# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import triton
import triton.language as tl

from .engine import TorchEngine
from .policy import (
    HEAD,
    LOG2E,
    SCALE,
    Pass,
    device_sms,
    encode_schedule,
    resolve_reduction,
    validate_pipeline,
)

FORWARD = tl.constexpr(Pass.FORWARD.value)
QUERY = tl.constexpr(Pass.QUERY.value)
KEY_VALUE = tl.constexpr(Pass.KEY_VALUE.value)
ORDERED = tl.constexpr(Pass.ORDERED.value)
BULK = tl.constexpr(Pass.BULK.value)


@triton.jit
def _load_rows(X, rows, D: tl.constexpr):
    idx = ((rows // D) * 3 * D + rows % D)[:, None] * D + tl.arange(0, D)[None, :]
    return (tl.load(X + idx), tl.load(X + idx + D * D), tl.load(X + idx + 2 * D * D))


VERSION = tuple(map(int, triton.__version__.split(".")[:2]))
if VERSION == (3, 2):
    from triton.tools.experimental_descriptor import create_2d_tma_descriptor

    def _descriptor(t):
        return create_2d_tma_descriptor(
            t.data_ptr(), t.numel() // HEAD, HEAD, HEAD, HEAD, t.element_size()
        )

    @triton.jit
    def _load_tile(X, row, D: tl.constexpr):
        return tl._experimental_descriptor_load(X, [row, 0], [D, D], tl.bfloat16)
elif VERSION in ((3, 5), (3, 6)):
    from triton.tools.tensor_descriptor import TensorDescriptor

    def _descriptor(t):
        return TensorDescriptor.from_tensor(t.view(-1, HEAD), [HEAD, HEAD])

    @triton.jit
    def _load_tile(X, row, D: tl.constexpr):
        return X.load([row, 0])
else:
    raise RuntimeError("Supported Triton compiler lines are 3.2, 3.5 and 3.6")


@triton.jit
def _load_streamed(X, offset, D: tl.constexpr, TMA: tl.constexpr):
    if TMA:
        row = offset * 3
        return (
            _load_tile(X, row, D),
            _load_tile(X, row + D, D),
            _load_tile(X, row + 2 * D, D),
        )
    else:
        return _load_rows(X, offset + tl.arange(0, D), D)


@triton.jit
def _split(x):
    hi = x.to(tl.bfloat16)
    rem = x - hi.to(tl.float32)
    mid = rem.to(tl.bfloat16)
    return (hi, mid, (rem - mid.to(tl.float32)).to(tl.bfloat16))


@triton.jit
def _limb(h, m, low, index: tl.constexpr):
    if index == 0:
        return h
    elif index == 1:
        return m
    else:
        return low


@triton.jit
def _dot(ah, am, al, bh, bm, bl, PAIRS: tl.constexpr, TRANSPOSE: tl.constexpr):
    partial = tl.full(
        (ah.shape[0], bh.shape[0] if TRANSPOSE else bh.shape[1]), 0, tl.float32
    )
    # Stop at the sentinel above the last pair encoded by policy.encode_schedule.
    for i in tl.static_range(6):
        if (PAIRS >> (4 * i)) > 1:
            x = _limb(ah, am, al, (PAIRS >> (4 * i)) & 3)
            y = _limb(bh, bm, bl, (PAIRS >> (4 * i + 2)) & 3)
            if TRANSPOSE:
                partial = tl.dot(x, tl.trans(y), partial)
            else:
                partial = tl.dot(x, y, partial)
    return partial


@triton.jit
def _forward_exp(x, FTZ: tl.constexpr):
    if FTZ:
        return tl.inline_asm_elementwise(
            "ex2.approx.ftz.f32 $0, $1;",
            constraints="=f,f",
            args=[x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    else:
        return tl.exp2(x)


@triton.jit
def _attention_pass(
    A,
    B,
    X,
    Y,
    Out,
    DV,
    Max,
    Inv,
    Delta,
    Partial,
    first,
    size,
    N: tl.constexpr,
    STREAM: tl.constexpr,
    VALID_KEYS: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    SCALE_FACTOR: tl.constexpr,
    LOG: tl.constexpr,
    MODE: tl.constexpr,
    PAIRS: tl.constexpr,
    TMA: tl.constexpr,
    FTZ: tl.constexpr,
    CONDITIONAL: tl.constexpr,
    OVERLAP: tl.constexpr,
    PERSIST: tl.constexpr,
    SAVE_STATS: tl.constexpr,
    HAS_INV: tl.constexpr,
):
    if PERSIST:
        start, stop, step = tl.program_id(0), size * (N // M), tl.num_programs(0)
    else:
        start, stop, step = 0, 1, 1
    # Nonpersistent CTAs compile to a single tile. Persistent CTAs stride across jobs.
    for job in range(start, stop, step):
        if PERSIST:
            head, block = job // (N // M), job % (N // M)
        else:
            head, block = tl.program_id(1), tl.program_id(0)
        base = (first + head) * STREAM
        rows = (first + head) * N + block * M + tl.arange(0, M)
        # Row passes fix Q/dO and stream K/V. Key-owned passes reverse these roles.
        ah, am, al = _load_rows(A, rows, D)
        acc = tl.zeros((M, D), tl.float32)
        if MODE == FORWARD:
            m = tl.full((M,), -float("inf"), tl.float32)
            z = tl.zeros((M,), tl.float32)
        else:
            bh, bm, bl = _load_rows(B, rows, D)
            if MODE == QUERY:
                maximum = tl.load(Max + rows)[:, None]
                if HAS_INV:
                    inv = tl.load(Inv + rows)[:, None]
                delta = tl.load(Delta + rows)[:, None]
            else:
                dv = tl.zeros((M, D), tl.float32)
        if OVERLAP:
            kh, km, kl = _load_streamed(X, base, D, TMA)
            score = _dot(ah, am, al, kh, km, kl, PAIRS, True) * SCALE_FACTOR
        for tile in range(0, STREAM, D):
            cols = base + tile + tl.arange(0, D)
            if OVERLAP:
                s = score
                if tile + D < STREAM:
                    kh, km, kl = _load_streamed(X, base + tile + D, D, TMA)
                    score = _dot(ah, am, al, kh, km, kl, PAIRS, True) * SCALE_FACTOR
            else:
                xh, xm, xl = _load_streamed(X, base + tile, D, TMA)
                s = _dot(ah, am, al, xh, xm, xl, PAIRS, True) * SCALE_FACTOR
            # Only query-owned passes reduce over the padded key axis.
            if MODE < KEY_VALUE and VALID_KEYS < STREAM:
                s = tl.where(
                    tile + tl.arange(0, D)[None, :] < VALID_KEYS, s, -float("inf")
                )
            yh, ym, yl = _load_streamed(Y, base + tile, D, TMA)
            if MODE == FORWARD:
                new_m = tl.maximum(m, tl.max(s, 1))
                if CONDITIONAL:
                    new_m = tl.where((m - new_m) * LOG >= -1.0, m, new_m)
                alpha = _forward_exp((m - new_m) * LOG, FTZ)
                p = _forward_exp((s - new_m[:, None]) * LOG, FTZ)
                z = z * alpha + tl.sum(p, 1)
                ph, pm, pl = _split(p)
                acc = acc * alpha[:, None] + _dot(ph, pm, pl, yh, ym, yl, PAIRS, False)
                m = new_m
            else:
                if MODE >= KEY_VALUE:
                    maximum = tl.load(Max + cols)[None, :]
                    if HAS_INV:
                        inv = tl.load(Inv + cols)[None, :]
                    delta = tl.load(Delta + cols)[None, :]
                p = tl.exp2((s - maximum) * LOG)
                if HAS_INV:
                    p = p * inv
                if MODE >= KEY_VALUE:
                    ph, pm, pl = _split(p)
                    dv += _dot(ph, pm, pl, yh, ym, yl, PAIRS, False)
                ds = p * (_dot(bh, bm, bl, yh, ym, yl, PAIRS, True) - delta)
                ph, pm, pl = _split(ds)
                acc += _dot(ph, pm, pl, xh, xm, xl, PAIRS, False)
                if MODE >= ORDERED:
                    dh, dm, dl = _split(tl.trans(ds))
                    dq = _dot(dh, dm, dl, ah, am, al, PAIRS, False)
                    if MODE == BULK:
                        Partial.atomic_add([base + tile, 0], dq * SCALE_FACTOR)
                    else:
                        offset = ((block.to(tl.int64) * size + head) * N + tile) * D
                        tl.store(
                            Partial
                            + offset
                            + tl.arange(0, D)[:, None] * D
                            + tl.arange(0, D)[None, :],
                            dq * SCALE_FACTOR,
                        )
        dst = rows[:, None] * D + tl.arange(0, D)[None, :]
        if MODE == FORWARD:
            reciprocal = 1.0 / z
            if SAVE_STATS:
                tl.store(Max + rows, m)
                tl.store(Inv + rows, reciprocal)
            else:
                tl.store(Max + rows, m + tl.log(z))
            tl.store(Out + dst, acc * reciprocal[:, None])
        else:
            tl.store(Out + dst, acc * SCALE_FACTOR)
            if MODE >= KEY_VALUE:
                tl.store(DV + dst, dv)


@dataclass(frozen=True)
class Tile:
    groups: int = 2
    stages: int = 2
    tma: bool = True
    persistent: bool = False

    def __post_init__(self):
        validate_pipeline(self.groups, self.stages)
        if type(self.tma) is not bool or type(self.persistent) is not bool:
            raise ValueError("TMA and persistent flags must be boolean")


def triton_op(
    rounds=6,
    groups=2,
    stages=2,
    tma=True,
    *,
    tiles=None,
    reduction=None,
    deterministic=None,
    head_batch=None,
    ftz=False,
    conditional=False,
    overlap=False,
    scale=SCALE,
    valid_keys=None,
    save_stats=True,
    saved_output=None,
    saved_stats=None,
):
    """Build a Torch engine with independent forward, dQ and dK/dV tile choices."""
    reduction = resolve_reduction(reduction, deterministic, head_batch, rounds)
    if reduction == "bulk" and VERSION == (3, 2):
        raise ValueError("Triton bulk reduction requires 3.5")
    if tiles is None:
        tiles = (Tile(groups, stages, tma),) * 2 + (
            Tile(1 if reduction != "split" else groups, stages, tma),
        )
    if len(tiles) != 3:
        raise ValueError("Expected forward, dQ and dK+dV tiles")
    if reduction != "split" and tiles[2].groups != 1:
        raise ValueError("Fused dQ requires one key/value compute group")
    schedule = encode_schedule(rounds)

    def bind(engine):
        q, k, v = engine.packed[:3]
        operands = [(q, q, k, v, engine.results[0])]
        dv = None
        if not engine.forward_only:
            dout = engine.packed[3]
            _, dq, dk, dv = engine.results
            operands.extend(((q, dout, k, v, dq), (k, v, q, dout, dk)))
        descriptors = {}

        def stream(t, tile):
            if not tile.tma:
                return t
            if t not in descriptors:
                descriptors[t] = _descriptor(t)
            return descriptors[t]

        passes = tuple(
            (a, b, stream(x, t), stream(y, t), dst)
            for t, (a, b, x, y, dst) in zip(
                tiles[: len(operands)],
                operands,
                strict=True,
            )
        )
        n, heads, stats, scratch = (
            engine.n,
            engine.heads,
            engine.stats,
            engine.dq_partials,
        )
        if reduction == "bulk":
            scratch = _descriptor(scratch)
        keys = engine.keys
        if any(
            length % (HEAD * t.groups)
            for length, t in zip((n, n, keys), tiles, strict=True)
        ):
            raise ValueError("Every pass must cover complete tiles")
        max_ptr, inv_ptr, delta_ptr = (
            stats[0],
            stats[1] if stats[1] is not None else stats[0],
            stats[2],
        )

        def run(mode, first=0, size=heads):
            idx = min(mode, Pass.KEY_VALUE)
            tile = tiles[idx]
            owned, streamed = (keys, n) if mode >= Pass.KEY_VALUE else (n, keys)
            blocks = owned // (tile.groups * HEAD)
            jobs = blocks * size
            grid = (
                (min(device_sms(q.device), jobs),)
                if tile.persistent
                else (blocks, size)
            )
            return _attention_pass[grid](
                *passes[idx],
                dv,
                max_ptr,
                inv_ptr,
                delta_ptr,
                scratch,
                first,
                size,
                owned,
                streamed,
                keys if valid_keys is None else valid_keys,
                tile.groups * HEAD,
                HEAD,
                scale,
                LOG2E,
                int(mode),
                schedule,
                tile.tma,
                ftz and mode == Pass.FORWARD,
                conditional and mode == Pass.FORWARD,
                overlap and mode == Pass.FORWARD,
                tile.persistent,
                engine.save_stats and mode == Pass.FORWARD,
                engine.has_inv and mode != Pass.FORWARD,
                num_warps=4 * tile.groups,
                num_stages=tile.stages,
            )

        return run

    return lambda x: TorchEngine(
        x,
        tiles[2].groups,
        bind,
        reduction,
        head_batch,
        save_stats=save_stats,
        saved_output=saved_output,
        saved_stats=saved_stats,
    )
