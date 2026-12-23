# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl

from .policy import encode_schedule
from .triton_dot import VERSION, _dot, _split

_PAIRS = encode_schedule(6)


@triton.jit
def _linear(
    A,
    W,
    Bias,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SK: tl.constexpr,
    SN: tl.constexpr,
    NATIVE: tl.constexpr,
    PAIRS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = M // BM
    num_n = N // BN
    group_blocks = GROUP_M * num_n
    first_m = (pid // group_blocks) * GROUP_M
    group_m = tl.minimum(num_m - first_m, GROUP_M)
    in_group = pid % group_blocks
    i = (first_m + in_group % group_m) * BM + tl.arange(0, BM)
    j = (in_group // group_m) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        a = tl.load(A + i[:, None] * K + k[None, :])
        w = tl.load(W + k[:, None] * SK + j[None, :] * SN)
        if NATIVE:
            partial = tl.dot(a, w, input_precision="bf16x6", out_dtype=tl.float32)
        else:
            ah, am, al = _split(a)
            wh, wm, wl = _split(w)
            partial = _dot(ah, am, al, wh, wm, wl, PAIRS, False)
        acc += partial
    if Bias is not None:
        acc += tl.load(Bias + j)[None, :]
    tl.store(Y + i[:, None] * N + j[None, :], acc)


def project(a, rhs, bias, *, native):
    if native and VERSION != (3, 6):
        raise RuntimeError("Native bf16x6 dot requires Triton 3.6")
    if not native and VERSION not in ((3, 2), (3, 5), (3, 6)):
        raise RuntimeError("Scheduled bf16x6 requires Triton 3.2, 3.5 or 3.6")
    m, k = a.shape
    n = rhs.size(1)
    bm, bn, warps = (64, 64, 4) if n % 128 else (128, 128, 8)
    result = a.new_empty((m, n))
    _linear[((m // bm) * (n // bn),)](
        a,
        rhs,
        bias,
        result,
        m,
        n,
        k,
        *rhs.stride(),
        native,
        _PAIRS,
        bm,
        bn,
        32,
        8,
        num_warps=warps,
        num_stages=3,
    )
    return result
