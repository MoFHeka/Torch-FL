# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from .policy import (
    HEAD,
    LIMBS,
    Pass,
    batch_size,
    ordered_splits,
    packet_shape,
    validate_tiles,
)

PACKET_LIMBS = tl.constexpr(LIMBS)


@triton.jit
def _store_packet(src, Packed, tile, pos, D: tl.constexpr):
    for j in tl.static_range(PACKET_LIMBS):
        part = src.to(tl.bfloat16)
        tl.store(Packed + (tile * PACKET_LIMBS + j) * D * D + pos, part)
        src = src - part.to(tl.float32)


@triton.jit
def _pack_input(
    Q,
    K,
    V,
    Grad,
    Output,
    PQ,
    PK,
    PV,
    PG,
    Delta,
    query_tiles,
    key_tiles,
    D: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    # Flatten the operand grids so rectangular attention launches no empty CTAs.
    job = tl.program_id(0)
    if job < query_tiles:
        src, dst, tile = Q, PQ, job
    elif job < query_tiles + key_tiles:
        src, dst, tile = K, PK, job - query_tiles
    elif job < query_tiles + 2 * key_tiles:
        src, dst, tile = V, PV, job - query_tiles - key_tiles
    else:
        src, dst, tile = Grad, PG, job - query_tiles - 2 * key_tiles
    pos = tl.arange(0, D * D)
    idx = tile * D * D + pos
    values = tl.load(src + idx)
    if BACKWARD:
        if job >= query_tiles + 2 * key_tiles:
            val = tl.reshape(values * tl.load(Output + idx), (D, D))
            tl.store(Delta + tile * D + tl.arange(0, D), tl.sum(val, axis=1))
    _store_packet(values, dst, tile, pos, D)


@triton.jit
def _fold_dq_partials(Partial, Out, stride, count: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.load(Partial + idx)
    for i in tl.static_range(1, count):
        total += tl.load(Partial + idx + i * stride)
    tl.store(Out + idx, total)


class TorchEngine:
    """Own Torch buffers for one set of attention inputs."""

    def __init__(
        self,
        x,
        groups,
        bind,
        reduction,
        head_batch,
        *,
        save_stats=True,
        saved_output=None,
        saved_stats=None,
    ):
        validate_tiles(x, groups)
        q, k = x[:2]
        self.heads = q.size(0) * q.size(1)
        self.n = q.size(-2)
        self.keys = k.size(-2)
        self.forward_only = len(x) == 3
        self.save_stats = save_stats
        self.reduction = reduction
        self.head_batch = batch_size(self.heads, head_batch)
        if self.forward_only and reduction != "split":
            raise ValueError("Fused backward requires dO")
        if not self.forward_only and (saved_output is None or saved_stats is None):
            raise ValueError("Backward requires forward output and saved state")
        if reduction == "ordered":
            splits = ordered_splits(self.keys, groups, self.head_batch, self.n)

        self.inputs = x
        self.packed = [
            torch.empty(packet_shape(t.numel()), device=q.device, dtype=torch.bfloat16)
            for t in x
        ]
        if self.forward_only:
            self.results = [torch.empty_like(q)]
            self.saved = q.new_empty((2, *q.shape[:-1]) if save_stats else q.shape[:-1])
            maximum, inverse = self.saved.unbind() if save_stats else (self.saved, None)
            delta = self.dq_partials = None
        else:
            maximum, inverse = saved_stats
            self.results = [saved_output, *(torch.empty_like(t) for t in x[:3])]
            delta = q.new_empty(q.shape[:-1])
            self.dq_partials = (
                q.new_empty((splits, self.head_batch, self.n, HEAD))
                if reduction == "ordered"
                else self.results[1]
            )
        self.stats = maximum, inverse, delta
        self.has_inv = inverse is not None
        self.launch_pass = bind(self)

    def _pack(self):
        q, k, v = self.inputs[:3]
        pq, pk, pv = self.packed[:3]
        backward = not self.forward_only
        tiles = sum(map(len, self.packed))
        _pack_input[(tiles,)](
            q,
            k,
            v,
            self.inputs[3] if backward else q,
            self.results[0],
            pq,
            pk,
            pv,
            self.packed[3] if backward else pq,
            self.stats[2],
            len(pq),
            len(pk),
            HEAD,
            backward,
            num_warps=4,
        )

    def forward(self):
        self._pack()
        self.launch_pass(Pass.FORWARD)

    def forward_state(self):
        return self.results[0], self.saved

    def gradients(self):
        return self.results[1:]

    def backward(self):
        self._pack()
        if self.reduction == "split":
            self.launch_pass(Pass.QUERY)
            self.launch_pass(Pass.KEY_VALUE)
        elif self.reduction == "bulk":
            self.dq_partials.zero_()
            self.launch_pass(Pass.BULK)
        elif self.reduction == "ordered":
            dst = self.results[1].flatten(0, 1)
            for first in range(0, self.heads, self.head_batch):
                size = min(self.head_batch, self.heads - first)
                self.launch_pass(Pass.ORDERED, first, size)
                # Partials are packed using the actual head count of the last batch.
                stride = size * self.n * HEAD
                block = 1024
                _fold_dq_partials[(stride // block,)](
                    self.dq_partials, dst[first:], stride, len(self.dq_partials), block
                )
        else:
            raise ValueError(f"Unknown dQ reduction {self.reduction}")
