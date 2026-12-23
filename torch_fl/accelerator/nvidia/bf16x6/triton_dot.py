# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl

VERSION = tuple(map(int, triton.__version__.split(".")[:2]))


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
