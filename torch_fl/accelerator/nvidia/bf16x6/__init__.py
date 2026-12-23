# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch-FL NVIDIA BF16x6 attention and frozen linear operators."""

from functools import cache


@cache
def _admit_triton():
    from torch_fl import native_host

    native_host.admit_bf16x6()


def __getattr__(name):
    if name in ("linear_bf16x6", "linear_bf16x6_dx"):
        from . import linear

        return getattr(linear, name)
    if name != "triton":
        raise AttributeError(name)
    _admit_triton()
    from .interface import Attention
    from .triton_backend import triton_op

    globals()[name] = Attention(triton_op)
    return globals()[name]
