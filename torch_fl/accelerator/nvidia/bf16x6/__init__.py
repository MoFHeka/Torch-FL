# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch-FL NVIDIA D64 BF16x6 attention."""


def __getattr__(name):
    if name != "triton":
        raise AttributeError(name)
    from torch_fl import native_host

    native_host.admit_bf16x6()
    from .interface import Attention
    from .triton_backend import triton_op

    globals()[name] = Attention(triton_op)
    return globals()[name]
