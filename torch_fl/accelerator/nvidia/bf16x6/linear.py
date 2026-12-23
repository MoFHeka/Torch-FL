# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

from . import _admit_triton
from .policy import require_sm90, validate_tensor


def _dimensions(x, weight, dx):
    if x.ndim not in (2, 3) or weight.ndim != 2:
        raise ValueError("Expected a 2D or 3D input and a 2D weight")
    n, k = weight.shape[::-1] if dx else weight.shape
    if x.size(-1) != k or min(n, k, x.numel()) <= 0:
        raise ValueError("Expected positive, matching projection dimensions")
    m = x.numel() // k
    if m % 128 or n % 64 or k % 64:
        raise ValueError("Expected full tiles of 128 rows and 64 channels")
    if max(m * n, m * k, n * k) >= 2**31:
        raise ValueError("Linear exceeds signed 32-bit indexing limits")
    return m, n, k


class _FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, backend, dx):
        if weight.requires_grad or (bias is not None and bias.requires_grad):
            raise ValueError("BF16x6 requires frozen weight and bias")
        if backend not in ("triton", "triton_manual", "cute"):
            raise ValueError("Expected triton, triton_manual or cute")
        m, n, k = _dimensions(x, weight, dx)
        validate_tensor(x, x, x.shape)
        validate_tensor(weight, x, weight.shape)
        if bias is not None:
            validate_tensor(bias, x, (n,))
        if not weight.is_contiguous() or (
            bias is not None and not bias.is_contiguous()
        ):
            raise ValueError("Expected contiguous weight and bias")
        if x.is_neg() or weight.is_neg() or (bias is not None and bias.is_neg()):
            raise ValueError("Resolve negative views before calling BF16x6 linear")
        if x.device.type not in ("cuda", "flagos"):
            raise ValueError("Expected CUDA or FlagOS inputs")
        require_sm90(x.device)
        ctx.save_for_backward(weight)
        ctx.backend, ctx.dx = backend, dx
        with torch.cuda.device(x.device.index):
            a = x.contiguous().view(m, k)
            if backend == "cute":
                if not hasattr(torch.ops.flagos, "_linear_bf16x6"):
                    raise RuntimeError("CuTe linear requires an SM90a native build")
                result = torch.ops.flagos._linear_bf16x6(a, weight, bias, dx)
            else:
                rhs = weight if dx else weight.T
                _admit_triton()
                from .triton_linear import project

                result = project(a, rhs, bias, native=backend == "triton")
        return result.view(*x.shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_output):
        (weight,) = ctx.saved_tensors
        grad = _FrozenLinear.apply(grad_output, weight, None, ctx.backend, not ctx.dx)
        return grad, None, None, None, None


def linear_bf16x6(x, weight, bias=None, *, backend):
    """Compute x @ weight.T + bias with frozen FP32 parameters on Hopper."""
    return _FrozenLinear.apply(x, weight, bias, backend, False)


def linear_bf16x6_dx(grad_output, weight, *, backend):
    """Compute grad_output @ weight without retaining the forward activation."""
    return _FrozenLinear.apply(grad_output, weight, None, backend, True)
