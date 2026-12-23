# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import torch_fl
from torch_fl.accelerator.nvidia.bf16x6 import linear_bf16x6, linear_bf16x6_dx


@pytest.mark.anyplatform
@pytest.mark.parametrize("backend", ["cute", "triton", "triton_manual"])
@pytest.mark.parametrize(
    "shape,n,bias", [((128, 64), 192, False), ((2, 128, 384), 128, True)]
)
def test_frozen_linear(backend, shape, n, bias):
    if not hasattr(torch.ops.flagos, "flash_attn_bf16x6_d64_fwd"):
        assert not hasattr(torch.ops.flagos, "_linear_bf16x6")
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return

    rng = torch.Generator().manual_seed(7)
    x = torch.randn(shape, generator=rng)
    w = torch.randn(n, shape[-1], generator=rng)
    b = torch.randn(n, generator=rng) if bias else None
    dy = torch.randn(*shape[:-2], n, shape[-2], generator=rng)
    stream = torch_fl.flagos.Stream()
    with torch_fl.flagos.stream(stream):
        inputs = x.to("flagos").requires_grad_()
        weight = w.to("flagos")
        offset = b.to("flagos") if bias else None
        grad = dy.to("flagos").transpose(-1, -2)
        if backend == "cute" and not hasattr(torch.ops.flagos, "_linear_bf16x6"):
            with pytest.raises(RuntimeError, match="SM90a"):
                linear_bf16x6(inputs, weight, backend=backend)
            return
        if backend == "triton":
            from torch_fl.accelerator.nvidia.bf16x6.triton_dot import VERSION

            if VERSION != (3, 6):
                with pytest.raises(RuntimeError, match="Triton 3.6"):
                    linear_bf16x6(inputs, weight, backend=backend)
                return
        output = linear_bf16x6(inputs, weight, offset, backend=backend)
        assert len(output.grad_fn.saved_tensors) == 1
        assert output.grad_fn.saved_tensors[0].data_ptr() == weight.data_ptr()
        (dx,) = torch.autograd.grad(output, inputs, grad)
        explicit = linear_bf16x6_dx(grad, weight, backend=backend)
        with torch.no_grad():
            repeated = linear_bf16x6(inputs, weight, offset, backend=backend)
    stream.synchronize()
    assert not repeated.requires_grad
    assert torch.equal(output.cpu(), repeated.cpu())
    assert torch.equal(dx.cpu(), explicit.cpu())
    assert torch.equal(weight.cpu(), w) and torch.equal(inputs.cpu(), x)
    expected = torch.nn.functional.linear(
        x.double(), w.double(), b.double() if bias else None
    )
    for result, ref in ((output, expected), (dx, dy.mT.double() @ w.double())):
        assert result.shape == ref.shape
        assert result.dtype == torch.float32 and result.device == inputs.device
        assert (result.cpu().double() - ref).norm() <= 1e-5 * ref.norm()


@pytest.mark.anyplatform
def test_frozen_linear_rejects_invalid_inputs():
    x = torch.empty(128, 64)
    w = torch.empty(128, 64)
    with pytest.raises(ValueError, match="frozen"):
        linear_bf16x6(x, w.requires_grad_(), backend="cute")
    w = w.detach()
    with pytest.raises(ValueError, match="frozen"):
        linear_bf16x6(x, w, torch.empty(128, requires_grad=True), backend="triton")
    with pytest.raises(ValueError, match="full tiles"):
        linear_bf16x6(x[:-1], w, backend="cute")
    with pytest.raises(ValueError, match="matching projection"):
        linear_bf16x6_dx(x, w, backend="triton")
    with pytest.raises(ValueError, match="FP32"):
        linear_bf16x6(x, w.half(), backend="triton")
    with pytest.raises(ValueError, match="FP32"):
        linear_bf16x6(x, w, torch.empty(64), backend="cute")
    with pytest.raises(ValueError, match="contiguous weight"):
        linear_bf16x6(x, torch.empty(64, 128).T, backend="cute")
    with pytest.raises(ValueError, match="alignment"):
        linear_bf16x6(x, w, torch.empty(129)[1:], backend="triton")
    with pytest.raises(ValueError, match="CUDA or FlagOS"):
        linear_bf16x6(x, w, backend="cute")
    with pytest.raises(ValueError, match="Expected triton"):
        linear_bf16x6(x, w, backend="auto")
    with pytest.raises(ValueError, match="negative views"):
        linear_bf16x6(x, torch._neg_view(w), backend="cute")
    with pytest.raises(ValueError, match="positive"):
        linear_bf16x6(x[:0], w, backend="triton")
    with pytest.raises(ValueError, match="2D or 3D"):
        linear_bf16x6(x.view(1, 1, 128, 64), w, backend="cute")
    with pytest.raises(ValueError, match="indexing limits"):
        linear_bf16x6(x[:1].expand(2**24, -1), w, backend="triton_manual")
