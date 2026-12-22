# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import torch_fl


@pytest.mark.anyplatform
def test_fdm_registration():
    native = hasattr(torch.ops.flagos, "flash_attn_tf32_d64_fwd")
    for direction in ("fwd", "bwd"):
        assert hasattr(torch.ops.flagos, f"flash_attn_bf16x6_d64_{direction}") == native


def _attention(name, tensors, scale):
    q, k, v, grad = tensors
    forward = getattr(torch.ops.flagos, f"flash_attn_{name}_d64_fwd")
    backward = getattr(torch.ops.flagos, f"flash_attn_{name}_d64_bwd")
    out, lse = forward(q, k, v, scale)
    return (out, lse, *backward(grad, q, k, v, out, lse, scale))


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "sq,sk,gain", [(1, 1, 1), (65, 79, 1), (32, 48, 16), (128, 128, 1), (384, 384, 1)]
)
def test_fdm_bf16x6(monkeypatch, sq, sk, gain):
    if not hasattr(torch.ops.flagos, "flash_attn_tf32_d64_fwd"):
        assert not hasattr(torch.ops.flagos, "flash_attn_bf16x6_d64_fwd")
        return

    generator = torch.Generator().manual_seed(13)
    inputs = [torch.randn(2, n, 3, 64, generator=generator) for n in (sq, sk, sk, sq)]
    inputs[0].mul_(gain)
    tensors = [x.to("flagos").transpose(1, 2) for x in inputs]
    q, k, v, grad = [x.transpose(1, 2).double().requires_grad_() for x in inputs]
    scale = 0.125
    scores = (q @ k.mT) * scale
    out = scores.softmax(-1) @ v
    expected = (out, scores.logsumexp(-1), *torch.autograd.grad(out, (q, k, v), grad))

    monkeypatch.delenv("FLAGOS_FDM_ALLOW_TF32", raising=False)
    actual = _attention("bf16x6", tensors, scale)
    for results in (actual, _attention("tf32", tensors, scale)):
        for value, ref in zip(results, expected, strict=True):
            assert value.device == tensors[0].device
            assert value.dtype == torch.float32
            torch.testing.assert_close(value.cpu().double(), ref, atol=1e-4, rtol=1e-4)

    monkeypatch.setenv("FLAGOS_FDM_ALLOW_TF32", "1")
    repeated = _attention("bf16x6", tensors, scale)
    for a, b in zip(actual, repeated, strict=True):
        assert torch.equal(a.cpu(), b.cpu())


@pytest.mark.anyplatform
def test_fdm_bf16x6_invalid_inputs():
    if not hasattr(torch.ops.flagos, "flash_attn_tf32_d64_fwd"):
        assert not hasattr(torch.ops.flagos, "flash_attn_bf16x6_d64_bwd")
        return
    assert torch_fl.flagos.is_available()
    x = torch.zeros(1, 2, 4, 64).to("flagos")
    forward = torch.ops.flagos.flash_attn_bf16x6_d64_fwd
    with pytest.raises(RuntimeError, match="FP32"):
        forward(x, x, x.bfloat16(), 0.125)
    with pytest.raises(RuntimeError, match="expected"):
        forward(x, x[:, :, :2], x, 0.125)
    with pytest.raises(RuntimeError, match="positive lengths"):
        forward(x, x[:, :, :0], x[:, :, :0], 0.125)
    with pytest.raises(RuntimeError, match="positive lengths"):
        forward(x[:0], x[:0], x[:0], 0.125)
    with pytest.raises(RuntimeError, match="expected"):
        torch.ops.flagos.flash_attn_bf16x6_d64_bwd(x, x, x, x, x, x, 0.125)

    with pytest.raises(RuntimeError, match="SM90a"):
        forward(x, x, x, 0.125, save_stats=True)
    out, lse = forward(x, x, x, 0.125)
    with pytest.raises(RuntimeError, match="SM90a"):
        torch.ops.flagos.flash_attn_bf16x6_d64_bwd(
            x, x, x, x, out, lse, 0.125, deterministic=True
        )


@pytest.mark.anyplatform
@pytest.mark.parametrize("allow_tf32", ["0", "1"])
def test_fdm_fp32_validates_before_launch(monkeypatch, allow_tf32):
    if not hasattr(torch.ops.flagos, "flash_attn_tf32_d64_fwd"):
        return
    monkeypatch.setenv("FLAGOS_FDM_ALLOW_TF32", allow_tf32)
    forward = torch.ops.flagos.flash_attn_tf32_d64_fwd
    backward = torch.ops.flagos.flash_attn_tf32_d64_bwd
    x = torch.zeros(1, 2, 4, 64).to("flagos")
    lse = torch.zeros(1, 2, 4).to("flagos")
    misaligned = torch.zeros(x.numel() + 1).to("flagos")[1:].view_as(x)
    with pytest.raises(RuntimeError, match="aligned"):
        forward(misaligned, x, x, 0.125)
    with pytest.raises(RuntimeError, match="expected"):
        forward(x, x[:, :1], x[:, :1], 0.125)
    with pytest.raises(RuntimeError, match="finite"):
        forward(x, x, x, float("inf"))
    for invalid in (x, lse[..., :2], lse.bfloat16(), lse.cpu()):
        with pytest.raises(RuntimeError, match="expected|FP32"):
            backward(x, x, x, x, x, invalid, 0.125)
    for index in range(5):
        args = [x] * 5
        args[index] = x[:, :1]
        with pytest.raises(RuntimeError, match="expected"):
            backward(*args, lse, 0.125)

    empty = x[:, :, :0]
    output, state = forward(empty, x, x, 0.125)
    dq, dk, dv = backward(empty, empty, x, x, output, state, 0.125)
    assert output.shape == dq.shape == empty.shape
    assert state.shape == empty.shape[:-1]
    for grad in (dk, dv):
        assert torch.equal(grad.cpu(), x.cpu())
