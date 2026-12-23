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
    "sq,sk,gain",
    [
        (1, 1, 1),
        (1, 2, 1),
        (65, 79, 1),
        (167, 65, 1),
        (32, 48, 16),
        (128, 128, 1),
        (384, 384, 1),
    ],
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
def test_fdm_bf16x6_saved_state():
    if not hasattr(torch.ops.flagos, "flash_attn_bf16x6_d64_fwd"):
        assert not hasattr(torch.ops.flagos, "flash_attn_bf16x6_d64_bwd")
        return
    forward = torch.ops.flagos.flash_attn_bf16x6_d64_fwd
    backward = torch.ops.flagos.flash_attn_bf16x6_d64_bwd
    generator = torch.Generator().manual_seed(7)
    inputs = [torch.randn(1, 3, 384, 64, generator=generator) for _ in range(4)]
    q, k, v, grad = [t.to("flagos") for t in inputs]
    scale = 0.0625
    output, lse = forward(q, k, v, scale)
    try:
        paired_output, stats = forward(q, k, v, scale, save_stats=True)
    except RuntimeError as err:
        assert "Paired row statistics require SM90a" in str(err)
        with pytest.raises(RuntimeError, match="SM90a"):
            backward(grad, q, k, v, output, lse, scale, deterministic=False)
        return
    assert stats.shape == (2, *q.shape[:-1])
    assert stats.device == q.device and stats.dtype == q.dtype
    assert torch.equal(output.cpu(), paired_output.cpu())
    maximum, reciprocal = stats.cpu().unbind()
    torch.testing.assert_close(maximum - reciprocal.log(), lse.cpu())
    query, key, value, upstream = [x.double().requires_grad_() for x in inputs]
    ref = (query @ key.mT * scale).softmax(-1) @ value
    expected = torch.autograd.grad(ref, (query, key, value), upstream)
    torch.testing.assert_close(output.cpu().double(), ref, atol=1e-5, rtol=1e-5)

    def gradients(**options):
        return tuple(
            t.cpu()
            for t in backward(
                grad, q, k, v, paired_output, stats.clone(), scale, **options
            )
        )

    ordered = gradients(deterministic=True)
    batched = gradients(deterministic=True, head_batch=2)
    for a, b in zip(ordered, batched, strict=True):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    for results in (ordered, gradients(), gradients(deterministic=False)):
        for actual, target in zip(results, expected, strict=True):
            torch.testing.assert_close(actual.double(), target, atol=1e-5, rtol=1e-5)
    for invalid in (
        dict(head_batch=2),
        dict(deterministic=True, head_batch=0),
        dict(deterministic=False, head_batch=1),
    ):
        with pytest.raises(RuntimeError, match="head_batch"):
            gradients(**invalid)
    was_det = torch.are_deterministic_algorithms_enabled()
    was_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="Bulk dQ"):
            gradients(deterministic=False)
        for a, b in zip(ordered, gradients(deterministic=True), strict=True):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    finally:
        torch.use_deterministic_algorithms(was_det, warn_only=was_warn)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "sq,sk,paired",
    [
        (1, 2, False),
        (65, 167, False),
        (167, 65, False),
        (128, 128, False),
        (384, 384, True),
    ],
)
def test_fdm_bf16x6_triton_interop(sq, sk, paired):
    if not hasattr(torch.ops.flagos, "flash_attn_bf16x6_d64_fwd"):
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return
    from torch_fl.accelerator.nvidia import bf16x6

    assert torch_fl.flagos.is_available()
    implementation = bf16x6.triton
    rng = torch.Generator().manual_seed(7)
    q, k, v, grad = [
        torch.randn(1, n, 3, 64, generator=rng).to("flagos").transpose(1, 2)
        for n in (sq, sk, sk, sq)
    ]
    forward = torch.ops.flagos.flash_attn_bf16x6_d64_fwd
    backward = torch.ops.flagos.flash_attn_bf16x6_d64_bwd
    scale = 0.0625
    try:
        output, state = forward(q, k, v, scale, save_stats=paired)
    except RuntimeError as err:
        assert paired and "Paired row statistics require SM90a" in str(err)
        return
    actual, stats = implementation.forward(q, k, v, scale, save_stats=paired)

    def lse(saved):
        assert saved.device == q.device and saved.dtype == q.dtype
        if not paired:
            return saved.cpu()
        maximum, inverse = saved.cpu().unbind()
        return maximum - inverse.log()

    torch.testing.assert_close(lse(stats), lse(state), atol=1e-5, rtol=1e-5)
    from torch_fl.accelerator.nvidia.bf16x6.triton_backend import VERSION

    fused = sq == sk and sq % 128 == 0
    for mode in (None, True, False) if fused else (None,):
        options = dict(deterministic=mode, head_batch=2 if mode else None)
        try:
            reference = backward(grad, q, k, v, actual, stats, scale, **options)
        except RuntimeError as err:
            assert mode is not None and "require SM90a" in str(err)
            continue
        if mode is False and VERSION == (3, 2):
            with pytest.raises(ValueError, match="requires 3.5"):
                implementation.backward(grad, q, k, v, output, state, scale, **options)
            continue
        grads = implementation.backward(grad, q, k, v, output, state, scale, **options)
        for a, b in zip((actual, *grads), (output, *reference), strict=True):
            assert a.device == b.device == q.device
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=1e-5, rtol=1e-5)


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
