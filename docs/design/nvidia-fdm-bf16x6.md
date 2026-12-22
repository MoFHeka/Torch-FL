# NVIDIA BF16x6 Attention for FP32 D64 Tensors

BF16x6 attention emulates FP32 scaled dot-product attention (`head_dim = 64`) by
splitting each FP32 input into three BF16 limbs and summing the six leading BF16
Tensor Core products in FP32.

## Quick start

The NVIDIA native build registers two explicit FlagOS operators. The caller owns
the output and saved state and passes both to backward.

```python
import torch
import torch_fl

ops = torch.ops.flagos
scale = 0.125
q, k, v, grad = [torch.randn(1, 2, 128, 64).to("flagos") for _ in range(4)]
out, lse = ops.flash_attn_bf16x6_d64_fwd(q, k, v, scale)
dq, dk, dv = ops.flash_attn_bf16x6_d64_bwd(grad, q, k, v, out, lse, scale)
```

These operators are independent of `flash_attn_tf32_d64_{fwd,bwd}` and are not
affected by `FLAGOS_FDM_ALLOW_TF32`. Keep saved states with the matching operator and precision mode.

## API contract

- **Tensors**: Dense, non-causal FP32 tensors on one NVIDIA device. `q`, `out`,
  and `grad` have shape `[B, H, Sq, 64]`; `k` and `v` have shape `[B, H, Sk, 64]`.
  All dimensions must be positive with `B * H <= 65535`.
- **Alignment & Scale**: `scale` must be a finite FP32 value. Contiguous inputs
  must be 16-byte aligned; non-contiguous inputs are materialized automatically.
  Masks, bias, dropout, and causal attention are not supported.
- **Saved State**: By default, forward returns natural-log LSE with shape
  `[B, H, Sq]`. On Hopper (SM 9.0) with `Sq == Sk` divisible by 128, passing
  `save_stats=True` returns `[2, B, H, Sq]` containing `(row_max, 1 / row_sum)`
  where `lse = row_max - log(1 / row_sum)`. Backward infers the format from rank.
  Saved states are portable between the native and Triton BF16x6 backends.
- **Dynamic Range**: Because each operand is rounded into BF16 limbs, values
  near BF16 underflow or overflow lose precision compared to IEEE FP32.

## Backward policy and Triton adapter

```python
out, stats = ops.flash_attn_bf16x6_d64_fwd(q, k, v, scale, save_stats=True)
dq, dk, dv = ops.flash_attn_bf16x6_d64_bwd(
    grad, q, k, v, out, stats, scale, deterministic=True, head_batch=1
)
```

| `deterministic` | Implementation | `dQ` Reduction Order |
|---|---|---|
| Omitted / `None` | Split `dQ` and `dK/dV` passes (default) | Deterministic |
| `True` | Fused `dK/dV/dQ` + separate `dQ` fold | Deterministic (ascending key block) |
| `False` | Fused `dK/dV/dQ` + TMA bulk `reduce-add` | Nondeterministic |

- Fused backward (`deterministic=True` or `False`) requires Hopper (SM 9.0) with
  `Sq == Sk` divisible by 128, and accepts either saved-state format.
- `torch.use_deterministic_algorithms(True)` rejects `deterministic=False`.
- `head_batch` requires `deterministic=True` and bounds the `dQ` partial
  workspace by processing heads in chunks.

An optional Hopper Triton adapter exposes the same API and saved-state contract:

```python
from torch_fl.accelerator.nvidia.bf16x6 import triton

out, stats = triton.forward(q, k, v, scale, save_stats=True)
dq, dk, dv = triton.backward(
    grad, q, k, v, out, stats, scale, deterministic=True, head_batch=1
)
```

- Requires NVIDIA Hopper (SM 9.0) and Triton 3.2, 3.5, or 3.6 (`deterministic=False`
  requires Triton 3.5+).
- Arbitrary sequence lengths are supported via internal padding, key masking,
  and output trimming.

See [Hopper Implementation and Benchmarks](nvidia-fdm-hopper.md) for architecture,
CMake options, and performance results.
