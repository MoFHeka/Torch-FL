# Frozen BF16x6 linear on NVIDIA Hopper

Use one operator for attention projections and feed-forward layers. Backend
selection is independent of attention and global TF32 settings.

```python
from torch_fl.accelerator.nvidia.bf16x6 import linear_bf16x6, linear_bf16x6_dx

y = linear_bf16x6(x, weight, bias, backend="triton")
dx = linear_bf16x6_dx(dy, weight, backend="triton")
```

With frozen contiguous weight `[N, K]` and optional frozen contiguous bias
`[N]`, forward computes `x @ weight.T + bias` and backward computes
`dy @ weight`. Autograd saves only the weight. The input and upstream gradient
may have two or three dimensions. Noncontiguous activations are made contiguous
once. The weight is read in place in both directions. All operands must be
FP32 on the same SM90 device with 16-byte alignment for contiguous inputs.
The flattened row count must be divisible by 128 and both channel counts by
64. All dimensions must be positive. Each matrix must fit signed 32-bit
element indexing. Resolve lazy negative views before calling. Unsupported
inputs raise an error.

| Backend | Requirements | Computation |
| --- | --- | --- |
| `triton` | Triton 3.6 | Compiler BF16x6 dot |
| `triton_manual` | Triton 3.2, 3.5 or 3.6 | Shared six-product schedule |
| `cute` | NVIDIA native FlagOS build with `FLAGOS_NVIDIA_BF16X6_SM90=ON` | CuTe WGMMA |

Each reduction tile starts a fresh FP32 partial sum. The output accumulator
adds completed partials in order and applies bias once. Triton splits operands
inside each program. CuTe packs the two matrices once per call into temporary
storage using six bytes per FP32 element. A TMA producer feeds two consumer
warp groups. Each group owns its output rows, so no cross-block reduction is
needed. The packed storage is released after the launch and is never cached
across calls. The compiler and explicit schedules can round differently. Use
finite inputs within BF16 range; special values, overflow, and subnormals can
differ from IEEE FP32.

## Launch policy

For an output width not divisible by 128, Triton uses a 64 by 64 output tile
with four warps. Other shapes use 128 by 128 with eight warps. Both use a
reduction depth of 32, three pipeline stages, and 8-row CTA swizzling for L2
locality without first-call autotuning or device synchronization. CuTe uses 128
rows, 64 or 128 columns, a reduction depth of 64, and 8-row CTA swizzling. Its
workspace in bytes is `6 * (input.numel() + weight.numel())`.

See [NVIDIA BF16x6 Hopper Implementation](nvidia-fdm-hopper.md) for shared
pipeline architecture and CMake build options.
