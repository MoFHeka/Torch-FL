# NVIDIA BF16x6 Hopper Implementation

This document describes the architecture, build options, and H100 benchmarks for
the [BF16x6 FP32 D64 attention operators](nvidia-fdm-bf16x6.md).

## Dispatch and Source Layout

The registered FlagOS operators use Torch-FL's PrivateUse1 allocator, device
guard, and current stream with no runtime dependency on Triton.

- **Hopper CuTe path (SM 9.0)**: Selected automatically on SM 9.0 whenever the
  SM90a object is built. Aligned `128`-multiple shapes run an unmasked fast path;
  arbitrary rectangular or unaligned `(Sq, Sk)` shapes pack directly into
  `128`-aligned BF16 packets with key/query tail masking and write directly to
  unpadded outputs. Paired statistics (`save_stats=True`) and fused backward
  require `Sq == Sk` divisible by 128.
- **General HMMA path**: Handles Ampere (SM 8.0) GPUs and builds without
  CUTLASS SM90 headers (`hmma_sm90.cu` provides a warp-specialized HMMA forward
  path on SM 9.0 when CUTLASS is absent).

| Path | Responsibility |
|---|---|
| `csrc/native_host/backends/nvidia/sdpa_fp32.cu` | Operator entry points, fail-fast validation, stream/device dispatch |
| `csrc/native_host/backends/nvidia/bf16x6.cuh`, `sdpa_bf16x6.cuh` | General HMMA 6-product math, tail handling, split backward |
| `csrc/native_host/backends/nvidia/bf16x6/hmma_sm90.cu` | Hopper HMMA producer and consumer for builds without CUTLASS |
| `csrc/native_host/backends/nvidia/bf16x6/dispatch.h` | Cached SM 9.0 check, reduction policy, temporary workspace |
| `csrc/native_host/backends/nvidia/bf16x6/sm90.h`, `sm90.cu` | Fused rectangular `PackInputs` (+ `delta`), TMA maps, `FoldQuery` |
| `csrc/native_host/backends/nvidia/bf16x6/bf16_wgmma.cuh`, `sm90_pipeline.cuh` | Packed 3-limb layout, TMA helpers, warp-group pipeline, WGMMA fragments |
| `csrc/native_host/backends/nvidia/bf16x6/sm90_kernel.cuh` | Warp-specialized TMA pipeline, online softmax, split and fused backward |
| `csrc/native_host/backends/nvidia/bf16x6/linear.{h,cc,cu}` | [Frozen BF16x6 linear](nvidia-bf16x6-linear.md) CuTe WGMMA operator |
| `torch_fl/accelerator/nvidia/bf16x6/` | Shared limb schedule (`bf16_schedule.py`), validation policy, Triton adapters |

## Kernel Architecture and Memory

- **3-Limb / 6-Product Arithmetic**: Each FP32 input is decomposed into three
  residual BF16 planes (`a0, a1, a2`). Each `64×64` matmul accumulates the six
  pairs `(2,0), (1,1), (0,2), (1,0), (0,1), (0,0)` from smallest to largest into
  a zero-initialized FP32 tile accumulator; outer attention sums stay in FP32.
- **SM90a Mainloop**: One TMA producer warp group (24 regs/thread) feeds two
  compute warp groups (240 regs/thread, 64 rows each) through a 2-stage
  128-byte swizzled ring buffer. Forward separates K and V barriers to overlap
  the next `QK` with the current `PV`. Split `dQ` caches row statistics in
  registers outside the key loop, and key-owned backward loads query statistics
  with vectorized `float2` reads.
- **Fused Backward (`deterministic=True/False`)**: Reduces 7 logical matmuls to
  5 per block using a bank-conflict-free shared-memory transpose for `dS`.
  `deterministic=True` combines the two warp groups via vectorized shared-memory
  loads and folds key-block partials in ascending order. `deterministic=False`
  issues asynchronous TMA `cp.reduce.async.bulk` overlapped with the next tile's
  WGMMAs.
- **Workspace**: Packing operands requires
  `6 * B * H * (n_q * padded_Sq + 2 * padded_Sk) * 64` bytes (`n_q = 1` forward,
  `2` backward; 336 MiB for backward at `[14, 16, 1024, 64]`). Ordered fused
  backward adds `(S / 128) * head_batch * S * 64 * 4` bytes (448 MiB for 224
  heads, or 112 MiB with `head_batch=56`).

## CMake Build Options

The SM90a CuTe object is enabled automatically when CUDA 12+ and CUTLASS SM90
headers (`CUTLASS_INCLUDE_DIR`) are available. All options are prefixed with
`FLAGOS_NVIDIA_BF16X6_`.

| Option | Default | Effect |
|---|---|---|
| `SM90` | Auto | Build the SM90a CuTe specialization (fails if forced ON without CUTLASS) |
| `STAGES` | `2` | TMA pipeline depth (`1` or `2`) |
| `SWIZZLE_BYTES` | `128` | TMA shared-memory swizzle width (`64` or `128`) |
| `COMPACT` | `ON` | Use 24/240 producer/consumer register budgets (`OFF`: 40/232) |
| `OVERLAP` | `ON` | Separate K/V barriers to overlap next `QK` with current `PV` |
| `DEFER_DP` | `ON` | Issue `dP` after `dV` to reduce accumulator live range |
| `REGISTER_A` | `OFF` | Keep stationary WGMMA operand in registers (requires `SWIZZLE_BYTES=128`) |
| `FTZ` | `OFF` | Flush subnormals in forward exponentials (`ex2.approx.ftz.f32`) |
| `CONDITIONAL` | `OFF` | Skip forward rescaling when row max grows by at most `ln(2)` |
| `PERSISTENT` | `OFF` | Reuse CTAs across tiles |

## H100 Performance and Accuracy

NVIDIA H100 80 GB HBM3, 12 layers, FP32 inputs of shape
`[14, 16, 1024, 64]`, `scale = 0.125`.

### Reference timing

Reference wall times include packing, forward with natural-log LSE, and
split backward with repacking. Timing varies with GPU load and compiler.

| Implementation | Wall Time (ms) | Speedup vs True FP32 |
|---|---:|---:|
| Native CuTe (SM90a) | 44.05 | 3.09× |
| Triton Adapter | 57.54 | 2.36× |
| Native True FP32 | 135.98 | 1.00× |

### Numerical Accuracy (Max Relative L2 Error vs FP64)

BF16x6 uses paired state. Ordered reduction uses `head_batch=56`.
The last column gives the largest error ratio against Triton IEEE for the
same layer and tensor. Bulk reduction can vary across runs.

| Backend | Backward | O | dQ | dK | dV | Max ratio |
|---|---|---:|---:|---:|---:|---:|
| Native CuTe | split | 6.89e-07 | 2.10e-06 | 1.97e-06 | 1.64e-06 | 0.492× |
| Native CuTe | ordered | 6.89e-07 | 2.27e-06 | 1.97e-06 | 1.64e-06 | 0.493× |
| Native CuTe | bulk | 6.89e-07 | 2.27e-06 | 1.97e-06 | 1.64e-06 | 0.493× |
| Triton | split | 6.89e-07 | 2.09e-06 | 1.97e-06 | 1.64e-06 | 0.496× |
| Triton | ordered | 6.89e-07 | 2.26e-06 | 1.97e-06 | 1.64e-06 | 0.497× |
| Triton | bulk | 6.89e-07 | 2.26e-06 | 1.97e-06 | 1.64e-06 | 0.497× |
| Native True FP32 | split | 2.24e-06 | 5.74e-06 | 6.86e-06 | 6.21e-06 | 1.623× |
