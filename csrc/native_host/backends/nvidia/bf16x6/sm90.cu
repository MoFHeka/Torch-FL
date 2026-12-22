// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "sm90.h"
#include "sm90_kernel.cuh"

namespace flagos::nvidia::bf16x6::sm90 {
namespace {
static_assert(kRowsPerBlock == D * Groups);
static_assert(kPacketBytesPerElement == Planes * sizeof(__nv_bfloat16));
constexpr int kPackThreads = 256;
constexpr int kVectorWidth = sizeof(float4) / sizeof(float);

struct PackedPair {
  Pair lo, hi;
};

template <bool Backward>
__global__ void PackInputs(Problem problem, const float* dout, float* delta) {
  const float* sources[] = {problem.q, problem.k, problem.v, dout};
  const int operand = blockIdx.y;
  const int index = blockIdx.x * kPackThreads + threadIdx.x;
  constexpr int vectors = Elements / kVectorWidth;
  const int tiles = problem.heads * (problem.length / D);
  const int tile = operand * tiles + index / vectors;
  auto* dst = static_cast<PackedPair*>(problem.packets) + tile * Planes * vectors + index % vectors;
  float4 value = reinterpret_cast<const float4*>(sources[operand])[index];
  if constexpr (Backward) {
    if (operand == 3) {
      // Sixteen lanes own one D64 row. Reuse the dO vector before splitting it.
      const float4 out = reinterpret_cast<const float4*>(problem.output)[index];
      float dot = (out.x * value.x + out.y * value.y) + (out.z * value.z + out.w * value.w);
      constexpr int lanes = D / kVectorWidth;
#pragma unroll
      for (int step = lanes / 2; step; step /= 2) dot += __shfl_xor_sync(0xffffffff, dot, step, lanes);
      if (threadIdx.x % lanes == 0) delta[index / lanes] = dot;
    }
  }
#pragma unroll
  for (int j = 0; j < Planes; ++j) {
    PackedPair part{__float22bfloat162_rn({value.x, value.y}), __float22bfloat162_rn({value.z, value.w})};
    dst[j * vectors] = part;
    float2 lo = __bfloat1622float2(part.lo), hi = __bfloat1622float2(part.hi);
    value.x -= lo.x;
    value.y -= lo.y;
    value.z -= hi.x;
    value.w -= hi.y;
  }
}

__global__ void FoldQuery(const float4* partials, float4* dq, int stride, int splits) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  float4 sum = partials[idx];
  for (int i = 1; i < splits; ++i) {
    float4 value = partials[i * stride + idx];
    sum.x += value.x;
    sum.y += value.y;
    sum.z += value.z;
    sum.w += value.w;
  }
  dq[idx] = sum;
}

template <bool Backward>
int Prepare(const Problem& problem, Args& args, cudaStream_t stream, const float* dout = nullptr,
            float* delta = nullptr) {
  constexpr int inputs = Backward ? 4 : 3;
  const int rows = problem.heads * problem.length;
  const int vectors = rows * (D / kVectorWidth);
  PackInputs<Backward>
      <<<dim3(vectors / kPackThreads, inputs), kPackThreads, 0, stream>>>(problem, dout, delta);
  if (auto err = cudaGetLastError()) return err;
  args.device = problem.device;
  args.n = problem.length;
  args.heads = problem.heads;
  args.scale = problem.scale;
  args.maximum = problem.row_stats;
  args.inverse = problem.paired_stats ? problem.row_stats + rows : nullptr;
  args.delta = delta;
  CUtensorMap* maps[] = {&args.q, &args.k, &args.v, &args.dout};
  const size_t bytes = size_t(rows) * D * kPacketBytesPerElement;
  for (int i = 0; i < inputs; ++i) {
    auto packet = static_cast<char*>(problem.packets) + i * bytes;
    if (auto status = encode(*maps[i], packet, problem.heads, problem.length)) return status;
  }
  return cudaSuccess;
}
}  // namespace

int Forward(const Problem& problem, cudaStream_t stream) {
  Args args{};
  if (auto status = Prepare<false>(problem, args, stream)) return status;
  args.out = problem.output;
  return run<Pass::FORWARD>(args, problem.heads, stream);
}

int Backward(const Problem& problem, const Gradients& grad, cudaStream_t stream) {
  Args args{};
  if (auto status = Prepare<true>(problem, args, stream, grad.dout, grad.delta)) return status;
  args.dv = grad.dv;
  args.out = grad.dk;
  if (grad.reduction == Reduction::Split) {
    args.out = grad.dq;
    if (auto status = run<Pass::QUERY>(args, problem.heads, stream)) return status;
    args.out = grad.dk;
    return run<Pass::KEY_VALUE>(args, problem.heads, stream);
  }
  if (grad.reduction == Reduction::Bulk) {
    args.partial = grad.dq;
    const size_t bytes = size_t(problem.heads) * problem.length * D * sizeof(float);
    if (auto status = cudaMemsetAsync(grad.dq, 0, bytes, stream)) return status;
    return run<Pass::BULK>(args, problem.heads, stream);
  }
  args.partial = grad.partials;
  const int vectors_per_head = problem.length * (D / kVectorWidth);
  for (int first = 0; first < problem.heads; first += grad.head_batch) {
    args.first = first;
    args.heads = min(grad.head_batch, problem.heads - first);
    if (auto status = run<Pass::ORDERED>(args, args.heads, stream)) return status;
    // The final head batch can be shorter. Its partials are densely packed.
    const int stride = args.heads * vectors_per_head;
    auto* dst = reinterpret_cast<float4*>(grad.dq) + first * vectors_per_head;
    FoldQuery<<<stride / kPackThreads, kPackThreads, 0, stream>>>(
        reinterpret_cast<const float4*>(grad.partials), dst, stride, problem.length / kRowsPerBlock);
    if (auto status = cudaGetLastError()) return status;
  }
  return cudaSuccess;
}
}  // namespace flagos::nvidia::bf16x6::sm90
