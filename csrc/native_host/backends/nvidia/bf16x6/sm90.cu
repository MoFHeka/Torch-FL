// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "sm90.h"
#include "sm90_kernel.cuh"

namespace flagos::nvidia::bf16x6::sm90 {
namespace {
static_assert(kRowsPerBlock == D * Groups);
static_assert(kPacketBytesPerElement == Planes * sizeof(__nv_bfloat16));
constexpr int kPackThreads = 256;

template <bool Backward>
__global__ void PackInputs(Problem problem, int padded_sq, int padded_sk, const float* dout, float* delta) {
  const int q_tiles_per_head = padded_sq / D;
  const int k_tiles_per_head = padded_sk / D;
  const int64_t q_tiles = static_cast<int64_t>(problem.heads) * q_tiles_per_head;
  const int64_t k_tiles = static_cast<int64_t>(problem.heads) * k_tiles_per_head;

  const int64_t index = static_cast<int64_t>(blockIdx.x) * kPackThreads + threadIdx.x;
  const int64_t global_tile = index / kTileVectors;
  const int vec_in_tile = static_cast<int>(index % kTileVectors);

  const float* src = nullptr;
  int64_t local_tile = 0;
  int valid_len = 0;
  int tiles_per_head = 0;
  bool is_dout = false;
  if (global_tile < q_tiles) {
    src = problem.q;
    local_tile = global_tile;
    valid_len = problem.sq;
    tiles_per_head = q_tiles_per_head;
  } else if (global_tile < q_tiles + k_tiles) {
    src = problem.k;
    local_tile = global_tile - q_tiles;
    valid_len = problem.sk;
    tiles_per_head = k_tiles_per_head;
  } else if (global_tile < q_tiles + 2 * k_tiles) {
    src = problem.v;
    local_tile = global_tile - q_tiles - k_tiles;
    valid_len = problem.sk;
    tiles_per_head = k_tiles_per_head;
  } else {
    src = dout;
    local_tile = global_tile - q_tiles - 2 * k_tiles;
    valid_len = problem.sq;
    tiles_per_head = q_tiles_per_head;
    is_dout = true;
  }

  const int64_t head = local_tile / tiles_per_head;
  const int tile_in_head = static_cast<int>(local_tile % tiles_per_head);
  const int row_in_tile = vec_in_tile / kRowVectors;
  const int col_vec = vec_in_tile % kRowVectors;
  const int row_in_head = tile_in_head * D + row_in_tile;
  const bool valid = row_in_head < valid_len;
  const int64_t src_vec = (head * valid_len + row_in_head) * kRowVectors + col_vec;

  float4 value = valid ? reinterpret_cast<const float4*>(src)[src_vec] : float4{};
  if constexpr (Backward) {
    if (is_dout) {
      // Sixteen lanes own one D64 row. Keep warp-wide shuffle convergent across tail rows.
      const float4 out = valid ? reinterpret_cast<const float4*>(problem.output)[src_vec] : float4{};
      // Preserve the delta rounding order independently of packet-store scheduling.
      float dot = __fmaf_rn(out.x, value.x, out.y * value.y) +
                  __fmaf_rn(out.z, value.z, out.w * value.w);
#pragma unroll
      for (int step = kRowVectors / 2; step; step /= 2)
        dot += __shfl_xor_sync(0xffffffff, dot, step, kRowVectors);
      if (valid && (threadIdx.x % kRowVectors == 0)) delta[head * valid_len + row_in_head] = dot;
    }
  }

  PackVector(problem.packets, global_tile, vec_in_tile, value);
}

__global__ void FoldQuery(const float4* partials, float4* dq, int64_t stride, int splits) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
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
  const int padded_sq = static_cast<int>(AlignLength(problem.sq));
  const int padded_sk = static_cast<int>(AlignLength(problem.sk));
  const int64_t q_tiles = static_cast<int64_t>(problem.heads) * (padded_sq / D);
  const int64_t k_tiles = static_cast<int64_t>(problem.heads) * (padded_sk / D);
  const int64_t total_tiles = (Backward ? 2 : 1) * q_tiles + 2 * k_tiles;
  const auto blocks = static_cast<unsigned int>(total_tiles * (kTileVectors / kPackThreads));
  PackInputs<Backward><<<blocks, kPackThreads, 0, stream>>>(problem, padded_sq, padded_sk, dout, delta);
  if (auto err = cudaGetLastError()) return err;

  args.device = problem.device;
  args.sq = problem.sq;
  args.sk = problem.sk;
  args.padded_sq = padded_sq;
  args.padded_sk = padded_sk;
  args.heads = problem.heads;
  args.scale = problem.scale;
  args.maximum = problem.row_stats;
  args.inverse = problem.paired_stats ? problem.row_stats + static_cast<int64_t>(problem.heads) * problem.sq
                                      : nullptr;
  args.delta = delta;

  auto* base = static_cast<char*>(problem.packets);
  const size_t q_bytes = static_cast<size_t>(q_tiles) * Elements * kPacketBytesPerElement;
  const size_t k_bytes = static_cast<size_t>(k_tiles) * Elements * kPacketBytesPerElement;
  if (auto status = encode(args.q, base, problem.heads, padded_sq)) return status;
  if (auto status = encode(args.k, base + q_bytes, problem.heads, padded_sk)) return status;
  if (auto status = encode(args.v, base + q_bytes + k_bytes, problem.heads, padded_sk)) return status;
  if constexpr (Backward) {
    if (auto status = encode(args.dout, base + q_bytes + 2 * k_bytes, problem.heads, padded_sq))
      return status;
  }
  return cudaSuccess;
}

template <Pass P>
int Dispatch(Args& args, int heads, bool masked, cudaStream_t stream) {
  return masked ? run<P, true>(args, heads, stream) : run<P, false>(args, heads, stream);
}
}  // namespace

int Forward(const Problem& problem, cudaStream_t stream) {
  Args args{};
  if (auto status = Prepare<false>(problem, args, stream)) return status;
  args.out = problem.output;
  const bool masked = args.sq != args.padded_sq || args.sk != args.padded_sk;
  return Dispatch<Pass::FORWARD>(args, problem.heads, masked, stream);
}

int Backward(const Problem& problem, const Gradients& grad, cudaStream_t stream) {
  Args args{};
  if (auto status = Prepare<true>(problem, args, stream, grad.dout, grad.delta)) return status;
  args.dv = grad.dv;
  args.out = grad.dk;
  const bool masked = args.sq != args.padded_sq || args.sk != args.padded_sk;
  if (grad.reduction == Reduction::Split) {
    args.out = grad.dq;
    if (auto status = Dispatch<Pass::QUERY>(args, problem.heads, masked, stream)) return status;
    args.out = grad.dk;
    return Dispatch<Pass::KEY_VALUE>(args, problem.heads, masked, stream);
  }
  if (grad.reduction == Reduction::Bulk) {
    args.partial = grad.dq;
    const size_t bytes = static_cast<size_t>(problem.heads) * problem.sq * D * sizeof(float);
    if (auto status = cudaMemsetAsync(grad.dq, 0, bytes, stream)) return status;
    return run<Pass::BULK, false>(args, problem.heads, stream);
  }
  args.partial = grad.partials;
  const int64_t vectors_per_head = static_cast<int64_t>(problem.sq) * kRowVectors;
  for (int first = 0; first < problem.heads; first += grad.head_batch) {
    args.first = first;
    args.heads = min(grad.head_batch, problem.heads - first);
    if (auto status = run<Pass::ORDERED, false>(args, args.heads, stream)) return status;
    // The final head batch can be shorter. Its partials are densely packed.
    const int64_t stride = args.heads * vectors_per_head;
    auto* dst = reinterpret_cast<float4*>(grad.dq) + first * vectors_per_head;
    FoldQuery<<<static_cast<unsigned int>(stride / kPackThreads), kPackThreads, 0, stream>>>(
        reinterpret_cast<const float4*>(grad.partials), dst, stride, problem.sq / kRowsPerBlock);
    if (auto status = cudaGetLastError()) return status;
  }
  return cudaSuccess;
}
}  // namespace flagos::nvidia::bf16x6::sm90
