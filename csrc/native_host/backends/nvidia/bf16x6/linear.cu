// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "linear.h"

#include "sm90_pipeline.cuh"

namespace flagos::nvidia::bf16x6::sm90 {
namespace {

struct LinearArgs {
  CUtensorMap a, b;
  const float* bias;
  float* output;
  int m, n, k;
};

__global__ void PackLinear(LinearProblem p, bool dx) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t tile = index / kTileVectors;
  const int pos = static_cast<int>(index % kTileVectors);
  const int64_t input_tiles = static_cast<int64_t>(p.m) * p.k / Elements;
  const bool lhs = tile < input_tiles;
  const auto* src = lhs ? p.input : p.weight;
  const int64_t stride = lhs || !dx ? p.k : p.n;
  const int64_t cols = stride / D;
  const int64_t t = lhs ? tile : tile - input_tiles;
  const int64_t r = t / cols * D + pos / kRowVectors;
  const int64_t c = t % cols * D + pos % kRowVectors * kVectorWidth;
  const auto v = *reinterpret_cast<const float4*>(src + r * stride + c);
  PackVector(p.workspace, tile, pos, v);
}

template <int Columns>
struct LinearRing {
  Packet a[Stages][Groups], b[Stages][Columns];
  Pipe pipe;
};

template <bool Dx, int Columns>
__global__ void __launch_bounds__(Block, 1) LinearKernel(const __grid_constant__ LinearArgs p) {
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& ring = *reinterpret_cast<LinearRing<Columns>*>(storage);
  const int group = threadIdx.x / Threads;
  constexpr int kSwizzleGroup = 8;
  const int row_blocks = p.m / (Groups * D);
  const int col_blocks = p.n / (Columns * D);
  const int group_blocks = kSwizzleGroup * col_blocks;
  const int first_row = (blockIdx.x / group_blocks) * kSwizzleGroup;
  const int group_rows = min(row_blocks - first_row, kSwizzleGroup);
  const int in_group = blockIdx.x % group_blocks;
  const int m = (first_row + in_group % group_rows) * Groups * D;
  const int n = (in_group / group_rows) * Columns * D;
  const int steps = p.k / D;
  if (threadIdx.x == Workers) {
    ring.pipe.init();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x >= Workers) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PRODUCER_REGS));
    if (threadIdx.x == Workers) {
      for (int k = 0; k < steps; ++k) {
        auto& barrier = ring.pipe.acquire(k, Groups + Columns);
#pragma unroll
        for (int i = 0; i < Groups; ++i)
          load(p.a, ring.a[k % Stages][i], (m / D + i) * steps + k, barrier);
#pragma unroll
        for (int i = 0; i < Columns; ++i) {
          const int col = n / D + i;
          load(p.b, ring.b[k % Stages][i], Dx ? k * (p.n / D) + col : col * steps + k, barrier);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CONSUMER_REGS));
  Fragment sums[Columns]{};
  for (int k = 0; k < steps; ++k) {
    ring.pipe.wait(k);
    Fragment partial[Columns]{};
#pragma unroll
    for (int i = 0; i < Columns; ++i)
      submit<!Dx>(ring.a[k % Stages][group], ring.b[k % Stages][i], partial[i]);
    cute::warpgroup_wait<0>();
    ring.pipe.release(k, group);
#pragma unroll
    for (int i = 0; i < Columns; ++i) {
      partial[i].fence();
      sums[i].add(partial[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < Columns; ++i) {
#pragma unroll
    for (int j = 0; j < Values / 2; ++j) {
      const int c = n + i * D + col(j);
      const int r = m + group * D + row(j);
      float2 value{sums[i].x[2 * j], sums[i].x[2 * j + 1]};
      if (p.bias) {
        const float2 b = *reinterpret_cast<const float2*>(p.bias + c);
        value.x += b.x;
        value.y += b.y;
      }
      *reinterpret_cast<float2*>(p.output + r * p.n + c) = value;
    }
  }
}

template <bool Dx, int Columns>
int Launch(const LinearArgs& p, int device, cudaStream_t stream) {
  constexpr size_t bytes = sizeof(LinearRing<Columns>);
  if (auto err = ConfigureSharedMemory<LinearKernel<Dx, Columns>, bytes>(device)) return err;
  const int grid = (p.m / (Groups * D)) * (p.n / (Columns * D));
  LinearKernel<Dx, Columns><<<grid, Block, bytes, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace

int Linear(const LinearProblem& p, bool dx, int device, cudaStream_t stream) {
  LinearArgs args{{}, {}, p.bias, p.output, p.m, p.n, p.k};
  const int64_t x = static_cast<int64_t>(p.m) * p.k;
  const int64_t w = static_cast<int64_t>(p.n) * p.k;
  auto* data = static_cast<char*>(p.workspace);
  if (auto err = encode(args.a, data, p.m, p.k / D)) return err;
  if (auto err = encode(args.b, data + x * kPacketBytesPerElement, p.n, p.k / D)) return err;
  PackLinear<<<(x + w) / (kVectorWidth * Workers), Workers, 0, stream>>>(p, dx);
  if (auto err = cudaGetLastError()) return err;
  if (p.n % (2 * D) == 0)
    return dx ? Launch<true, 2>(args, device, stream) : Launch<false, 2>(args, device, stream);
  return dx ? Launch<true, 1>(args, device, stream) : Launch<false, 1>(args, device, stream);
}

}  // namespace flagos::nvidia::bf16x6::sm90
