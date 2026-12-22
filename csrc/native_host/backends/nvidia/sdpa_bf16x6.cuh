// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "bf16x6.cuh"

#include <type_traits>

namespace flagos::nvidia::bf16x6 {

enum class Pass { Forward, QueryGradient, KeyValueGradient };

constexpr int kHead = schedule::D;
constexpr int kTile = 16;
constexpr int kWarps = 4;
constexpr int kRows = kWarps * kTile;

constexpr int kGroupThreads = kWarps * 32;
constexpr int kVectors = kHead / 4;
constexpr float kLog2e = schedule::log2e;

struct Tile {
  // A four-word pad shifts successive ldmatrix rows by one 16-byte bank group.
  alignas(16) uint32_t data[3][kTile][kHead / 2 + 4];

  __device__ void Stage(const float* src, int64_t rows) {
    #pragma unroll
    for (int i = threadIdx.x % kGroupThreads; i < kTile * kVectors; i += kGroupThreads) {
      const int row = i / kVectors;
      const int col = i % kVectors * 4;
      const auto v = row < rows ? *reinterpret_cast<const float4*>(src + row * kHead + col)
                                : float4{};
      const Expansion lo = Expansion::Split({v.x, v.y});
      const Expansion hi = Expansion::Split({v.z, v.w});
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
        data[j][row][col / 2] = lo.limb[j];
        data[j][row][col / 2 + 1] = hi.limb[j];
      }
    }
  }

  template <bool Transpose>
  __device__ Right Load(int n, int k = 0) const {
    const int lane = threadIdx.x % 16;
    const int row = Transpose ? lane : n * 8 + lane % 8;
    const int col = Transpose ? n * 4 : k * 8 + (lane / 8) * 4;
    Right b;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
      const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(&data[i][row][col]));
      if constexpr (Transpose) {
        asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
            : "=r"(b.pair[i][0]), "=r"(b.pair[i][1]) : "r"(addr) : "memory");
      } else {
        asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
            : "=r"(b.pair[i][0]), "=r"(b.pair[i][1]) : "r"(addr) : "memory");
      }
    }
    return b;
  }
};

struct Stage {
  Tile keys, values;
};

constexpr int kResidentBlocks = 2;

struct CooperativePipeline {
  using Index = int64_t;
  static constexpr int kBlockThreads = kGroupThreads;
  Stage stage;

  __device__ bool Start(const float*, const float*, int64_t) { return true; }

  __device__ const Stage& Acquire(const float* keys, const float* values, int64_t j, int64_t cols) {
    stage.keys.Stage(keys + j * kHead, cols - j);
    stage.values.Stage(values + j * kHead, cols - j);
    __syncthreads();
    return stage;
  }

  __device__ void Release(int64_t, int64_t) { __syncthreads(); }
};

void LaunchHopperForward(dim3 grid, cudaStream_t stream, const float* q, const float* k, const float* v,
                         float* out, float* lse, int64_t sq, int64_t sk, float scale);

struct Rows {
  Left a[kHead / kTile];

  __device__ void Load(const float* src, int64_t row, int64_t rows) {
    #pragma unroll
    for (int k = 0; k < kHead / kTile; ++k) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const auto r = row + (i % 2) * 8;
        const int col = k * kTile + (i / 2) * 8 + (threadIdx.x % 4) * 2;
        const float2 pair = r < rows ? *reinterpret_cast<const float2*>(src + r * kHead + col)
                                     : float2{};
        a[k].pair[i] = Expansion::Split(pair);
      }
    }
  }

  __device__ Fragment Scores(const Tile& tile, int n) const {
    Right b[kHead / kTile];
    #pragma unroll
    for (int k = 0; k < kHead / kTile; ++k) b[k] = tile.Load<false>(n, k);
    return Dot(a, b);
  }
};

struct Accumulator {
  Fragment cols[kHead / 8];

  __device__ void Rescale(int row, float alpha) {
    #pragma unroll
    for (auto& f : cols) {
      f.x[2 * row] *= alpha;
      f.x[2 * row + 1] *= alpha;
    }
  }

  __device__ void Update(const Fragment (&weights)[2], const Tile& tile) {
    Left a[1];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto* p = weights[i / 2].x + (i % 2) * 2;
      a[0].pair[i] = Expansion::Split({p[0], p[1]});
    }
    #pragma unroll
    for (int n = 0; n < kHead / 8; ++n) {
      const Right b[] = {tile.Load<true>(n)};
      cols[n].Add(Dot(a, b));
    }
  }

  __device__ void Store(float* dst, int64_t row, int r, float factor) const {
    #pragma unroll
    for (int n = 0; n < kHead / 8; ++n) {
      const int col = n * 8 + (threadIdx.x % 4) * 2;
      const auto* p = cols[n].x + r * 2;
      *reinterpret_cast<float2*>(dst + row * kHead + col) = {p[0] * factor, p[1] * factor};
    }
  }
};

struct OnlineSoftmax {
  float maximum[2] = {-INFINITY, -INFINITY};
  float sum[2] = {};

  __device__ void Update(Fragment (&s)[2], Accumulator& out) {
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      float m = maximum[r];
      #pragma unroll
      for (auto& f : s) m = fmaxf(m, fmaxf(f.x[2 * r], f.x[2 * r + 1]));
      // Four adjacent lanes share one row of the m16n8 accumulator.
      m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
      m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
      const float alpha = exp2f((maximum[r] - m) * kLog2e);
      out.Rescale(r, alpha);
      maximum[r] = m;
      float subtotal = 0;
      #pragma unroll
      for (auto& f : s) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
          auto& p = f.x[2 * r + i];
          p = exp2f((p - m) * kLog2e);
          subtotal += p;
        }
      }
      subtotal += __shfl_xor_sync(0xffffffff, subtotal, 1);
      subtotal += __shfl_xor_sync(0xffffffff, subtotal, 2);
      sum[r] = fmaf(sum[r], alpha, subtotal);
    }
  }
};

template <Pass Mode, typename Pipeline = CooperativePipeline>
__global__ void __launch_bounds__(Pipeline::kBlockThreads, kResidentBlocks) Attention(
    const float* q, const float* k, const float* v, const float* grad,
    float* result, float* dv, std::conditional_t<Mode == Pass::Forward, float*, const float*> lse, const float* delta,
    int64_t sq, int64_t sk, float scale) {
  constexpr bool forward = Mode == Pass::Forward;
  constexpr bool kv = Mode == Pass::KeyValueGradient;
  const int64_t bh = blockIdx.y;
  // dK/dV own key rows and stream Q/dO, so their score fragments are transposed.
  using Index = typename Pipeline::Index;
  const Index rows = kv ? sk : sq;
  const Index cols = kv ? sq : sk;
  const Index row = static_cast<Index>(blockIdx.x) * kRows +
      (threadIdx.x / 32) * kTile + (threadIdx.x / 4) % 8;
  const int lane_col = (threadIdx.x % 4) * 2;
  const int64_t base = bh * rows * kHead;
  const int64_t other = bh * cols * kHead;
  const float* streamed_keys = (kv ? q : k) + other;
  const float* streamed_values = (kv ? grad : v) + other;
  __shared__ Pipeline pipeline;
  if (!pipeline.Start(streamed_keys, streamed_values, cols)) return;

  Rows owner, upstream;
  owner.Load((kv ? k : q) + base, row, rows);
  if constexpr (!forward) upstream.Load((kv ? v : grad) + base, row, rows);

  Accumulator out{}, value_grad{};
  OnlineSoftmax softmax;
  for (Index j = 0; j < cols; j += kTile) {
    const auto& stage = pipeline.Acquire(streamed_keys, streamed_values, j, cols);
    const auto& keys = stage.keys;
    const auto& values = stage.values;
    Fragment p[2], ds[2];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
      p[n] = owner.Scores(keys, n);
      if constexpr (!forward) ds[n] = upstream.Scores(values, n);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const auto col = j + n * 8 + lane_col + i % 2;
        const float score = __fmul_rn(p[n].x[i], scale);
        if constexpr (forward) {
          p[n].x[i] = col < cols ? score : -INFINITY;
        } else {
          const auto r = row + (i / 2) * 8;
          // LSE and delta always follow the query axis.
          const auto idx = bh * sq + (kv ? col : r);
          const bool valid = col < cols && r < rows;
          const float prob = valid ? exp2f((score - lse[idx]) * kLog2e) : 0.0f;
          p[n].x[i] = prob;
          ds[n].x[i] = valid ? prob * (ds[n].x[i] - delta[idx]) : 0.0f;
        }
      }
    }
    if constexpr (forward) {
      softmax.Update(p, out);
      out.Update(p, values);
    } else {
      if constexpr (kv) value_grad.Update(p, values);
      out.Update(ds, keys);
    }
    pipeline.Release(j, cols);
  }

  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto r = row + 8 * i;
    if (r < rows) {
      if constexpr (forward) {
        out.Store(result + base, r, i, 1.0f / softmax.sum[i]);
        if (lane_col == 0) lse[bh * sq + r] = softmax.maximum[i] + logf(softmax.sum[i]);
      } else {
        out.Store(result + base, r, i, scale);
        if constexpr (kv) value_grad.Store(dv + base, r, i, 1.0f);
      }
    }
  }
}

}  // namespace flagos::nvidia::bf16x6
