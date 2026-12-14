// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "fused_ops.h"

#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <flagos.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace flagos::nvidia {
namespace {

template <typename T>
__device__ __forceinline__ float ToF32(T v) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(v);
  else if constexpr (std::is_same_v<T, __half>) return __half2float(v);
  else return static_cast<float>(v);
}

template <typename T>
__device__ __forceinline__ T FromF32(float v) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16(v);
  else if constexpr (std::is_same_v<T, __half>) return __float2half(v);
  else return static_cast<T>(v);
}

template <typename T>
__device__ __forceinline__ float RoundTo(float v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else return ToF32(FromF32<T>(v));
}

__device__ __forceinline__ float WarpReduceSum(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

template <int kThreads>
__device__ __forceinline__ float BlockReduceSum(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  val = WarpReduceSum(val);
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  val = (threadIdx.x < (kThreads / 32)) ? smem[lane] : 0.0f;
  if (warp == 0) val = WarpReduceSum(val);
  return val;
}

__device__ __forceinline__ bool IsAligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

__device__ __forceinline__ void UnpackBF16x8(uint4 v, float out[8]) {
  __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
  __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
  __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
  __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
  float2 f0 = __bfloat1622float2(p0);
  float2 f1 = __bfloat1622float2(p1);
  float2 f2 = __bfloat1622float2(p2);
  float2 f3 = __bfloat1622float2(p3);
  out[0] = f0.x; out[1] = f0.y;
  out[2] = f1.x; out[3] = f1.y;
  out[4] = f2.x; out[5] = f2.y;
  out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ uint4 PackBF16x8(const float in[8]) {
  __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(in[0], in[1]));
  __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(in[2], in[3]));
  __nv_bfloat162 p2 = __float22bfloat162_rn(make_float2(in[4], in[5]));
  __nv_bfloat162 p3 = __float22bfloat162_rn(make_float2(in[6], in[7]));
  uint4 r;
  r.x = *reinterpret_cast<const unsigned int*>(&p0);
  r.y = *reinterpret_cast<const unsigned int*>(&p1);
  r.z = *reinterpret_cast<const unsigned int*>(&p2);
  r.w = *reinterpret_cast<const unsigned int*>(&p3);
  return r;
}

__device__ __forceinline__ void UnpackBF16x4(uint2 v, float out[4]) {
  __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
  __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
  float2 f0 = __bfloat1622float2(p0);
  float2 f1 = __bfloat1622float2(p1);
  out[0] = f0.x; out[1] = f0.y;
  out[2] = f1.x; out[3] = f1.y;
}

__device__ __forceinline__ uint2 PackBF16x4(const float in[4]) {
  __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(in[0], in[1]));
  __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(in[2], in[3]));
  uint2 r;
  r.x = *reinterpret_cast<const unsigned int*>(&p0);
  r.y = *reinterpret_cast<const unsigned int*>(&p1);
  return r;
}

// ============================================================================
// 1. Qwen3.5 RMSNorm: y = (x_f32 * rsqrt(mean(x_f32^2) + eps) * (1 + w_f32)).to(x.dtype)
// ============================================================================

// Fast single-pass register-cached vectorized BF16 kernel for D % 8 == 0 && D <= 4096.
__global__ void QwenRMSNormFwdBF16Vec8CachedKernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ Rstd,
    int64_t M, int64_t N, float eps) {
  constexpr int kThreads = 256;
  __shared__ float smem[8];
  __shared__ float s_rstd;

  const int64_t n_vec = N >> 3;
  const float inv_n = 1.0f / static_cast<float>(N);
  const uint4* w_vec = reinterpret_cast<const uint4*>(W);

  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const uint4* x_vec = reinterpret_cast<const uint4*>(X + row * N);
    uint4* y_vec = reinterpret_cast<uint4*>(Y + row * N);

    float x_reg[2][8];
    int64_t idx_reg[2];
    int cnt = 0;
    float sum_sq = 0.0f;

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int64_t j = threadIdx.x + k * kThreads;
      if (j < n_vec) {
        idx_reg[cnt] = j;
        UnpackBF16x8(x_vec[j], x_reg[cnt]);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
          sum_sq = fmaf(x_reg[cnt][c], x_reg[cnt][c], sum_sq);
        }
        ++cnt;
      }
    }

    sum_sq = BlockReduceSum<kThreads>(sum_sq, smem);
    if (threadIdx.x == 0) {
      s_rstd = rsqrtf(sum_sq * inv_n + eps);
      Rstd[row] = s_rstd;
    }
    __syncthreads();
    const float rstd = s_rstd;

    for (int k = 0; k < cnt; ++k) {
      const int64_t j = idx_reg[k];
      float w_f[8];
      UnpackBF16x8(w_vec[j], w_f);
      float y_f[8];
      #pragma unroll
      for (int c = 0; c < 8; ++c) {
        y_f[c] = (x_reg[k][c] * rstd) * (1.0f + w_f[c]);
      }
      y_vec[j] = PackBF16x8(y_f);
    }
  }
}

template <typename T, typename WT, int kThreads>
__global__ void QwenRMSNormFwdGeneralKernel(
    const T* __restrict__ X,
    const WT* __restrict__ W,
    T* __restrict__ Y,
    float* __restrict__ Rstd,
    int64_t M, int64_t N, float eps) {
  __shared__ float smem[32];
  __shared__ float s_rstd;
  const float inv_n = 1.0f / static_cast<float>(N);

  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const T* x_row = X + row * N;
    T* y_row = Y + row * N;

    float sum_sq = 0.0f;
    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      const float xv = ToF32(x_row[j]);
      sum_sq = fmaf(xv, xv, sum_sq);
    }
    sum_sq = BlockReduceSum<kThreads>(sum_sq, smem);
    if (threadIdx.x == 0) {
      s_rstd = rsqrtf(sum_sq * inv_n + eps);
      Rstd[row] = s_rstd;
    }
    __syncthreads();
    const float rstd = s_rstd;

    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      const float xv = ToF32(x_row[j]);
      const float wv = ToF32(W[j]);
      y_row[j] = FromF32<T>((xv * rstd) * (1.0f + wv));
    }
  }
}

// Fast single-pass register-cached vectorized BF16 backward dx kernel for D % 8 == 0 && D <= 4096.
__global__ void QwenRMSNormBwdDxBF16Vec8CachedKernel(
    const __nv_bfloat16* __restrict__ dY,
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ Rstd,
    __nv_bfloat16* __restrict__ dX,
    int64_t M, int64_t N) {
  constexpr int kThreads = 256;
  __shared__ float smem[8];
  __shared__ float s_dot;

  const int64_t n_vec = N >> 3;
  const float inv_n = 1.0f / static_cast<float>(N);
  const uint4* w_vec = reinterpret_cast<const uint4*>(W);

  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const uint4* dy_vec = reinterpret_cast<const uint4*>(dY + row * N);
    const uint4* x_vec = reinterpret_cast<const uint4*>(X + row * N);
    uint4* dx_vec = reinterpret_cast<uint4*>(dX + row * N);
    const float rstd = Rstd[row];

    float x_reg[2][8];
    float m_reg[2][8];
    int64_t idx_reg[2];
    int cnt = 0;
    float dot = 0.0f;

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int64_t j = threadIdx.x + k * kThreads;
      if (j < n_vec) {
        idx_reg[cnt] = j;
        float dy_f[8], w_f[8];
        UnpackBF16x8(dy_vec[j], dy_f);
        UnpackBF16x8(x_vec[j], x_reg[cnt]);
        UnpackBF16x8(w_vec[j], w_f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
          const float mv = dy_f[c] * (1.0f + w_f[c]);
          m_reg[cnt][c] = mv;
          dot = fmaf(mv, x_reg[cnt][c], dot);
        }
        ++cnt;
      }
    }

    dot = BlockReduceSum<kThreads>(dot, smem);
    if (threadIdx.x == 0) {
      s_dot = dot * inv_n * (rstd * rstd);
    }
    __syncthreads();
    const float c_term = s_dot;

    for (int k = 0; k < cnt; ++k) {
      float dx_f[8];
      #pragma unroll
      for (int c = 0; c < 8; ++c) {
        dx_f[c] = rstd * (m_reg[k][c] - x_reg[k][c] * c_term);
      }
      dx_vec[idx_reg[k]] = PackBF16x8(dx_f);
    }
  }
}

template <typename T, typename WT, int kThreads>
__global__ void QwenRMSNormBwdDxGeneralKernel(
    const T* __restrict__ dY,
    const T* __restrict__ X,
    const WT* __restrict__ W,
    const float* __restrict__ Rstd,
    T* __restrict__ dX,
    int64_t M, int64_t N) {
  __shared__ float smem[32];
  __shared__ float s_dot;
  const float inv_n = 1.0f / static_cast<float>(N);

  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const T* dy_row = dY + row * N;
    const T* x_row = X + row * N;
    T* dx_row = dX + row * N;
    const float rstd = Rstd[row];

    float dot = 0.0f;
    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      const float mv = ToF32(dy_row[j]) * (1.0f + ToF32(W[j]));
      dot = fmaf(mv, ToF32(x_row[j]), dot);
    }
    dot = BlockReduceSum<kThreads>(dot, smem);
    if (threadIdx.x == 0) {
      s_dot = dot * inv_n * (rstd * rstd);
    }
    __syncthreads();
    const float c_term = s_dot;

    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      const float mv = ToF32(dy_row[j]) * (1.0f + ToF32(W[j]));
      const float xv = ToF32(x_row[j]);
      dx_row[j] = FromF32<T>(rstd * (mv - xv * c_term));
    }
  }
}

// Deterministic 2-stage column reduction for dW: dw[col] = sum_row(dy[row,col] * x[row,col] * rstd[row])
template <typename T>
__global__ void QwenRMSNormBwdDwPartKernel(
    const T* __restrict__ dY,
    const T* __restrict__ X,
    const float* __restrict__ Rstd,
    float* __restrict__ Partial,
    int64_t M, int64_t N) {
  constexpr int kTileX = 32;
  constexpr int kTileY = 8;
  __shared__ float s_dw[kTileY][kTileX];

  const int64_t col = int64_t(blockIdx.x) * kTileX + threadIdx.x;
  float dw = 0.0f;
  if (col < N) {
    const int64_t row_start = int64_t(blockIdx.y) * kTileY + threadIdx.y;
    const int64_t row_step = int64_t(gridDim.y) * kTileY;
    for (int64_t r = row_start; r < M; r += row_step) {
      const float dy = ToF32(dY[r * N + col]);
      const float xhat = ToF32(X[r * N + col]) * Rstd[r];
      dw = fmaf(dy, xhat, dw);
    }
  }
  s_dw[threadIdx.y][threadIdx.x] = dw;
  __syncthreads();

  if (threadIdx.y == 0 && col < N) {
    float tot = 0.0f;
    #pragma unroll
    for (int y = 0; y < kTileY; ++y) tot += s_dw[y][threadIdx.x];
    Partial[int64_t(blockIdx.y) * N + col] = tot;
  }
}

template <typename WT>
__global__ void ReducePartialColsKernel(
    const float* __restrict__ Partial,
    WT* __restrict__ dW,
    int64_t num_parts, int64_t N) {
  const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col < N) {
    float tot = 0.0f;
    for (int64_t p = 0; p < num_parts; ++p) {
      tot += Partial[p * N + col];
    }
    dW[col] = FromF32<WT>(tot);
  }
}

// ============================================================================
// 2. Qwen3.5 Gated RMSNorm (used in every GatedDeltaNet layer, D=128):
//    rstd = rsqrt(mean(x_f32^2) + eps)
//    h_norm = (x_f32 * rstd).to(T)
//    wn = (w * h_norm).to(T)
//    y = (wn.float() * silu(gate.float())).to(T)
// ============================================================================

// Ultra-fast warp-per-row kernel for BF16 D == 128 (32 lanes x 4 elems/lane = 128, uint2 loads/stores).
__global__ void QwenGatedRMSNormFwdBF16D128WarpKernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ G,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ Rstd,
    int64_t M, float eps) {
  constexpr int kWarpsPerBlock = 4;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const uint2* w_u2 = reinterpret_cast<const uint2*>(W);
  float w_f[4];
  UnpackBF16x4(w_u2[lane], w_f);

  const int64_t row_step = int64_t(gridDim.x) * kWarpsPerBlock;
  for (int64_t row = int64_t(blockIdx.x) * kWarpsPerBlock + warp; row < M; row += row_step) {
    const uint2* x_u2 = reinterpret_cast<const uint2*>(X + row * 128);
    const uint2* g_u2 = reinterpret_cast<const uint2*>(G + row * 128);
    uint2* y_u2 = reinterpret_cast<uint2*>(Y + row * 128);

    float x_f[4], g_f[4];
    UnpackBF16x4(x_u2[lane], x_f);
    UnpackBF16x4(g_u2[lane], g_f);

    float sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) sq = fmaf(x_f[c], x_f[c], sq);
    sq = WarpReduceSum(sq);
    float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);
    rstd = __shfl_sync(0xffffffff, rstd, 0);
    if (lane == 0) Rstd[row] = rstd;

    float y_f[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float h_norm = RoundTo<__nv_bfloat16>(x_f[c] * rstd);
      const float wn = RoundTo<__nv_bfloat16>(w_f[c] * h_norm);
      const float sig = 1.0f / (1.0f + expf(-g_f[c]));
      y_f[c] = wn * (g_f[c] * sig);
    }
    y_u2[lane] = PackBF16x4(y_f);
  }
}

__global__ void QwenGatedRMSNormBwdDxDgBF16D128WarpKernel(
    const __nv_bfloat16* __restrict__ dY,
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ G,
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ Rstd,
    __nv_bfloat16* __restrict__ dX,
    __nv_bfloat16* __restrict__ dG,
    int64_t M) {
  constexpr int kWarpsPerBlock = 4;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const uint2* w_u2 = reinterpret_cast<const uint2*>(W);
  float w_f[4];
  UnpackBF16x4(w_u2[lane], w_f);

  const int64_t row_step = int64_t(gridDim.x) * kWarpsPerBlock;
  for (int64_t row = int64_t(blockIdx.x) * kWarpsPerBlock + warp; row < M; row += row_step) {
    const uint2* dy_u2 = reinterpret_cast<const uint2*>(dY + row * 128);
    const uint2* x_u2 = reinterpret_cast<const uint2*>(X + row * 128);
    const uint2* g_u2 = reinterpret_cast<const uint2*>(G + row * 128);
    uint2* dx_u2 = reinterpret_cast<uint2*>(dX + row * 128);
    uint2* dg_u2 = reinterpret_cast<uint2*>(dG + row * 128);

    const float rstd = Rstd[row];
    float dy_f[4], x_f[4], g_f[4];
    UnpackBF16x4(dy_u2[lane], dy_f);
    UnpackBF16x4(x_u2[lane], x_f);
    UnpackBF16x4(g_u2[lane], g_f);

    float dg_f[4], dh_f[4];
    float dot = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float h_norm = RoundTo<__nv_bfloat16>(x_f[c] * rstd);
      const float wn = RoundTo<__nv_bfloat16>(w_f[c] * h_norm);
      const float sig = 1.0f / (1.0f + expf(-g_f[c]));
      const float silu_g = g_f[c] * sig;
      const float d_silu_g = sig * (1.0f + g_f[c] * (1.0f - sig));
      dg_f[c] = dy_f[c] * wn * d_silu_g;
      const float d_wn = RoundTo<__nv_bfloat16>(dy_f[c] * silu_g);
      dh_f[c] = RoundTo<__nv_bfloat16>(d_wn * w_f[c]);
      dot = fmaf(dh_f[c], x_f[c], dot);
    }
    dg_u2[lane] = PackBF16x4(dg_f);

    dot = WarpReduceSum(dot);
    const float c_term = __shfl_sync(0xffffffff, dot * (1.0f / 128.0f) * (rstd * rstd), 0);

    float dx_f[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      dx_f[c] = rstd * (dh_f[c] - x_f[c] * c_term);
    }
    dx_u2[lane] = PackBF16x4(dx_f);
  }
}

template <typename T, typename WT, int kThreads>
__global__ void QwenGatedRMSNormFwdGeneralKernel(
    const T* __restrict__ X,
    const T* __restrict__ G,
    const WT* __restrict__ W,
    T* __restrict__ Y,
    float* __restrict__ Rstd,
    int64_t M, int64_t N, float eps) {
  __shared__ float smem[32];
  __shared__ float s_rstd;
  const float inv_n = 1.0f / static_cast<float>(N);

  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const T* x_row = X + row * N;
    const T* g_row = G + row * N;
    T* y_row = Y + row * N;

    float sq = 0.0f;
    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      const float xv = ToF32(x_row[j]);
      sq = fmaf(xv, xv, sq);
    }
    sq = BlockReduceSum<kThreads>(sq, smem);
    if (threadIdx.x == 0) {
      s_rstd = rsqrtf(sq * inv_n + eps);
      Rstd[row] = s_rstd;
    }
    __syncthreads();
    const float rstd = s_rstd;

    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      const float h_norm = RoundTo<T>(ToF32(x_row[j]) * rstd);
      const float wn = RoundTo<T>(ToF32(W[j]) * h_norm);
      const float gf = ToF32(g_row[j]);
      const float sig = 1.0f / (1.0f + expf(-gf));
      y_row[j] = FromF32<T>(wn * (gf * sig));
    }
  }
}

template <typename T, typename WT, int kThreads>
__global__ void QwenGatedRMSNormBwdDxDgGeneralKernel(
    const T* __restrict__ dY,
    const T* __restrict__ X,
    const T* __restrict__ G,
    const WT* __restrict__ W,
    const float* __restrict__ Rstd,
    T* __restrict__ dX,
    T* __restrict__ dG,
    int64_t M, int64_t N) {
  __shared__ float smem[32];
  __shared__ float s_dot;
  const float inv_n = 1.0f / static_cast<float>(N);

  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const T* dy_row = dY + row * N;
    const T* x_row = X + row * N;
    const T* g_row = G + row * N;
    T* dx_row = dX + row * N;
    T* dg_row = dG + row * N;
    const float rstd = Rstd[row];

    float dot = 0.0f;
    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      const float xv = ToF32(x_row[j]);
      const float gf = ToF32(g_row[j]);
      const float dy = ToF32(dy_row[j]);
      const float wv = ToF32(W[j]);
      const float h_norm = RoundTo<T>(xv * rstd);
      const float wn = RoundTo<T>(wv * h_norm);
      const float sig = 1.0f / (1.0f + expf(-gf));
      const float silu_g = gf * sig;
      const float d_silu_g = sig * (1.0f + gf * (1.0f - sig));
      dg_row[j] = FromF32<T>(dy * wn * d_silu_g);
      const float d_wn = RoundTo<T>(dy * silu_g);
      const float dh = RoundTo<T>(d_wn * wv);
      dot = fmaf(dh, xv, dot);
    }
    dot = BlockReduceSum<kThreads>(dot, smem);
    if (threadIdx.x == 0) {
      s_dot = dot * inv_n * (rstd * rstd);
    }
    __syncthreads();
    const float c_term = s_dot;

    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      const float xv = ToF32(x_row[j]);
      const float gf = ToF32(g_row[j]);
      const float dy = ToF32(dy_row[j]);
      const float wv = ToF32(W[j]);
      const float sig = 1.0f / (1.0f + expf(-gf));
      const float d_wn = RoundTo<T>(dy * (gf * sig));
      const float dh = RoundTo<T>(d_wn * wv);
      dx_row[j] = FromF32<T>(rstd * (dh - xv * c_term));
    }
  }
}

template <typename T>
__global__ void QwenGatedRMSNormBwdDwPartKernel(
    const T* __restrict__ dY,
    const T* __restrict__ X,
    const T* __restrict__ G,
    const float* __restrict__ Rstd,
    float* __restrict__ Partial,
    int64_t M, int64_t N) {
  constexpr int kTileX = 32;
  constexpr int kTileY = 8;
  __shared__ float s_dw[kTileY][kTileX];

  const int64_t col = int64_t(blockIdx.x) * kTileX + threadIdx.x;
  float dw = 0.0f;
  if (col < N) {
    const int64_t row_start = int64_t(blockIdx.y) * kTileY + threadIdx.y;
    const int64_t row_step = int64_t(gridDim.y) * kTileY;
    for (int64_t r = row_start; r < M; r += row_step) {
      const int64_t off = r * N + col;
      const float dy = ToF32(dY[off]);
      const float gf = ToF32(G[off]);
      const float sig = 1.0f / (1.0f + expf(-gf));
      const float d_wn = RoundTo<T>(dy * (gf * sig));
      const float h_norm = RoundTo<T>(ToF32(X[off]) * Rstd[r]);
      dw = fmaf(d_wn, h_norm, dw);
    }
  }
  s_dw[threadIdx.y][threadIdx.x] = dw;
  __syncthreads();

  if (threadIdx.y == 0 && col < N) {
    float tot = 0.0f;
    #pragma unroll
    for (int y = 0; y < kTileY; ++y) tot += s_dw[y][threadIdx.x];
    Partial[int64_t(blockIdx.y) * N + col] = tot;
  }
}

// ============================================================================
// 3. Fused SwiGLU: out = silu(gate) * up, backward -> (dgate, dup) in 1 pass
// ============================================================================

__global__ void FusedSiluMulFwdBF16Vec8Kernel(
    const uint4* __restrict__ Gate,
    const uint4* __restrict__ Up,
    uint4* __restrict__ Out,
    int64_t n_vec) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec; i += step) {
    float g[8], u[8], o[8];
    UnpackBF16x8(Gate[i], g);
    UnpackBF16x8(Up[i], u);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float sig = 1.0f / (1.0f + expf(-g[c]));
      const float s = RoundTo<__nv_bfloat16>(g[c] * sig);
      o[c] = s * u[c];
    }
    Out[i] = PackBF16x8(o);
  }
}

__global__ void FusedSiluMulBwdBF16Vec8Kernel(
    const uint4* __restrict__ dOut,
    const uint4* __restrict__ Gate,
    const uint4* __restrict__ Up,
    uint4* __restrict__ dGate,
    uint4* __restrict__ dUp,
    int64_t n_vec) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec; i += step) {
    float dy[8], g[8], u[8], dg[8], du[8];
    UnpackBF16x8(dOut[i], dy);
    UnpackBF16x8(Gate[i], g);
    UnpackBF16x8(Up[i], u);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float sig = 1.0f / (1.0f + expf(-g[c]));
      const float s = RoundTo<__nv_bfloat16>(g[c] * sig);
      du[c] = dy[c] * s;
      const float ds = RoundTo<__nv_bfloat16>(dy[c] * u[c]);
      dg[c] = ds * sig * (1.0f + g[c] * (1.0f - sig));
    }
    dGate[i] = PackBF16x8(dg);
    dUp[i] = PackBF16x8(du);
  }
}

template <typename T>
__global__ void FusedSiluMulFwdScalarKernel(
    const T* __restrict__ Gate,
    const T* __restrict__ Up,
    T* __restrict__ Out,
    int64_t n) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    const float g = ToF32(Gate[i]);
    const float u = ToF32(Up[i]);
    const float sig = 1.0f / (1.0f + expf(-g));
    const float s = RoundTo<T>(g * sig);
    Out[i] = FromF32<T>(s * u);
  }
}

template <typename T>
__global__ void FusedSiluMulBwdScalarKernel(
    const T* __restrict__ dOut,
    const T* __restrict__ Gate,
    const T* __restrict__ Up,
    T* __restrict__ dGate,
    T* __restrict__ dUp,
    int64_t n) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    const float dy = ToF32(dOut[i]);
    const float g = ToF32(Gate[i]);
    const float u = ToF32(Up[i]);
    const float sig = 1.0f / (1.0f + expf(-g));
    const float s = RoundTo<T>(g * sig);
    dUp[i] = FromF32<T>(dy * s);
    const float ds = RoundTo<T>(dy * u);
    dGate[i] = FromF32<T>(ds * sig * (1.0f + g * (1.0f - sig)));
  }
}

template <typename T, typename WT>
void DispatchQwenRMSNormFwd(
    const at::Tensor& x, const at::Tensor& w, at::Tensor& y, at::Tensor& rstd,
    int64_t M, int64_t N, float eps, cudaStream_t stream) {
  const int blocks = static_cast<int>(std::min<int64_t>(M, 65535));
  if constexpr (std::is_same_v<T, __nv_bfloat16> && std::is_same_v<WT, __nv_bfloat16>) {
    if ((N & 7) == 0 && N <= 4096 &&
        (reinterpret_cast<uintptr_t>(x.const_data_ptr()) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w.const_data_ptr()) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(y.mutable_data_ptr()) & 15u) == 0) {
      QwenRMSNormFwdBF16Vec8CachedKernel<<<blocks, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(x.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(w.const_data_ptr()),
          static_cast<__nv_bfloat16*>(y.mutable_data_ptr()),
          rstd.mutable_data_ptr<float>(), M, N, eps);
      return;
    }
  }
  if (N <= 256) {
    QwenRMSNormFwdGeneralKernel<T, WT, 128><<<blocks, 128, 0, stream>>>(
        static_cast<const T*>(x.const_data_ptr()),
        static_cast<const WT*>(w.const_data_ptr()),
        static_cast<T*>(y.mutable_data_ptr()),
        rstd.mutable_data_ptr<float>(), M, N, eps);
  } else if (N <= 1024) {
    QwenRMSNormFwdGeneralKernel<T, WT, 256><<<blocks, 256, 0, stream>>>(
        static_cast<const T*>(x.const_data_ptr()),
        static_cast<const WT*>(w.const_data_ptr()),
        static_cast<T*>(y.mutable_data_ptr()),
        rstd.mutable_data_ptr<float>(), M, N, eps);
  } else {
    QwenRMSNormFwdGeneralKernel<T, WT, 512><<<blocks, 512, 0, stream>>>(
        static_cast<const T*>(x.const_data_ptr()),
        static_cast<const WT*>(w.const_data_ptr()),
        static_cast<T*>(y.mutable_data_ptr()),
        rstd.mutable_data_ptr<float>(), M, N, eps);
  }
}

template <typename T, typename WT>
void DispatchQwenRMSNormBwd(
    const at::Tensor& dy, const at::Tensor& x, const at::Tensor& w, const at::Tensor& rstd,
    at::Tensor& dx, at::Tensor& dw, int64_t M, int64_t N, cudaStream_t stream) {
  const int blocks = static_cast<int>(std::min<int64_t>(M, 65535));
  if constexpr (std::is_same_v<T, __nv_bfloat16> && std::is_same_v<WT, __nv_bfloat16>) {
    if ((N & 7) == 0 && N <= 4096 &&
        (reinterpret_cast<uintptr_t>(dy.const_data_ptr()) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(x.const_data_ptr()) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w.const_data_ptr()) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(dx.mutable_data_ptr()) & 15u) == 0) {
      QwenRMSNormBwdDxBF16Vec8CachedKernel<<<blocks, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(dy.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(x.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(w.const_data_ptr()),
          rstd.const_data_ptr<float>(),
          static_cast<__nv_bfloat16*>(dx.mutable_data_ptr()), M, N);
    } else if (N <= 256) {
      QwenRMSNormBwdDxGeneralKernel<T, WT, 128><<<blocks, 128, 0, stream>>>(
          static_cast<const T*>(dy.const_data_ptr()),
          static_cast<const T*>(x.const_data_ptr()),
          static_cast<const WT*>(w.const_data_ptr()),
          rstd.const_data_ptr<float>(),
          static_cast<T*>(dx.mutable_data_ptr()), M, N);
    } else if (N <= 1024) {
      QwenRMSNormBwdDxGeneralKernel<T, WT, 256><<<blocks, 256, 0, stream>>>(
          static_cast<const T*>(dy.const_data_ptr()),
          static_cast<const T*>(x.const_data_ptr()),
          static_cast<const WT*>(w.const_data_ptr()),
          rstd.const_data_ptr<float>(),
          static_cast<T*>(dx.mutable_data_ptr()), M, N);
    } else {
      QwenRMSNormBwdDxGeneralKernel<T, WT, 512><<<blocks, 512, 0, stream>>>(
          static_cast<const T*>(dy.const_data_ptr()),
          static_cast<const T*>(x.const_data_ptr()),
          static_cast<const WT*>(w.const_data_ptr()),
          rstd.const_data_ptr<float>(),
          static_cast<T*>(dx.mutable_data_ptr()), M, N);
    }
  } else {
    if (N <= 256) {
      QwenRMSNormBwdDxGeneralKernel<T, WT, 128><<<blocks, 128, 0, stream>>>(
          static_cast<const T*>(dy.const_data_ptr()),
          static_cast<const T*>(x.const_data_ptr()),
          static_cast<const WT*>(w.const_data_ptr()),
          rstd.const_data_ptr<float>(),
          static_cast<T*>(dx.mutable_data_ptr()), M, N);
    } else if (N <= 1024) {
      QwenRMSNormBwdDxGeneralKernel<T, WT, 256><<<blocks, 256, 0, stream>>>(
          static_cast<const T*>(dy.const_data_ptr()),
          static_cast<const T*>(x.const_data_ptr()),
          static_cast<const WT*>(w.const_data_ptr()),
          rstd.const_data_ptr<float>(),
          static_cast<T*>(dx.mutable_data_ptr()), M, N);
    } else {
      QwenRMSNormBwdDxGeneralKernel<T, WT, 512><<<blocks, 512, 0, stream>>>(
          static_cast<const T*>(dy.const_data_ptr()),
          static_cast<const T*>(x.const_data_ptr()),
          static_cast<const WT*>(w.const_data_ptr()),
          rstd.const_data_ptr<float>(),
          static_cast<T*>(dx.mutable_data_ptr()), M, N);
    }
  }

  // Deterministic 2-stage column reduction for dW
  const int64_t num_parts = std::max<int64_t>(1, std::min<int64_t>(64, (M + 31) / 32));
  auto partial = at::empty({num_parts, N}, x.options().dtype(at::kFloat));
  dim3 grid_dw(static_cast<unsigned int>((N + 31) / 32), static_cast<unsigned int>(num_parts));
  dim3 block_dw(32, 8);
  QwenRMSNormBwdDwPartKernel<T><<<grid_dw, block_dw, 0, stream>>>(
      static_cast<const T*>(dy.const_data_ptr()),
      static_cast<const T*>(x.const_data_ptr()),
      rstd.const_data_ptr<float>(),
      partial.mutable_data_ptr<float>(), M, N);
  const int red_blocks = static_cast<int>((N + 255) / 256);
  ReducePartialColsKernel<WT><<<red_blocks, 256, 0, stream>>>(
      partial.const_data_ptr<float>(),
      static_cast<WT*>(dw.mutable_data_ptr()), num_parts, N);
}

template <typename T, typename WT>
void DispatchQwenGatedRMSNormFwd(
    const at::Tensor& x, const at::Tensor& gate, const at::Tensor& w,
    at::Tensor& y, at::Tensor& rstd, int64_t M, int64_t N, float eps, cudaStream_t stream) {
  if constexpr (std::is_same_v<T, __nv_bfloat16> && std::is_same_v<WT, __nv_bfloat16>) {
    if (N == 128 &&
        (reinterpret_cast<uintptr_t>(x.const_data_ptr()) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(gate.const_data_ptr()) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(w.const_data_ptr()) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(y.mutable_data_ptr()) & 7u) == 0) {
      const int blocks = static_cast<int>(std::min<int64_t>((M + 3) / 4, 65535));
      QwenGatedRMSNormFwdBF16D128WarpKernel<<<blocks, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(x.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(gate.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(w.const_data_ptr()),
          static_cast<__nv_bfloat16*>(y.mutable_data_ptr()),
          rstd.mutable_data_ptr<float>(), M, eps);
      return;
    }
  }
  const int blocks = static_cast<int>(std::min<int64_t>(M, 65535));
  if (N <= 256) {
    QwenGatedRMSNormFwdGeneralKernel<T, WT, 128><<<blocks, 128, 0, stream>>>(
        static_cast<const T*>(x.const_data_ptr()),
        static_cast<const T*>(gate.const_data_ptr()),
        static_cast<const WT*>(w.const_data_ptr()),
        static_cast<T*>(y.mutable_data_ptr()),
        rstd.mutable_data_ptr<float>(), M, N, eps);
  } else {
    QwenGatedRMSNormFwdGeneralKernel<T, WT, 256><<<blocks, 256, 0, stream>>>(
        static_cast<const T*>(x.const_data_ptr()),
        static_cast<const T*>(gate.const_data_ptr()),
        static_cast<const WT*>(w.const_data_ptr()),
        static_cast<T*>(y.mutable_data_ptr()),
        rstd.mutable_data_ptr<float>(), M, N, eps);
  }
}

template <typename T, typename WT>
void DispatchQwenGatedRMSNormBwd(
    const at::Tensor& dy, const at::Tensor& x, const at::Tensor& gate,
    const at::Tensor& w, const at::Tensor& rstd,
    at::Tensor& dx, at::Tensor& dgate, at::Tensor& dw,
    int64_t M, int64_t N, cudaStream_t stream) {
  if constexpr (std::is_same_v<T, __nv_bfloat16> && std::is_same_v<WT, __nv_bfloat16>) {
    if (N == 128 &&
        (reinterpret_cast<uintptr_t>(dy.const_data_ptr()) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(x.const_data_ptr()) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(gate.const_data_ptr()) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(w.const_data_ptr()) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(dx.mutable_data_ptr()) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(dgate.mutable_data_ptr()) & 7u) == 0) {
      const int blocks = static_cast<int>(std::min<int64_t>((M + 3) / 4, 65535));
      QwenGatedRMSNormBwdDxDgBF16D128WarpKernel<<<blocks, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(dy.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(x.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(gate.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(w.const_data_ptr()),
          rstd.const_data_ptr<float>(),
          static_cast<__nv_bfloat16*>(dx.mutable_data_ptr()),
          static_cast<__nv_bfloat16*>(dgate.mutable_data_ptr()), M);
    } else {
      const int blocks = static_cast<int>(std::min<int64_t>(M, 65535));
      QwenGatedRMSNormBwdDxDgGeneralKernel<T, WT, 128><<<blocks, 128, 0, stream>>>(
          static_cast<const T*>(dy.const_data_ptr()),
          static_cast<const T*>(x.const_data_ptr()),
          static_cast<const T*>(gate.const_data_ptr()),
          static_cast<const WT*>(w.const_data_ptr()),
          rstd.const_data_ptr<float>(),
          static_cast<T*>(dx.mutable_data_ptr()),
          static_cast<T*>(dgate.mutable_data_ptr()), M, N);
    }
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>(M, 65535));
    if (N <= 256) {
      QwenGatedRMSNormBwdDxDgGeneralKernel<T, WT, 128><<<blocks, 128, 0, stream>>>(
          static_cast<const T*>(dy.const_data_ptr()),
          static_cast<const T*>(x.const_data_ptr()),
          static_cast<const T*>(gate.const_data_ptr()),
          static_cast<const WT*>(w.const_data_ptr()),
          rstd.const_data_ptr<float>(),
          static_cast<T*>(dx.mutable_data_ptr()),
          static_cast<T*>(dgate.mutable_data_ptr()), M, N);
    } else {
      QwenGatedRMSNormBwdDxDgGeneralKernel<T, WT, 256><<<blocks, 256, 0, stream>>>(
          static_cast<const T*>(dy.const_data_ptr()),
          static_cast<const T*>(x.const_data_ptr()),
          static_cast<const T*>(gate.const_data_ptr()),
          static_cast<const WT*>(w.const_data_ptr()),
          rstd.const_data_ptr<float>(),
          static_cast<T*>(dx.mutable_data_ptr()),
          static_cast<T*>(dgate.mutable_data_ptr()), M, N);
    }
  }

  const int64_t num_parts = std::max<int64_t>(1, std::min<int64_t>(128, (M + 63) / 64));
  auto partial = at::empty({num_parts, N}, x.options().dtype(at::kFloat));
  dim3 grid_dw(static_cast<unsigned int>((N + 31) / 32), static_cast<unsigned int>(num_parts));
  dim3 block_dw(32, 8);
  QwenGatedRMSNormBwdDwPartKernel<T><<<grid_dw, block_dw, 0, stream>>>(
      static_cast<const T*>(dy.const_data_ptr()),
      static_cast<const T*>(x.const_data_ptr()),
      static_cast<const T*>(gate.const_data_ptr()),
      rstd.const_data_ptr<float>(),
      partial.mutable_data_ptr<float>(), M, N);
  const int red_blocks = static_cast<int>((N + 255) / 256);
  ReducePartialColsKernel<WT><<<red_blocks, 256, 0, stream>>>(
      partial.const_data_ptr<float>(),
      static_cast<WT*>(dw.mutable_data_ptr()), num_parts, N);
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> QwenRMSNormFwd(
    const at::Tensor& x_in, const at::Tensor& w_in, double eps) {
  TORCH_CHECK(x_in.dim() >= 1 && w_in.dim() == 1, "QwenRMSNormFwd: invalid dims");
  const int64_t N = x_in.size(-1);
  TORCH_CHECK(w_in.size(0) == N, "QwenRMSNormFwd: weight size mismatch");
  auto x = x_in.contiguous();
  auto w = w_in.contiguous();
  const int64_t M = x.numel() / N;
  auto y = at::empty(x.sizes(), x.options());
  auto rstd = at::empty({M}, x.options().dtype(at::kFloat));
  if (M == 0 || N == 0) return {y, rstd};

  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  const float eps_f = static_cast<float>(eps);

  const auto xt = x.scalar_type();
  const auto wt = w.scalar_type();
  if (xt == at::kBFloat16 && wt == at::kBFloat16) {
    DispatchQwenRMSNormFwd<__nv_bfloat16, __nv_bfloat16>(x, w, y, rstd, M, N, eps_f, stream);
  } else if (xt == at::kBFloat16 && wt == at::kFloat) {
    DispatchQwenRMSNormFwd<__nv_bfloat16, float>(x, w, y, rstd, M, N, eps_f, stream);
  } else if (xt == at::kFloat && wt == at::kFloat) {
    DispatchQwenRMSNormFwd<float, float>(x, w, y, rstd, M, N, eps_f, stream);
  } else if (xt == at::kHalf && wt == at::kHalf) {
    DispatchQwenRMSNormFwd<__half, __half>(x, w, y, rstd, M, N, eps_f, stream);
  } else if (xt == at::kHalf && wt == at::kFloat) {
    DispatchQwenRMSNormFwd<__half, float>(x, w, y, rstd, M, N, eps_f, stream);
  } else {
    TORCH_CHECK(false, "QwenRMSNormFwd: unsupported dtype combo");
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "QwenRMSNormFwd failed: ", cudaGetErrorString(err));
  return {y, rstd};
}

std::tuple<at::Tensor, at::Tensor> QwenRMSNormBwd(
    const at::Tensor& dy_in, const at::Tensor& x_in, const at::Tensor& w_in, const at::Tensor& rstd_in) {
  auto dy = dy_in.contiguous();
  auto x = x_in.contiguous();
  auto w = w_in.contiguous();
  auto rstd = rstd_in.contiguous();
  const int64_t N = x.size(-1);
  const int64_t M = x.numel() / N;
  auto dx = at::empty(x.sizes(), x.options());
  auto dw = at::zeros(w.sizes(), w.options());
  if (M == 0 || N == 0) return {dx, dw};

  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  const auto xt = x.scalar_type();
  const auto wt = w.scalar_type();
  if (xt == at::kBFloat16 && wt == at::kBFloat16) {
    DispatchQwenRMSNormBwd<__nv_bfloat16, __nv_bfloat16>(dy, x, w, rstd, dx, dw, M, N, stream);
  } else if (xt == at::kBFloat16 && wt == at::kFloat) {
    DispatchQwenRMSNormBwd<__nv_bfloat16, float>(dy, x, w, rstd, dx, dw, M, N, stream);
  } else if (xt == at::kFloat && wt == at::kFloat) {
    DispatchQwenRMSNormBwd<float, float>(dy, x, w, rstd, dx, dw, M, N, stream);
  } else if (xt == at::kHalf && wt == at::kHalf) {
    DispatchQwenRMSNormBwd<__half, __half>(dy, x, w, rstd, dx, dw, M, N, stream);
  } else if (xt == at::kHalf && wt == at::kFloat) {
    DispatchQwenRMSNormBwd<__half, float>(dy, x, w, rstd, dx, dw, M, N, stream);
  } else {
    TORCH_CHECK(false, "QwenRMSNormBwd: unsupported dtype combo");
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "QwenRMSNormBwd failed: ", cudaGetErrorString(err));
  return {dx, dw};
}

std::tuple<at::Tensor, at::Tensor> QwenGatedRMSNormFwd(
    const at::Tensor& x_in, const at::Tensor& gate_in, const at::Tensor& w_in, double eps) {
  TORCH_CHECK(x_in.dim() >= 1 && w_in.dim() == 1 && x_in.sizes().equals(gate_in.sizes()),
              "QwenGatedRMSNormFwd: invalid dims/shapes");
  const int64_t N = x_in.size(-1);
  TORCH_CHECK(w_in.size(0) == N, "QwenGatedRMSNormFwd: weight size mismatch");
  auto x = x_in.contiguous();
  auto gate = gate_in.contiguous();
  auto w = w_in.contiguous();
  const int64_t M = x.numel() / N;
  auto y = at::empty(x.sizes(), x.options());
  auto rstd = at::empty({M}, x.options().dtype(at::kFloat));
  if (M == 0 || N == 0) return {y, rstd};

  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  const float eps_f = static_cast<float>(eps);
  const auto xt = x.scalar_type();
  const auto wt = w.scalar_type();
  TORCH_CHECK(gate.scalar_type() == xt, "QwenGatedRMSNormFwd: gate dtype must match x");
  if (xt == at::kBFloat16 && wt == at::kBFloat16) {
    DispatchQwenGatedRMSNormFwd<__nv_bfloat16, __nv_bfloat16>(x, gate, w, y, rstd, M, N, eps_f, stream);
  } else if (xt == at::kBFloat16 && wt == at::kFloat) {
    DispatchQwenGatedRMSNormFwd<__nv_bfloat16, float>(x, gate, w, y, rstd, M, N, eps_f, stream);
  } else if (xt == at::kFloat && wt == at::kFloat) {
    DispatchQwenGatedRMSNormFwd<float, float>(x, gate, w, y, rstd, M, N, eps_f, stream);
  } else if (xt == at::kHalf && wt == at::kHalf) {
    DispatchQwenGatedRMSNormFwd<__half, __half>(x, gate, w, y, rstd, M, N, eps_f, stream);
  } else if (xt == at::kHalf && wt == at::kFloat) {
    DispatchQwenGatedRMSNormFwd<__half, float>(x, gate, w, y, rstd, M, N, eps_f, stream);
  } else {
    TORCH_CHECK(false, "QwenGatedRMSNormFwd: unsupported dtype combo");
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "QwenGatedRMSNormFwd failed: ", cudaGetErrorString(err));
  return {y, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> QwenGatedRMSNormBwd(
    const at::Tensor& dy_in, const at::Tensor& x_in, const at::Tensor& gate_in,
    const at::Tensor& w_in, const at::Tensor& rstd_in) {
  auto dy = dy_in.contiguous();
  auto x = x_in.contiguous();
  auto gate = gate_in.contiguous();
  auto w = w_in.contiguous();
  auto rstd = rstd_in.contiguous();
  const int64_t N = x.size(-1);
  const int64_t M = x.numel() / N;
  auto dx = at::empty(x.sizes(), x.options());
  auto dgate = at::empty(gate.sizes(), gate.options());
  auto dw = at::zeros(w.sizes(), w.options());
  if (M == 0 || N == 0) return {dx, dgate, dw};

  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  const auto xt = x.scalar_type();
  const auto wt = w.scalar_type();
  if (xt == at::kBFloat16 && wt == at::kBFloat16) {
    DispatchQwenGatedRMSNormBwd<__nv_bfloat16, __nv_bfloat16>(dy, x, gate, w, rstd, dx, dgate, dw, M, N, stream);
  } else if (xt == at::kBFloat16 && wt == at::kFloat) {
    DispatchQwenGatedRMSNormBwd<__nv_bfloat16, float>(dy, x, gate, w, rstd, dx, dgate, dw, M, N, stream);
  } else if (xt == at::kFloat && wt == at::kFloat) {
    DispatchQwenGatedRMSNormBwd<float, float>(dy, x, gate, w, rstd, dx, dgate, dw, M, N, stream);
  } else if (xt == at::kHalf && wt == at::kHalf) {
    DispatchQwenGatedRMSNormBwd<__half, __half>(dy, x, gate, w, rstd, dx, dgate, dw, M, N, stream);
  } else if (xt == at::kHalf && wt == at::kFloat) {
    DispatchQwenGatedRMSNormBwd<__half, float>(dy, x, gate, w, rstd, dx, dgate, dw, M, N, stream);
  } else {
    TORCH_CHECK(false, "QwenGatedRMSNormBwd: unsupported dtype combo");
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "QwenGatedRMSNormBwd failed: ", cudaGetErrorString(err));
  return {dx, dgate, dw};
}

at::Tensor FusedSiluMulFwd(const at::Tensor& gate_in, const at::Tensor& up_in) {
  TORCH_CHECK(gate_in.sizes().equals(up_in.sizes()) && gate_in.scalar_type() == up_in.scalar_type(),
              "FusedSiluMulFwd: shape/dtype mismatch");
  auto gate = gate_in.contiguous();
  auto up = up_in.contiguous();
  auto out = at::empty(gate.sizes(), gate.options());
  const int64_t n = gate.numel();
  if (n == 0) return out;

  const c10::OptionalDeviceGuard guard(gate.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(gate.device().index()));
  constexpr int threads = 256;
  const auto dt = gate.scalar_type();
  if (dt == at::kBFloat16 && (n & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(gate.const_data_ptr()) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(up.const_data_ptr()) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out.mutable_data_ptr()) & 15u) == 0) {
    const int64_t nv = n >> 3;
    const int blocks = static_cast<int>(std::min<int64_t>((nv + threads - 1) / threads, 65535));
    FusedSiluMulFwdBF16Vec8Kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint4*>(gate.const_data_ptr()),
        static_cast<const uint4*>(up.const_data_ptr()),
        static_cast<uint4*>(out.mutable_data_ptr()), nv);
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
    if (dt == at::kBFloat16) {
      FusedSiluMulFwdScalarKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(gate.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(up.const_data_ptr()),
          static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n);
    } else if (dt == at::kFloat) {
      FusedSiluMulFwdScalarKernel<float><<<blocks, threads, 0, stream>>>(
          gate.const_data_ptr<float>(), up.const_data_ptr<float>(), out.mutable_data_ptr<float>(), n);
    } else if (dt == at::kHalf) {
      FusedSiluMulFwdScalarKernel<__half><<<blocks, threads, 0, stream>>>(
          static_cast<const __half*>(gate.const_data_ptr()),
          static_cast<const __half*>(up.const_data_ptr()),
          static_cast<__half*>(out.mutable_data_ptr()), n);
    } else {
      TORCH_CHECK(false, "FusedSiluMulFwd: unsupported dtype");
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "FusedSiluMulFwd failed: ", cudaGetErrorString(err));
  return out;
}

std::tuple<at::Tensor, at::Tensor> FusedSiluMulBwd(
    const at::Tensor& dout_in, const at::Tensor& gate_in, const at::Tensor& up_in) {
  auto dout = dout_in.contiguous();
  auto gate = gate_in.contiguous();
  auto up = up_in.contiguous();
  auto dgate = at::empty(gate.sizes(), gate.options());
  auto dup = at::empty(up.sizes(), up.options());
  const int64_t n = gate.numel();
  if (n == 0) return {dgate, dup};

  const c10::OptionalDeviceGuard guard(gate.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(gate.device().index()));
  constexpr int threads = 256;
  const auto dt = gate.scalar_type();
  if (dt == at::kBFloat16 && (n & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(dout.const_data_ptr()) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(gate.const_data_ptr()) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(up.const_data_ptr()) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(dgate.mutable_data_ptr()) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(dup.mutable_data_ptr()) & 15u) == 0) {
    const int64_t nv = n >> 3;
    const int blocks = static_cast<int>(std::min<int64_t>((nv + threads - 1) / threads, 65535));
    FusedSiluMulBwdBF16Vec8Kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint4*>(dout.const_data_ptr()),
        static_cast<const uint4*>(gate.const_data_ptr()),
        static_cast<const uint4*>(up.const_data_ptr()),
        static_cast<uint4*>(dgate.mutable_data_ptr()),
        static_cast<uint4*>(dup.mutable_data_ptr()), nv);
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
    if (dt == at::kBFloat16) {
      FusedSiluMulBwdScalarKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(dout.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(gate.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(up.const_data_ptr()),
          static_cast<__nv_bfloat16*>(dgate.mutable_data_ptr()),
          static_cast<__nv_bfloat16*>(dup.mutable_data_ptr()), n);
    } else if (dt == at::kFloat) {
      FusedSiluMulBwdScalarKernel<float><<<blocks, threads, 0, stream>>>(
          dout.const_data_ptr<float>(), gate.const_data_ptr<float>(), up.const_data_ptr<float>(),
          dgate.mutable_data_ptr<float>(), dup.mutable_data_ptr<float>(), n);
    } else if (dt == at::kHalf) {
      FusedSiluMulBwdScalarKernel<__half><<<blocks, threads, 0, stream>>>(
          static_cast<const __half*>(dout.const_data_ptr()),
          static_cast<const __half*>(gate.const_data_ptr()),
          static_cast<const __half*>(up.const_data_ptr()),
          static_cast<__half*>(dgate.mutable_data_ptr()),
          static_cast<__half*>(dup.mutable_data_ptr()), n);
    } else {
      TORCH_CHECK(false, "FusedSiluMulBwd: unsupported dtype");
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "FusedSiluMulBwd failed: ", cudaGetErrorString(err));
  return {dgate, dup};
}


namespace {

constexpr int kCausalConvMaxW = 8;
constexpr int kCausalConvTileT = 128;
constexpr int kCausalConvBlockD = 128;

// Channel-last [B, L, D] depthwise causal 1D convolution with optional fused SiLU
// and optional packed-sequence seq_idx [B, L] (int32).
// Thread layout: blockDim.x = kCausalConvBlockD along D (100% coalesced 128B loads/stores),
// grid.x = ceil(D / kCausalConvBlockD), grid.y = ceil(L / kCausalConvTileT), grid.z = B.
template <typename T, typename W_T, bool kHasBias, bool kHasSeqIdx, bool kSilu>
__global__ void CausalConv1dFwdKernel(
    const T* __restrict__ x,
    const W_T* __restrict__ weight,
    const W_T* __restrict__ bias,
    const int32_t* __restrict__ seq_idx,
    T* __restrict__ out,
    int64_t B,
    int64_t L,
    int64_t D,
    int W) {
  const int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (d >= D) return;
  const int64_t b = static_cast<int64_t>(blockIdx.z);
  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kCausalConvTileT;
  const int64_t t1 = (t0 + kCausalConvTileT < L) ? (t0 + kCausalConvTileT) : L;
  if (t0 >= L) return;

  float w_reg[kCausalConvMaxW];
  const W_T* w_ptr = weight + d * W;
  #pragma unroll
  for (int k = 0; k < kCausalConvMaxW; ++k) {
    w_reg[k] = (k < W) ? ToF32(w_ptr[k]) : 0.0f;
  }
  const float b_reg = kHasBias ? ToF32(bias[d]) : 0.0f;

  const T* x_b = x + b * L * D + d;
  T* out_b = out + b * L * D + d;
  const int32_t* seq_b = kHasSeqIdx ? (seq_idx + b * L) : nullptr;

  // x_win[j] holds x[t - j] for j = 0..W-1 (shifted each step).
  float x_win[kCausalConvMaxW];
  int32_t seq_win[kCausalConvMaxW];
  #pragma unroll
  for (int j = 0; j < kCausalConvMaxW; ++j) {
    x_win[j] = 0.0f;
    seq_win[j] = -1;
  }
  // Preload halo before t0: positions t0 - (W - 1) .. t0 - 1.
  for (int j = 1; j < W; ++j) {
    const int64_t tp = t0 - j;
    if (tp >= 0) {
      x_win[j - 1] = ToF32(x_b[tp * D]);
      if constexpr (kHasSeqIdx) seq_win[j - 1] = seq_b[tp];
    }
  }

  for (int64_t t = t0; t < t1; ++t) {
    // Shift window right by 1 so x_win[1..W-1] holds t-1..t-(W-1).
    #pragma unroll
    for (int j = kCausalConvMaxW - 1; j >= 1; --j) {
      x_win[j] = x_win[j - 1];
      if constexpr (kHasSeqIdx) seq_win[j] = seq_win[j - 1];
    }
    x_win[0] = ToF32(x_b[t * D]);
    int32_t cur_seq = 0;
    if constexpr (kHasSeqIdx) {
      cur_seq = seq_b[t];
      seq_win[0] = cur_seq;
    }

    float acc = b_reg;
    #pragma unroll
    for (int j = 0; j < kCausalConvMaxW; ++j) {
      if (j < W) {
        bool valid = true;
        if constexpr (kHasSeqIdx) {
          valid = (seq_win[j] == cur_seq);
        }
        if (valid) {
          acc += w_reg[W - 1 - j] * x_win[j];
        }
      }
    }
    if constexpr (kSilu) {
      const float s = 1.0f / (1.0f + expf(-acc));
      acc = acc * s;
    }
    out_b[t * D] = FromF32<T>(acc);
  }
}

template <typename T, typename W_T, bool kHasBias, bool kHasSeqIdx, bool kSilu>
__global__ void CausalConv1dBwdKernel(
    const T* __restrict__ dout,
    const T* __restrict__ x,
    const W_T* __restrict__ weight,
    const W_T* __restrict__ bias,
    const int32_t* __restrict__ seq_idx,
    T* __restrict__ dx,
    float* __restrict__ dw_f32,
    float* __restrict__ db_f32,
    int64_t B,
    int64_t L,
    int64_t D,
    int W) {
  const int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (d >= D) return;
  const int64_t b = static_cast<int64_t>(blockIdx.z);
  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kCausalConvTileT;
  const int64_t t1 = (t0 + kCausalConvTileT < L) ? (t0 + kCausalConvTileT) : L;
  if (t0 >= L) return;

  float w_reg[kCausalConvMaxW];
  float dw_acc[kCausalConvMaxW];
  const W_T* w_ptr = weight + d * W;
  #pragma unroll
  for (int k = 0; k < kCausalConvMaxW; ++k) {
    w_reg[k] = (k < W) ? ToF32(w_ptr[k]) : 0.0f;
    dw_acc[k] = 0.0f;
  }
  const float b_reg = kHasBias ? ToF32(bias[d]) : 0.0f;
  float db_acc = 0.0f;

  const T* x_b = x + b * L * D + d;
  const T* dout_b = dout + b * L * D + d;
  T* dx_b = dx + b * L * D + d;
  const int32_t* seq_b = kHasSeqIdx ? (seq_idx + b * L) : nullptr;

  // x_win[j] holds x[s - j], dy_win[j] holds dy_raw[s - j] for j = 0..W-1.
  float x_win[kCausalConvMaxW];
  int32_t x_seq_win[kCausalConvMaxW];
  float dy_win[kCausalConvMaxW];
  int32_t dy_seq_win[kCausalConvMaxW];
  #pragma unroll
  for (int j = 0; j < kCausalConvMaxW; ++j) {
    x_win[j] = 0.0f;
    x_seq_win[j] = -1;
    dy_win[j] = 0.0f;
    dy_seq_win[j] = -1;
  }
  // Preload x halo before t0.
  for (int j = 1; j < W; ++j) {
    const int64_t tp = t0 - j;
    if (tp >= 0) {
      x_win[j - 1] = ToF32(x_b[tp * D]);
      if constexpr (kHasSeqIdx) x_seq_win[j - 1] = seq_b[tp];
    }
  }

  const int64_t s_end = (t1 + W - 1 < L) ? (t1 + W - 1) : L;
  for (int64_t s = t0; s < s_end; ++s) {
    #pragma unroll
    for (int j = kCausalConvMaxW - 1; j >= 1; --j) {
      x_win[j] = x_win[j - 1];
      if constexpr (kHasSeqIdx) x_seq_win[j] = x_seq_win[j - 1];
      dy_win[j] = dy_win[j - 1];
      if constexpr (kHasSeqIdx) dy_seq_win[j] = dy_seq_win[j - 1];
    }
    x_win[0] = ToF32(x_b[s * D]);
    int32_t cur_seq = 0;
    if constexpr (kHasSeqIdx) {
      cur_seq = seq_b[s];
      x_seq_win[0] = cur_seq;
    }

    float dy_s = ToF32(dout_b[s * D]);
    if constexpr (kSilu) {
      float y_raw = b_reg;
      #pragma unroll
      for (int j = 0; j < kCausalConvMaxW; ++j) {
        if (j < W) {
          bool valid = true;
          if constexpr (kHasSeqIdx) valid = (x_seq_win[j] == cur_seq);
          if (valid) y_raw += w_reg[W - 1 - j] * x_win[j];
        }
      }
      const float sig = 1.0f / (1.0f + expf(-y_raw));
      dy_s = dy_s * sig * (1.0f + y_raw * (1.0f - sig));
    }

    if (s < t1) {
      if constexpr (kHasBias) db_acc += dy_s;
      #pragma unroll
      for (int j = 0; j < kCausalConvMaxW; ++j) {
        if (j < W && s - j >= 0) {
          bool valid = true;
          if constexpr (kHasSeqIdx) valid = (x_seq_win[j] == cur_seq);
          if (valid) dw_acc[W - 1 - j] += dy_s * x_win[j];
        }
      }
    }

    dy_win[0] = dy_s;
    if constexpr (kHasSeqIdx) dy_seq_win[0] = cur_seq;

    const int64_t t_emit = s - (W - 1);
    if (t_emit >= t0 && t_emit < t1) {
      const int32_t t_seq = kHasSeqIdx ? dy_seq_win[W - 1] : 0;
      float dx_val = 0.0f;
      #pragma unroll
      for (int j = 0; j < kCausalConvMaxW; ++j) {
        if (j < W) {
          const int idx = (W - 1) - j;
          bool valid = true;
          if constexpr (kHasSeqIdx) valid = (dy_seq_win[idx] == t_seq);
          if (valid) dx_val += w_reg[W - 1 - j] * dy_win[idx];
        }
      }
      dx_b[t_emit * D] = FromF32<T>(dx_val);
    }
  }

  // Tail flush when s_end == L (positions where t + (W - 1) >= L).
  const int64_t t_tail_start = (s_end - (W - 1) > t0) ? (s_end - (W - 1)) : t0;
  for (int64_t t = t_tail_start; t < t1; ++t) {
    const int64_t max_j = s_end - t;
    const int32_t t_seq = kHasSeqIdx ? dy_seq_win[(s_end - 1) - t] : 0;
    float dx_val = 0.0f;
    for (int j = 0; j < max_j; ++j) {
      const int idx = static_cast<int>((s_end - 1) - (t + j));
      bool valid = true;
      if constexpr (kHasSeqIdx) valid = (dy_seq_win[idx] == t_seq);
      if (valid) dx_val += w_reg[W - 1 - j] * dy_win[idx];
    }
    dx_b[t * D] = FromF32<T>(dx_val);
  }

  // Accumulate tile gradients into global FP32 dw/db buffers.
  float* dw_ptr = dw_f32 + d * W;
  for (int k = 0; k < W; ++k) {
    atomicAdd(dw_ptr + k, dw_acc[k]);
  }
  if constexpr (kHasBias) {
    atomicAdd(db_f32 + d, db_acc);
  }
}

template <typename T, typename W_T>
void DispatchCausalConv1dFwd(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor* bias_ptr,
    const at::Tensor* seq_ptr,
    at::Tensor& out,
    bool silu,
    cudaStream_t stream) {
  const int64_t B = x.size(0);
  const int64_t L = x.size(1);
  const int64_t D = x.size(2);
  const int W = static_cast<int>(w.size(1));
  const dim3 grid(
      static_cast<unsigned int>((D + kCausalConvBlockD - 1) / kCausalConvBlockD),
      static_cast<unsigned int>((L + kCausalConvTileT - 1) / kCausalConvTileT),
      static_cast<unsigned int>(B));
  const dim3 block(kCausalConvBlockD);
  const T* x_p = reinterpret_cast<const T*>(x.const_data_ptr());
  const W_T* w_p = reinterpret_cast<const W_T*>(w.const_data_ptr());
  const W_T* b_p = bias_ptr ? reinterpret_cast<const W_T*>(bias_ptr->const_data_ptr()) : nullptr;
  const int32_t* s_p = seq_ptr ? seq_ptr->const_data_ptr<int32_t>() : nullptr;
  T* o_p = reinterpret_cast<T*>(out.mutable_data_ptr());

  const bool has_b = (b_p != nullptr);
  const bool has_s = (s_p != nullptr);
#define LAUNCH_CC_FWD(HB, HS, SI) \
  CausalConv1dFwdKernel<T, W_T, HB, HS, SI><<<grid, block, 0, stream>>>( \
      x_p, w_p, b_p, s_p, o_p, B, L, D, W)
  if (has_b) {
    if (has_s) {
      if (silu) LAUNCH_CC_FWD(true, true, true); else LAUNCH_CC_FWD(true, true, false);
    } else {
      if (silu) LAUNCH_CC_FWD(true, false, true); else LAUNCH_CC_FWD(true, false, false);
    }
  } else {
    if (has_s) {
      if (silu) LAUNCH_CC_FWD(false, true, true); else LAUNCH_CC_FWD(false, true, false);
    } else {
      if (silu) LAUNCH_CC_FWD(false, false, true); else LAUNCH_CC_FWD(false, false, false);
    }
  }
#undef LAUNCH_CC_FWD
}

template <typename T, typename W_T>
void DispatchCausalConv1dBwd(
    const at::Tensor& dout,
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor* bias_ptr,
    const at::Tensor* seq_ptr,
    at::Tensor& dx,
    at::Tensor& dw_f32,
    at::Tensor& db_f32,
    bool silu,
    cudaStream_t stream) {
  const int64_t B = x.size(0);
  const int64_t L = x.size(1);
  const int64_t D = x.size(2);
  const int W = static_cast<int>(w.size(1));
  const dim3 grid(
      static_cast<unsigned int>((D + kCausalConvBlockD - 1) / kCausalConvBlockD),
      static_cast<unsigned int>((L + kCausalConvTileT - 1) / kCausalConvTileT),
      static_cast<unsigned int>(B));
  const dim3 block(kCausalConvBlockD);
  const T* dout_p = reinterpret_cast<const T*>(dout.const_data_ptr());
  const T* x_p = reinterpret_cast<const T*>(x.const_data_ptr());
  const W_T* w_p = reinterpret_cast<const W_T*>(w.const_data_ptr());
  const W_T* b_p = bias_ptr ? reinterpret_cast<const W_T*>(bias_ptr->const_data_ptr()) : nullptr;
  const int32_t* s_p = seq_ptr ? seq_ptr->const_data_ptr<int32_t>() : nullptr;
  T* dx_p = reinterpret_cast<T*>(dx.mutable_data_ptr());
  float* dw_p = dw_f32.mutable_data_ptr<float>();
  float* db_p = bias_ptr ? db_f32.mutable_data_ptr<float>() : nullptr;

  const bool has_b = (b_p != nullptr);
  const bool has_s = (s_p != nullptr);
#define LAUNCH_CC_BWD(HB, HS, SI) \
  CausalConv1dBwdKernel<T, W_T, HB, HS, SI><<<grid, block, 0, stream>>>( \
      dout_p, x_p, w_p, b_p, s_p, dx_p, dw_p, db_p, B, L, D, W)
  if (has_b) {
    if (has_s) {
      if (silu) LAUNCH_CC_BWD(true, true, true); else LAUNCH_CC_BWD(true, true, false);
    } else {
      if (silu) LAUNCH_CC_BWD(true, false, true); else LAUNCH_CC_BWD(true, false, false);
    }
  } else {
    if (has_s) {
      if (silu) LAUNCH_CC_BWD(false, true, true); else LAUNCH_CC_BWD(false, true, false);
    } else {
      if (silu) LAUNCH_CC_BWD(false, false, true); else LAUNCH_CC_BWD(false, false, false);
    }
  }
#undef LAUNCH_CC_BWD
}

}  // namespace

at::Tensor CausalConv1dFwd(
    const at::Tensor& x_in,
    const at::Tensor& weight_in,
    const std::optional<at::Tensor>& bias_opt,
    const std::optional<at::Tensor>& seq_idx_opt,
    bool silu_activation) {
  TORCH_CHECK(x_in.dim() == 3, "CausalConv1dFwd: x must be 3D [B, L, D]");
  TORCH_CHECK(weight_in.dim() == 2, "CausalConv1dFwd: weight must be 2D [D, W]");
  const int64_t D = x_in.size(2);
  const int64_t W = weight_in.size(1);
  TORCH_CHECK(weight_in.size(0) == D, "CausalConv1dFwd: weight D mismatch");
  TORCH_CHECK(W >= 1 && W <= kCausalConvMaxW, "CausalConv1dFwd: W must be in [1, 8]");

  auto x = x_in.contiguous();
  auto w = weight_in.contiguous();
  at::Tensor b_t;
  const at::Tensor* b_ptr = nullptr;
  if (bias_opt.has_value() && bias_opt->defined()) {
    b_t = (bias_opt->scalar_type() == w.scalar_type() ? *bias_opt : bias_opt->to(w.scalar_type())).contiguous();
    TORCH_CHECK(b_t.numel() == D, "CausalConv1dFwd: bias size mismatch");
    b_ptr = &b_t;
  }
  at::Tensor s_t;
  const at::Tensor* s_ptr = nullptr;
  if (seq_idx_opt.has_value() && seq_idx_opt->defined()) {
    s_t = (seq_idx_opt->scalar_type() == at::kInt ? *seq_idx_opt : seq_idx_opt->to(at::kInt)).contiguous();
    TORCH_CHECK(s_t.dim() == 2 && s_t.size(0) == x.size(0) && s_t.size(1) == x.size(1),
                "CausalConv1dFwd: seq_idx shape must match [B, L]");
    s_ptr = &s_t;
  }

  auto out = at::empty(x.sizes(), x.options());
  if (x.numel() == 0) return out;

  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  const auto x_dt = x.scalar_type();
  const auto w_dt = w.scalar_type();
  if (x_dt == at::kBFloat16 && w_dt == at::kBFloat16) {
    DispatchCausalConv1dFwd<__nv_bfloat16, __nv_bfloat16>(x, w, b_ptr, s_ptr, out, silu_activation, stream);
  } else if (x_dt == at::kBFloat16 && w_dt == at::kFloat) {
    DispatchCausalConv1dFwd<__nv_bfloat16, float>(x, w, b_ptr, s_ptr, out, silu_activation, stream);
  } else if (x_dt == at::kFloat && w_dt == at::kFloat) {
    DispatchCausalConv1dFwd<float, float>(x, w, b_ptr, s_ptr, out, silu_activation, stream);
  } else if (x_dt == at::kHalf && w_dt == at::kHalf) {
    DispatchCausalConv1dFwd<__half, __half>(x, w, b_ptr, s_ptr, out, silu_activation, stream);
  } else if (x_dt == at::kHalf && w_dt == at::kFloat) {
    DispatchCausalConv1dFwd<__half, float>(x, w, b_ptr, s_ptr, out, silu_activation, stream);
  } else {
    TORCH_CHECK(false, "CausalConv1dFwd: unsupported dtype combo");
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "CausalConv1dFwd failed: ", cudaGetErrorString(err));
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> CausalConv1dBwd(
    const at::Tensor& dout_in,
    const at::Tensor& x_in,
    const at::Tensor& weight_in,
    const std::optional<at::Tensor>& bias_opt,
    const std::optional<at::Tensor>& seq_idx_opt,
    bool silu_activation) {
  auto dout = dout_in.contiguous();
  auto x = x_in.contiguous();
  auto w = weight_in.contiguous();
  const int64_t D = x.size(2);
  const int64_t W = w.size(1);

  at::Tensor b_t;
  const at::Tensor* b_ptr = nullptr;
  if (bias_opt.has_value() && bias_opt->defined()) {
    b_t = (bias_opt->scalar_type() == w.scalar_type() ? *bias_opt : bias_opt->to(w.scalar_type())).contiguous();
    b_ptr = &b_t;
  }
  at::Tensor s_t;
  const at::Tensor* s_ptr = nullptr;
  if (seq_idx_opt.has_value() && seq_idx_opt->defined()) {
    s_t = (seq_idx_opt->scalar_type() == at::kInt ? *seq_idx_opt : seq_idx_opt->to(at::kInt)).contiguous();
    s_ptr = &s_t;
  }

  auto dx = at::empty(x.sizes(), x.options());
  auto dw_f32 = at::zeros({D, W}, w.options().dtype(at::kFloat));
  auto db_f32 = b_ptr ? at::zeros({D}, w.options().dtype(at::kFloat)) : at::Tensor();
  if (x.numel() == 0) {
    auto dw = (w.scalar_type() == at::kFloat) ? dw_f32 : dw_f32.to(w.scalar_type());
    auto db = b_ptr ? ((bias_opt->scalar_type() == at::kFloat) ? db_f32 : db_f32.to(bias_opt->scalar_type()))
                    : at::empty({0}, w.options());
    return {dx, dw, db};
  }

  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  const auto x_dt = x.scalar_type();
  const auto w_dt = w.scalar_type();
  if (x_dt == at::kBFloat16 && w_dt == at::kBFloat16) {
    DispatchCausalConv1dBwd<__nv_bfloat16, __nv_bfloat16>(
        dout, x, w, b_ptr, s_ptr, dx, dw_f32, db_f32, silu_activation, stream);
  } else if (x_dt == at::kBFloat16 && w_dt == at::kFloat) {
    DispatchCausalConv1dBwd<__nv_bfloat16, float>(
        dout, x, w, b_ptr, s_ptr, dx, dw_f32, db_f32, silu_activation, stream);
  } else if (x_dt == at::kFloat && w_dt == at::kFloat) {
    DispatchCausalConv1dBwd<float, float>(
        dout, x, w, b_ptr, s_ptr, dx, dw_f32, db_f32, silu_activation, stream);
  } else if (x_dt == at::kHalf && w_dt == at::kHalf) {
    DispatchCausalConv1dBwd<__half, __half>(
        dout, x, w, b_ptr, s_ptr, dx, dw_f32, db_f32, silu_activation, stream);
  } else if (x_dt == at::kHalf && w_dt == at::kFloat) {
    DispatchCausalConv1dBwd<__half, float>(
        dout, x, w, b_ptr, s_ptr, dx, dw_f32, db_f32, silu_activation, stream);
  } else {
    TORCH_CHECK(false, "CausalConv1dBwd: unsupported dtype combo");
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "CausalConv1dBwd failed: ", cudaGetErrorString(err));
  auto dw = (w.scalar_type() == at::kFloat) ? dw_f32 : dw_f32.to(w.scalar_type());
  auto db = b_ptr ? ((bias_opt->scalar_type() == at::kFloat) ? db_f32 : db_f32.to(bias_opt->scalar_type()))
                  : at::empty({0}, w.options());
  return {dx, dw, db};
}


namespace {

struct AdamWTensorDesc {
  float* param;
  const float* grad;
  float* exp_avg;
  float* exp_avg_sq;
  int64_t numel;
  int64_t chunk_end;  // prefix sum of chunks (inclusive upper bound)
};

constexpr int64_t kAdamWChunkElems = 32768;

__global__ void FusedAdamWMultiTensorKernel(
    const AdamWTensorDesc* __restrict__ descs,
    int num_tensors,
    int64_t total_chunks,
    float lr,
    float beta1,
    float one_minus_beta1,
    float beta2,
    float one_minus_beta2,
    float step_size,
    float inv_sqrt_bc2,
    float wd_factor,
    float eps) {
  for (int64_t chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x) {
    // Binary search tensor index containing `chunk`.
    int lo = 0, hi = num_tensors - 1;
    while (lo < hi) {
      int mid = (lo + hi) >> 1;
      if (descs[mid].chunk_end <= chunk) lo = mid + 1;
      else hi = mid;
    }
    const AdamWTensorDesc d = descs[lo];
    const int64_t prev_end = (lo > 0) ? descs[lo - 1].chunk_end : 0;
    const int64_t local_chunk = chunk - prev_end;
    const int64_t start = local_chunk * kAdamWChunkElems;
    const int64_t end = (start + kAdamWChunkElems < d.numel) ? (start + kAdamWChunkElems) : d.numel;

    float* __restrict__ p = d.param;
    const float* __restrict__ g = d.grad;
    float* __restrict__ m = d.exp_avg;
    float* __restrict__ v = d.exp_avg_sq;

    const bool vec_ok = ((start & 3) == 0) && ((end & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(p) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(g) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(m) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(v) & 15u) == 0);
    if (vec_ok) {
      const int64_t v_start = start >> 2;
      const int64_t v_end = end >> 2;
      float4* pv = reinterpret_cast<float4*>(p);
      const float4* gv = reinterpret_cast<const float4*>(g);
      float4* mv = reinterpret_cast<float4*>(m);
      float4* vv = reinterpret_cast<float4*>(v);
      for (int64_t vi = v_start + threadIdx.x; vi < v_end; vi += blockDim.x) {
        float4 pf = pv[vi];
        const float4 gf = gv[vi];
        float4 mf = mv[vi];
        float4 vf = vv[vi];

        #define ADAMW_UPD(COMP) \
          do { \
            float pv_ = pf.COMP * wd_factor; \
            float mv_ = beta1 * mf.COMP + one_minus_beta1 * gf.COMP; \
            float vv_ = beta2 * vf.COMP + one_minus_beta2 * gf.COMP * gf.COMP; \
            float den_ = sqrtf(vv_) * inv_sqrt_bc2 + eps; \
            pf.COMP = pv_ - step_size * (mv_ / den_); \
            mf.COMP = mv_; \
            vf.COMP = vv_; \
          } while (0)
        ADAMW_UPD(x);
        ADAMW_UPD(y);
        ADAMW_UPD(z);
        ADAMW_UPD(w);
        #undef ADAMW_UPD

        pv[vi] = pf;
        mv[vi] = mf;
        vv[vi] = vf;
      }
    } else {
      for (int64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        float pv_ = p[i] * wd_factor;
        const float gv_ = g[i];
        float mv_ = beta1 * m[i] + one_minus_beta1 * gv_;
        float vv_ = beta2 * v[i] + one_minus_beta2 * gv_ * gv_;
        float den_ = sqrtf(vv_) * inv_sqrt_bc2 + eps;
        p[i] = pv_ - step_size * (mv_ / den_);
        m[i] = mv_;
        v[i] = vv_;
      }
    }
  }
}

}  // namespace

void FusedAdamWStep(
    at::TensorList params,
    at::TensorList grads,
    at::TensorList exp_avgs,
    at::TensorList exp_avg_sqs,
    int64_t step,
    double lr,
    double beta1,
    double beta2,
    double weight_decay,
    double eps) {
  const size_t n = params.size();
  if (n == 0) return;
  TORCH_CHECK(grads.size() == n && exp_avgs.size() == n && exp_avg_sqs.size() == n,
              "FusedAdamWStep: list length mismatch");
  TORCH_CHECK(step >= 1, "FusedAdamWStep: step must be >= 1");

  const auto dev = params[0].device();
  const c10::OptionalDeviceGuard guard(dev);
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(dev.index()));

  std::vector<AdamWTensorDesc> host_descs;
  host_descs.reserve(n);
  int64_t total_chunks = 0;
  for (size_t i = 0; i < n; ++i) {
    const int64_t numel = params[i].numel();
    if (numel == 0) continue;
    TORCH_CHECK(params[i].scalar_type() == at::kFloat &&
                grads[i].scalar_type() == at::kFloat &&
                exp_avgs[i].scalar_type() == at::kFloat &&
                exp_avg_sqs[i].scalar_type() == at::kFloat,
                "FusedAdamWStep: expected contiguous float32 tensors");
    TORCH_CHECK(params[i].is_contiguous() && grads[i].is_contiguous() &&
                exp_avgs[i].is_contiguous() && exp_avg_sqs[i].is_contiguous(),
                "FusedAdamWStep: tensors must be contiguous");
    const int64_t chunks = (numel + kAdamWChunkElems - 1) / kAdamWChunkElems;
    total_chunks += chunks;
    AdamWTensorDesc d{};
    d.param = params[i].mutable_data_ptr<float>();
    d.grad = grads[i].const_data_ptr<float>();
    d.exp_avg = exp_avgs[i].mutable_data_ptr<float>();
    d.exp_avg_sq = exp_avg_sqs[i].mutable_data_ptr<float>();
    d.numel = numel;
    d.chunk_end = total_chunks;
    host_descs.push_back(d);
  }
  if (host_descs.empty()) return;

  const size_t desc_bytes = host_descs.size() * sizeof(AdamWTensorDesc);
  auto dev_descs = at::empty({static_cast<int64_t>(desc_bytes)}, params[0].options().dtype(at::kByte));
  auto cp_err = cudaMemcpyAsync(
      dev_descs.mutable_data_ptr(), host_descs.data(), desc_bytes, cudaMemcpyHostToDevice, stream);
  TORCH_CHECK(cp_err == cudaSuccess, "FusedAdamWStep memcpy failed: ", cudaGetErrorString(cp_err));

  const double bc1 = 1.0 - std::pow(beta1, static_cast<double>(step));
  const double bc2 = 1.0 - std::pow(beta2, static_cast<double>(step));
  const float step_size = static_cast<float>(lr / bc1);
  const float inv_sqrt_bc2 = static_cast<float>(1.0 / std::sqrt(bc2));
  const float wd_factor = static_cast<float>(1.0 - lr * weight_decay);

  const int blocks = static_cast<int>(std::min<int64_t>(total_chunks, 2048));
  constexpr int threads = 256;
  FusedAdamWMultiTensorKernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const AdamWTensorDesc*>(dev_descs.const_data_ptr()),
      static_cast<int>(host_descs.size()),
      total_chunks,
      static_cast<float>(lr),
      static_cast<float>(beta1),
      static_cast<float>(1.0 - beta1),
      static_cast<float>(beta2),
      static_cast<float>(1.0 - beta2),
      step_size,
      inv_sqrt_bc2,
      wd_factor,
      static_cast<float>(eps));
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "FusedAdamWStep kernel failed: ", cudaGetErrorString(err));
}

}  // namespace flagos::nvidia
