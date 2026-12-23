// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_fp32.h"
#include "sdpa_bf16x6.cuh"
#include "bf16x6/dispatch.h"

#include <ATen/Context.h>
#include <ATen/ops/bmm.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros_like.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_runtime.h>
#include <flagos.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>

namespace flagos::nvidia {
namespace {

bool SdpaAllowsTf32() {
  const auto& context = at::globalContext();
  return context.float32Precision(at::Float32Backend::CUDA, at::Float32Op::MATMUL) ==
          at::Float32Precision::TF32 &&
      !at::NoTF32Guard::should_disable_tf32();
}

__device__ __forceinline__ float WarpReduceMax(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
  }
  return val;
}

__device__ __forceinline__ float WarpReduceSum(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

template <int kThreads>
__device__ __forceinline__ float BlockReduceMax(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  val = WarpReduceMax(val);
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  val = (threadIdx.x < (kThreads / 32)) ? smem[lane] : -INFINITY;
  if (warp == 0) val = WarpReduceMax(val);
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t FloatToTf32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void MmaTf32M16N8K8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// True O(N)-memory tiled online-softmax TF32 FlashAttention-2 forward kernel (D == 64).
// Uses SM80/SM90 TF32 Tensor Cores (mma.sync.aligned.m16n8k8), exp2f fast math,
// zero HBM score matrix, and direct strided reads of Q/K/V (stride(3) == 1).
// Tile: Br = 64 (4 warps x 16 rows), Bc = 32 (zero register spills, 4 CTAs/SM), D = 64.
template <bool HasMask, bool IsCausal>
__global__ void __launch_bounds__(128, 4) FlashAttnTf32FwdD64Kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ mask,
    float* __restrict__ O,
    float* __restrict__ LSE,
    int64_t Hq, int64_t Sq, int64_t Sk,
    int64_t qs0, int64_t qs1, int64_t qs2,
    int64_t ks0, int64_t ks1, int64_t ks2,
    int64_t vs0, int64_t vs1, int64_t vs2,
    int64_t ms0, int64_t ms1, int64_t ms2, int64_t ms3,
    float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kWarps = 4;
  constexpr int kBr = 64;
  constexpr int kBc = 32;
  constexpr int kD = 64;
  constexpr int kKStride = 68;  // 0 bank conflicts for sK[n][k]
  constexpr int kVStride = 72;  // 0 bank conflicts for sV[k][n]
  constexpr int kPStride = 36;  // 0 bank conflicts for sP[r][k]
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2 = scale * kLog2E;

  __shared__ uint32_t sK[kBc][kKStride];
  __shared__ uint32_t sV[kBc][kVStride];
  __shared__ uint32_t sP[kWarps][16][kPStride];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int64_t bh = blockIdx.y;
  const int64_t b = bh / Hq;
  const int64_t h = bh % Hq;
  const int64_t q_block = static_cast<int64_t>(blockIdx.x) * kBr;
  const int64_t warp_q0 = q_block + warp * 16;
  const int64_t row0 = warp_q0 + g;
  const int64_t row1 = warp_q0 + g + 8;

  const float* q_base = Q + b * qs0 + h * qs1;
  const float* k_base = K + b * ks0 + h * ks1;
  const float* v_base = V + b * vs0 + h * vs1;
  const float* m_base = HasMask ? (mask + b * ms0 + h * ms1) : nullptr;
  float* o_base = O + bh * (Sq * kD);

  uint32_t q_reg[8][4];
  const float* q_ptr0 = (row0 < Sq) ? (q_base + row0 * qs2) : nullptr;
  const float* q_ptr1 = (row1 < Sq) ? (q_base + row1 * qs2) : nullptr;
  #pragma unroll
  for (int kd = 0; kd < 8; ++kd) {
    const int c0 = kd * 8 + t;
    const int c1 = c0 + 4;
    q_reg[kd][0] = q_ptr0 ? FloatToTf32(q_ptr0[c0]) : 0u;
    q_reg[kd][1] = q_ptr1 ? FloatToTf32(q_ptr1[c0]) : 0u;
    q_reg[kd][2] = q_ptr0 ? FloatToTf32(q_ptr0[c1]) : 0u;
    q_reg[kd][3] = q_ptr1 ? FloatToTf32(q_ptr1[c1]) : 0u;
  }

  float o_acc[8][4];
  #pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
    o_acc[nd][0] = 0.0f;
    o_acc[nd][1] = 0.0f;
    o_acc[nd][2] = 0.0f;
    o_acc[nd][3] = 0.0f;
  }
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f;

  const int64_t k_limit = IsCausal ? min(Sk, q_block + kBr) : Sk;

  const int load_row_base = tid >> 4;
  const int load_col_base = (tid & 15) * 4;
  const float* m_row0 = (HasMask && row0 < Sq) ? (m_base + row0 * ms2) : nullptr;
  const float* m_row1 = (HasMask && row1 < Sq) ? (m_base + row1 * ms2) : nullptr;

  for (int64_t j = 0; j < k_limit; j += kBc) {
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r = load_row_base + step * 8;
      const int64_t k_idx = j + r;
      if (k_idx < Sk) {
        const float* kp = k_base + k_idx * ks2 + load_col_base;
        const float* vp = v_base + k_idx * vs2 + load_col_base;
        const float4 kf = *reinterpret_cast<const float4*>(kp);
        const float4 vf = *reinterpret_cast<const float4*>(vp);
        sK[r][load_col_base + 0] = FloatToTf32(kf.x);
        sK[r][load_col_base + 1] = FloatToTf32(kf.y);
        sK[r][load_col_base + 2] = FloatToTf32(kf.z);
        sK[r][load_col_base + 3] = FloatToTf32(kf.w);
        sV[r][load_col_base + 0] = FloatToTf32(vf.x);
        sV[r][load_col_base + 1] = FloatToTf32(vf.y);
        sV[r][load_col_base + 2] = FloatToTf32(vf.z);
        sV[r][load_col_base + 3] = FloatToTf32(vf.w);
      } else {
        sK[r][load_col_base + 0] = 0u;
        sK[r][load_col_base + 1] = 0u;
        sK[r][load_col_base + 2] = 0u;
        sK[r][load_col_base + 3] = 0u;
        sV[r][load_col_base + 0] = 0u;
        sV[r][load_col_base + 1] = 0u;
        sV[r][load_col_base + 2] = 0u;
        sV[r][load_col_base + 3] = 0u;
      }
    }
    __syncthreads();

    float s_acc[4][4];
    #pragma unroll
    for (int nk = 0; nk < 4; ++nk) {
      s_acc[nk][0] = 0.0f;
      s_acc[nk][1] = 0.0f;
      s_acc[nk][2] = 0.0f;
      s_acc[nk][3] = 0.0f;
      const int kn = nk * 8 + g;
      #pragma unroll
      for (int kd = 0; kd < 8; ++kd) {
        const uint32_t b0 = sK[kn][kd * 8 + t];
        const uint32_t b1 = sK[kn][kd * 8 + t + 4];
        MmaTf32M16N8K8(
            s_acc[nk][0], s_acc[nk][1], s_acc[nk][2], s_acc[nk][3],
            q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3],
            b0, b1);
      }
    }

    float local_m0 = -INFINITY;
    float local_m1 = -INFINITY;
    #pragma unroll
    for (int nk = 0; nk < 4; ++nk) {
      const int64_t c0 = j + nk * 8 + 2 * t;
      const int64_t c1 = c0 + 1;

      if (row0 < Sq && c0 < Sk && (!IsCausal || c0 <= row0)) {
        float v = s_acc[nk][0] * scale_log2;
        if constexpr (HasMask) v += m_row0[c0 * ms3] * kLog2E;
        s_acc[nk][0] = v;
        local_m0 = fmaxf(local_m0, v);
      } else {
        s_acc[nk][0] = -INFINITY;
      }
      if (row0 < Sq && c1 < Sk && (!IsCausal || c1 <= row0)) {
        float v = s_acc[nk][1] * scale_log2;
        if constexpr (HasMask) v += m_row0[c1 * ms3] * kLog2E;
        s_acc[nk][1] = v;
        local_m0 = fmaxf(local_m0, v);
      } else {
        s_acc[nk][1] = -INFINITY;
      }
      if (row1 < Sq && c0 < Sk && (!IsCausal || c0 <= row1)) {
        float v = s_acc[nk][2] * scale_log2;
        if constexpr (HasMask) v += m_row1[c0 * ms3] * kLog2E;
        s_acc[nk][2] = v;
        local_m1 = fmaxf(local_m1, v);
      } else {
        s_acc[nk][2] = -INFINITY;
      }
      if (row1 < Sq && c1 < Sk && (!IsCausal || c1 <= row1)) {
        float v = s_acc[nk][3] * scale_log2;
        if constexpr (HasMask) v += m_row1[c1 * ms3] * kLog2E;
        s_acc[nk][3] = v;
        local_m1 = fmaxf(local_m1, v);
      } else {
        s_acc[nk][3] = -INFINITY;
      }
    }

    local_m0 = fmaxf(local_m0, __shfl_xor_sync(0xffffffff, local_m0, 1));
    local_m0 = fmaxf(local_m0, __shfl_xor_sync(0xffffffff, local_m0, 2));
    local_m1 = fmaxf(local_m1, __shfl_xor_sync(0xffffffff, local_m1, 1));
    local_m1 = fmaxf(local_m1, __shfl_xor_sync(0xffffffff, local_m1, 2));

    const float new_m0 = fmaxf(m0, local_m0);
    const float new_m1 = fmaxf(m1, local_m1);
    const float alpha0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - new_m0);
    const float alpha1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - new_m1);

    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o_acc[nd][0] *= alpha0;
      o_acc[nd][1] *= alpha0;
      o_acc[nd][2] *= alpha1;
      o_acc[nd][3] *= alpha1;
    }
    l0 *= alpha0;
    l1 *= alpha1;
    m0 = new_m0;
    m1 = new_m1;

    float local_l0 = 0.0f;
    float local_l1 = 0.0f;
    #pragma unroll
    for (int nk = 0; nk < 4; ++nk) {
      const int col0 = nk * 8 + 2 * t;
      const float p00 = (m0 == -INFINITY) ? 0.0f : exp2f(s_acc[nk][0] - m0);
      const float p01 = (m0 == -INFINITY) ? 0.0f : exp2f(s_acc[nk][1] - m0);
      const float p10 = (m1 == -INFINITY) ? 0.0f : exp2f(s_acc[nk][2] - m1);
      const float p11 = (m1 == -INFINITY) ? 0.0f : exp2f(s_acc[nk][3] - m1);
      local_l0 += p00 + p01;
      local_l1 += p10 + p11;
      sP[warp][g][col0] = FloatToTf32(p00);
      sP[warp][g][col0 + 1] = FloatToTf32(p01);
      sP[warp][g + 8][col0] = FloatToTf32(p10);
      sP[warp][g + 8][col0 + 1] = FloatToTf32(p11);
    }
    local_l0 += __shfl_xor_sync(0xffffffff, local_l0, 1);
    local_l0 += __shfl_xor_sync(0xffffffff, local_l0, 2);
    local_l1 += __shfl_xor_sync(0xffffffff, local_l1, 1);
    local_l1 += __shfl_xor_sync(0xffffffff, local_l1, 2);
    l0 += local_l0;
    l1 += local_l1;
    __syncwarp();

    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t a0 = sP[warp][g][kk * 8 + t];
      const uint32_t a1 = sP[warp][g + 8][kk * 8 + t];
      const uint32_t a2 = sP[warp][g][kk * 8 + t + 4];
      const uint32_t a3 = sP[warp][g + 8][kk * 8 + t + 4];
      #pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        const int vn = nd * 8 + g;
        MmaTf32M16N8K8(
            o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
            a0, a1, a2, a3, sV[kk * 8 + t][vn], sV[kk * 8 + t + 4][vn]);
      }
    }
    __syncthreads();
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (row0 < Sq) {
    float* op0 = o_base + row0 * kD;
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      op0[nd * 8 + 2 * t] = o_acc[nd][0] * inv_l0;
      op0[nd * 8 + 2 * t + 1] = o_acc[nd][1] * inv_l0;
    }
  }
  if (row1 < Sq) {
    float* op1 = o_base + row1 * kD;
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      op1[nd * 8 + 2 * t] = o_acc[nd][2] * inv_l1;
      op1[nd * 8 + 2 * t + 1] = o_acc[nd][3] * inv_l1;
    }
  }
  if (LSE != nullptr && t == 0) {
    float* lse_base = LSE + bh * Sq;
    if (row0 < Sq) lse_base[row0] = (l0 > 0.0f) ? (m0 + log2f(l0)) : -INFINITY;
    if (row1 < Sq) lse_base[row1] = (l1 > 0.0f) ? (m1 + log2f(l1)) : -INFINITY;
  }
#endif
}

// Register-cached 1-read + 1-write fused Scale + Mask + Causal + SafeSoftmax for Sk <= kThreads * kMaxItems (256 * 10 = 2560).
template <bool HasMask, bool IsCausal, int kThreads, int kMaxItems>
__global__ void FusedScaleMaskSoftmaxRegKernel(
    float* __restrict__ scores,
    const float* __restrict__ mask,
    int64_t Hq, int64_t Sq, int64_t Sk,
    int64_t ms0, int64_t ms1, int64_t ms2, int64_t ms3,
    float scale) {
  __shared__ float smem[32];
  __shared__ float s_max;
  __shared__ float s_inv_sum;

  const int64_t row_idx = blockIdx.x;
  const int64_t bh = row_idx / Sq;
  const int64_t q = row_idx % Sq;
  const int64_t b = bh / Hq;
  const int64_t h = bh % Hq;
  float* row = scores + row_idx * Sk;
  const int64_t mask_row_off = HasMask ? (b * ms0 + h * ms1 + q * ms2) : 0;

  float vals[kMaxItems];
  float local_max = -INFINITY;
  #pragma unroll
  for (int it = 0; it < kMaxItems; ++it) {
    const int64_t k = int64_t(it) * kThreads + threadIdx.x;
    if (k < Sk) {
      float v;
      if constexpr (IsCausal) {
        if (k > q) {
          v = -INFINITY;
        } else {
          v = row[k] * scale;
          if constexpr (HasMask) v += mask[mask_row_off + k * ms3];
        }
      } else {
        v = row[k] * scale;
        if constexpr (HasMask) v += mask[mask_row_off + k * ms3];
      }
      vals[it] = v;
      local_max = fmaxf(local_max, v);
    }
  }

  const float rmax = BlockReduceMax<kThreads>(local_max, smem);
  if (threadIdx.x == 0) s_max = rmax;
  __syncthreads();
  const float max_val = s_max;

  if (max_val == -INFINITY) {
    #pragma unroll
    for (int it = 0; it < kMaxItems; ++it) {
      const int64_t k = int64_t(it) * kThreads + threadIdx.x;
      if (k < Sk) row[k] = 0.0f;
    }
    return;
  }

  float local_sum = 0.0f;
  #pragma unroll
  for (int it = 0; it < kMaxItems; ++it) {
    const int64_t k = int64_t(it) * kThreads + threadIdx.x;
    if (k < Sk) {
      float e = __expf(vals[it] - max_val);
      vals[it] = e;
      local_sum += e;
    }
  }
  const float rsum = BlockReduceSum<kThreads>(local_sum, smem);
  if (threadIdx.x == 0) s_inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
  __syncthreads();
  const float inv_sum = s_inv_sum;

  #pragma unroll
  for (int it = 0; it < kMaxItems; ++it) {
    const int64_t k = int64_t(it) * kThreads + threadIdx.x;
    if (k < Sk) row[k] = vals[it] * inv_sum;
  }
}

template <bool HasMask, bool IsCausal, int kThreads>
__global__ void FusedScaleMaskSoftmaxGeneralKernel(
    float* __restrict__ scores,
    const float* __restrict__ mask,
    int64_t Hq, int64_t Sq, int64_t Sk,
    int64_t ms0, int64_t ms1, int64_t ms2, int64_t ms3,
    float scale) {
  __shared__ float smem[32];
  __shared__ float s_max;
  __shared__ float s_inv_sum;

  const int64_t row_idx = blockIdx.x;
  const int64_t bh = row_idx / Sq;
  const int64_t q = row_idx % Sq;
  const int64_t b = bh / Hq;
  const int64_t h = bh % Hq;
  float* row = scores + row_idx * Sk;
  const int64_t mask_row_off = HasMask ? (b * ms0 + h * ms1 + q * ms2) : 0;

  float local_max = -INFINITY;
  for (int64_t k = threadIdx.x; k < Sk; k += kThreads) {
    float v;
    if constexpr (IsCausal) {
      if (k > q) v = -INFINITY;
      else {
        v = row[k] * scale;
        if constexpr (HasMask) v += mask[mask_row_off + k * ms3];
      }
    } else {
      v = row[k] * scale;
      if constexpr (HasMask) v += mask[mask_row_off + k * ms3];
    }
    row[k] = v;
    local_max = fmaxf(local_max, v);
  }
  const float rmax = BlockReduceMax<kThreads>(local_max, smem);
  if (threadIdx.x == 0) s_max = rmax;
  __syncthreads();
  const float max_val = s_max;

  if (max_val == -INFINITY) {
    for (int64_t k = threadIdx.x; k < Sk; k += kThreads) row[k] = 0.0f;
    return;
  }

  float local_sum = 0.0f;
  for (int64_t k = threadIdx.x; k < Sk; k += kThreads) {
    float e = expf(row[k] - max_val);
    row[k] = e;
    local_sum += e;
  }
  const float rsum = BlockReduceSum<kThreads>(local_sum, smem);
  if (threadIdx.x == 0) s_inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
  __syncthreads();
  const float inv_sum = s_inv_sum;

  for (int64_t k = threadIdx.x; k < Sk; k += kThreads) {
    row[k] *= inv_sum;
  }
}

}  // namespace

at::Tensor TryFp32FlashAttentionForward(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const std::optional<at::Tensor>& attn_mask,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa) {
  if (!query.defined() || !key.defined() || !value.defined()) return {};
  const auto device = query.device();
  if (!device.is_privateuseone() || key.device() != device || value.device() != device) return {};
  if (query.scalar_type() != at::kFloat || key.scalar_type() != at::kFloat ||
      value.scalar_type() != at::kFloat) return {};
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4) return {};
  if (query.is_neg() || key.is_neg() || value.is_neg()) return {};

  const int64_t B = query.size(0);
  const int64_t Hq = query.size(1);
  const int64_t Sq = query.size(2);
  const int64_t D = query.size(3);
  const int64_t Hkv = key.size(1);
  const int64_t Sk = key.size(2);
  if (B <= 0 || Hq <= 0 || Hkv <= 0 || Sq <= 0 || Sk <= 0 || D <= 0) return {};
  if (key.size(0) != B || value.size(0) != B || value.size(1) != Hkv ||
      key.size(3) != D || value.size(2) != Sk || value.size(3) != D) return {};
  if (Hq != Hkv) return {};

  bool has_mask = (attn_mask && attn_mask->defined());
  if (has_mask && is_causal) return {};

  at::Tensor m;
  int64_t ms0 = 0, ms1 = 0, ms2 = 0, ms3 = 0;
  if (has_mask) {
    m = *attn_mask;
    if (m.device() != device || m.scalar_type() != at::kFloat || m.is_neg()) return {};
    if (m.dim() == 2) m = m.unsqueeze(0).unsqueeze(0);
    else if (m.dim() == 3) m = m.unsqueeze(1);
    if (m.dim() != 4) return {};
    if ((m.size(0) != 1 && m.size(0) != B) ||
        (m.size(1) != 1 && m.size(1) != Hq) ||
        (m.size(2) != 1 && m.size(2) != Sq) ||
        (m.size(3) != 1 && m.size(3) != Sk)) return {};
    ms0 = (m.size(0) == 1) ? 0 : m.stride(0);
    ms1 = (m.size(1) == 1) ? 0 : m.stride(1);
    ms2 = (m.size(2) == 1) ? 0 : m.stride(2);
    ms3 = (m.size(3) == 1) ? 0 : m.stride(3);
  }

  const float factor = static_cast<float>(scale.value_or(1.0 / std::sqrt(double(D))));
  if (!std::isfinite(factor)) return {};

  const c10::OptionalDeviceGuard guard(device);
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));

  // Fast path: True O(N)-memory tiled online-softmax TF32 FlashAttention-2 (D == 64).
  // Respects torch.set_float32_matmul_precision("highest"): only active when TF32 is allowed.
  if (D == 64 && SdpaAllowsTf32()) {
    auto is_vec4_aligned = [](const at::Tensor& t) {
      return t.stride(3) == 1 && (t.stride(0) % 4 == 0) && (t.stride(1) % 4 == 0) &&
          (t.stride(2) % 4 == 0) &&
          (reinterpret_cast<uintptr_t>(t.const_data_ptr()) % 16 == 0);
    };
    at::Tensor q_in = (query.stride(3) == 1) ? query : query.contiguous();
    at::Tensor k_in = is_vec4_aligned(key) ? key : key.contiguous();
    at::Tensor v_in = is_vec4_aligned(value) ? value : value.contiguous();
    auto out = at::empty({B, Hq, Sq, D}, query.options());
    const dim3 grid(static_cast<unsigned int>((Sq + 63) / 64), static_cast<unsigned int>(B * Hq));
    constexpr unsigned int kBlock = 128;
    const float* qp = static_cast<const float*>(q_in.const_data_ptr());
    const float* kp = static_cast<const float*>(k_in.const_data_ptr());
    const float* vp = static_cast<const float*>(v_in.const_data_ptr());
    const float* mp = has_mask ? static_cast<const float*>(m.const_data_ptr()) : nullptr;
    float* op = static_cast<float*>(out.mutable_data_ptr());
    if (has_mask) {
      FlashAttnTf32FwdD64Kernel<true, false><<<grid, kBlock, 0, stream>>>(
          qp, kp, vp, mp, op, nullptr, Hq, Sq, Sk,
          q_in.stride(0), q_in.stride(1), q_in.stride(2),
          k_in.stride(0), k_in.stride(1), k_in.stride(2),
          v_in.stride(0), v_in.stride(1), v_in.stride(2),
          ms0, ms1, ms2, ms3, factor);
    } else if (is_causal) {
      FlashAttnTf32FwdD64Kernel<false, true><<<grid, kBlock, 0, stream>>>(
          qp, kp, vp, nullptr, op, nullptr, Hq, Sq, Sk,
          q_in.stride(0), q_in.stride(1), q_in.stride(2),
          k_in.stride(0), k_in.stride(1), k_in.stride(2),
          v_in.stride(0), v_in.stride(1), v_in.stride(2),
          0, 0, 0, 0, factor);
    } else {
      FlashAttnTf32FwdD64Kernel<false, false><<<grid, kBlock, 0, stream>>>(
          qp, kp, vp, nullptr, op, nullptr, Hq, Sq, Sk,
          q_in.stride(0), q_in.stride(1), q_in.stride(2),
          k_in.stride(0), k_in.stride(1), k_in.stride(2),
          v_in.stride(0), v_in.stride(1), v_in.stride(2),
          0, 0, 0, 0, factor);
    }
    auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "NVIDIA FlashAttnTf32FwdD64Kernel failed: ", cudaGetErrorString(err));
    return out;
  }

  // Fallback path (strict IEEE-754 FP32 or D != 64): materialized bmm + fused softmax.
  if (B * Hq * Sq * Sk > (128LL << 20)) return {};

  auto q_3d = query.reshape({B * Hq, Sq, D});
  auto k_3d_t = key.reshape({B * Hq, Sk, D}).transpose(1, 2);
  auto v_3d = value.reshape({B * Hq, Sk, D});
  auto scores = at::bmm(q_3d, k_3d_t);
  if (!scores.is_contiguous()) scores = scores.contiguous();

  const unsigned int grid = static_cast<unsigned int>(B * Hq * Sq);
  constexpr int kThreads = 256;
  float* sp = static_cast<float*>(scores.mutable_data_ptr());
  const float* mp = has_mask ? static_cast<const float*>(m.const_data_ptr()) : nullptr;

  if (Sk <= kThreads * 5) {  // <= 1280 (DINOv3 1029!)
    if (has_mask) FusedScaleMaskSoftmaxRegKernel<true, false, kThreads, 5><<<grid, kThreads, 0, stream>>>(sp, mp, Hq, Sq, Sk, ms0, ms1, ms2, ms3, factor);
    else if (is_causal) FusedScaleMaskSoftmaxRegKernel<false, true, kThreads, 5><<<grid, kThreads, 0, stream>>>(sp, nullptr, Hq, Sq, Sk, 0, 0, 0, 0, factor);
    else FusedScaleMaskSoftmaxRegKernel<false, false, kThreads, 5><<<grid, kThreads, 0, stream>>>(sp, nullptr, Hq, Sq, Sk, 0, 0, 0, 0, factor);
  } else if (Sk <= kThreads * 9) {  // <= 2304 (codec_enc 2049!)
    if (has_mask) FusedScaleMaskSoftmaxRegKernel<true, false, kThreads, 9><<<grid, kThreads, 0, stream>>>(sp, mp, Hq, Sq, Sk, ms0, ms1, ms2, ms3, factor);
    else if (is_causal) FusedScaleMaskSoftmaxRegKernel<false, true, kThreads, 9><<<grid, kThreads, 0, stream>>>(sp, nullptr, Hq, Sq, Sk, 0, 0, 0, 0, factor);
    else FusedScaleMaskSoftmaxRegKernel<false, false, kThreads, 9><<<grid, kThreads, 0, stream>>>(sp, nullptr, Hq, Sq, Sk, 0, 0, 0, 0, factor);
  } else {
    if (has_mask) FusedScaleMaskSoftmaxGeneralKernel<true, false, kThreads><<<grid, kThreads, 0, stream>>>(sp, mp, Hq, Sq, Sk, ms0, ms1, ms2, ms3, factor);
    else if (is_causal) FusedScaleMaskSoftmaxGeneralKernel<false, true, kThreads><<<grid, kThreads, 0, stream>>>(sp, nullptr, Hq, Sq, Sk, 0, 0, 0, 0, factor);
    else FusedScaleMaskSoftmaxGeneralKernel<false, false, kThreads><<<grid, kThreads, 0, stream>>>(sp, nullptr, Hq, Sq, Sk, 0, 0, 0, 0, factor);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA FusedScaleMaskSoftmax failed: ", cudaGetErrorString(err));

  auto out_3d = at::bmm(scores, v_3d);
  return out_3d.reshape({B, Hq, Sq, D});
}


namespace {

// Compute Delta[bh, row] = sum_{d=0..63} dO[bh, row, d] * O[bh, row, d]
// 1 warp per row, 4 warps per block (128 threads).
__global__ void FlashAttnTf32BwdPreprocessKernel(
    const float* __restrict__ dO,
    const float* __restrict__ O,
    float* __restrict__ Delta,
    int64_t total_rows) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (row >= total_rows) return;
  const float* dop = dO + row * 64;
  const float* op = O + row * 64;
  float v = dop[lane] * op[lane] + dop[lane + 32] * op[lane + 32];
  v = WarpReduceSum(v);
  if (lane == 0) Delta[row] = v;
}

// Zero-atomic O(N)-memory TF32 FlashAttention-2 backward Pass 1: dQ (D == 64, non-causal, no mask).
// Grid: (ceil(Sq / 64), B * H), Block: 128 threads (4 warps x 16 rows).
__global__ void __launch_bounds__(128, 3) FlashAttnTf32BwdDqD64Kernel(
    const float* __restrict__ dO,
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    float* __restrict__ dQ,
    int64_t Sq, int64_t Sk,
    float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kWarps = 4;
  constexpr int kBr = 64;
  constexpr int kBc = 32;
  constexpr int kD = 64;
  constexpr int kStride68 = 68;
  constexpr int kStride72 = 72;
  constexpr int kPStride = 36;
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2 = scale * kLog2E;

  __shared__ uint32_t sDO[kBr][kStride68];
  __shared__ uint32_t sK[kBc][kStride68];
  __shared__ uint32_t sV[kBc][kStride72];
  __shared__ uint32_t sP[kWarps][16][kPStride];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int64_t bh = blockIdx.y;
  const int64_t q_block = static_cast<int64_t>(blockIdx.x) * kBr;
  const int64_t warp_q0 = q_block + warp * 16;
  const int64_t row0 = warp_q0 + g;
  const int64_t row1 = warp_q0 + g + 8;

  const float* q_base = Q + bh * Sq * kD;
  const float* do_base = dO + bh * Sq * kD;
  const float* k_base = K + bh * Sk * kD;
  const float* v_base = V + bh * Sk * kD;
  const float* lse_base = LSE + bh * Sq;
  const float* delta_base = Delta + bh * Sq;
  float* dq_base = dQ + bh * Sq * kD;

  // Preload Q into registers and dO into shared memory.
  uint32_t q_reg[8][4];
  const float* qp0 = (row0 < Sq) ? (q_base + row0 * kD) : nullptr;
  const float* qp1 = (row1 < Sq) ? (q_base + row1 * kD) : nullptr;
  #pragma unroll
  for (int kd = 0; kd < 8; ++kd) {
    const int c0 = kd * 8 + t;
    const int c1 = c0 + 4;
    q_reg[kd][0] = qp0 ? FloatToTf32(qp0[c0]) : 0u;
    q_reg[kd][1] = qp1 ? FloatToTf32(qp1[c0]) : 0u;
    q_reg[kd][2] = qp0 ? FloatToTf32(qp0[c1]) : 0u;
    q_reg[kd][3] = qp1 ? FloatToTf32(qp1[c1]) : 0u;
  }

  const int load_row_base = tid >> 4;   // 0..7
  const int load_col_base = (tid & 15) * 4;
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    const int r = load_row_base + step * 8;
    const int64_t q_idx = q_block + r;
    if (q_idx < Sq) {
      const float4 dof = *reinterpret_cast<const float4*>(do_base + q_idx * kD + load_col_base);
      sDO[r][load_col_base + 0] = FloatToTf32(dof.x);
      sDO[r][load_col_base + 1] = FloatToTf32(dof.y);
      sDO[r][load_col_base + 2] = FloatToTf32(dof.z);
      sDO[r][load_col_base + 3] = FloatToTf32(dof.w);
    } else {
      sDO[r][load_col_base + 0] = 0u;
      sDO[r][load_col_base + 1] = 0u;
      sDO[r][load_col_base + 2] = 0u;
      sDO[r][load_col_base + 3] = 0u;
    }
  }

  const float lse0 = (row0 < Sq) ? lse_base[row0] : 0.0f;
  const float lse1 = (row1 < Sq) ? lse_base[row1] : 0.0f;
  const float delta0 = (row0 < Sq) ? delta_base[row0] : 0.0f;
  const float delta1 = (row1 < Sq) ? delta_base[row1] : 0.0f;

  float dq_acc[8][4];
  #pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
    dq_acc[nd][0] = 0.0f;
    dq_acc[nd][1] = 0.0f;
    dq_acc[nd][2] = 0.0f;
    dq_acc[nd][3] = 0.0f;
  }

  for (int64_t j = 0; j < Sk; j += kBc) {
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r = load_row_base + step * 8;
      const int64_t k_idx = j + r;
      if (k_idx < Sk) {
        const float4 kf = *reinterpret_cast<const float4*>(k_base + k_idx * kD + load_col_base);
        const float4 vf = *reinterpret_cast<const float4*>(v_base + k_idx * kD + load_col_base);
        sK[r][load_col_base + 0] = FloatToTf32(kf.x);
        sK[r][load_col_base + 1] = FloatToTf32(kf.y);
        sK[r][load_col_base + 2] = FloatToTf32(kf.z);
        sK[r][load_col_base + 3] = FloatToTf32(kf.w);
        sV[r][load_col_base + 0] = FloatToTf32(vf.x);
        sV[r][load_col_base + 1] = FloatToTf32(vf.y);
        sV[r][load_col_base + 2] = FloatToTf32(vf.z);
        sV[r][load_col_base + 3] = FloatToTf32(vf.w);
      } else {
        sK[r][load_col_base + 0] = 0u;
        sK[r][load_col_base + 1] = 0u;
        sK[r][load_col_base + 2] = 0u;
        sK[r][load_col_base + 3] = 0u;
        sV[r][load_col_base + 0] = 0u;
        sV[r][load_col_base + 1] = 0u;
        sV[r][load_col_base + 2] = 0u;
        sV[r][load_col_base + 3] = 0u;
      }
    }
    __syncthreads();

    // MMA 1: S = Q @ K^T  and  MMA 2: dP = dO @ V^T
    float s_acc[4][4];
    float dp_acc[4][4];
    const int do_r0 = warp * 16 + g;
    const int do_r1 = do_r0 + 8;
    #pragma unroll
    for (int nk = 0; nk < 4; ++nk) {
      s_acc[nk][0] = 0.0f; s_acc[nk][1] = 0.0f; s_acc[nk][2] = 0.0f; s_acc[nk][3] = 0.0f;
      dp_acc[nk][0] = 0.0f; dp_acc[nk][1] = 0.0f; dp_acc[nk][2] = 0.0f; dp_acc[nk][3] = 0.0f;
      const int kn = nk * 8 + g;
      #pragma unroll
      for (int kd = 0; kd < 8; ++kd) {
        const int c0 = kd * 8 + t;
        const int c1 = c0 + 4;
        MmaTf32M16N8K8(
            s_acc[nk][0], s_acc[nk][1], s_acc[nk][2], s_acc[nk][3],
            q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3],
            sK[kn][c0], sK[kn][c1]);
        MmaTf32M16N8K8(
            dp_acc[nk][0], dp_acc[nk][1], dp_acc[nk][2], dp_acc[nk][3],
            sDO[do_r0][c0], sDO[do_r1][c0], sDO[do_r0][c1], sDO[do_r1][c1],
            sV[kn][c0], sV[kn][c1]);
      }
    }

    // dS = P * (dP - Delta) -> store in sP
    #pragma unroll
    for (int nk = 0; nk < 4; ++nk) {
      const int col0 = nk * 8 + 2 * t;
      const int64_t c0 = j + col0;
      const int64_t c1 = c0 + 1;
      const float p00 = (row0 < Sq && c0 < Sk) ? exp2f(s_acc[nk][0] * scale_log2 - lse0) : 0.0f;
      const float p01 = (row0 < Sq && c1 < Sk) ? exp2f(s_acc[nk][1] * scale_log2 - lse0) : 0.0f;
      const float p10 = (row1 < Sq && c0 < Sk) ? exp2f(s_acc[nk][2] * scale_log2 - lse1) : 0.0f;
      const float p11 = (row1 < Sq && c1 < Sk) ? exp2f(s_acc[nk][3] * scale_log2 - lse1) : 0.0f;
      sP[warp][g][col0] = FloatToTf32(p00 * (dp_acc[nk][0] - delta0));
      sP[warp][g][col0 + 1] = FloatToTf32(p01 * (dp_acc[nk][1] - delta0));
      sP[warp][g + 8][col0] = FloatToTf32(p10 * (dp_acc[nk][2] - delta1));
      sP[warp][g + 8][col0 + 1] = FloatToTf32(p11 * (dp_acc[nk][3] - delta1));
    }
    __syncwarp();

    // MMA 3: dQ += dS @ K
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t a0 = sP[warp][g][kk * 8 + t];
      const uint32_t a1 = sP[warp][g + 8][kk * 8 + t];
      const uint32_t a2 = sP[warp][g][kk * 8 + t + 4];
      const uint32_t a3 = sP[warp][g + 8][kk * 8 + t + 4];
      #pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        const int kn = nd * 8 + g;
        MmaTf32M16N8K8(
            dq_acc[nd][0], dq_acc[nd][1], dq_acc[nd][2], dq_acc[nd][3],
            a0, a1, a2, a3, sK[kk * 8 + t][kn], sK[kk * 8 + t + 4][kn]);
      }
    }
    __syncthreads();
  }

  if (row0 < Sq) {
    float* dqp0 = dq_base + row0 * kD;
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      dqp0[nd * 8 + 2 * t] = dq_acc[nd][0] * scale;
      dqp0[nd * 8 + 2 * t + 1] = dq_acc[nd][1] * scale;
    }
  }
  if (row1 < Sq) {
    float* dqp1 = dq_base + row1 * kD;
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      dqp1[nd * 8 + 2 * t] = dq_acc[nd][2] * scale;
      dqp1[nd * 8 + 2 * t + 1] = dq_acc[nd][3] * scale;
    }
  }
#endif
}

// Zero-atomic O(N)-memory TF32 FlashAttention-2 backward Pass 2: dK and dV (D == 64, non-causal, no mask).
// Grid: (ceil(Sk / 64), B * H), Block: 128 threads (4 warps x 16 KV rows).
__global__ void __launch_bounds__(128, 3) FlashAttnTf32BwdDkDvD64Kernel(
    const float* __restrict__ dO,
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int64_t Sq, int64_t Sk,
    float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kWarps = 4;
  constexpr int kBc = 64;
  constexpr int kBr = 32;
  constexpr int kD = 64;
  constexpr int kStride68 = 68;
  constexpr int kStride72 = 72;
  constexpr int kPStride = 36;
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2 = scale * kLog2E;

  __shared__ uint32_t sVown[kBc][kStride68];
  __shared__ uint32_t sQ[kBr][kStride68];
  __shared__ uint32_t sDO[kBr][kStride72];
  __shared__ uint32_t sP[kWarps][16][kPStride];
  __shared__ float sLSE[kBr];
  __shared__ float sDelta[kBr];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int64_t bh = blockIdx.y;
  const int64_t kv_block = static_cast<int64_t>(blockIdx.x) * kBc;
  const int64_t warp_kv0 = kv_block + warp * 16;
  const int64_t row0 = warp_kv0 + g;
  const int64_t row1 = warp_kv0 + g + 8;

  const float* q_base = Q + bh * Sq * kD;
  const float* do_base = dO + bh * Sq * kD;
  const float* k_base = K + bh * Sk * kD;
  const float* v_base = V + bh * Sk * kD;
  const float* lse_base = LSE + bh * Sq;
  const float* delta_base = Delta + bh * Sq;
  float* dk_base = dK + bh * Sk * kD;
  float* dv_base = dV + bh * Sk * kD;

  // Preload K into registers and V into shared memory.
  uint32_t k_reg[8][4];
  const float* kp0 = (row0 < Sk) ? (k_base + row0 * kD) : nullptr;
  const float* kp1 = (row1 < Sk) ? (k_base + row1 * kD) : nullptr;
  #pragma unroll
  for (int kd = 0; kd < 8; ++kd) {
    const int c0 = kd * 8 + t;
    const int c1 = c0 + 4;
    k_reg[kd][0] = kp0 ? FloatToTf32(kp0[c0]) : 0u;
    k_reg[kd][1] = kp1 ? FloatToTf32(kp1[c0]) : 0u;
    k_reg[kd][2] = kp0 ? FloatToTf32(kp0[c1]) : 0u;
    k_reg[kd][3] = kp1 ? FloatToTf32(kp1[c1]) : 0u;
  }

  const int load_row_base = tid >> 4;
  const int load_col_base = (tid & 15) * 4;
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    const int r = load_row_base + step * 8;
    const int64_t kv_idx = kv_block + r;
    if (kv_idx < Sk) {
      const float4 vf = *reinterpret_cast<const float4*>(v_base + kv_idx * kD + load_col_base);
      sVown[r][load_col_base + 0] = FloatToTf32(vf.x);
      sVown[r][load_col_base + 1] = FloatToTf32(vf.y);
      sVown[r][load_col_base + 2] = FloatToTf32(vf.z);
      sVown[r][load_col_base + 3] = FloatToTf32(vf.w);
    } else {
      sVown[r][load_col_base + 0] = 0u;
      sVown[r][load_col_base + 1] = 0u;
      sVown[r][load_col_base + 2] = 0u;
      sVown[r][load_col_base + 3] = 0u;
    }
  }

  float dk_acc[8][4];
  float dv_acc[8][4];
  #pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
    dk_acc[nd][0] = 0.0f; dk_acc[nd][1] = 0.0f; dk_acc[nd][2] = 0.0f; dk_acc[nd][3] = 0.0f;
    dv_acc[nd][0] = 0.0f; dv_acc[nd][1] = 0.0f; dv_acc[nd][2] = 0.0f; dv_acc[nd][3] = 0.0f;
  }

  const int v_r0 = warp * 16 + g;
  const int v_r1 = v_r0 + 8;

  for (int64_t i = 0; i < Sq; i += kBr) {
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r = load_row_base + step * 8;
      const int64_t q_idx = i + r;
      if (q_idx < Sq) {
        const float4 qf = *reinterpret_cast<const float4*>(q_base + q_idx * kD + load_col_base);
        const float4 dof = *reinterpret_cast<const float4*>(do_base + q_idx * kD + load_col_base);
        sQ[r][load_col_base + 0] = FloatToTf32(qf.x);
        sQ[r][load_col_base + 1] = FloatToTf32(qf.y);
        sQ[r][load_col_base + 2] = FloatToTf32(qf.z);
        sQ[r][load_col_base + 3] = FloatToTf32(qf.w);
        sDO[r][load_col_base + 0] = FloatToTf32(dof.x);
        sDO[r][load_col_base + 1] = FloatToTf32(dof.y);
        sDO[r][load_col_base + 2] = FloatToTf32(dof.z);
        sDO[r][load_col_base + 3] = FloatToTf32(dof.w);
      } else {
        sQ[r][load_col_base + 0] = 0u;
        sQ[r][load_col_base + 1] = 0u;
        sQ[r][load_col_base + 2] = 0u;
        sQ[r][load_col_base + 3] = 0u;
        sDO[r][load_col_base + 0] = 0u;
        sDO[r][load_col_base + 1] = 0u;
        sDO[r][load_col_base + 2] = 0u;
        sDO[r][load_col_base + 3] = 0u;
      }
    }
    if (tid < kBr) {
      const int64_t q_idx = i + tid;
      sLSE[tid] = (q_idx < Sq) ? lse_base[q_idx] : 0.0f;
      sDelta[tid] = (q_idx < Sq) ? delta_base[q_idx] : 0.0f;
    }
    __syncthreads();

    // MMA 1: S^T = K @ Q^T  and  MMA 2: dP^T = V @ dO^T
    float st_acc[4][4];
    float dpt_acc[4][4];
    #pragma unroll
    for (int nq = 0; nq < 4; ++nq) {
      st_acc[nq][0] = 0.0f; st_acc[nq][1] = 0.0f; st_acc[nq][2] = 0.0f; st_acc[nq][3] = 0.0f;
      dpt_acc[nq][0] = 0.0f; dpt_acc[nq][1] = 0.0f; dpt_acc[nq][2] = 0.0f; dpt_acc[nq][3] = 0.0f;
      const int qn = nq * 8 + g;
      #pragma unroll
      for (int kd = 0; kd < 8; ++kd) {
        const int c0 = kd * 8 + t;
        const int c1 = c0 + 4;
        MmaTf32M16N8K8(
            st_acc[nq][0], st_acc[nq][1], st_acc[nq][2], st_acc[nq][3],
            k_reg[kd][0], k_reg[kd][1], k_reg[kd][2], k_reg[kd][3],
            sQ[qn][c0], sQ[qn][c1]);
        MmaTf32M16N8K8(
            dpt_acc[nq][0], dpt_acc[nq][1], dpt_acc[nq][2], dpt_acc[nq][3],
            sVown[v_r0][c0], sVown[v_r1][c0], sVown[v_r0][c1], sVown[v_r1][c1],
            sDO[qn][c0], sDO[qn][c1]);
      }
    }

    // Store P^T into sP, compute dV += P^T @ dO
    float pt_vals[4][4];
    #pragma unroll
    for (int nq = 0; nq < 4; ++nq) {
      const int col0 = nq * 8 + 2 * t;
      const int64_t q0 = i + col0;
      const int64_t q1 = q0 + 1;
      const float l0 = sLSE[col0];
      const float l1 = sLSE[col0 + 1];
      const float p00 = (row0 < Sk && q0 < Sq) ? exp2f(st_acc[nq][0] * scale_log2 - l0) : 0.0f;
      const float p01 = (row0 < Sk && q1 < Sq) ? exp2f(st_acc[nq][1] * scale_log2 - l1) : 0.0f;
      const float p10 = (row1 < Sk && q0 < Sq) ? exp2f(st_acc[nq][2] * scale_log2 - l0) : 0.0f;
      const float p11 = (row1 < Sk && q1 < Sq) ? exp2f(st_acc[nq][3] * scale_log2 - l1) : 0.0f;
      pt_vals[nq][0] = p00;
      pt_vals[nq][1] = p01;
      pt_vals[nq][2] = p10;
      pt_vals[nq][3] = p11;
      sP[warp][g][col0] = FloatToTf32(p00);
      sP[warp][g][col0 + 1] = FloatToTf32(p01);
      sP[warp][g + 8][col0] = FloatToTf32(p10);
      sP[warp][g + 8][col0 + 1] = FloatToTf32(p11);
    }
    __syncwarp();

    // MMA 3: dV += P^T @ dO
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t a0 = sP[warp][g][kk * 8 + t];
      const uint32_t a1 = sP[warp][g + 8][kk * 8 + t];
      const uint32_t a2 = sP[warp][g][kk * 8 + t + 4];
      const uint32_t a3 = sP[warp][g + 8][kk * 8 + t + 4];
      #pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        const int vn = nd * 8 + g;
        MmaTf32M16N8K8(
            dv_acc[nd][0], dv_acc[nd][1], dv_acc[nd][2], dv_acc[nd][3],
            a0, a1, a2, a3, sDO[kk * 8 + t][vn], sDO[kk * 8 + t + 4][vn]);
      }
    }
    __syncwarp();

    // Overwrite sP with dS^T = P^T * (dP^T - Delta[q])
    #pragma unroll
    for (int nq = 0; nq < 4; ++nq) {
      const int col0 = nq * 8 + 2 * t;
      const float d0 = sDelta[col0];
      const float d1 = sDelta[col0 + 1];
      sP[warp][g][col0] = FloatToTf32(pt_vals[nq][0] * (dpt_acc[nq][0] - d0));
      sP[warp][g][col0 + 1] = FloatToTf32(pt_vals[nq][1] * (dpt_acc[nq][1] - d1));
      sP[warp][g + 8][col0] = FloatToTf32(pt_vals[nq][2] * (dpt_acc[nq][2] - d0));
      sP[warp][g + 8][col0 + 1] = FloatToTf32(pt_vals[nq][3] * (dpt_acc[nq][3] - d1));
    }
    __syncwarp();

    // MMA 4: dK += dS^T @ Q
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t a0 = sP[warp][g][kk * 8 + t];
      const uint32_t a1 = sP[warp][g + 8][kk * 8 + t];
      const uint32_t a2 = sP[warp][g][kk * 8 + t + 4];
      const uint32_t a3 = sP[warp][g + 8][kk * 8 + t + 4];
      #pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        const int qn = nd * 8 + g;
        MmaTf32M16N8K8(
            dk_acc[nd][0], dk_acc[nd][1], dk_acc[nd][2], dk_acc[nd][3],
            a0, a1, a2, a3, sQ[kk * 8 + t][qn], sQ[kk * 8 + t + 4][qn]);
      }
    }
    __syncthreads();
  }

  if (row0 < Sk) {
    float* dkp0 = dk_base + row0 * kD;
    float* dvp0 = dv_base + row0 * kD;
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      dkp0[nd * 8 + 2 * t] = dk_acc[nd][0] * scale;
      dkp0[nd * 8 + 2 * t + 1] = dk_acc[nd][1] * scale;
      dvp0[nd * 8 + 2 * t] = dv_acc[nd][0];
      dvp0[nd * 8 + 2 * t + 1] = dv_acc[nd][1];
    }
  }
  if (row1 < Sk) {
    float* dkp1 = dk_base + row1 * kD;
    float* dvp1 = dv_base + row1 * kD;
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      dkp1[nd * 8 + 2 * t] = dk_acc[nd][2] * scale;
      dkp1[nd * 8 + 2 * t + 1] = dk_acc[nd][3] * scale;
      dvp1[nd * 8 + 2 * t] = dv_acc[nd][2];
      dvp1[nd * 8 + 2 * t + 1] = dv_acc[nd][3];
    }
  }
#endif
}


// ============================================================================
// True IEEE FP32 (23-bit mantissa FFMA, exact expf/logf, ZERO TF32 truncation)
// O(N)-memory FlashAttention-2 forward & zero-atomic backward (D == 64).
// Required for ill-conditioned FP32 attention (e.g., ORCA-Delta mu128 Teacher
// FDM where Q@K^T/sqrt(64) reaches ~8.8e5 and 10-bit TF32 causes >10% bwd err).
// ============================================================================

__device__ __forceinline__ float SubWarp8ReduceMax(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

__device__ __forceinline__ float SubWarp8ReduceSum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

// True IEEE FP32 Forward (D == 64, non-causal, no mask).
// Grid: (ceil(Sq / 64), B * H), Block: 128 threads (16 row-groups x 8 col-lanes).
// Static SMEM: (64*68 + 32*68 + 32*68 + 64*36) * 4 = 44,032 B (< 48 KB).
__global__ void __launch_bounds__(128, 3) FlashAttnFp32FwdD64Kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ LSE,
    int64_t Sq, int64_t Sk,
    float scale) {
  constexpr int kBr = 64;
  constexpr int kBc = 32;
  constexpr int kD = 64;
  constexpr int kDStride = 68;
  constexpr int kPStride = 36;

  __shared__ float sQ[kBr][kDStride];
  __shared__ float sK[kBc][kDStride];
  __shared__ float sV[kBc][kDStride];
  __shared__ float sP[kBr][kPStride];

  const int tid = threadIdx.x;
  const int ty = tid >> 3;  // 0..15
  const int tx = tid & 7;   // 0..7 (8 contiguous lanes in same warp)

  const int64_t bh = blockIdx.y;
  const int64_t q_block = static_cast<int64_t>(blockIdx.x) * kBr;

  const float* q_base = Q + bh * Sq * kD;
  const float* k_base = K + bh * Sk * kD;
  const float* v_base = V + bh * Sk * kD;
  float* o_base = O + bh * Sq * kD;
  float* lse_base = LSE + bh * Sq;

  const int load_r = tid >> 4;        // 0..7
  const int load_c = (tid & 15) * 4;  // 0, 4, ..., 60

  // Load Q tile [64, 64] once
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    const int r = load_r + step * 8;
    const int64_t q_idx = q_block + r;
    if (q_idx < Sq) {
      const float4 qf = *reinterpret_cast<const float4*>(q_base + q_idx * kD + load_c);
      sQ[r][load_c + 0] = qf.x;
      sQ[r][load_c + 1] = qf.y;
      sQ[r][load_c + 2] = qf.z;
      sQ[r][load_c + 3] = qf.w;
    } else {
      sQ[r][load_c + 0] = 0.0f;
      sQ[r][load_c + 1] = 0.0f;
      sQ[r][load_c + 2] = 0.0f;
      sQ[r][load_c + 3] = 0.0f;
    }
  }

  float m_i[4];
  float l_i[4];
  float o_acc[4][8];
  #pragma unroll
  for (int ri = 0; ri < 4; ++ri) {
    m_i[ri] = -INFINITY;
    l_i[ri] = 0.0f;
    #pragma unroll
    for (int di = 0; di < 8; ++di) o_acc[ri][di] = 0.0f;
  }

  for (int64_t j = 0; j < Sk; j += kBc) {
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r = load_r + step * 8;
      const int64_t kv_idx = j + r;
      if (kv_idx < Sk) {
        const float4 kf = *reinterpret_cast<const float4*>(k_base + kv_idx * kD + load_c);
        const float4 vf = *reinterpret_cast<const float4*>(v_base + kv_idx * kD + load_c);
        sK[r][load_c + 0] = kf.x; sK[r][load_c + 1] = kf.y;
        sK[r][load_c + 2] = kf.z; sK[r][load_c + 3] = kf.w;
        sV[r][load_c + 0] = vf.x; sV[r][load_c + 1] = vf.y;
        sV[r][load_c + 2] = vf.z; sV[r][load_c + 3] = vf.w;
      } else {
        sK[r][load_c + 0] = 0.0f; sK[r][load_c + 1] = 0.0f;
        sK[r][load_c + 2] = 0.0f; sK[r][load_c + 3] = 0.0f;
        sV[r][load_c + 0] = 0.0f; sV[r][load_c + 1] = 0.0f;
        sV[r][load_c + 2] = 0.0f; sV[r][load_c + 3] = 0.0f;
      }
    }
    __syncthreads();

    // S = Q @ K^T (4x4 FP32 FFMA outer product per thread)
    float s_acc[4][4];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri)
      #pragma unroll
      for (int ci = 0; ci < 4; ++ci)
        s_acc[ri][ci] = 0.0f;

    #pragma unroll
    for (int kd = 0; kd < kD; ++kd) {
      float qv[4];
      float kv[4];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri) qv[ri] = sQ[ty + ri * 16][kd];
      #pragma unroll
      for (int ci = 0; ci < 4; ++ci) kv[ci] = sK[tx + ci * 8][kd];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri)
        #pragma unroll
        for (int ci = 0; ci < 4; ++ci)
          s_acc[ri][ci] = fmaf(qv[ri], kv[ci], s_acc[ri][ci]);
    }

    // Online softmax (exact IEEE FP32 natural log)
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r_loc = ty + ri * 16;
      float tile_max = -INFINITY;
      float s_scaled[4];
      #pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        const int c_loc = tx + ci * 8;
        const float sv = (j + c_loc < Sk) ? (s_acc[ri][ci] * scale) : -INFINITY;
        s_scaled[ci] = sv;
        tile_max = fmaxf(tile_max, sv);
      }
      tile_max = SubWarp8ReduceMax(tile_max);
      const float m_old = m_i[ri];
      const float m_new = fmaxf(m_old, tile_max);
      const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);

      float tile_sum = 0.0f;
      #pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        const int c_loc = tx + ci * 8;
        const float pv = (j + c_loc < Sk && m_new > -INFINITY) ? expf(s_scaled[ci] - m_new) : 0.0f;
        sP[r_loc][c_loc] = pv;
        tile_sum += pv;
      }
      tile_sum = SubWarp8ReduceSum(tile_sum);
      l_i[ri] = l_i[ri] * alpha + tile_sum;
      m_i[ri] = m_new;

      #pragma unroll
      for (int di = 0; di < 8; ++di) o_acc[ri][di] *= alpha;
    }
    __syncthreads();

    // O += P @ V (4x8 FP32 FFMA per thread)
    #pragma unroll
    for (int kc = 0; kc < kBc; ++kc) {
      float pv[4];
      float vv[8];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri) pv[ri] = sP[ty + ri * 16][kc];
      #pragma unroll
      for (int di = 0; di < 8; ++di) vv[di] = sV[kc][tx + di * 8];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri)
        #pragma unroll
        for (int di = 0; di < 8; ++di)
          o_acc[ri][di] = fmaf(pv[ri], vv[di], o_acc[ri][di]);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int ri = 0; ri < 4; ++ri) {
    const int64_t q_row = q_block + ty + ri * 16;
    if (q_row < Sq) {
      const float inv_l = (l_i[ri] > 0.0f) ? (1.0f / l_i[ri]) : 0.0f;
      float* op = o_base + q_row * kD;
      #pragma unroll
      for (int di = 0; di < 8; ++di) {
        op[tx + di * 8] = o_acc[ri][di] * inv_l;
      }
      if (tx == 0) {
        lse_base[q_row] = m_i[ri] + logf(l_i[ri]);
      }
    }
  }
}

// True IEEE FP32 Backward Pass 1: dQ (zero-atomic, dynamic SMEM = 61,440 B).
// Grid: (ceil(Sq / 64), B * H), Block: 128 threads.
__global__ void __launch_bounds__(128, 3) FlashAttnFp32BwdDqD64Kernel(
    const float* __restrict__ dO,
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    float* __restrict__ dQ,
    int64_t Sq, int64_t Sk,
    float scale) {
  constexpr int kBr = 64;
  constexpr int kBc = 32;
  constexpr int kD = 64;
  constexpr int kDStride = 68;
  constexpr int kPStride = 36;

  extern __shared__ float smem[];
  float (*sQ)[kDStride] = reinterpret_cast<float (*)[kDStride]>(smem);
  float (*sDO)[kDStride] = reinterpret_cast<float (*)[kDStride]>(smem + kBr * kDStride);
  float (*sK)[kDStride] = reinterpret_cast<float (*)[kDStride]>(smem + 2 * kBr * kDStride);
  float (*sV)[kDStride] = reinterpret_cast<float (*)[kDStride]>(smem + (2 * kBr + kBc) * kDStride);
  float (*sDS)[kPStride] = reinterpret_cast<float (*)[kPStride]>(smem + (2 * kBr + 2 * kBc) * kDStride);

  const int tid = threadIdx.x;
  const int ty = tid >> 3;
  const int tx = tid & 7;

  const int64_t bh = blockIdx.y;
  const int64_t q_block = static_cast<int64_t>(blockIdx.x) * kBr;

  const float* q_base = Q + bh * Sq * kD;
  const float* do_base = dO + bh * Sq * kD;
  const float* k_base = K + bh * Sk * kD;
  const float* v_base = V + bh * Sk * kD;
  const float* lse_base = LSE + bh * Sq;
  const float* delta_base = Delta + bh * Sq;
  float* dq_base = dQ + bh * Sq * kD;

  const int load_r = tid >> 4;
  const int load_c = (tid & 15) * 4;

  // Load Q and dO tiles [64, 64] once
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    const int r = load_r + step * 8;
    const int64_t q_idx = q_block + r;
    if (q_idx < Sq) {
      const float4 qf = *reinterpret_cast<const float4*>(q_base + q_idx * kD + load_c);
      const float4 dof = *reinterpret_cast<const float4*>(do_base + q_idx * kD + load_c);
      sQ[r][load_c + 0] = qf.x; sQ[r][load_c + 1] = qf.y;
      sQ[r][load_c + 2] = qf.z; sQ[r][load_c + 3] = qf.w;
      sDO[r][load_c + 0] = dof.x; sDO[r][load_c + 1] = dof.y;
      sDO[r][load_c + 2] = dof.z; sDO[r][load_c + 3] = dof.w;
    } else {
      sQ[r][load_c + 0] = 0.0f; sQ[r][load_c + 1] = 0.0f;
      sQ[r][load_c + 2] = 0.0f; sQ[r][load_c + 3] = 0.0f;
      sDO[r][load_c + 0] = 0.0f; sDO[r][load_c + 1] = 0.0f;
      sDO[r][load_c + 2] = 0.0f; sDO[r][load_c + 3] = 0.0f;
    }
  }

  float lse_r[4];
  float delta_r[4];
  float dq_acc[4][8];
  #pragma unroll
  for (int ri = 0; ri < 4; ++ri) {
    const int64_t q_row = q_block + ty + ri * 16;
    lse_r[ri] = (q_row < Sq) ? lse_base[q_row] : 0.0f;
    delta_r[ri] = (q_row < Sq) ? delta_base[q_row] : 0.0f;
    #pragma unroll
    for (int di = 0; di < 8; ++di) dq_acc[ri][di] = 0.0f;
  }

  for (int64_t j = 0; j < Sk; j += kBc) {
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r = load_r + step * 8;
      const int64_t kv_idx = j + r;
      if (kv_idx < Sk) {
        const float4 kf = *reinterpret_cast<const float4*>(k_base + kv_idx * kD + load_c);
        const float4 vf = *reinterpret_cast<const float4*>(v_base + kv_idx * kD + load_c);
        sK[r][load_c + 0] = kf.x; sK[r][load_c + 1] = kf.y;
        sK[r][load_c + 2] = kf.z; sK[r][load_c + 3] = kf.w;
        sV[r][load_c + 0] = vf.x; sV[r][load_c + 1] = vf.y;
        sV[r][load_c + 2] = vf.z; sV[r][load_c + 3] = vf.w;
      } else {
        sK[r][load_c + 0] = 0.0f; sK[r][load_c + 1] = 0.0f;
        sK[r][load_c + 2] = 0.0f; sK[r][load_c + 3] = 0.0f;
        sV[r][load_c + 0] = 0.0f; sV[r][load_c + 1] = 0.0f;
        sV[r][load_c + 2] = 0.0f; sV[r][load_c + 3] = 0.0f;
      }
    }
    __syncthreads();

    float s_acc[4][4];
    float dp_acc[4][4];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri)
      #pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        s_acc[ri][ci] = 0.0f;
        dp_acc[ri][ci] = 0.0f;
      }

    #pragma unroll
    for (int kd = 0; kd < kD; ++kd) {
      float qv[4], kv[4], dov[4], vv[4];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri) {
        qv[ri] = sQ[ty + ri * 16][kd];
        dov[ri] = sDO[ty + ri * 16][kd];
      }
      #pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        kv[ci] = sK[tx + ci * 8][kd];
        vv[ci] = sV[tx + ci * 8][kd];
      }
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri)
        #pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
          s_acc[ri][ci] = fmaf(qv[ri], kv[ci], s_acc[ri][ci]);
          dp_acc[ri][ci] = fmaf(dov[ri], vv[ci], dp_acc[ri][ci]);
        }
    }

    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r_loc = ty + ri * 16;
      const int64_t q_row = q_block + r_loc;
      #pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        const int c_loc = tx + ci * 8;
        const float pv = (q_row < Sq && j + c_loc < Sk)
                             ? expf(s_acc[ri][ci] * scale - lse_r[ri])
                             : 0.0f;
        sDS[r_loc][c_loc] = pv * (dp_acc[ri][ci] - delta_r[ri]);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int kc = 0; kc < kBc; ++kc) {
      float dsv[4];
      float kv[8];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri) dsv[ri] = sDS[ty + ri * 16][kc];
      #pragma unroll
      for (int di = 0; di < 8; ++di) kv[di] = sK[kc][tx + di * 8];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri)
        #pragma unroll
        for (int di = 0; di < 8; ++di)
          dq_acc[ri][di] = fmaf(dsv[ri], kv[di], dq_acc[ri][di]);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int ri = 0; ri < 4; ++ri) {
    const int64_t q_row = q_block + ty + ri * 16;
    if (q_row < Sq) {
      float* dqp = dq_base + q_row * kD;
      #pragma unroll
      for (int di = 0; di < 8; ++di) {
        dqp[tx + di * 8] = dq_acc[ri][di] * scale;
      }
    }
  }
}

// True IEEE FP32 Backward Pass 2: dK and dV (zero-atomic, dynamic SMEM = 61,696 B).
// Grid: (ceil(Sk / 64), B * H), Block: 128 threads.
__global__ void __launch_bounds__(128, 3) FlashAttnFp32BwdDkDvD64Kernel(
    const float* __restrict__ dO,
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int64_t Sq, int64_t Sk,
    float scale) {
  constexpr int kBc = 64;
  constexpr int kBr = 32;
  constexpr int kD = 64;
  constexpr int kDStride = 68;
  constexpr int kPStride = 36;

  extern __shared__ float smem[];
  float (*sK)[kDStride] = reinterpret_cast<float (*)[kDStride]>(smem);
  float (*sV)[kDStride] = reinterpret_cast<float (*)[kDStride]>(smem + kBc * kDStride);
  float (*sQ)[kDStride] = reinterpret_cast<float (*)[kDStride]>(smem + 2 * kBc * kDStride);
  float (*sDO)[kDStride] = reinterpret_cast<float (*)[kDStride]>(smem + (2 * kBc + kBr) * kDStride);
  float (*sP)[kPStride] = reinterpret_cast<float (*)[kPStride]>(smem + (2 * kBc + 2 * kBr) * kDStride);
  float* sLSE = smem + (2 * kBc + 2 * kBr) * kDStride + kBc * kPStride;
  float* sDelta = sLSE + kBr;

  const int tid = threadIdx.x;
  const int ty = tid >> 3;
  const int tx = tid & 7;

  const int64_t bh = blockIdx.y;
  const int64_t kv_block = static_cast<int64_t>(blockIdx.x) * kBc;

  const float* q_base = Q + bh * Sq * kD;
  const float* do_base = dO + bh * Sq * kD;
  const float* k_base = K + bh * Sk * kD;
  const float* v_base = V + bh * Sk * kD;
  const float* lse_base = LSE + bh * Sq;
  const float* delta_base = Delta + bh * Sq;
  float* dk_base = dK + bh * Sk * kD;
  float* dv_base = dV + bh * Sk * kD;

  const int load_r = tid >> 4;
  const int load_c = (tid & 15) * 4;

  // Load K and V tiles [64, 64] once
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    const int r = load_r + step * 8;
    const int64_t kv_idx = kv_block + r;
    if (kv_idx < Sk) {
      const float4 kf = *reinterpret_cast<const float4*>(k_base + kv_idx * kD + load_c);
      const float4 vf = *reinterpret_cast<const float4*>(v_base + kv_idx * kD + load_c);
      sK[r][load_c + 0] = kf.x; sK[r][load_c + 1] = kf.y;
      sK[r][load_c + 2] = kf.z; sK[r][load_c + 3] = kf.w;
      sV[r][load_c + 0] = vf.x; sV[r][load_c + 1] = vf.y;
      sV[r][load_c + 2] = vf.z; sV[r][load_c + 3] = vf.w;
    } else {
      sK[r][load_c + 0] = 0.0f; sK[r][load_c + 1] = 0.0f;
      sK[r][load_c + 2] = 0.0f; sK[r][load_c + 3] = 0.0f;
      sV[r][load_c + 0] = 0.0f; sV[r][load_c + 1] = 0.0f;
      sV[r][load_c + 2] = 0.0f; sV[r][load_c + 3] = 0.0f;
    }
  }

  float dk_acc[4][8];
  float dv_acc[4][8];
  #pragma unroll
  for (int ri = 0; ri < 4; ++ri)
    #pragma unroll
    for (int di = 0; di < 8; ++di) {
      dk_acc[ri][di] = 0.0f;
      dv_acc[ri][di] = 0.0f;
    }

  for (int64_t i = 0; i < Sq; i += kBr) {
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r = load_r + step * 8;
      const int64_t q_idx = i + r;
      if (q_idx < Sq) {
        const float4 qf = *reinterpret_cast<const float4*>(q_base + q_idx * kD + load_c);
        const float4 dof = *reinterpret_cast<const float4*>(do_base + q_idx * kD + load_c);
        sQ[r][load_c + 0] = qf.x; sQ[r][load_c + 1] = qf.y;
        sQ[r][load_c + 2] = qf.z; sQ[r][load_c + 3] = qf.w;
        sDO[r][load_c + 0] = dof.x; sDO[r][load_c + 1] = dof.y;
        sDO[r][load_c + 2] = dof.z; sDO[r][load_c + 3] = dof.w;
      } else {
        sQ[r][load_c + 0] = 0.0f; sQ[r][load_c + 1] = 0.0f;
        sQ[r][load_c + 2] = 0.0f; sQ[r][load_c + 3] = 0.0f;
        sDO[r][load_c + 0] = 0.0f; sDO[r][load_c + 1] = 0.0f;
        sDO[r][load_c + 2] = 0.0f; sDO[r][load_c + 3] = 0.0f;
      }
    }
    if (tid < kBr) {
      const int64_t q_idx = i + tid;
      sLSE[tid] = (q_idx < Sq) ? lse_base[q_idx] : 0.0f;
      sDelta[tid] = (q_idx < Sq) ? delta_base[q_idx] : 0.0f;
    }
    __syncthreads();

    float st_acc[4][4];
    float dpt_acc[4][4];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri)
      #pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        st_acc[ri][ci] = 0.0f;
        dpt_acc[ri][ci] = 0.0f;
      }

    #pragma unroll
    for (int kd = 0; kd < kD; ++kd) {
      float kv[4], vv[4], qv[4], dov[4];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri) {
        kv[ri] = sK[ty + ri * 16][kd];
        vv[ri] = sV[ty + ri * 16][kd];
      }
      #pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        qv[ci] = sQ[tx + ci * 8][kd];
        dov[ci] = sDO[tx + ci * 8][kd];
      }
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri)
        #pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
          st_acc[ri][ci] = fmaf(kv[ri], qv[ci], st_acc[ri][ci]);
          dpt_acc[ri][ci] = fmaf(vv[ri], dov[ci], dpt_acc[ri][ci]);
        }
    }

    // Store P^T into sP, compute dV += P^T @ dO
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r_loc = ty + ri * 16;
      const int64_t kv_row = kv_block + r_loc;
      #pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        const int c_loc = tx + ci * 8;
        const float pv = (kv_row < Sk && i + c_loc < Sq)
                             ? expf(st_acc[ri][ci] * scale - sLSE[c_loc])
                             : 0.0f;
        st_acc[ri][ci] = pv;
        sP[r_loc][c_loc] = pv;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int kq = 0; kq < kBr; ++kq) {
      float pv[4], dov[8];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri) pv[ri] = sP[ty + ri * 16][kq];
      #pragma unroll
      for (int di = 0; di < 8; ++di) dov[di] = sDO[kq][tx + di * 8];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri)
        #pragma unroll
        for (int di = 0; di < 8; ++di)
          dv_acc[ri][di] = fmaf(pv[ri], dov[di], dv_acc[ri][di]);
    }
    __syncthreads();

    // Overwrite sP with dS^T = P^T * (dP^T - Delta[q]), compute dK += dS^T @ Q
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r_loc = ty + ri * 16;
      #pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        const int c_loc = tx + ci * 8;
        sP[r_loc][c_loc] = st_acc[ri][ci] * (dpt_acc[ri][ci] - sDelta[c_loc]);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int kq = 0; kq < kBr; ++kq) {
      float dsv[4], qv[8];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri) dsv[ri] = sP[ty + ri * 16][kq];
      #pragma unroll
      for (int di = 0; di < 8; ++di) qv[di] = sQ[kq][tx + di * 8];
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri)
        #pragma unroll
        for (int di = 0; di < 8; ++di)
          dk_acc[ri][di] = fmaf(dsv[ri], qv[di], dk_acc[ri][di]);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int ri = 0; ri < 4; ++ri) {
    const int64_t kv_row = kv_block + ty + ri * 16;
    if (kv_row < Sk) {
      float* dkp = dk_base + kv_row * kD;
      float* dvp = dv_base + kv_row * kD;
      #pragma unroll
      for (int di = 0; di < 8; ++di) {
        dkp[tx + di * 8] = dk_acc[ri][di] * scale;
        dvp[tx + di * 8] = dv_acc[ri][di];
      }
    }
  }
}

bool UseFdmTf32FastPath() {
  const char* env = std::getenv("FLAGOS_FDM_ALLOW_TF32");
  return env != nullptr && (env[0] == '1' || env[0] == 't' || env[0] == 'T');
}

void CheckFdmTensor(const at::Tensor& tensor, const at::Tensor& query, at::IntArrayRef shape) {
  TORCH_CHECK(tensor.device() == query.device() && tensor.scalar_type() == at::kFloat &&
                  tensor.layout() == at::kStrided,
              "D64 attention requires dense FP32 inputs on one device");
  TORCH_CHECK(tensor.sizes() == shape, "D64 attention expected ", shape, ", got ", tensor.sizes());
  TORCH_CHECK(!tensor.is_contiguous() || reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % alignof(float4) == 0,
              "D64 attention requires 16-byte aligned contiguous inputs");
}

template <bool UseBf16x6>
void CheckFdmInputs(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, double scale,
                    const char* op) {
  TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1, op, ": expected FlagOS tensors");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, op, ": expected 4D [B, H, S, 64]");
  TORCH_CHECK(q.scalar_type() == at::kFloat && k.scalar_type() == at::kFloat &&
                  v.scalar_type() == at::kFloat, op, ": expected float32 (FP32)");
  TORCH_CHECK(q.size(3) == bf16x6::kHead && k.size(3) == bf16x6::kHead &&
                  v.size(3) == bf16x6::kHead, op, ": D must be 64");
  TORCH_CHECK((!UseBf16x6 && q.numel() == 0) || (q.numel() > 0 && k.size(2) > 0 &&
                  q.size(0) * q.size(1) <= 65535),
              op, ": requires positive lengths and at most 65535 batch-head pairs");
  TORCH_CHECK(std::isfinite(static_cast<float>(scale)), op, ": expected a finite FP32 scale");
  if constexpr (UseBf16x6) {
    constexpr auto limit = std::numeric_limits<int>::max() - bf16x6::kRows + 1;
    TORCH_CHECK(q.size(2) <= limit && k.size(2) <= limit, op, ": sequence exceeds tile indexing limits");
  }
  CheckFdmTensor(q, q, q.sizes());
  CheckFdmTensor(k, q, {q.size(0), q.size(1), k.size(2), bf16x6::kHead});
  CheckFdmTensor(v, q, k.sizes());
}

template <bool UseBf16x6>
std::tuple<at::Tensor, at::Tensor> FlashAttentionFwd(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    double scale, bool save_stats = false) {
  CheckFdmInputs<UseBf16x6>(query, key, value, scale, UseBf16x6 ? "FlashAttnBf16x6D64Fwd" : "FlashAttnTf32D64Fwd");
  const int64_t B = query.size(0);
  const int64_t H = query.size(1);
  const int64_t Sq = query.size(2);
  const int64_t Sk = key.size(2);
  const c10::OptionalDeviceGuard guard(query.device());
  const int device = query.device().index();
  bool use_sm90 = false;
  if constexpr (UseBf16x6) {
    use_sm90 = bf16x6::UseSm90(query, Sk);
    TORCH_CHECK((use_sm90 && bf16x6::IsAlignedSelfAttention(Sq, Sk)) || !save_stats,
                "Paired row statistics require SM90a and complete self-attention tiles");
  }
  auto q = query.contiguous();
  auto k = key.contiguous();
  auto v = value.contiguous();
  auto out = at::empty({B, H, Sq, 64}, q.options());
  auto lse = save_stats ? at::empty({2, B, H, Sq}, q.options()) : at::empty({B, H, Sq}, q.options());
  if (out.numel() == 0) return {out, lse};
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device));
  const dim3 grid(static_cast<unsigned int>((Sq + 63) / 64), static_cast<unsigned int>(B * H));
  if constexpr (UseBf16x6) {
#ifdef FLAGOS_HAVE_BF16X6_SM90
    if (use_sm90) {
      bf16x6::ForwardSm90(q, k, v, out, lse, scale, stream);
      return {out, lse};
    }
#endif
#ifdef FLAGOS_HAVE_BF16X6_HMMA_SM90
    if (bf16x6::IsSm90Device(device)) {
      bf16x6::LaunchHopperForward(grid, stream, q.const_data_ptr<float>(), k.const_data_ptr<float>(),
                                  v.const_data_ptr<float>(), out.mutable_data_ptr<float>(),
                                  lse.mutable_data_ptr<float>(), Sq, Sk, scale);
    } else
#endif
    {
      bf16x6::Attention<bf16x6::Pass::Forward><<<grid, bf16x6::CooperativePipeline::kBlockThreads, 0, stream>>>(
          q.const_data_ptr<float>(), k.const_data_ptr<float>(), v.const_data_ptr<float>(), nullptr,
          out.mutable_data_ptr<float>(), nullptr, lse.mutable_data_ptr<float>(), nullptr, Sq, Sk, scale);
    }
  } else if (UseFdmTf32FastPath()) {
    FlashAttnTf32FwdD64Kernel<false, false><<<grid, 128, 0, stream>>>(
        q.const_data_ptr<float>(), k.const_data_ptr<float>(), v.const_data_ptr<float>(),
        nullptr, out.mutable_data_ptr<float>(), lse.mutable_data_ptr<float>(),
        H, Sq, Sk,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        0, 0, 0, 0, static_cast<float>(scale));
  } else {
    FlashAttnFp32FwdD64Kernel<<<grid, 128, 0, stream>>>(
        q.const_data_ptr<float>(), k.const_data_ptr<float>(), v.const_data_ptr<float>(),
        out.mutable_data_ptr<float>(), lse.mutable_data_ptr<float>(),
        Sq, Sk, static_cast<float>(scale));
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess,
              UseBf16x6 ? "FlashAttnBf16x6D64Fwd failed: " : "FlashAttnTf32D64Fwd failed: ",
              cudaGetErrorString(err));
  return {out, lse};
}

template <bool UseBf16x6>
std::tuple<at::Tensor, at::Tensor, at::Tensor> FlashAttentionBwd(
    const at::Tensor& grad_output,
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& output,
    const at::Tensor& lse,
    double scale, std::optional<bool> deterministic = std::nullopt,
    std::optional<int64_t> head_batch = std::nullopt) {
  CheckFdmInputs<UseBf16x6>(query, key, value, scale, UseBf16x6 ? "FlashAttnBf16x6D64Bwd" : "FlashAttnTf32D64Bwd");
  CheckFdmTensor(grad_output, query, query.sizes());
  CheckFdmTensor(output, query, query.sizes());
  if (UseBf16x6 && lse.dim() == 4)
    CheckFdmTensor(lse, query, {2, query.size(0), query.size(1), query.size(2)});
  else
    CheckFdmTensor(lse, query, query.sizes().slice(0, 3));
  bf16x6::BackwardPlan plan{};
  const int64_t B = query.size(0);
  const int64_t H = query.size(1);
  const int64_t Sq = query.size(2);
  const int64_t Sk = key.size(2);
  const c10::OptionalDeviceGuard guard(query.device());
  const int device = query.device().index();
  bool use_sm90 = false;
  if constexpr (UseBf16x6) {
    use_sm90 = bf16x6::UseSm90(query, Sk);
    TORCH_CHECK((use_sm90 && bf16x6::IsAlignedSelfAttention(Sq, Sk)) ||
                    (lse.dim() == 3 && !deterministic.has_value() && !head_batch.has_value()),
                "Paired statistics and fused backward require SM90a and complete self-attention tiles");
    if (use_sm90) plan = bf16x6::PlanBackward(query, deterministic, head_batch);
  }
  if (query.numel() == 0)
    return {at::empty_like(query), at::zeros_like(key), at::zeros_like(value)};
  auto dO = grad_output.contiguous();
  auto q = query.contiguous();
  auto k = key.contiguous();
  auto v = value.contiguous();
  auto o = output.contiguous();
  auto lse_c = lse.contiguous();
  auto dq = at::empty_like(q);
  auto dk = at::empty_like(k);
  auto dv = at::empty_like(v);

  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device));

  auto delta = at::empty({B, H, Sq}, q.options());
  if constexpr (UseBf16x6) {
#ifdef FLAGOS_HAVE_BF16X6_SM90
    if (use_sm90) {
      bf16x6::BackwardSm90(q, k, v, o, lse_c, dO, dq, dk, dv, delta, scale, plan, stream);
      return {dq, dk, dv};
    }
#endif
  }
  const int64_t total_rows = B * H * Sq;
  FlashAttnTf32BwdPreprocessKernel<<<static_cast<unsigned int>((total_rows + 3) / 4), 128, 0, stream>>>(
      dO.const_data_ptr<float>(), o.const_data_ptr<float>(),
      delta.mutable_data_ptr<float>(), total_rows);

  const dim3 grid_q(static_cast<unsigned int>((Sq + 63) / 64), static_cast<unsigned int>(B * H));
  const dim3 grid_kv(static_cast<unsigned int>((Sk + 63) / 64), static_cast<unsigned int>(B * H));

  if constexpr (UseBf16x6) {
    bf16x6::Attention<bf16x6::Pass::QueryGradient><<<grid_q, bf16x6::kGroupThreads, 0, stream>>>(
        q.const_data_ptr<float>(), k.const_data_ptr<float>(), v.const_data_ptr<float>(),
        dO.const_data_ptr<float>(), dq.mutable_data_ptr<float>(), nullptr,
        lse_c.const_data_ptr<float>(), delta.const_data_ptr<float>(), Sq, Sk, scale);
    bf16x6::Attention<bf16x6::Pass::KeyValueGradient><<<grid_kv, bf16x6::kGroupThreads, 0, stream>>>(
        q.const_data_ptr<float>(), k.const_data_ptr<float>(), v.const_data_ptr<float>(),
        dO.const_data_ptr<float>(), dk.mutable_data_ptr<float>(), dv.mutable_data_ptr<float>(),
        lse_c.const_data_ptr<float>(), delta.const_data_ptr<float>(), Sq, Sk, scale);
  } else if (UseFdmTf32FastPath()) {
    FlashAttnTf32BwdDqD64Kernel<<<grid_q, 128, 0, stream>>>(
        dO.const_data_ptr<float>(), q.const_data_ptr<float>(),
        k.const_data_ptr<float>(), v.const_data_ptr<float>(),
        lse_c.const_data_ptr<float>(), delta.const_data_ptr<float>(),
        dq.mutable_data_ptr<float>(), Sq, Sk, static_cast<float>(scale));

    FlashAttnTf32BwdDkDvD64Kernel<<<grid_kv, 128, 0, stream>>>(
        dO.const_data_ptr<float>(), q.const_data_ptr<float>(),
        k.const_data_ptr<float>(), v.const_data_ptr<float>(),
        lse_c.const_data_ptr<float>(), delta.const_data_ptr<float>(),
        dk.mutable_data_ptr<float>(), dv.mutable_data_ptr<float>(),
        Sq, Sk, static_cast<float>(scale));
  } else {
    constexpr size_t kDqSmemBytes = (2 * 64 * 68 + 2 * 32 * 68 + 64 * 36) * sizeof(float);
    constexpr size_t kDkDvSmemBytes = (2 * 64 * 68 + 2 * 32 * 68 + 64 * 36 + 64) * sizeof(float);
    auto status = ConfigureSharedMemory<FlashAttnFp32BwdDqD64Kernel, kDqSmemBytes>(device);
    TORCH_CHECK(status == cudaSuccess, "FP32 dQ shared memory: ", cudaGetErrorString(status));
    status = ConfigureSharedMemory<FlashAttnFp32BwdDkDvD64Kernel, kDkDvSmemBytes>(device);
    TORCH_CHECK(status == cudaSuccess, "FP32 dK/dV shared memory: ", cudaGetErrorString(status));
    FlashAttnFp32BwdDqD64Kernel<<<grid_q, 128, kDqSmemBytes, stream>>>(
        dO.const_data_ptr<float>(), q.const_data_ptr<float>(),
        k.const_data_ptr<float>(), v.const_data_ptr<float>(),
        lse_c.const_data_ptr<float>(), delta.const_data_ptr<float>(),
        dq.mutable_data_ptr<float>(), Sq, Sk, static_cast<float>(scale));

    FlashAttnFp32BwdDkDvD64Kernel<<<grid_kv, 128, kDkDvSmemBytes, stream>>>(
        dO.const_data_ptr<float>(), q.const_data_ptr<float>(),
        k.const_data_ptr<float>(), v.const_data_ptr<float>(),
        lse_c.const_data_ptr<float>(), delta.const_data_ptr<float>(),
        dk.mutable_data_ptr<float>(), dv.mutable_data_ptr<float>(),
        Sq, Sk, static_cast<float>(scale));
  }

  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess,
              UseBf16x6 ? "FlashAttnBf16x6D64Bwd failed: " : "FlashAttnTf32D64Bwd failed: ",
              cudaGetErrorString(err));
  return {dq, dk, dv};
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> FlashAttnTf32D64Fwd(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    double scale) {
  return FlashAttentionFwd<false>(query, key, value, scale);
}

std::tuple<at::Tensor, at::Tensor> FlashAttnBf16x6D64Fwd(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    double scale, bool save_stats) {
  return FlashAttentionFwd<true>(query, key, value, scale, save_stats);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> FlashAttnTf32D64Bwd(
    const at::Tensor& grad_output,
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& output,
    const at::Tensor& lse,
    double scale) {
  return FlashAttentionBwd<false>(grad_output, query, key, value, output, lse, scale);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> FlashAttnBf16x6D64Bwd(
    const at::Tensor& grad_output,
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& output,
    const at::Tensor& lse,
    double scale, std::optional<bool> deterministic, std::optional<int64_t> head_batch) {
  return FlashAttentionBwd<true>(grad_output, query, key, value, output, lse, scale, deterministic, head_batch);
}

}  // namespace flagos::nvidia
