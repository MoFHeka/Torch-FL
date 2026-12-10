// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_fp32.h"

#include <ATen/Context.h>
#include <ATen/ops/bmm.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_runtime.h>
#include <flagos.h>

#include <algorithm>
#include <cmath>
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
          qp, kp, vp, mp, op, Hq, Sq, Sk,
          q_in.stride(0), q_in.stride(1), q_in.stride(2),
          k_in.stride(0), k_in.stride(1), k_in.stride(2),
          v_in.stride(0), v_in.stride(1), v_in.stride(2),
          ms0, ms1, ms2, ms3, factor);
    } else if (is_causal) {
      FlashAttnTf32FwdD64Kernel<false, true><<<grid, kBlock, 0, stream>>>(
          qp, kp, vp, nullptr, op, Hq, Sq, Sk,
          q_in.stride(0), q_in.stride(1), q_in.stride(2),
          k_in.stride(0), k_in.stride(1), k_in.stride(2),
          v_in.stride(0), v_in.stride(1), v_in.stride(2),
          0, 0, 0, 0, factor);
    } else {
      FlashAttnTf32FwdD64Kernel<false, false><<<grid, kBlock, 0, stream>>>(
          qp, kp, vp, nullptr, op, Hq, Sq, Sk,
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

}  // namespace flagos::nvidia
