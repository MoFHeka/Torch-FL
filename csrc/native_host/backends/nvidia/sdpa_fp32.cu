// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_fp32.h"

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
  if (B * Hq * Sq * Sk > (128LL << 20)) return {};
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

  auto q_3d = query.reshape({B * Hq, Sq, D});
  auto k_3d_t = key.reshape({B * Hq, Sk, D}).transpose(1, 2);
  auto v_3d = value.reshape({B * Hq, Sk, D});
  auto scores = at::bmm(q_3d, k_3d_t);
  if (!scores.is_contiguous()) scores = scores.contiguous();

  const c10::OptionalDeviceGuard guard(device);
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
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
