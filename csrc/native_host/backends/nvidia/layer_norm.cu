// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "layer_norm.h"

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
#include <vector>

namespace flagos::nvidia {
namespace {

template <typename T>
__device__ __forceinline__ float LoadF(const T* p) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(*p);
  else if constexpr (std::is_same_v<T, __half>) return __half2float(*p);
  else return static_cast<float>(*p);
}

template <typename T>
__device__ __forceinline__ void StoreF(T* p, float v) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) *p = __float2bfloat16(v);
  else if constexpr (std::is_same_v<T, __half>) *p = __float2half(v);
  else *p = static_cast<T>(v);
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

template <typename T, int kThreads>
__global__ void LayerNormFwdKernel(
    const T* __restrict__ X,
    const T* __restrict__ W,
    const T* __restrict__ B,
    T* __restrict__ Y,
    float* __restrict__ Mean,
    float* __restrict__ Rstd,
    int64_t M, int64_t N, float eps) {
  __shared__ float smem[32];
  __shared__ float s_mean;
  __shared__ float s_rstd;

  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const T* x_row = X + row * N;
    T* y_row = Y + row * N;

    // Pass 1: mean
    float sum = 0.0f;
    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      sum += LoadF(x_row + j);
    }
    sum = BlockReduceSum<kThreads>(sum, smem);
    if (threadIdx.x == 0) {
      s_mean = sum / static_cast<float>(N);
      Mean[row] = s_mean;
    }
    __syncthreads();
    const float mu = s_mean;

    // Pass 2: variance (centered two-pass for high numerical precision matching PyTorch)
    float var_sum = 0.0f;
    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      float d = LoadF(x_row + j) - mu;
      var_sum = fmaf(d, d, var_sum);
    }
    var_sum = BlockReduceSum<kThreads>(var_sum, smem);
    if (threadIdx.x == 0) {
      s_rstd = rsqrtf(var_sum / static_cast<float>(N) + eps);
      Rstd[row] = s_rstd;
    }
    __syncthreads();
    const float rstd = s_rstd;

    // Pass 3: normalize + affine
    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      float val = (LoadF(x_row + j) - mu) * rstd;
      if (W != nullptr) val *= LoadF(W + j);
      if (B != nullptr) val += LoadF(B + j);
      StoreF(y_row + j, val);
    }
  }
}

template <typename T, int kThreads>
__global__ void LayerNormBwdInputKernel(
    const T* __restrict__ dY,
    const T* __restrict__ X,
    const T* __restrict__ W,
    const float* __restrict__ Mean,
    const float* __restrict__ Rstd,
    T* __restrict__ dX,
    int64_t M, int64_t N) {
  __shared__ float smem1[32];
  __shared__ float smem2[32];
  __shared__ float s_c1;
  __shared__ float s_c2;

  const float inv_n = 1.0f / static_cast<float>(N);
  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const T* dy_row = dY + row * N;
    const T* x_row = X + row * N;
    T* dx_row = dX + row * N;
    const float mu = Mean[row];
    const float rstd = Rstd[row];

    float sum_g = 0.0f;
    float sum_gx = 0.0f;
    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      float g = LoadF(dy_row + j);
      if (W != nullptr) g *= LoadF(W + j);
      float xhat = (LoadF(x_row + j) - mu) * rstd;
      sum_g += g;
      sum_gx = fmaf(g, xhat, sum_gx);
    }
    sum_g = BlockReduceSum<kThreads>(sum_g, smem1);
    sum_gx = BlockReduceSum<kThreads>(sum_gx, smem2);
    if (threadIdx.x == 0) {
      s_c1 = sum_gx * inv_n;
      s_c2 = sum_g * inv_n;
    }
    __syncthreads();
    const float c1 = s_c1;
    const float c2 = s_c2;

    for (int64_t j = threadIdx.x; j < N; j += kThreads) {
      float g = LoadF(dy_row + j);
      if (W != nullptr) g *= LoadF(W + j);
      float xhat = (LoadF(x_row + j) - mu) * rstd;
      float dx = (g - c2 - xhat * c1) * rstd;
      StoreF(dx_row + j, dx);
    }
  }
}

// 2D grid reduction for dW and dB: blockIdx.x = col tile (32 cols), blockIdx.y = row chunk
template <typename T>
__global__ void LayerNormBwdParamKernel(
    const T* __restrict__ dY,
    const T* __restrict__ X,
    const float* __restrict__ Mean,
    const float* __restrict__ Rstd,
    float* __restrict__ dW_acc,
    float* __restrict__ dB_acc,
    int64_t M, int64_t N) {
  constexpr int kTileX = 32;
  constexpr int kTileY = 8;
  __shared__ float s_dw[kTileY][kTileX];
  __shared__ float s_db[kTileY][kTileX];

  const int64_t col = int64_t(blockIdx.x) * kTileX + threadIdx.x;
  float dw = 0.0f;
  float db = 0.0f;
  if (col < N) {
    const int64_t row_start = int64_t(blockIdx.y) * kTileY + threadIdx.y;
    const int64_t row_step = int64_t(gridDim.y) * kTileY;
    for (int64_t r = row_start; r < M; r += row_step) {
      const float dy = LoadF(dY + r * N + col);
      const float xhat = (LoadF(X + r * N + col) - Mean[r]) * Rstd[r];
      dw = fmaf(dy, xhat, dw);
      db += dy;
    }
  }
  s_dw[threadIdx.y][threadIdx.x] = dw;
  s_db[threadIdx.y][threadIdx.x] = db;
  __syncthreads();

  if (threadIdx.y == 0 && col < N) {
    float tot_dw = 0.0f;
    float tot_db = 0.0f;
    #pragma unroll
    for (int y = 0; y < kTileY; ++y) {
      tot_dw += s_dw[y][threadIdx.x];
      tot_db += s_db[y][threadIdx.x];
    }
    if (dW_acc != nullptr) atomicAdd(dW_acc + col, tot_dw);
    if (dB_acc != nullptr) atomicAdd(dB_acc + col, tot_db);
  }
}

template <typename T>
__global__ void CastFloatToKernel(const float* __restrict__ src, T* __restrict__ dst, int64_t n) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) StoreF(dst + idx, src[idx]);
}

bool CheckNormalizedShape(
    const at::Tensor& input, at::IntArrayRef normalized_shape,
    int64_t& M, int64_t& N, std::vector<int64_t>& stat_shape) {
  const int64_t ndim = input.dim();
  const int64_t norm_ndim = static_cast<int64_t>(normalized_shape.size());
  if (norm_ndim <= 0 || norm_ndim > ndim) return false;
  N = 1;
  for (int64_t i = 0; i < norm_ndim; ++i) {
    if (input.size(ndim - norm_ndim + i) != normalized_shape[i]) return false;
    N *= normalized_shape[i];
  }
  M = 1;
  stat_shape.clear();
  stat_shape.reserve(ndim);
  for (int64_t i = 0; i < ndim - norm_ndim; ++i) {
    M *= input.size(i);
    stat_shape.push_back(input.size(i));
  }
  for (int64_t i = 0; i < norm_ndim; ++i) stat_shape.push_back(1);
  return M > 0 && N > 0;
}

template <typename T>
void LaunchFwd(const T* x, const T* w, const T* b, T* y, float* mean, float* rstd,
               int64_t M, int64_t N, float eps, cudaStream_t stream) {
  const int blocks = static_cast<int>(std::min<int64_t>(M, 65535));
  if (N <= 256) {
    LayerNormFwdKernel<T, 128><<<blocks, 128, 0, stream>>>(x, w, b, y, mean, rstd, M, N, eps);
  } else if (N <= 1024) {
    LayerNormFwdKernel<T, 256><<<blocks, 256, 0, stream>>>(x, w, b, y, mean, rstd, M, N, eps);
  } else {
    LayerNormFwdKernel<T, 512><<<blocks, 512, 0, stream>>>(x, w, b, y, mean, rstd, M, N, eps);
  }
}

template <typename T>
void LaunchBwdInput(const T* dy, const T* x, const T* w, const float* mean, const float* rstd,
                    T* dx, int64_t M, int64_t N, cudaStream_t stream) {
  const int blocks = static_cast<int>(std::min<int64_t>(M, 65535));
  if (N <= 256) {
    LayerNormBwdInputKernel<T, 128><<<blocks, 128, 0, stream>>>(dy, x, w, mean, rstd, dx, M, N);
  } else if (N <= 1024) {
    LayerNormBwdInputKernel<T, 256><<<blocks, 256, 0, stream>>>(dy, x, w, mean, rstd, dx, M, N);
  } else {
    LayerNormBwdInputKernel<T, 512><<<blocks, 512, 0, stream>>>(dy, x, w, mean, rstd, dx, M, N);
  }
}

}  // namespace

bool TryLayerNormForward(
    const at::Tensor& input,
    at::IntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    double eps,
    std::tuple<at::Tensor, at::Tensor, at::Tensor>& out) {
  if (!input.defined() || !input.device().is_privateuseone() ||
      input.layout() != at::kStrided || input.is_neg() || input.has_names()) return false;
  const auto dt = input.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) return false;
  int64_t M = 0, N = 0;
  std::vector<int64_t> stat_shape;
  if (!CheckNormalizedShape(input, normalized_shape, M, N, stat_shape)) return false;

  const bool has_w = weight && weight->defined();
  const bool has_b = bias && bias->defined();
  if (has_w && (weight->device() != input.device() || weight->scalar_type() != dt || weight->numel() != N)) return false;
  if (has_b && (bias->device() != input.device() || bias->scalar_type() != dt || bias->numel() != N)) return false;

  auto x_c = input.is_contiguous() ? input : input.contiguous();
  at::Tensor w_c = has_w ? (weight->is_contiguous() ? *weight : weight->contiguous()) : at::Tensor();
  at::Tensor b_c = has_b ? (bias->is_contiguous() ? *bias : bias->contiguous()) : at::Tensor();

  auto y = at::empty(x_c.sizes(), x_c.options());
  auto mean = at::empty(stat_shape, x_c.options().dtype(at::kFloat));
  auto rstd = at::empty(stat_shape, x_c.options().dtype(at::kFloat));

  const c10::OptionalDeviceGuard guard(input.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const float feps = static_cast<float>(eps);

  if (dt == at::kFloat) {
    LaunchFwd<float>(
        static_cast<const float*>(x_c.const_data_ptr()),
        has_w ? static_cast<const float*>(w_c.const_data_ptr()) : nullptr,
        has_b ? static_cast<const float*>(b_c.const_data_ptr()) : nullptr,
        static_cast<float*>(y.mutable_data_ptr()),
        static_cast<float*>(mean.mutable_data_ptr()),
        static_cast<float*>(rstd.mutable_data_ptr()),
        M, N, feps, stream);
  } else if (dt == at::kBFloat16) {
    LaunchFwd<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(x_c.const_data_ptr()),
        has_w ? static_cast<const __nv_bfloat16*>(w_c.const_data_ptr()) : nullptr,
        has_b ? static_cast<const __nv_bfloat16*>(b_c.const_data_ptr()) : nullptr,
        static_cast<__nv_bfloat16*>(y.mutable_data_ptr()),
        static_cast<float*>(mean.mutable_data_ptr()),
        static_cast<float*>(rstd.mutable_data_ptr()),
        M, N, feps, stream);
  } else {
    LaunchFwd<__half>(
        static_cast<const __half*>(x_c.const_data_ptr()),
        has_w ? static_cast<const __half*>(w_c.const_data_ptr()) : nullptr,
        has_b ? static_cast<const __half*>(b_c.const_data_ptr()) : nullptr,
        static_cast<__half*>(y.mutable_data_ptr()),
        static_cast<float*>(mean.mutable_data_ptr()),
        static_cast<float*>(rstd.mutable_data_ptr()),
        M, N, feps, stream);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryLayerNormForward failed: ", cudaGetErrorString(err));
  out = std::make_tuple(std::move(y), std::move(mean), std::move(rstd));
  return true;
}

bool TryLayerNormBackward(
    const at::Tensor& grad_out,
    const at::Tensor& input,
    at::IntArrayRef normalized_shape,
    const at::Tensor& mean,
    const at::Tensor& rstd,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    std::array<bool, 3> output_mask,
    std::tuple<at::Tensor, at::Tensor, at::Tensor>& out) {
  if (!grad_out.defined() || !input.defined() || !mean.defined() || !rstd.defined()) return false;
  const auto device = input.device();
  if (!device.is_privateuseone() || grad_out.device() != device ||
      mean.device() != device || rstd.device() != device) return false;
  const auto dt = input.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) return false;
  if (grad_out.scalar_type() != dt) return false;
  if (mean.scalar_type() != at::kFloat || rstd.scalar_type() != at::kFloat) return false;
  int64_t M = 0, N = 0;
  std::vector<int64_t> stat_shape;
  if (!CheckNormalizedShape(input, normalized_shape, M, N, stat_shape)) return false;

  const bool has_w = weight && weight->defined();
  const bool has_b = bias && bias->defined();
  if (has_w && (weight->device() != device || weight->scalar_type() != dt || weight->numel() != N)) return false;
  if (has_b && (bias->device() != device || bias->scalar_type() != dt || bias->numel() != N)) return false;

  auto dy_c = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();
  auto x_c = input.is_contiguous() ? input : input.contiguous();
  auto mean_c = mean.is_contiguous() ? mean : mean.contiguous();
  auto rstd_c = rstd.is_contiguous() ? rstd : rstd.contiguous();
  at::Tensor w_c = has_w ? (weight->is_contiguous() ? *weight : weight->contiguous()) : at::Tensor();

  const c10::OptionalDeviceGuard guard(device);
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));

  at::Tensor dx, dw, db;
  if (output_mask[0]) {
    dx = at::empty(x_c.sizes(), x_c.options());
    if (dt == at::kFloat) {
      LaunchBwdInput<float>(
          static_cast<const float*>(dy_c.const_data_ptr()),
          static_cast<const float*>(x_c.const_data_ptr()),
          has_w ? static_cast<const float*>(w_c.const_data_ptr()) : nullptr,
          static_cast<const float*>(mean_c.const_data_ptr()),
          static_cast<const float*>(rstd_c.const_data_ptr()),
          static_cast<float*>(dx.mutable_data_ptr()), M, N, stream);
    } else if (dt == at::kBFloat16) {
      LaunchBwdInput<__nv_bfloat16>(
          static_cast<const __nv_bfloat16*>(dy_c.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(x_c.const_data_ptr()),
          has_w ? static_cast<const __nv_bfloat16*>(w_c.const_data_ptr()) : nullptr,
          static_cast<const float*>(mean_c.const_data_ptr()),
          static_cast<const float*>(rstd_c.const_data_ptr()),
          static_cast<__nv_bfloat16*>(dx.mutable_data_ptr()), M, N, stream);
    } else {
      LaunchBwdInput<__half>(
          static_cast<const __half*>(dy_c.const_data_ptr()),
          static_cast<const __half*>(x_c.const_data_ptr()),
          has_w ? static_cast<const __half*>(w_c.const_data_ptr()) : nullptr,
          static_cast<const float*>(mean_c.const_data_ptr()),
          static_cast<const float*>(rstd_c.const_data_ptr()),
          static_cast<__half*>(dx.mutable_data_ptr()), M, N, stream);
    }
  }

  const bool need_dw = output_mask[1] && has_w;
  const bool need_db = output_mask[2] && has_b;
  if (need_dw || need_db) {
    at::Tensor dw_acc, db_acc;
    if (need_dw) {
      dw_acc = at::zeros({N}, x_c.options().dtype(at::kFloat));
    }
    if (need_db) {
      db_acc = at::zeros({N}, x_c.options().dtype(at::kFloat));
    }
    const dim3 block(32, 8);
    const unsigned int gx = static_cast<unsigned int>((N + 31) / 32);
    const unsigned int gy = static_cast<unsigned int>(std::min<int64_t>((M + 7) / 8, 64));
    const dim3 grid(gx, gy);
    float* dw_p = need_dw ? static_cast<float*>(dw_acc.mutable_data_ptr()) : nullptr;
    float* db_p = need_db ? static_cast<float*>(db_acc.mutable_data_ptr()) : nullptr;
    if (dt == at::kFloat) {
      LayerNormBwdParamKernel<float><<<grid, block, 0, stream>>>(
          static_cast<const float*>(dy_c.const_data_ptr()),
          static_cast<const float*>(x_c.const_data_ptr()),
          static_cast<const float*>(mean_c.const_data_ptr()),
          static_cast<const float*>(rstd_c.const_data_ptr()),
          dw_p, db_p, M, N);
    } else if (dt == at::kBFloat16) {
      LayerNormBwdParamKernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(dy_c.const_data_ptr()),
          static_cast<const __nv_bfloat16*>(x_c.const_data_ptr()),
          static_cast<const float*>(mean_c.const_data_ptr()),
          static_cast<const float*>(rstd_c.const_data_ptr()),
          dw_p, db_p, M, N);
    } else {
      LayerNormBwdParamKernel<__half><<<grid, block, 0, stream>>>(
          static_cast<const __half*>(dy_c.const_data_ptr()),
          static_cast<const __half*>(x_c.const_data_ptr()),
          static_cast<const float*>(mean_c.const_data_ptr()),
          static_cast<const float*>(rstd_c.const_data_ptr()),
          dw_p, db_p, M, N);
    }
    if (need_dw) {
      if (dt == at::kFloat) {
        dw = dw_acc.view(weight->sizes());
      } else {
        dw = at::empty(weight->sizes(), weight->options());
        const int cblocks = static_cast<int>((N + 255) / 256);
        if (dt == at::kBFloat16) {
          CastFloatToKernel<__nv_bfloat16><<<cblocks, 256, 0, stream>>>(
              dw_p, static_cast<__nv_bfloat16*>(dw.mutable_data_ptr()), N);
        } else {
          CastFloatToKernel<__half><<<cblocks, 256, 0, stream>>>(
              dw_p, static_cast<__half*>(dw.mutable_data_ptr()), N);
        }
      }
    }
    if (need_db) {
      if (dt == at::kFloat) {
        db = db_acc.view(bias->sizes());
      } else {
        db = at::empty(bias->sizes(), bias->options());
        const int cblocks = static_cast<int>((N + 255) / 256);
        if (dt == at::kBFloat16) {
          CastFloatToKernel<__nv_bfloat16><<<cblocks, 256, 0, stream>>>(
              db_p, static_cast<__nv_bfloat16*>(db.mutable_data_ptr()), N);
        } else {
          CastFloatToKernel<__half><<<cblocks, 256, 0, stream>>>(
              db_p, static_cast<__half*>(db.mutable_data_ptr()), N);
        }
      }
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryLayerNormBackward failed: ", cudaGetErrorString(err));
  out = std::make_tuple(std::move(dx), std::move(dw), std::move(db));
  return true;
}

}  // namespace flagos::nvidia
