// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "sort.h"

#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <c10/core/DeviceGuard.h>
#include <cub/cub.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <flagos.h>

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>

namespace flagos::nvidia {
namespace {

__global__ void FillRowIndicesKernel(int64_t* __restrict__ out, int64_t rows, int64_t cols) {
  const int64_t total = rows * cols;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t pos = idx0; pos < total; pos += step) {
    out[pos] = pos % cols;
  }
}

__global__ void FillOffsetsKernel(int* __restrict__ offsets, int64_t rows, int cols) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t r = idx0; r <= rows; r += step) {
    offsets[r] = static_cast<int>(r * cols);
  }
}

template <typename T>
__global__ void CastToFloatKernel(const T* __restrict__ src, float* __restrict__ dst, int64_t n) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) dst[i] = __bfloat162float(src[i]);
    else dst[i] = __half2float(src[i]);
  }
}

template <typename T>
__global__ void CastFromFloatKernel(const float* __restrict__ src, T* __restrict__ dst, int64_t n) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) dst[i] = __float2bfloat16(src[i]);
    else dst[i] = __float2half(src[i]);
  }
}

template <typename KeyT>
bool RunCubSort(
    const KeyT* keys_in,
    KeyT* keys_out,
    const int64_t* vals_in,
    int64_t* vals_out,
    int64_t rows,
    int64_t cols,
    bool descending,
    const at::TensorOptions& byte_opts,
    cudaStream_t stream) {
  if (rows == 1) {
    size_t temp_bytes = 0;
    cudaError_t err = descending
        ? cub::DeviceRadixSort::SortPairsDescending(
              nullptr, temp_bytes, keys_in, keys_out, vals_in, vals_out,
              static_cast<int>(cols), 0, sizeof(KeyT) * 8, stream)
        : cub::DeviceRadixSort::SortPairs(
              nullptr, temp_bytes, keys_in, keys_out, vals_in, vals_out,
              static_cast<int>(cols), 0, sizeof(KeyT) * 8, stream);
    if (err != cudaSuccess) return false;
    auto temp = at::empty({static_cast<int64_t>(std::max<size_t>(temp_bytes, 1))}, byte_opts);
    err = descending
        ? cub::DeviceRadixSort::SortPairsDescending(
              temp.mutable_data_ptr(), temp_bytes, keys_in, keys_out, vals_in, vals_out,
              static_cast<int>(cols), 0, sizeof(KeyT) * 8, stream)
        : cub::DeviceRadixSort::SortPairs(
              temp.mutable_data_ptr(), temp_bytes, keys_in, keys_out, vals_in, vals_out,
              static_cast<int>(cols), 0, sizeof(KeyT) * 8, stream);
    return err == cudaSuccess;
  } else {
    const int64_t total = rows * cols;
    if (total > std::numeric_limits<int>::max()) return false;
    auto offsets = at::empty({rows + 1}, byte_opts.dtype(at::kInt));
    constexpr int threads = 256;
    const int oblocks = static_cast<int>(std::min<int64_t>((rows + threads) / threads, 65535));
    FillOffsetsKernel<<<oblocks, threads, 0, stream>>>(
        static_cast<int*>(offsets.mutable_data_ptr()), rows, static_cast<int>(cols));
    const int* off_ptr = static_cast<const int*>(offsets.const_data_ptr());
    size_t temp_bytes = 0;
    cudaError_t err = descending
        ? cub::DeviceSegmentedRadixSort::SortPairsDescending(
              nullptr, temp_bytes, keys_in, keys_out, vals_in, vals_out,
              static_cast<int>(total), static_cast<int>(rows), off_ptr, off_ptr + 1,
              0, sizeof(KeyT) * 8, stream)
        : cub::DeviceSegmentedRadixSort::SortPairs(
              nullptr, temp_bytes, keys_in, keys_out, vals_in, vals_out,
              static_cast<int>(total), static_cast<int>(rows), off_ptr, off_ptr + 1,
              0, sizeof(KeyT) * 8, stream);
    if (err != cudaSuccess) return false;
    auto temp = at::empty({static_cast<int64_t>(std::max<size_t>(temp_bytes, 1))}, byte_opts);
    err = descending
        ? cub::DeviceSegmentedRadixSort::SortPairsDescending(
              temp.mutable_data_ptr(), temp_bytes, keys_in, keys_out, vals_in, vals_out,
              static_cast<int>(total), static_cast<int>(rows), off_ptr, off_ptr + 1,
              0, sizeof(KeyT) * 8, stream)
        : cub::DeviceSegmentedRadixSort::SortPairs(
              temp.mutable_data_ptr(), temp_bytes, keys_in, keys_out, vals_in, vals_out,
              static_cast<int>(total), static_cast<int>(rows), off_ptr, off_ptr + 1,
              0, sizeof(KeyT) * 8, stream);
    return err == cudaSuccess;
  }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> TrySort(
    const at::Tensor& self,
    int64_t dim,
    bool descending,
    std::optional<bool> /*stable*/) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names()) {
    return {};
  }
  const auto dt = self.scalar_type();
  if (dt != at::kLong && dt != at::kInt && dt != at::kFloat &&
      dt != at::kBFloat16 && dt != at::kHalf && dt != at::kByte && dt != at::kBool) {
    return {};
  }
  const int64_t ndim = self.dim();
  if (ndim == 0) {
    return {self.clone(), at::zeros({}, self.options().dtype(at::kLong))};
  }
  dim = at::maybe_wrap_dim(dim, ndim);
  const int64_t cols = self.size(dim);
  if (self.numel() == 0) {
    return {at::empty(self.sizes(), self.options()),
            at::empty(self.sizes(), self.options().dtype(at::kLong))};
  }
  if (cols > std::numeric_limits<int>::max()) return {};

  const bool need_transpose = (dim != ndim - 1);
  at::Tensor work = need_transpose ? self.transpose(dim, ndim - 1).contiguous() : self.contiguous();
  const int64_t total = work.numel();
  const int64_t rows = total / cols;

  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  const auto byte_opts = self.options().dtype(at::kByte);
  const auto idx_opts = self.options().dtype(at::kLong);

  auto idx_in = at::empty(work.sizes(), idx_opts);
  auto idx_out = at::empty(work.sizes(), idx_opts);
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
  FillRowIndicesKernel<<<blocks, threads, 0, stream>>>(
      static_cast<int64_t*>(idx_in.mutable_data_ptr()), rows, cols);

  if (cols <= 1) {
    auto vals = work.clone();
    if (need_transpose) {
      return {vals.transpose(dim, ndim - 1).contiguous(),
              idx_in.transpose(dim, ndim - 1).contiguous()};
    }
    return {vals, idx_in};
  }

  auto vals_out = at::empty(work.sizes(), work.options());
  bool ok = false;
  if (dt == at::kLong) {
    ok = RunCubSort<int64_t>(
        static_cast<const int64_t*>(work.const_data_ptr()),
        static_cast<int64_t*>(vals_out.mutable_data_ptr()),
        static_cast<const int64_t*>(idx_in.const_data_ptr()),
        static_cast<int64_t*>(idx_out.mutable_data_ptr()),
        rows, cols, descending, byte_opts, stream);
  } else if (dt == at::kInt) {
    ok = RunCubSort<int32_t>(
        static_cast<const int32_t*>(work.const_data_ptr()),
        static_cast<int32_t*>(vals_out.mutable_data_ptr()),
        static_cast<const int64_t*>(idx_in.const_data_ptr()),
        static_cast<int64_t*>(idx_out.mutable_data_ptr()),
        rows, cols, descending, byte_opts, stream);
  } else if (dt == at::kFloat) {
    ok = RunCubSort<float>(
        static_cast<const float*>(work.const_data_ptr()),
        static_cast<float*>(vals_out.mutable_data_ptr()),
        static_cast<const int64_t*>(idx_in.const_data_ptr()),
        static_cast<int64_t*>(idx_out.mutable_data_ptr()),
        rows, cols, descending, byte_opts, stream);
  } else if (dt == at::kByte || dt == at::kBool) {
    ok = RunCubSort<uint8_t>(
        reinterpret_cast<const uint8_t*>(work.const_data_ptr()),
        reinterpret_cast<uint8_t*>(vals_out.mutable_data_ptr()),
        static_cast<const int64_t*>(idx_in.const_data_ptr()),
        static_cast<int64_t*>(idx_out.mutable_data_ptr()),
        rows, cols, descending, byte_opts, stream);
  } else if (dt == at::kBFloat16 || dt == at::kHalf) {
    auto f_in = at::empty(work.sizes(), self.options().dtype(at::kFloat));
    auto f_out = at::empty(work.sizes(), self.options().dtype(at::kFloat));
    if (dt == at::kBFloat16) {
      CastToFloatKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(work.const_data_ptr()),
          static_cast<float*>(f_in.mutable_data_ptr()), total);
    } else {
      CastToFloatKernel<__half><<<blocks, threads, 0, stream>>>(
          static_cast<const __half*>(work.const_data_ptr()),
          static_cast<float*>(f_in.mutable_data_ptr()), total);
    }
    ok = RunCubSort<float>(
        static_cast<const float*>(f_in.const_data_ptr()),
        static_cast<float*>(f_out.mutable_data_ptr()),
        static_cast<const int64_t*>(idx_in.const_data_ptr()),
        static_cast<int64_t*>(idx_out.mutable_data_ptr()),
        rows, cols, descending, byte_opts, stream);
    if (ok) {
      if (dt == at::kBFloat16) {
        CastFromFloatKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(f_out.const_data_ptr()),
            static_cast<__nv_bfloat16*>(vals_out.mutable_data_ptr()), total);
      } else {
        CastFromFloatKernel<__half><<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(f_out.const_data_ptr()),
            static_cast<__half*>(vals_out.mutable_data_ptr()), total);
      }
    }
  }
  if (!ok) return {};
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TrySort failed: ", cudaGetErrorString(err));
  if (need_transpose) {
    return {vals_out.transpose(dim, ndim - 1).contiguous(),
            idx_out.transpose(dim, ndim - 1).contiguous()};
  }
  return {vals_out, idx_out};
}

}  // namespace flagos::nvidia
