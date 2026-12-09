// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "extra_pointwise.h"

#include <ATen/ExpandUtils.h>
#include <ATen/TensorIterator.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/empty_strided.h>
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

namespace flagos::nvidia {
namespace {

constexpr int kMaxDims = 8;

struct BinaryLayout {
  int ndim;
  int64_t sizes[kMaxDims];
  int64_t out_strides[kMaxDims];
  int64_t a_strides[kMaxDims];
  int64_t b_strides[kMaxDims];
};

struct TernaryLayout {
  int ndim;
  int64_t sizes[kMaxDims];
  int64_t out_strides[kMaxDims];
  int64_t a_strides[kMaxDims];
  int64_t b_strides[kMaxDims];
  int64_t c_strides[kMaxDims];
};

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

inline c10::Scalar ReadCpuScalarFast(const at::Tensor& t) {
  switch (t.scalar_type()) {
    case at::kFloat: return c10::Scalar(*t.const_data_ptr<float>());
    case at::kDouble: return c10::Scalar(*t.const_data_ptr<double>());
    case at::kLong: return c10::Scalar(*t.const_data_ptr<int64_t>());
    case at::kInt: return c10::Scalar(*t.const_data_ptr<int32_t>());
    case at::kBool: return c10::Scalar(*t.const_data_ptr<bool>());
    case at::kBFloat16: return c10::Scalar(static_cast<float>(*t.const_data_ptr<at::BFloat16>()));
    case at::kHalf: return c10::Scalar(static_cast<float>(*t.const_data_ptr<at::Half>()));
    default: return t.item();
  }
}

// --- MSE Loss Backward ---
template <typename T>
__global__ void MseLossBackwardFlatKernel(
    const T* __restrict__ grad_out, bool scalar_grad,
    const T* __restrict__ self, const T* __restrict__ target,
    T* __restrict__ grad_in, int64_t n, float norm) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  const float g0 = scalar_grad ? ToF32(grad_out[0]) : 0.0f;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    const float g = scalar_grad ? g0 : ToF32(grad_out[i]);
    const float diff = ToF32(self[i]) - ToF32(target[i]);
    grad_in[i] = FromF32<T>(norm * diff * g);
  }
}

// --- Add / Sub ---
template <typename T, bool Sub, bool Flat>
__global__ void AddSubFloatKernel(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out,
    int64_t n, float alpha, BinaryLayout layout) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    int64_t oa = i, ob = i, oo = i;
    if constexpr (!Flat) {
      int64_t rem = i;
      oa = ob = oo = 0;
      for (int d = 0; d < layout.ndim; ++d) {
        const int64_t sz = layout.sizes[d];
        const int64_t c = rem % sz;
        rem /= sz;
        oo += c * layout.out_strides[d];
        oa += c * layout.a_strides[d];
        ob += c * layout.b_strides[d];
      }
    }
    const float va = ToF32(a[oa]);
    const float vb = ToF32(b[ob]);
    const float res = Sub ? (va - alpha * vb) : (va + alpha * vb);
    out[oo] = FromF32<T>(res);
  }
}

template <typename T, bool Sub, bool Flat>
__global__ void AddSubIntKernel(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out,
    int64_t n, T alpha, BinaryLayout layout) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    int64_t oa = i, ob = i, oo = i;
    if constexpr (!Flat) {
      int64_t rem = i;
      oa = ob = oo = 0;
      for (int d = 0; d < layout.ndim; ++d) {
        const int64_t sz = layout.sizes[d];
        const int64_t c = rem % sz;
        rem /= sz;
        oo += c * layout.out_strides[d];
        oa += c * layout.a_strides[d];
        ob += c * layout.b_strides[d];
      }
    }
    out[oo] = Sub ? (a[oa] - alpha * b[ob]) : (a[oa] + alpha * b[ob]);
  }
}

// --- SiLU Backward ---
template <typename T, bool Flat>
__global__ void SiluBackwardKernel(
    const T* __restrict__ grad_out, const T* __restrict__ self, T* __restrict__ out,
    int64_t n, BinaryLayout layout) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    int64_t og = i, ox = i, oo = i;
    if constexpr (!Flat) {
      int64_t rem = i;
      og = ox = oo = 0;
      for (int d = 0; d < layout.ndim; ++d) {
        const int64_t sz = layout.sizes[d];
        const int64_t c = rem % sz;
        rem /= sz;
        oo += c * layout.out_strides[d];
        og += c * layout.a_strides[d];
        ox += c * layout.b_strides[d];
      }
    }
    const float g = ToF32(grad_out[og]);
    const float x = ToF32(self[ox]);
    const float s = 1.0f / (1.0f + expf(-x));
    const float res = g * s * (1.0f + x * (1.0f - s));
    out[oo] = FromF32<T>(res);
  }
}

// --- Where ---
template <typename T, bool Flat>
__global__ void WhereKernel(
    const uint8_t* __restrict__ cond, const T* __restrict__ a, const T* __restrict__ b,
    T* __restrict__ out, int64_t n, TernaryLayout layout) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    int64_t oc = i, oa = i, ob = i, oo = i;
    if constexpr (!Flat) {
      int64_t rem = i;
      oc = oa = ob = oo = 0;
      for (int d = 0; d < layout.ndim; ++d) {
        const int64_t sz = layout.sizes[d];
        const int64_t coord = rem % sz;
        rem /= sz;
        oo += coord * layout.out_strides[d];
        oc += coord * layout.a_strides[d];
        oa += coord * layout.b_strides[d];
        ob += coord * layout.c_strides[d];
      }
    }
    out[oo] = (cond[oc] != 0) ? a[oa] : b[ob];
  }
}

// --- MaskedFill ---
template <typename T, bool Flat>
__global__ void MaskedFillKernel(
    const T* __restrict__ self, const uint8_t* __restrict__ mask,
    T* __restrict__ out, int64_t n, T fill_val, BinaryLayout layout) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    int64_t os = i, om = i, oo = i;
    if constexpr (!Flat) {
      int64_t rem = i;
      os = om = oo = 0;
      for (int d = 0; d < layout.ndim; ++d) {
        const int64_t sz = layout.sizes[d];
        const int64_t c = rem % sz;
        rem /= sz;
        oo += c * layout.out_strides[d];
        os += c * layout.a_strides[d];
        om += c * layout.b_strides[d];
      }
    }
    out[oo] = (mask[om] != 0) ? fill_val : self[os];
  }
}

bool FillBinaryLayout(const at::TensorIterator& iter, BinaryLayout& layout,
                      int64_t elem0, int64_t elem1, int64_t elem2) {
  if (iter.ndim() > kMaxDims) return false;
  layout.ndim = iter.ndim();
  for (int d = 0; d < layout.ndim; ++d) {
    layout.sizes[d] = iter.shape()[d];
    layout.out_strides[d] = iter.strides(0)[d] / elem0;
    layout.a_strides[d] = iter.strides(1)[d] / elem1;
    layout.b_strides[d] = iter.strides(2)[d] / elem2;
  }
  return true;
}

template <bool Sub>
at::Tensor TryAddSubImpl(const at::Tensor& left_in, const at::Tensor& right_in, const c10::Scalar& alpha) {
  const auto device = left_in.device();
  if (!device.is_privateuseone() || right_in.device() != device ||
      alpha.isComplex() ||
      left_in.layout() != at::kStrided || right_in.layout() != at::kStrided ||
      left_in.is_neg() || right_in.is_neg() || left_in.has_names() || right_in.has_names()) {
    return {};
  }
  const auto dt_l = left_in.scalar_type();
  const auto dt_r = right_in.scalar_type();
  const auto dtype = (dt_l == dt_r) ? dt_l : c10::promoteTypes(dt_l, dt_r);
  const bool is_float = (dtype == at::kFloat || dtype == at::kBFloat16 || dtype == at::kHalf);
  const bool is_int = (dtype == at::kLong || dtype == at::kInt);
  if (!is_float && !is_int) return {};
  if (is_int && !alpha.isIntegral(false)) return {};
  at::Tensor left = (dt_l == dtype) ? left_in : left_in.to(dtype);
  at::Tensor right = (dt_r == dtype) ? right_in : right_in.to(dtype);

  const c10::OptionalDeviceGuard guard(device);
  at::Tensor output;
  BinaryLayout layout{};
  bool flat = false;
  const void* pa = nullptr;
  const void* pb = nullptr;

  if (left.sizes().equals(right.sizes()) && left.strides().equals(right.strides()) &&
      left.is_non_overlapping_and_dense()) {
    output = at::empty_strided(left.sizes(), left.strides(), left.options());
    flat = true;
    pa = left.const_data_ptr();
    pb = right.const_data_ptr();
  } else {
    auto iter = at::TensorIterator::binary_op(output, left, right);
    output = iter.output();
    if (output.numel() == 0) return output;
    flat = iter.is_contiguous();
    if (!flat) {
      const int64_t es = left.element_size();
      if (!FillBinaryLayout(iter, layout, es, es, es)) return {};
    }
    pa = iter.data_ptr(1);
    pb = iter.data_ptr(2);
  }
  const int64_t n = output.numel();
  if (n == 0) return output;

  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  auto launch = [&](auto dummy_t) {
    using T = decltype(dummy_t);
    if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, int32_t>) {
      const T a_val = static_cast<T>(alpha.toLong());
      if (flat) AddSubIntKernel<T, Sub, true><<<blocks, threads, 0, stream>>>(
          static_cast<const T*>(pa), static_cast<const T*>(pb), static_cast<T*>(output.mutable_data_ptr()), n, a_val, layout);
      else AddSubIntKernel<T, Sub, false><<<blocks, threads, 0, stream>>>(
          static_cast<const T*>(pa), static_cast<const T*>(pb), static_cast<T*>(output.mutable_data_ptr()), n, a_val, layout);
    } else {
      const float a_val = alpha.toFloat();
      if (flat) AddSubFloatKernel<T, Sub, true><<<blocks, threads, 0, stream>>>(
          static_cast<const T*>(pa), static_cast<const T*>(pb), static_cast<T*>(output.mutable_data_ptr()), n, a_val, layout);
      else AddSubFloatKernel<T, Sub, false><<<blocks, threads, 0, stream>>>(
          static_cast<const T*>(pa), static_cast<const T*>(pb), static_cast<T*>(output.mutable_data_ptr()), n, a_val, layout);
    }
  };
  switch (dtype) {
    case at::kFloat:    launch(float{}); break;
    case at::kBFloat16: launch(__nv_bfloat16{}); break;
    case at::kHalf:     launch(__half{}); break;
    case at::kLong:     launch(int64_t{}); break;
    case at::kInt:      launch(int32_t{}); break;
    default: return {};
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "NVIDIA TryAddSub kernel failed");
  return output;
}

}  // namespace

at::Tensor TryMseLossBackward(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    const at::Tensor& target,
    int64_t reduction) {
  const auto device = self.device();
  const auto dtype = self.scalar_type();
  if (!device.is_privateuseone() || target.device() != device || grad_output.device() != device ||
      target.scalar_type() != dtype || grad_output.scalar_type() != dtype ||
      !self.sizes().equals(target.sizes()) ||
      (dtype != at::kFloat && dtype != at::kBFloat16 && dtype != at::kHalf)) {
    return {};
  }
  const bool scalar_grad = (grad_output.numel() == 1);
  if (!scalar_grad && !grad_output.sizes().equals(self.sizes())) return {};

  const c10::OptionalDeviceGuard guard(device);
  auto s_c = self.contiguous();
  auto t_c = target.contiguous();
  auto g_c = grad_output.contiguous();
  auto grad_in = at::empty(s_c.sizes(), s_c.options());
  const int64_t n = grad_in.numel();
  if (n == 0) return grad_in;

  // Reduction: None=0, Mean=1, Sum=2
  const float norm = (reduction == 1) ? static_cast<float>(2.0 / static_cast<double>(n)) : 2.0f;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  switch (dtype) {
    case at::kFloat:
      MseLossBackwardFlatKernel<float><<<blocks, threads, 0, stream>>>(
          g_c.const_data_ptr<float>(), scalar_grad, s_c.const_data_ptr<float>(),
          t_c.const_data_ptr<float>(), grad_in.mutable_data_ptr<float>(), n, norm);
      break;
    case at::kBFloat16:
      MseLossBackwardFlatKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(g_c.const_data_ptr()), scalar_grad,
          reinterpret_cast<const __nv_bfloat16*>(s_c.const_data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(t_c.const_data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(grad_in.mutable_data_ptr()), n, norm);
      break;
    case at::kHalf:
      MseLossBackwardFlatKernel<__half><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const __half*>(g_c.const_data_ptr()), scalar_grad,
          reinterpret_cast<const __half*>(s_c.const_data_ptr()),
          reinterpret_cast<const __half*>(t_c.const_data_ptr()),
          reinterpret_cast<__half*>(grad_in.mutable_data_ptr()), n, norm);
      break;
    default: return {};
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "NVIDIA TryMseLossBackward failed");
  return grad_in;
}

at::Tensor TryAdd(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha) {
  return TryAddSubImpl<false>(self, other, alpha);
}

at::Tensor TrySub(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha) {
  return TryAddSubImpl<true>(self, other, alpha);
}

static bool IsRowStrided2D(const at::Tensor& t, int64_t& rows, int64_t& cols, int64_t& row_stride);
void LaunchSiluBwdBf16Vec8(const void*, const void*, void*, int64_t, int64_t, int64_t, int64_t, cudaStream_t);

at::Tensor TrySiluBackward(const at::Tensor& grad_output, const at::Tensor& self) {
  const auto dtype = self.scalar_type();
  const auto device = self.device();
  if (!device.is_privateuseone() || grad_output.device() != device ||
      grad_output.scalar_type() != dtype ||
      (dtype != at::kFloat && dtype != at::kBFloat16 && dtype != at::kHalf) ||
      grad_output.layout() != at::kStrided || self.layout() != at::kStrided ||
      grad_output.is_neg() || self.is_neg() || grad_output.has_names() || self.has_names()) {
    return {};
  }
  const c10::OptionalDeviceGuard guard(device);
  const auto stream_fast = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  if (grad_output.sizes().equals(self.sizes()) && self.numel() > 0 &&
      (dtype == at::kBFloat16 || dtype == at::kFloat)) {
    int64_t gr = 1, gc = grad_output.numel(), gs = grad_output.numel();
    int64_t sr = 1, sc = self.numel(), ss = self.numel();
    const bool g_ok = grad_output.is_contiguous() || IsRowStrided2D(grad_output, gr, gc, gs);
    const bool s_ok = self.is_contiguous() || IsRowStrided2D(self, sr, sc, ss);
    if (g_ok && s_ok && (gr == sr || grad_output.is_contiguous() || self.is_contiguous())) {
      int64_t rows = self.is_contiguous() ? gr : sr;
      int64_t cols = self.is_contiguous() ? gc : sc;
      if (grad_output.is_contiguous()) gs = cols;
      if (self.is_contiguous()) ss = cols;
      const int vec = (dtype == at::kBFloat16) ? 8 : 4;
      const uintptr_t pg = reinterpret_cast<uintptr_t>(grad_output.const_data_ptr());
      const uintptr_t ps = reinterpret_cast<uintptr_t>(self.const_data_ptr());
      if (rows * cols == self.numel() && (cols % vec == 0) && (gs % vec == 0) && (ss % vec == 0) &&
          (pg % 16 == 0) && (ps % 16 == 0)) {
        auto out = at::empty(self.sizes(), self.options());
        constexpr int threads = 256;
        const int64_t total_vec = rows * (cols / vec);
        const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
        if (dtype == at::kBFloat16) {
          LaunchSiluBwdBf16Vec8(grad_output.const_data_ptr(), self.const_data_ptr(), out.mutable_data_ptr(),
                                rows, cols / 8, gs / 8, ss / 8, stream_fast);
          return out;
        }
      }
    }
  }
  at::Tensor output;
  BinaryLayout layout{};
  bool flat = false;
  const void* pg = nullptr;
  const void* px = nullptr;
  if (grad_output.sizes().equals(self.sizes()) && grad_output.strides().equals(self.strides()) &&
      self.is_non_overlapping_and_dense()) {
    output = at::empty_strided(self.sizes(), self.strides(), self.options());
    flat = true;
    pg = grad_output.const_data_ptr();
    px = self.const_data_ptr();
  } else {
    auto iter = at::TensorIterator::binary_op(output, grad_output, self);
    output = iter.output();
    if (output.numel() == 0) return output;
    flat = iter.is_contiguous();
    if (!flat) {
      const int64_t es = self.element_size();
      if (!FillBinaryLayout(iter, layout, es, es, es)) return {};
    }
    pg = iter.data_ptr(1);
    px = iter.data_ptr(2);
  }
  const int64_t n = output.numel();
  if (n == 0) return output;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  auto launch = [&](auto dummy_t) {
    using T = decltype(dummy_t);
    if (flat) SiluBackwardKernel<T, true><<<blocks, threads, 0, stream>>>(
        static_cast<const T*>(pg), static_cast<const T*>(px), static_cast<T*>(output.mutable_data_ptr()), n, layout);
    else SiluBackwardKernel<T, false><<<blocks, threads, 0, stream>>>(
        static_cast<const T*>(pg), static_cast<const T*>(px), static_cast<T*>(output.mutable_data_ptr()), n, layout);
  };
  switch (dtype) {
    case at::kFloat:    launch(float{}); break;
    case at::kBFloat16: launch(__nv_bfloat16{}); break;
    case at::kHalf:     launch(__half{}); break;
    default: return {};
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "NVIDIA TrySiluBackward failed");
  return output;
}

at::Tensor TryWhere(const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other) {
  const auto device = self.device();
  const auto dtype = self.scalar_type();
  if (!device.is_privateuseone() || condition.device() != device || other.device() != device ||
      other.scalar_type() != dtype ||
      (condition.scalar_type() != at::kBool && condition.scalar_type() != at::kByte) ||
      condition.layout() != at::kStrided || self.layout() != at::kStrided || other.layout() != at::kStrided ||
      self.is_neg() || other.is_neg() || condition.has_names() || self.has_names() || other.has_names()) {
    return {};
  }
  if (dtype != at::kFloat && dtype != at::kBFloat16 && dtype != at::kHalf &&
      dtype != at::kLong && dtype != at::kInt && dtype != at::kBool) {
    return {};
  }
  const c10::OptionalDeviceGuard guard(device);
  at::Tensor output;
  at::TensorIteratorConfig config;
  config.check_all_same_dtype(false)
      .add_output(output)
      .add_const_input(condition)
      .add_const_input(self)
      .add_const_input(other)
      .declare_static_dtype_and_device(dtype, device);
  auto iter = config.build();
  output = iter.output();
  const int64_t n = output.numel();
  if (n == 0) return output;

  TernaryLayout layout{};
  const bool flat = iter.is_contiguous();
  if (!flat) {
    if (iter.ndim() > kMaxDims) return {};
    layout.ndim = iter.ndim();
    const int64_t es = self.element_size();
    for (int d = 0; d < layout.ndim; ++d) {
      layout.sizes[d] = iter.shape()[d];
      layout.out_strides[d] = iter.strides(0)[d] / es;
      layout.a_strides[d] = iter.strides(1)[d];  // 1-byte bool/uint8
      layout.b_strides[d] = iter.strides(2)[d] / es;
      layout.c_strides[d] = iter.strides(3)[d] / es;
    }
  }
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  auto launch = [&](auto dummy_t) {
    using T = decltype(dummy_t);
    const auto* pc = static_cast<const uint8_t*>(iter.data_ptr(1));
    const auto* pa = static_cast<const T*>(iter.data_ptr(2));
    const auto* pb = static_cast<const T*>(iter.data_ptr(3));
    auto* po = static_cast<T*>(iter.data_ptr(0));
    if (flat) WhereKernel<T, true><<<blocks, threads, 0, stream>>>(pc, pa, pb, po, n, layout);
    else WhereKernel<T, false><<<blocks, threads, 0, stream>>>(pc, pa, pb, po, n, layout);
  };
  switch (dtype) {
    case at::kFloat:    launch(float{}); break;
    case at::kBFloat16: launch(__nv_bfloat16{}); break;
    case at::kHalf:     launch(__half{}); break;
    case at::kLong:     launch(int64_t{}); break;
    case at::kInt:      launch(int32_t{}); break;
    case at::kBool:     launch(bool{}); break;
    default: return {};
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "NVIDIA TryWhere failed");
  return output;
}

at::Tensor TryMaskedFill(const at::Tensor& self, const at::Tensor& mask, const c10::Scalar& value) {
  const auto device = self.device();
  const auto dtype = self.scalar_type();
  if (!device.is_privateuseone() || mask.device() != device || value.isComplex() ||
      (mask.scalar_type() != at::kBool && mask.scalar_type() != at::kByte) ||
      self.layout() != at::kStrided || mask.layout() != at::kStrided ||
      self.is_neg() || self.has_names() || mask.has_names()) {
    return {};
  }
  if (dtype != at::kFloat && dtype != at::kBFloat16 && dtype != at::kHalf &&
      dtype != at::kLong && dtype != at::kInt && dtype != at::kBool) {
    return {};
  }
  const c10::OptionalDeviceGuard guard(device);
  at::Tensor output;
  at::TensorIteratorConfig config;
  config.check_all_same_dtype(false)
      .add_output(output)
      .add_const_input(self)
      .add_const_input(mask)
      .declare_static_dtype_and_device(dtype, device);
  auto iter = config.build();
  output = iter.output();
  const int64_t n = output.numel();
  if (n == 0) return output;

  BinaryLayout layout{};
  const bool flat = iter.is_contiguous();
  if (!flat) {
    const int64_t es = self.element_size();
    if (!FillBinaryLayout(iter, layout, es, es, 1)) return {};
  }
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  auto launch = [&](auto dummy_t) {
    using T = decltype(dummy_t);
    T fv;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) fv = __float2bfloat16(value.toFloat());
    else if constexpr (std::is_same_v<T, __half>) fv = __float2half(value.toFloat());
    else if constexpr (std::is_same_v<T, float>) fv = value.toFloat();
    else if constexpr (std::is_same_v<T, bool>) fv = value.toBool();
    else fv = static_cast<T>(value.toLong());
    const auto* ps = static_cast<const T*>(iter.data_ptr(1));
    const auto* pm = static_cast<const uint8_t*>(iter.data_ptr(2));
    auto* po = static_cast<T*>(iter.data_ptr(0));
    if (flat) MaskedFillKernel<T, true><<<blocks, threads, 0, stream>>>(ps, pm, po, n, fv, layout);
    else MaskedFillKernel<T, false><<<blocks, threads, 0, stream>>>(ps, pm, po, n, fv, layout);
  };
  switch (dtype) {
    case at::kFloat:    launch(float{}); break;
    case at::kBFloat16: launch(__nv_bfloat16{}); break;
    case at::kHalf:     launch(__half{}); break;
    case at::kLong:     launch(int64_t{}); break;
    case at::kInt:      launch(int32_t{}); break;
    case at::kBool:     launch(bool{}); break;
    default: return {};
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "NVIDIA TryMaskedFill failed");
  return output;
}


namespace {

template <typename T>
__global__ void NllLossFwdNoneKernel(
    const T* __restrict__ input,
    const int64_t* __restrict__ target,
    const T* __restrict__ weight,
    T* __restrict__ output,
    int64_t N, int64_t C, int64_t ignore_index) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += step) {
    const int64_t t = target[i];
    if (t == ignore_index) {
      output[i] = FromF32<T>(0.0f);
    } else if (t >= 0 && t < C) {
      const float w = weight ? ToF32(weight[t]) : 1.0f;
      output[i] = FromF32<T>(-ToF32(input[i * C + t]) * w);
    } else {
      output[i] = FromF32<T>(0.0f);
    }
  }
}

template <typename T>
__global__ void NllLossFwdReduceKernel(
    const T* __restrict__ input,
    const int64_t* __restrict__ target,
    const T* __restrict__ weight,
    T* __restrict__ output,
    T* __restrict__ total_weight,
    int64_t N, int64_t C, int64_t ignore_index, bool mean_reduction) {
  float local_loss = 0.0f;
  float local_w = 0.0f;
  for (int64_t i = threadIdx.x; i < N; i += blockDim.x) {
    const int64_t t = target[i];
    if (t != ignore_index && t >= 0 && t < C) {
      const float w = weight ? ToF32(weight[t]) : 1.0f;
      local_loss += -ToF32(input[i * C + t]) * w;
      local_w += w;
    }
  }
  __shared__ float s_loss[256];
  __shared__ float s_w[256];
  s_loss[threadIdx.x] = local_loss;
  s_w[threadIdx.x] = local_w;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      s_loss[threadIdx.x] += s_loss[threadIdx.x + off];
      s_w[threadIdx.x] += s_w[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float tw = s_w[0];
    total_weight[0] = FromF32<T>(tw);
    output[0] = FromF32<T>(mean_reduction ? (s_loss[0] / tw) : s_loss[0]);
  }
}

template <typename T>
__global__ void NllLossBwdKernel(
    const T* __restrict__ grad_output,
    const int64_t* __restrict__ target,
    const T* __restrict__ weight,
    const T* __restrict__ total_weight,
    T* __restrict__ grad_input,
    int64_t N, int64_t C, int64_t ignore_index, int64_t reduction) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  const float g_scalar = (reduction == 0) ? 0.0f : ToF32(grad_output[0]);
  const float tw = (reduction == 1) ? ToF32(total_weight[0]) : 1.0f;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += step) {
    const int64_t t = target[i];
    if (t == ignore_index || t < 0 || t >= C) continue;
    const float w = weight ? ToF32(weight[t]) : 1.0f;
    float val = 0.0f;
    if (reduction == 0) {
      val = -ToF32(grad_output[i]) * w;
    } else if (reduction == 1) {
      val = (tw != 0.0f) ? (-g_scalar * w / tw) : 0.0f;
    } else {
      val = -g_scalar * w;
    }
    grad_input[i * C + t] = FromF32<T>(val);
  }
}

template <typename T>
void LaunchNllLossFwd(
    const at::Tensor& x, const at::Tensor& tgt, const at::Tensor* w,
    at::Tensor& out, at::Tensor& total_w,
    int64_t N, int64_t C, int64_t reduction, int64_t ignore_index, cudaStream_t stream) {
  if (reduction == 0) {
    constexpr int threads = 256;
    const int blocks = static_cast<int>(std::min<int64_t>((N + threads - 1) / threads, 65535));
    if (blocks > 0) {
      NllLossFwdNoneKernel<T><<<blocks, threads, 0, stream>>>(
          static_cast<const T*>(x.const_data_ptr()),
          static_cast<const int64_t*>(tgt.const_data_ptr()),
          w ? static_cast<const T*>(w->const_data_ptr()) : nullptr,
          static_cast<T*>(out.mutable_data_ptr()),
          N, C, ignore_index);
    }
    total_w.zero_();
  } else {
    NllLossFwdReduceKernel<T><<<1, 256, 0, stream>>>(
        static_cast<const T*>(x.const_data_ptr()),
        static_cast<const int64_t*>(tgt.const_data_ptr()),
        w ? static_cast<const T*>(w->const_data_ptr()) : nullptr,
        static_cast<T*>(out.mutable_data_ptr()),
        static_cast<T*>(total_w.mutable_data_ptr()),
        N, C, ignore_index, reduction == 1);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA NllLossFwd kernel failed: ", cudaGetErrorString(err));
}

template <typename T>
void LaunchNllLossBwd(
    const at::Tensor& go, const at::Tensor& tgt, const at::Tensor* w,
    const at::Tensor& tw, at::Tensor& gx,
    int64_t N, int64_t C, int64_t reduction, int64_t ignore_index, cudaStream_t stream) {
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((N + threads - 1) / threads, 65535));
  if (blocks > 0) {
    NllLossBwdKernel<T><<<blocks, threads, 0, stream>>>(
        static_cast<const T*>(go.const_data_ptr()),
        static_cast<const int64_t*>(tgt.const_data_ptr()),
        w ? static_cast<const T*>(w->const_data_ptr()) : nullptr,
        static_cast<const T*>(tw.const_data_ptr()),
        static_cast<T*>(gx.mutable_data_ptr()),
        N, C, ignore_index, reduction);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA NllLossBwd kernel failed: ", cudaGetErrorString(err));
}

}  // namespace

bool TryNllLossForward(
    const at::Tensor& self,
    const at::Tensor& target,
    const std::optional<at::Tensor>& weight,
    int64_t reduction,
    int64_t ignore_index,
    std::tuple<at::Tensor, at::Tensor>& result) {
  if (!self.device().is_privateuseone() || target.device() != self.device()) return false;
  if (target.scalar_type() != at::kLong) return false;
  if (self.dim() != 1 && self.dim() != 2) return false;
  const auto dt = self.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) return false;
  if (weight && weight->defined() &&
      (weight->device() != self.device() || weight->scalar_type() != dt)) {
    return false;
  }

  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  auto x = self.contiguous();
  auto tgt = target.contiguous();
  at::Tensor w_buf;
  const at::Tensor* w_ptr = nullptr;
  if (weight && weight->defined()) {
    w_buf = weight->contiguous();
    w_ptr = &w_buf;
  }

  const int64_t N = (x.dim() == 1) ? 1 : x.size(0);
  const int64_t C = (x.dim() == 1) ? x.size(0) : x.size(1);
  at::Tensor out = (reduction == 0)
      ? ((x.dim() == 1) ? at::empty({}, x.options()) : at::empty({N}, x.options()))
      : at::empty({}, x.options());
  at::Tensor total_w = at::empty({}, x.options());

  switch (dt) {
    case at::kFloat:    LaunchNllLossFwd<float>(x, tgt, w_ptr, out, total_w, N, C, reduction, ignore_index, stream); break;
    case at::kBFloat16: LaunchNllLossFwd<__nv_bfloat16>(x, tgt, w_ptr, out, total_w, N, C, reduction, ignore_index, stream); break;
    case at::kHalf:     LaunchNllLossFwd<__half>(x, tgt, w_ptr, out, total_w, N, C, reduction, ignore_index, stream); break;
    default: return false;
  }
  result = std::make_tuple(std::move(out), std::move(total_w));
  return true;
}

at::Tensor TryNllLossBackward(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    const at::Tensor& target,
    const std::optional<at::Tensor>& weight,
    int64_t reduction,
    int64_t ignore_index,
    const at::Tensor& total_weight) {
  if (!self.device().is_privateuseone() || target.device() != self.device() ||
      grad_output.device() != self.device() || total_weight.device() != self.device()) {
    return {};
  }
  if (target.scalar_type() != at::kLong) return {};
  if (self.dim() != 1 && self.dim() != 2) return {};
  const auto dt = self.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) return {};
  if (grad_output.scalar_type() != dt || total_weight.scalar_type() != dt) return {};
  if (weight && weight->defined() &&
      (weight->device() != self.device() || weight->scalar_type() != dt)) {
    return {};
  }

  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  auto go = grad_output.contiguous();
  auto tgt = target.contiguous();
  auto tw = total_weight.contiguous();
  at::Tensor w_buf;
  const at::Tensor* w_ptr = nullptr;
  if (weight && weight->defined()) {
    w_buf = weight->contiguous();
    w_ptr = &w_buf;
  }

  const int64_t N = (self.dim() == 1) ? 1 : self.size(0);
  const int64_t C = (self.dim() == 1) ? self.size(0) : self.size(1);
  auto gx = at::zeros(self.sizes(), self.options());
  switch (dt) {
    case at::kFloat:    LaunchNllLossBwd<float>(go, tgt, w_ptr, tw, gx, N, C, reduction, ignore_index, stream); break;
    case at::kBFloat16: LaunchNllLossBwd<__nv_bfloat16>(go, tgt, w_ptr, tw, gx, N, C, reduction, ignore_index, stream); break;
    case at::kHalf:     LaunchNllLossBwd<__half>(go, tgt, w_ptr, tw, gx, N, C, reduction, ignore_index, stream); break;
    default: return {};
  }
  return gx;
}


namespace {

template <typename T>
__global__ void FlatScalarMulKernel(const T* __restrict__ a, T* __restrict__ out, int64_t n, float s) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    out[i] = FromF32<T>(ToF32(a[i]) * s);
  }
}

template <typename T>
__global__ void FlatScalarAddKernel(const T* __restrict__ a, T* __restrict__ out, int64_t n, float s) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    out[i] = FromF32<T>(ToF32(a[i]) + s);
  }
}

template <typename T>
__global__ void FlatAddInplaceKernel(T* __restrict__ a, const T* __restrict__ b, int64_t n, float alpha) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    a[i] = FromF32<T>(ToF32(a[i]) + alpha * ToF32(b[i]));
  }
}

}  // namespace

template <typename T>
__global__ void FlatIntScalarMulKernel(const T* __restrict__ a, T* __restrict__ out, int64_t n, int64_t s) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) out[i] = static_cast<T>(static_cast<int64_t>(a[i]) * s);
}

template <typename T>
__global__ void FlatIntScalarAddKernel(const T* __restrict__ a, T* __restrict__ out, int64_t n, int64_t s) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) out[i] = static_cast<T>(static_cast<int64_t>(a[i]) + s);
}

at::Tensor TryMulScalar(const at::Tensor& self, const c10::Scalar& other) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names() || other.isComplex()) {
    return {};
  }
  const auto dt_in = self.scalar_type();
  const bool is_int_in = (dt_in == at::kLong || dt_in == at::kInt);
  const bool is_flt_in = (dt_in == at::kFloat || dt_in == at::kBFloat16 || dt_in == at::kHalf);
  if (!is_flt_in && !is_int_in) return {};
  at::Tensor src = self;
  auto dt = dt_in;
  if (is_int_in && other.isFloatingPoint()) {
    src = self.to(at::kFloat);
    dt = at::kFloat;
  }
  if (!src.is_non_overlapping_and_dense()) src = src.contiguous();
  auto out = at::empty_strided(src.sizes(), src.strides(), src.options());
  const int64_t n = src.numel();
  if (n == 0) return out;
  const c10::OptionalDeviceGuard guard(src.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(src.device().index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (dt == at::kLong) {
    FlatIntScalarMulKernel<int64_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int64_t*>(src.const_data_ptr()), static_cast<int64_t*>(out.mutable_data_ptr()), n, other.toLong());
  } else if (dt == at::kInt) {
    FlatIntScalarMulKernel<int32_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int32_t*>(src.const_data_ptr()), static_cast<int32_t*>(out.mutable_data_ptr()), n, other.toLong());
  } else {
    const float s = other.toFloat();
    if (dt == at::kFloat) {
      FlatScalarMulKernel<float><<<blocks, threads, 0, stream>>>(
          static_cast<const float*>(src.const_data_ptr()), static_cast<float*>(out.mutable_data_ptr()), n, s);
    } else if (dt == at::kBFloat16) {
      FlatScalarMulKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(src.const_data_ptr()), static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n, s);
    } else {
      FlatScalarMulKernel<__half><<<blocks, threads, 0, stream>>>(
          static_cast<const __half*>(src.const_data_ptr()), static_cast<__half*>(out.mutable_data_ptr()), n, s);
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryMulScalar failed: ", cudaGetErrorString(err));
  return out;
}

at::Tensor TryAddScalar(const at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names() || other.isComplex() || alpha.isComplex()) {
    return {};
  }
  const auto dt_in = self.scalar_type();
  const bool is_int_in = (dt_in == at::kLong || dt_in == at::kInt);
  const bool is_flt_in = (dt_in == at::kFloat || dt_in == at::kBFloat16 || dt_in == at::kHalf);
  if (!is_flt_in && !is_int_in) return {};
  at::Tensor src = self;
  auto dt = dt_in;
  if (is_int_in && (other.isFloatingPoint() || alpha.isFloatingPoint())) {
    src = self.to(at::kFloat);
    dt = at::kFloat;
  }
  if (!src.is_non_overlapping_and_dense()) src = src.contiguous();
  auto out = at::empty_strided(src.sizes(), src.strides(), src.options());
  const int64_t n = src.numel();
  if (n == 0) return out;
  const c10::OptionalDeviceGuard guard(src.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(src.device().index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (dt == at::kLong) {
    const int64_t s = other.toLong() * alpha.toLong();
    FlatIntScalarAddKernel<int64_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int64_t*>(src.const_data_ptr()), static_cast<int64_t*>(out.mutable_data_ptr()), n, s);
  } else if (dt == at::kInt) {
    const int64_t s = other.toLong() * alpha.toLong();
    FlatIntScalarAddKernel<int32_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int32_t*>(src.const_data_ptr()), static_cast<int32_t*>(out.mutable_data_ptr()), n, s);
  } else {
    const float s = static_cast<float>(other.toDouble() * alpha.toDouble());
    if (dt == at::kFloat) {
      FlatScalarAddKernel<float><<<blocks, threads, 0, stream>>>(
          static_cast<const float*>(src.const_data_ptr()), static_cast<float*>(out.mutable_data_ptr()), n, s);
    } else if (dt == at::kBFloat16) {
      FlatScalarAddKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(src.const_data_ptr()), static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n, s);
    } else {
      FlatScalarAddKernel<__half><<<blocks, threads, 0, stream>>>(
          static_cast<const __half*>(src.const_data_ptr()), static_cast<__half*>(out.mutable_data_ptr()), n, s);
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryAddScalar failed: ", cudaGetErrorString(err));
  return out;
}

bool TryAddInplace(at::Tensor& self, const at::Tensor& other_in, const c10::Scalar& alpha) {
  if (!self.defined() || !other_in.defined() || !self.device().is_privateuseone() ||
      self.layout() != at::kStrided || other_in.layout() != at::kStrided ||
      self.is_neg() || other_in.is_neg() || self.has_names() || other_in.has_names() ||
      alpha.isComplex()) {
    return false;
  }
  if (other_in.dim() == 0 && other_in.is_cpu()) {
    return TryAddScalarInplace(self, ReadCpuScalarFast(other_in), alpha);
  }
  if (other_in.device() != self.device()) return false;
  const auto dt = self.scalar_type();
  const bool is_flt = (dt == at::kFloat || dt == at::kBFloat16 || dt == at::kHalf);
  const bool is_int = (dt == at::kLong || dt == at::kInt);
  if (!is_flt && !is_int) return false;
  if (is_int && !alpha.isIntegral(false)) return false;
  const int64_t n = self.numel();
  if (n == 0) return true;
  if (!at::is_expandable_to(other_in.sizes(), self.sizes())) return false;

  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  at::Tensor other = (other_in.scalar_type() == dt) ? other_in : other_in.to(dt);
  if (other.storage().data() == self.storage().data() && !other.is_same(self)) {
    other = other.clone();
  }

  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (is_flt && self.sizes().equals(other.sizes()) &&
      self.is_non_overlapping_and_dense() && other.is_non_overlapping_and_dense() &&
      self.strides().equals(other.strides())) {
    const float a = alpha.toFloat();
    if (dt == at::kFloat) {
      FlatAddInplaceKernel<float><<<blocks, threads, 0, stream>>>(
          static_cast<float*>(self.mutable_data_ptr()), static_cast<const float*>(other.const_data_ptr()), n, a);
    } else if (dt == at::kBFloat16) {
      FlatAddInplaceKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          static_cast<__nv_bfloat16*>(self.mutable_data_ptr()), static_cast<const __nv_bfloat16*>(other.const_data_ptr()), n, a);
    } else {
      FlatAddInplaceKernel<__half><<<blocks, threads, 0, stream>>>(
          static_cast<__half*>(self.mutable_data_ptr()), static_cast<const __half*>(other.const_data_ptr()), n, a);
    }
    auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "NVIDIA TryAddInplace failed: ", cudaGetErrorString(err));
    return true;
  }

  // General strided / broadcast in-place add via TensorIterator + AddSubKernel
  if (!self.is_non_overlapping_and_dense()) {
    // TensorIterator checks overlap; safe for non-overlapping strided targets too
  }
  auto iter = at::TensorIteratorConfig()
                  .add_output(self)
                  .add_input(self)
                  .add_input(other)
                  .check_all_same_dtype(true)
                  .build();
  BinaryLayout layout{};
  const bool flat = iter.is_contiguous();
  const int64_t es = self.element_size();
  if (!flat && !FillBinaryLayout(iter, layout, es, es, es)) return false;
  void* pout = iter.data_ptr(0);
  const void* pa = iter.data_ptr(1);
  const void* pb = iter.data_ptr(2);
  if (is_flt) {
    const float a = alpha.toFloat();
    if (dt == at::kFloat) {
      if (flat) AddSubFloatKernel<float, false, true><<<blocks, threads, 0, stream>>>(static_cast<const float*>(pa), static_cast<const float*>(pb), static_cast<float*>(pout), n, a, layout);
      else AddSubFloatKernel<float, false, false><<<blocks, threads, 0, stream>>>(static_cast<const float*>(pa), static_cast<const float*>(pb), static_cast<float*>(pout), n, a, layout);
    } else if (dt == at::kBFloat16) {
      if (flat) AddSubFloatKernel<__nv_bfloat16, false, true><<<blocks, threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(pa), static_cast<const __nv_bfloat16*>(pb), static_cast<__nv_bfloat16*>(pout), n, a, layout);
      else AddSubFloatKernel<__nv_bfloat16, false, false><<<blocks, threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(pa), static_cast<const __nv_bfloat16*>(pb), static_cast<__nv_bfloat16*>(pout), n, a, layout);
    } else {
      if (flat) AddSubFloatKernel<__half, false, true><<<blocks, threads, 0, stream>>>(static_cast<const __half*>(pa), static_cast<const __half*>(pb), static_cast<__half*>(pout), n, a, layout);
      else AddSubFloatKernel<__half, false, false><<<blocks, threads, 0, stream>>>(static_cast<const __half*>(pa), static_cast<const __half*>(pb), static_cast<__half*>(pout), n, a, layout);
    }
  } else {
    const int64_t a = alpha.toLong();
    if (dt == at::kLong) {
      if (flat) AddSubIntKernel<int64_t, false, true><<<blocks, threads, 0, stream>>>(static_cast<const int64_t*>(pa), static_cast<const int64_t*>(pb), static_cast<int64_t*>(pout), n, a, layout);
      else AddSubIntKernel<int64_t, false, false><<<blocks, threads, 0, stream>>>(static_cast<const int64_t*>(pa), static_cast<const int64_t*>(pb), static_cast<int64_t*>(pout), n, a, layout);
    } else {
      if (flat) AddSubIntKernel<int32_t, false, true><<<blocks, threads, 0, stream>>>(static_cast<const int32_t*>(pa), static_cast<const int32_t*>(pb), static_cast<int32_t*>(pout), n, a, layout);
      else AddSubIntKernel<int32_t, false, false><<<blocks, threads, 0, stream>>>(static_cast<const int32_t*>(pa), static_cast<const int32_t*>(pb), static_cast<int32_t*>(pout), n, a, layout);
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryAddInplace strided failed: ", cudaGetErrorString(err));
  return true;
}


namespace {

enum class UnaryOp { Neg, Relu, Sqrt };

template <typename T, UnaryOp Op>
__global__ void FlatUnaryKernel(const T* __restrict__ in, T* __restrict__ out, int64_t n) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    float x = ToF32(in[i]);
    float y;
    if constexpr (Op == UnaryOp::Neg) y = -x;
    else if constexpr (Op == UnaryOp::Relu) y = (x > 0.0f) ? x : 0.0f;
    else y = sqrtf(x);
    out[i] = FromF32<T>(y);
  }
}

template <typename T>
__global__ void FlatIsFiniteKernel(const T* __restrict__ in, bool* __restrict__ out, int64_t n) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    out[i] = isfinite(ToF32(in[i]));
  }
}

template <typename T>
__global__ void FlatScalarMulInplaceKernel(T* __restrict__ self, int64_t n, float s) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    self[i] = FromF32<T>(ToF32(self[i]) * s);
  }
}

template <typename T>
__global__ void FlatScalarAddInplaceKernel(T* __restrict__ self, int64_t n, float s) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    self[i] = FromF32<T>(ToF32(self[i]) + s);
  }
}

template <typename T>
__global__ void FlatScalarDivKernel(const T* __restrict__ in, T* __restrict__ out, int64_t n, float s) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    out[i] = FromF32<T>(ToF32(in[i]) / s);
  }
}

template <typename T>
__global__ void FlatScalarDivInplaceKernel(T* __restrict__ self, int64_t n, float s) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    self[i] = FromF32<T>(ToF32(self[i]) / s);
  }
}

template <typename T, bool Flat>
__global__ void DivFloatKernel(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out,
    int64_t n, BinaryLayout layout) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    if constexpr (Flat) {
      out[i] = FromF32<T>(ToF32(a[i]) / ToF32(b[i]));
    } else {
      int64_t rem = i, ao = 0, bo = 0;
      for (int d = layout.ndim - 1; d >= 0; --d) {
        int64_t coord = rem % layout.sizes[d];
        rem /= layout.sizes[d];
        ao += coord * layout.a_strides[d];
        bo += coord * layout.b_strides[d];
      }
      out[i] = FromF32<T>(ToF32(a[ao]) / ToF32(b[bo]));
    }
  }
}

template <typename T, bool Flat>
__global__ void MaskedFillInplaceKernel(
    T* __restrict__ self, const bool* __restrict__ mask, T val,
    int64_t n, BinaryLayout layout) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    if constexpr (Flat) {
      if (mask[i]) self[i] = val;
    } else {
      int64_t rem = i, so = 0, mo = 0;
      for (int d = layout.ndim - 1; d >= 0; --d) {
        int64_t coord = rem % layout.sizes[d];
        rem /= layout.sizes[d];
        so += coord * layout.a_strides[d];
        mo += coord * layout.b_strides[d];
      }
      if (mask[mo]) self[so] = val;
    }
  }
}

template <typename T>
__global__ void FlatLerpInplaceScalarKernel(
    T* __restrict__ self, const T* __restrict__ end, int64_t n, float w) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    const float a = ToF32(self[i]);
    const float b = ToF32(end[i]);
    const float res = (w < 0.5f) ? (a + w * (b - a)) : (b - (b - a) * (1.0f - w));
    self[i] = FromF32<T>(res);
  }
}

template <typename T>
__global__ void FlatAddcmulInplaceKernel(
    T* __restrict__ self, const T* __restrict__ t1, const T* __restrict__ t2,
    int64_t n, float val) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    const float res = ToF32(self[i]) + val * (ToF32(t1[i]) * ToF32(t2[i]));
    self[i] = FromF32<T>(res);
  }
}

template <typename T>
__global__ void FlatAddcdivInplaceKernel(
    T* __restrict__ self, const T* __restrict__ t1, const T* __restrict__ t2,
    int64_t n, float val) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    const float res = ToF32(self[i]) + val * (ToF32(t1[i]) / ToF32(t2[i]));
    self[i] = FromF32<T>(res);
  }
}

bool IsSimpleFloatDense(const at::Tensor& t) {
  if (!t.defined() || !t.device().is_privateuseone() || t.layout() != at::kStrided ||
      t.is_neg() || t.has_names()) return false;
  const auto dt = t.scalar_type();
  return (dt == at::kFloat || dt == at::kBFloat16 || dt == at::kHalf) &&
         t.is_non_overlapping_and_dense();
}

template <UnaryOp Op>
at::Tensor RunSimpleUnary(const at::Tensor& self) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names()) return {};
  const auto dt = self.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) return {};
  auto x = self.is_non_overlapping_and_dense() ? self : self.contiguous();
  auto out = at::empty_strided(x.sizes(), x.strides(), x.options());
  const int64_t n = x.numel();
  if (n == 0) return out;
  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (dt == at::kFloat) {
    FlatUnaryKernel<float, Op><<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(x.const_data_ptr()), static_cast<float*>(out.mutable_data_ptr()), n);
  } else if (dt == at::kBFloat16) {
    FlatUnaryKernel<__nv_bfloat16, Op><<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.const_data_ptr()), static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n);
  } else {
    FlatUnaryKernel<__half, Op><<<blocks, threads, 0, stream>>>(
        static_cast<const __half*>(x.const_data_ptr()), static_cast<__half*>(out.mutable_data_ptr()), n);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA RunSimpleUnary failed: ", cudaGetErrorString(err));
  return out;
}

}  // namespace

bool TryMulScalarInplace(at::Tensor& self, const c10::Scalar& other) {
  if (!IsSimpleFloatDense(self) || other.isComplex()) return false;
  const int64_t n = self.numel();
  if (n == 0) return true;
  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  const float s = other.toFloat();
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  const auto dt = self.scalar_type();
  if (dt == at::kFloat) {
    FlatScalarMulInplaceKernel<float><<<blocks, threads, 0, stream>>>(static_cast<float*>(self.mutable_data_ptr()), n, s);
  } else if (dt == at::kBFloat16) {
    FlatScalarMulInplaceKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(self.mutable_data_ptr()), n, s);
  } else {
    FlatScalarMulInplaceKernel<__half><<<blocks, threads, 0, stream>>>(static_cast<__half*>(self.mutable_data_ptr()), n, s);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool TryAddScalarInplace(at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha) {
  if (!IsSimpleFloatDense(self) || other.isComplex() || alpha.isComplex()) return false;
  const int64_t n = self.numel();
  if (n == 0) return true;
  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  const float s = static_cast<float>(other.toDouble() * alpha.toDouble());
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  const auto dt = self.scalar_type();
  if (dt == at::kFloat) {
    FlatScalarAddInplaceKernel<float><<<blocks, threads, 0, stream>>>(static_cast<float*>(self.mutable_data_ptr()), n, s);
  } else if (dt == at::kBFloat16) {
    FlatScalarAddInplaceKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(self.mutable_data_ptr()), n, s);
  } else {
    FlatScalarAddInplaceKernel<__half><<<blocks, threads, 0, stream>>>(static_cast<__half*>(self.mutable_data_ptr()), n, s);
  }
  return cudaGetLastError() == cudaSuccess;
}

at::Tensor TrySubScalar(const at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha) {
  if (other.isComplex() || alpha.isComplex()) return {};
  return TryAddScalar(self, c10::Scalar(-other.toDouble() * alpha.toDouble()), c10::Scalar(1.0));
}

bool TrySubScalarInplace(at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha) {
  if (other.isComplex() || alpha.isComplex()) return false;
  return TryAddScalarInplace(self, c10::Scalar(-other.toDouble() * alpha.toDouble()), c10::Scalar(1.0));
}

at::Tensor TryDivScalar(const at::Tensor& self, const c10::Scalar& other) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names() || other.isComplex()) return {};
  const auto dt = self.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) return {};
  auto x = self.is_non_overlapping_and_dense() ? self : self.contiguous();
  auto out = at::empty_strided(x.sizes(), x.strides(), x.options());
  const int64_t n = x.numel();
  if (n == 0) return out;
  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  const float s = other.toFloat();
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (dt == at::kFloat) {
    FlatScalarDivKernel<float><<<blocks, threads, 0, stream>>>(static_cast<const float*>(x.const_data_ptr()), static_cast<float*>(out.mutable_data_ptr()), n, s);
  } else if (dt == at::kBFloat16) {
    FlatScalarDivKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.const_data_ptr()), static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n, s);
  } else {
    FlatScalarDivKernel<__half><<<blocks, threads, 0, stream>>>(static_cast<const __half*>(x.const_data_ptr()), static_cast<__half*>(out.mutable_data_ptr()), n, s);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryDivScalar failed: ", cudaGetErrorString(err));
  return out;
}

bool TryDivScalarInplace(at::Tensor& self, const c10::Scalar& other) {
  if (!IsSimpleFloatDense(self) || other.isComplex()) return false;
  const int64_t n = self.numel();
  if (n == 0) return true;
  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  const float s = other.toFloat();
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  const auto dt = self.scalar_type();
  if (dt == at::kFloat) {
    FlatScalarDivInplaceKernel<float><<<blocks, threads, 0, stream>>>(static_cast<float*>(self.mutable_data_ptr()), n, s);
  } else if (dt == at::kBFloat16) {
    FlatScalarDivInplaceKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(self.mutable_data_ptr()), n, s);
  } else {
    FlatScalarDivInplaceKernel<__half><<<blocks, threads, 0, stream>>>(static_cast<__half*>(self.mutable_data_ptr()), n, s);
  }
  return cudaGetLastError() == cudaSuccess;
}

at::Tensor TryDivTensor(const at::Tensor& self_in, const at::Tensor& other_in) {
  if (!self_in.defined() || !other_in.defined()) return {};
  if (other_in.dim() == 0 && other_in.is_cpu() && self_in.device().is_privateuseone()) {
    return TryDivScalar(self_in, other_in.item());
  }
  if (!self_in.device().is_privateuseone() || other_in.device() != self_in.device()) return {};
  if (self_in.layout() != at::kStrided || other_in.layout() != at::kStrided ||
      self_in.is_neg() || other_in.is_neg() || self_in.has_names() || other_in.has_names()) return {};
  const auto common = c10::promoteTypes(self_in.scalar_type(), other_in.scalar_type());
  if (common != at::kFloat && common != at::kBFloat16 && common != at::kHalf) return {};

  at::Tensor a = (self_in.scalar_type() == common) ? self_in : self_in.to(common);
  at::Tensor b = (other_in.scalar_type() == common) ? other_in : other_in.to(common);
  auto out_sizes = at::infer_size(a.sizes(), b.sizes());
  if (static_cast<int>(out_sizes.size()) > kMaxDims) return {};
  auto out = at::empty(out_sizes, a.options());
  const int64_t n = out.numel();
  if (n == 0) return out;

  const bool flat = a.sizes().equals(out_sizes) && b.sizes().equals(out_sizes) &&
                    a.is_contiguous() && b.is_contiguous();
  BinaryLayout layout{};
  if (!flat) {
    auto a_exp = a.expand(out_sizes);
    auto b_exp = b.expand(out_sizes);
    layout.ndim = static_cast<int>(out_sizes.size());
    for (int d = 0; d < layout.ndim; ++d) {
      layout.sizes[d] = out_sizes[d];
      layout.a_strides[d] = a_exp.stride(d);
      layout.b_strides[d] = b_exp.stride(d);
    }
    a = a_exp;
    b = b_exp;
  }
  const c10::OptionalDeviceGuard guard(a.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(a.device().index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (common == at::kFloat) {
    if (flat) DivFloatKernel<float, true><<<blocks, threads, 0, stream>>>(static_cast<const float*>(a.const_data_ptr()), static_cast<const float*>(b.const_data_ptr()), static_cast<float*>(out.mutable_data_ptr()), n, layout);
    else DivFloatKernel<float, false><<<blocks, threads, 0, stream>>>(static_cast<const float*>(a.const_data_ptr()), static_cast<const float*>(b.const_data_ptr()), static_cast<float*>(out.mutable_data_ptr()), n, layout);
  } else if (common == at::kBFloat16) {
    if (flat) DivFloatKernel<__nv_bfloat16, true><<<blocks, threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(a.const_data_ptr()), static_cast<const __nv_bfloat16*>(b.const_data_ptr()), static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n, layout);
    else DivFloatKernel<__nv_bfloat16, false><<<blocks, threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(a.const_data_ptr()), static_cast<const __nv_bfloat16*>(b.const_data_ptr()), static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n, layout);
  } else {
    if (flat) DivFloatKernel<__half, true><<<blocks, threads, 0, stream>>>(static_cast<const __half*>(a.const_data_ptr()), static_cast<const __half*>(b.const_data_ptr()), static_cast<__half*>(out.mutable_data_ptr()), n, layout);
    else DivFloatKernel<__half, false><<<blocks, threads, 0, stream>>>(static_cast<const __half*>(a.const_data_ptr()), static_cast<const __half*>(b.const_data_ptr()), static_cast<__half*>(out.mutable_data_ptr()), n, layout);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryDivTensor failed: ", cudaGetErrorString(err));
  return out;
}

at::Tensor TryNeg(const at::Tensor& self) { return RunSimpleUnary<UnaryOp::Neg>(self); }
at::Tensor TryRelu(const at::Tensor& self) { return RunSimpleUnary<UnaryOp::Relu>(self); }
at::Tensor TrySqrt(const at::Tensor& self) { return RunSimpleUnary<UnaryOp::Sqrt>(self); }

at::Tensor TryIsFinite(const at::Tensor& self) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names()) return {};
  const auto dt = self.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) return {};
  auto x = self.is_non_overlapping_and_dense() ? self : self.contiguous();
  auto out = at::empty_strided(x.sizes(), x.strides(), x.options().dtype(at::kBool));
  const int64_t n = x.numel();
  if (n == 0) return out;
  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (dt == at::kFloat) {
    FlatIsFiniteKernel<float><<<blocks, threads, 0, stream>>>(static_cast<const float*>(x.const_data_ptr()), static_cast<bool*>(out.mutable_data_ptr()), n);
  } else if (dt == at::kBFloat16) {
    FlatIsFiniteKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.const_data_ptr()), static_cast<bool*>(out.mutable_data_ptr()), n);
  } else {
    FlatIsFiniteKernel<__half><<<blocks, threads, 0, stream>>>(static_cast<const __half*>(x.const_data_ptr()), static_cast<bool*>(out.mutable_data_ptr()), n);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryIsFinite failed: ", cudaGetErrorString(err));
  return out;
}

bool TryMaskedFillInplace(at::Tensor& self, const at::Tensor& mask, const c10::Scalar& value) {
  if (!self.defined() || !mask.defined() || !self.device().is_privateuseone() ||
      mask.device() != self.device() || mask.scalar_type() != at::kBool ||
      self.layout() != at::kStrided || mask.layout() != at::kStrided ||
      self.is_neg() || self.has_names() || value.isComplex()) return false;
  const auto dt = self.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) return false;
  if (self.dim() > kMaxDims || mask.dim() > self.dim()) return false;
  auto out_sizes = at::infer_size(self.sizes(), mask.sizes());
  if (!self.sizes().equals(out_sizes)) return false;
  const int64_t n = self.numel();
  if (n == 0) return true;

  const bool flat = self.is_contiguous() && mask.is_contiguous() && mask.sizes().equals(self.sizes());
  BinaryLayout layout{};
  at::Tensor m_exp = mask;
  if (!flat) {
    m_exp = mask.expand(self.sizes());
    layout.ndim = static_cast<int>(self.dim());
    for (int d = 0; d < layout.ndim; ++d) {
      layout.sizes[d] = self.size(d);
      layout.a_strides[d] = self.stride(d);
      layout.b_strides[d] = m_exp.stride(d);
    }
  }
  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  const float fv = value.toFloat();
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (dt == at::kFloat) {
    if (flat) MaskedFillInplaceKernel<float, true><<<blocks, threads, 0, stream>>>(static_cast<float*>(self.mutable_data_ptr()), static_cast<const bool*>(m_exp.const_data_ptr()), fv, n, layout);
    else MaskedFillInplaceKernel<float, false><<<blocks, threads, 0, stream>>>(static_cast<float*>(self.mutable_data_ptr()), static_cast<const bool*>(m_exp.const_data_ptr()), fv, n, layout);
  } else if (dt == at::kBFloat16) {
    __nv_bfloat16 bv = __float2bfloat16(fv);
    if (flat) MaskedFillInplaceKernel<__nv_bfloat16, true><<<blocks, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(self.mutable_data_ptr()), static_cast<const bool*>(m_exp.const_data_ptr()), bv, n, layout);
    else MaskedFillInplaceKernel<__nv_bfloat16, false><<<blocks, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(self.mutable_data_ptr()), static_cast<const bool*>(m_exp.const_data_ptr()), bv, n, layout);
  } else {
    __half hv = __float2half(fv);
    if (flat) MaskedFillInplaceKernel<__half, true><<<blocks, threads, 0, stream>>>(static_cast<__half*>(self.mutable_data_ptr()), static_cast<const bool*>(m_exp.const_data_ptr()), hv, n, layout);
    else MaskedFillInplaceKernel<__half, false><<<blocks, threads, 0, stream>>>(static_cast<__half*>(self.mutable_data_ptr()), static_cast<const bool*>(m_exp.const_data_ptr()), hv, n, layout);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool TryLerpInplaceScalar(at::Tensor& self, const at::Tensor& end, const c10::Scalar& weight) {
  if (!IsSimpleFloatDense(self) || !IsSimpleFloatDense(end) || weight.isComplex()) return false;
  if (self.device() != end.device() || self.scalar_type() != end.scalar_type() ||
      !self.sizes().equals(end.sizes()) || !self.strides().equals(end.strides())) return false;
  const int64_t n = self.numel();
  if (n == 0) return true;
  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  const float w = weight.toFloat();
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  const auto dt = self.scalar_type();
  if (dt == at::kFloat) {
    FlatLerpInplaceScalarKernel<float><<<blocks, threads, 0, stream>>>(static_cast<float*>(self.mutable_data_ptr()), static_cast<const float*>(end.const_data_ptr()), n, w);
  } else if (dt == at::kBFloat16) {
    FlatLerpInplaceScalarKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(self.mutable_data_ptr()), static_cast<const __nv_bfloat16*>(end.const_data_ptr()), n, w);
  } else {
    FlatLerpInplaceScalarKernel<__half><<<blocks, threads, 0, stream>>>(static_cast<__half*>(self.mutable_data_ptr()), static_cast<const __half*>(end.const_data_ptr()), n, w);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool TryAddcmulInplace(at::Tensor& self, const at::Tensor& t1, const at::Tensor& t2, const c10::Scalar& value) {
  if (!IsSimpleFloatDense(self) || !IsSimpleFloatDense(t1) || !IsSimpleFloatDense(t2) || value.isComplex()) return false;
  if (self.device() != t1.device() || self.device() != t2.device() ||
      self.scalar_type() != t1.scalar_type() || self.scalar_type() != t2.scalar_type() ||
      !self.sizes().equals(t1.sizes()) || !self.sizes().equals(t2.sizes()) ||
      !self.strides().equals(t1.strides()) || !self.strides().equals(t2.strides())) return false;
  const int64_t n = self.numel();
  if (n == 0) return true;
  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  const float v = value.toFloat();
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  const auto dt = self.scalar_type();
  if (dt == at::kFloat) {
    FlatAddcmulInplaceKernel<float><<<blocks, threads, 0, stream>>>(static_cast<float*>(self.mutable_data_ptr()), static_cast<const float*>(t1.const_data_ptr()), static_cast<const float*>(t2.const_data_ptr()), n, v);
  } else if (dt == at::kBFloat16) {
    FlatAddcmulInplaceKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(self.mutable_data_ptr()), static_cast<const __nv_bfloat16*>(t1.const_data_ptr()), static_cast<const __nv_bfloat16*>(t2.const_data_ptr()), n, v);
  } else {
    FlatAddcmulInplaceKernel<__half><<<blocks, threads, 0, stream>>>(static_cast<__half*>(self.mutable_data_ptr()), static_cast<const __half*>(t1.const_data_ptr()), static_cast<const __half*>(t2.const_data_ptr()), n, v);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool TryAddcdivInplace(at::Tensor& self, const at::Tensor& t1, const at::Tensor& t2, const c10::Scalar& value) {
  if (!IsSimpleFloatDense(self) || !IsSimpleFloatDense(t1) || !IsSimpleFloatDense(t2) || value.isComplex()) return false;
  if (self.device() != t1.device() || self.device() != t2.device() ||
      self.scalar_type() != t1.scalar_type() || self.scalar_type() != t2.scalar_type() ||
      !self.sizes().equals(t1.sizes()) || !self.sizes().equals(t2.sizes()) ||
      !self.strides().equals(t1.strides()) || !self.strides().equals(t2.strides())) return false;
  const int64_t n = self.numel();
  if (n == 0) return true;
  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  const float v = value.toFloat();
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  const auto dt = self.scalar_type();
  if (dt == at::kFloat) {
    FlatAddcdivInplaceKernel<float><<<blocks, threads, 0, stream>>>(static_cast<float*>(self.mutable_data_ptr()), static_cast<const float*>(t1.const_data_ptr()), static_cast<const float*>(t2.const_data_ptr()), n, v);
  } else if (dt == at::kBFloat16) {
    FlatAddcdivInplaceKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(self.mutable_data_ptr()), static_cast<const __nv_bfloat16*>(t1.const_data_ptr()), static_cast<const __nv_bfloat16*>(t2.const_data_ptr()), n, v);
  } else {
    FlatAddcdivInplaceKernel<__half><<<blocks, threads, 0, stream>>>(static_cast<__half*>(self.mutable_data_ptr()), static_cast<const __half*>(t1.const_data_ptr()), static_cast<const __half*>(t2.const_data_ptr()), n, v);
  }
  return cudaGetLastError() == cudaSuccess;
}


// --- V6: TryRsubScalar, TryAll, TryIndexSelect, TrySumDim ---

template <typename T>
__global__ void FlatRsubScalarKernel(const T* __restrict__ a, T* __restrict__ out, int64_t n, float other, float alpha) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    out[i] = FromF32<T>(other - alpha * ToF32(a[i]));
  }
}

template <typename T>
__global__ void FlatIntRsubScalarKernel(const T* __restrict__ a, T* __restrict__ out, int64_t n, int64_t other, int64_t alpha) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    out[i] = static_cast<T>(other - alpha * static_cast<int64_t>(a[i]));
  }
}

at::Tensor TryRsubScalar(const at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names() || other.isComplex() || alpha.isComplex()) {
    return {};
  }
  const auto dt_in = self.scalar_type();
  const bool is_int_in = (dt_in == at::kLong || dt_in == at::kInt);
  const bool is_flt_in = (dt_in == at::kFloat || dt_in == at::kBFloat16 || dt_in == at::kHalf);
  if (!is_flt_in && !is_int_in) return {};
  at::Tensor src = self;
  auto dt = dt_in;
  if (is_int_in && (other.isFloatingPoint() || alpha.isFloatingPoint())) {
    src = self.to(at::kFloat);
    dt = at::kFloat;
  }
  if (!src.is_non_overlapping_and_dense()) src = src.contiguous();
  auto out = at::empty_strided(src.sizes(), src.strides(), src.options());
  const int64_t n = src.numel();
  if (n == 0) return out;
  const c10::OptionalDeviceGuard guard(src.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(src.device().index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (dt == at::kLong) {
    FlatIntRsubScalarKernel<int64_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int64_t*>(src.const_data_ptr()), static_cast<int64_t*>(out.mutable_data_ptr()),
        n, other.toLong(), alpha.toLong());
  } else if (dt == at::kInt) {
    FlatIntRsubScalarKernel<int32_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int32_t*>(src.const_data_ptr()), static_cast<int32_t*>(out.mutable_data_ptr()),
        n, other.toLong(), alpha.toLong());
  } else {
    const float o = other.toFloat(), al = alpha.toFloat();
    if (dt == at::kFloat) {
      FlatRsubScalarKernel<float><<<blocks, threads, 0, stream>>>(
          static_cast<const float*>(src.const_data_ptr()), static_cast<float*>(out.mutable_data_ptr()), n, o, al);
    } else if (dt == at::kBFloat16) {
      FlatRsubScalarKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(src.const_data_ptr()), static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n, o, al);
    } else {
      FlatRsubScalarKernel<__half><<<blocks, threads, 0, stream>>>(
          static_cast<const __half*>(src.const_data_ptr()), static_cast<__half*>(out.mutable_data_ptr()), n, o, al);
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryRsubScalar failed: ", cudaGetErrorString(err));
  return out;
}

template <typename T>
__global__ void AllTrueKernel(const T* __restrict__ x, uint8_t* __restrict__ out, int64_t n) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  bool ok = true;
  for (int64_t i = idx0; i < n; i += step) {
    if (x[i] == static_cast<T>(0)) {
      ok = false;
      break;
    }
  }
  if (!ok) {
    out[0] = 0;
  }
}

__global__ void AllTrueFloatKernel(const float* __restrict__ x, uint8_t* __restrict__ out, int64_t n) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  bool ok = true;
  for (int64_t i = idx0; i < n; i += step) {
    if (x[i] == 0.0f) {
      ok = false;
      break;
    }
  }
  if (!ok) {
    out[0] = 0;
  }
}

at::Tensor TryAll(const at::Tensor& self) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names()) {
    return {};
  }
  const auto dt = self.scalar_type();
  if (dt != at::kBool && dt != at::kByte && dt != at::kInt && dt != at::kLong && dt != at::kFloat) {
    return {};
  }
  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  auto out = at::empty({}, self.options().dtype(at::kBool));
  cudaMemsetAsync(out.mutable_data_ptr(), 1, 1, stream);
  const int64_t n = self.numel();
  if (n == 0) return out;
  auto x = self.is_non_overlapping_and_dense() ? self : self.contiguous();
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  auto* out_ptr = reinterpret_cast<uint8_t*>(out.mutable_data_ptr());
  if (dt == at::kBool || dt == at::kByte) {
    AllTrueKernel<uint8_t><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(x.const_data_ptr()), out_ptr, n);
  } else if (dt == at::kInt) {
    AllTrueKernel<int32_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int32_t*>(x.const_data_ptr()), out_ptr, n);
  } else if (dt == at::kLong) {
    AllTrueKernel<int64_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int64_t*>(x.const_data_ptr()), out_ptr, n);
  } else {
    AllTrueFloatKernel<<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(x.const_data_ptr()), out_ptr, n);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryAll failed: ", cudaGetErrorString(err));
  return out;
}

template <typename T, typename IdxT>
__global__ void IndexSelectKernel(
    const T* __restrict__ src,
    const IdxT* __restrict__ indices,
    T* __restrict__ dst,
    int64_t outer,
    int64_t dim_size,
    int64_t num_idx,
    int64_t inner) {
  const int64_t total = outer * num_idx * inner;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t ni = num_idx * inner;
  const int64_t di = dim_size * inner;
  for (int64_t pos = idx0; pos < total; pos += step) {
    const int64_t o = pos / ni;
    const int64_t rem = pos - o * ni;
    const int64_t k = rem / inner;
    const int64_t i = rem - k * inner;
    int64_t sel = static_cast<int64_t>(indices[k]);
    if (sel < 0) sel += dim_size;
    dst[pos] = src[o * di + sel * inner + i];
  }
}

at::Tensor TryIndexSelect(const at::Tensor& self, int64_t dim, const at::Tensor& index) {
  if (!self.defined() || !index.defined() || !self.device().is_privateuseone() ||
      index.device() != self.device() || self.layout() != at::kStrided ||
      index.layout() != at::kStrided || self.is_neg() || self.has_names() ||
      index.dim() > 1) {
    return {};
  }
  const auto idx_dt = index.scalar_type();
  if (idx_dt != at::kLong && idx_dt != at::kInt) return {};
  const int64_t es = self.element_size();
  if (es != 1 && es != 2 && es != 4 && es != 8) return {};
  if (self.dim() == 0) {
    if (index.numel() == 0) return at::empty({0}, self.options());
    return self.clone();
  }
  dim = at::maybe_wrap_dim(dim, self.dim());
  auto src = self.contiguous();
  auto idx_c = index.contiguous();
  const int64_t num_idx = idx_c.numel();
  std::vector<int64_t> out_sizes(src.sizes().begin(), src.sizes().end());
  out_sizes[dim] = num_idx;
  auto out = at::empty(out_sizes, src.options());
  const int64_t total = out.numel();
  if (total == 0) return out;
  int64_t outer = 1, inner = 1;
  for (int64_t d = 0; d < dim; ++d) outer *= src.size(d);
  for (int64_t d = dim + 1; d < src.dim(); ++d) inner *= src.size(d);
  const int64_t dim_size = src.size(dim);
  const c10::OptionalDeviceGuard guard(src.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(src.device().index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
  auto launch = [&](auto dummy_elem) {
    using E = decltype(dummy_elem);
    if (idx_dt == at::kLong) {
      IndexSelectKernel<E, int64_t><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const E*>(src.const_data_ptr()),
          static_cast<const int64_t*>(idx_c.const_data_ptr()),
          reinterpret_cast<E*>(out.mutable_data_ptr()),
          outer, dim_size, num_idx, inner);
    } else {
      IndexSelectKernel<E, int32_t><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const E*>(src.const_data_ptr()),
          static_cast<const int32_t*>(idx_c.const_data_ptr()),
          reinterpret_cast<E*>(out.mutable_data_ptr()),
          outer, dim_size, num_idx, inner);
    }
  };
  if (es == 1) launch(uint8_t{});
  else if (es == 2) launch(uint16_t{});
  else if (es == 4) launch(uint32_t{});
  else launch(uint64_t{});
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryIndexSelect failed: ", cudaGetErrorString(err));
  return out;
}

// --- Native CUDA Deterministic Sum Reduction (FP32 / INT64 accum) ---

template <typename T>
__device__ __forceinline__ float SumLoadFloat(const T* p, int64_t i) {
  return ToF32(p[i]);
}
template <>
__device__ __forceinline__ float SumLoadFloat<bool>(const bool* p, int64_t i) {
  return p[i] ? 1.0f : 0.0f;
}
template <>
__device__ __forceinline__ float SumLoadFloat<int64_t>(const int64_t* p, int64_t i) {
  return static_cast<float>(p[i]);
}
template <>
__device__ __forceinline__ float SumLoadFloat<int32_t>(const int32_t* p, int64_t i) {
  return static_cast<float>(p[i]);
}

template <typename T>
__device__ __forceinline__ int64_t SumLoadI64(const T* p, int64_t i) {
  return static_cast<int64_t>(p[i]);
}
template <>
__device__ __forceinline__ int64_t SumLoadI64<bool>(const bool* p, int64_t i) {
  return p[i] ? 1LL : 0LL;
}

template <typename OutT>
__device__ __forceinline__ OutT SumStoreFloat(float v) {
  return FromF32<OutT>(v);
}

template <typename AccT>
__device__ __forceinline__ AccT WarpReduceSum(AccT v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, offset);
  }
  return v;
}

template <typename InT, typename OutT>
__global__ void SumAllFloatStage1Kernel(const InT* __restrict__ in, float* __restrict__ partial, int64_t n) {
  __shared__ float smem[32];
  float acc = 0.0f;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    acc += SumLoadFloat(in, i);
  }
  acc = WarpReduceSum(acc);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = (blockDim.x + 31) >> 5;
    float v = (lane < nwarps) ? smem[lane] : 0.0f;
    v = WarpReduceSum(v);
    if (lane == 0) partial[blockIdx.x] = v;
  }
}

template <typename OutT>
__global__ void SumAllFloatStage2Kernel(const float* __restrict__ partial, OutT* __restrict__ out, int64_t n, float scale) {
  __shared__ float smem[32];
  float acc = 0.0f;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    acc += partial[i];
  }
  acc = WarpReduceSum(acc);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = (blockDim.x + 31) >> 5;
    float v = (lane < nwarps) ? smem[lane] : 0.0f;
    v = WarpReduceSum(v);
    if (lane == 0) out[0] = SumStoreFloat<OutT>(v * scale);
  }
}

template <typename InT, typename OutT>
__global__ void SumAllI64Stage1Kernel(const InT* __restrict__ in, int64_t* __restrict__ partial, int64_t n) {
  __shared__ int64_t smem[32];
  int64_t acc = 0;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    acc += SumLoadI64(in, i);
  }
  acc = WarpReduceSum(acc);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = (blockDim.x + 31) >> 5;
    int64_t v = (lane < nwarps) ? smem[lane] : 0;
    v = WarpReduceSum(v);
    if (lane == 0) partial[blockIdx.x] = v;
  }
}

template <typename OutT>
__global__ void SumAllI64Stage2Kernel(const int64_t* __restrict__ partial, OutT* __restrict__ out, int64_t n) {
  __shared__ int64_t smem[32];
  int64_t acc = 0;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    acc += partial[i];
  }
  acc = WarpReduceSum(acc);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = (blockDim.x + 31) >> 5;
    int64_t v = (lane < nwarps) ? smem[lane] : 0;
    v = WarpReduceSum(v);
    if (lane == 0) out[0] = static_cast<OutT>(v);
  }
}

template <typename InT, typename OutT>
__global__ void SumInnerFloatKernel(const InT* __restrict__ in, OutT* __restrict__ out, int64_t outer, int64_t reduce_len, float scale) {
  __shared__ float smem[32];
  for (int64_t row = blockIdx.x; row < outer; row += gridDim.x) {
    const InT* row_ptr = in + row * reduce_len;
    float acc = 0.0f;
    for (int64_t r = threadIdx.x; r < reduce_len; r += blockDim.x) {
      acc += SumLoadFloat(row_ptr, r);
    }
    acc = WarpReduceSum(acc);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
      const int nwarps = (blockDim.x + 31) >> 5;
      float v = (lane < nwarps) ? smem[lane] : 0.0f;
      v = WarpReduceSum(v);
      if (lane == 0) out[row] = SumStoreFloat<OutT>(v * scale);
    }
    __syncthreads();
  }
}

template <typename InT, typename OutT>
__global__ void SumInnerI64Kernel(const InT* __restrict__ in, OutT* __restrict__ out, int64_t outer, int64_t reduce_len) {
  __shared__ int64_t smem[32];
  for (int64_t row = blockIdx.x; row < outer; row += gridDim.x) {
    const InT* row_ptr = in + row * reduce_len;
    int64_t acc = 0;
    for (int64_t r = threadIdx.x; r < reduce_len; r += blockDim.x) {
      acc += SumLoadI64(row_ptr, r);
    }
    acc = WarpReduceSum(acc);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
      const int nwarps = (blockDim.x + 31) >> 5;
      int64_t v = (lane < nwarps) ? smem[lane] : 0;
      v = WarpReduceSum(v);
      if (lane == 0) out[row] = static_cast<OutT>(v);
    }
    __syncthreads();
  }
}

template <typename InT, typename OutT>
__global__ void SumNonInnerFloatKernel(
    const InT* __restrict__ in, OutT* __restrict__ out,
    int64_t outer, int64_t reduce_len, int64_t inner, float scale) {
  const int64_t total = outer * inner;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t ri = reduce_len * inner;
  for (int64_t pos = idx0; pos < total; pos += step) {
    const int64_t o = pos / inner;
    const int64_t i = pos - o * inner;
    const InT* base = in + o * ri + i;
    float acc = 0.0f;
    for (int64_t r = 0; r < reduce_len; ++r) {
      acc += SumLoadFloat(base, r * inner);
    }
    out[pos] = SumStoreFloat<OutT>(acc * scale);
  }
}

template <typename InT>
__global__ void SumNonInnerSplitKFloatStage1(
    const InT* __restrict__ in, float* __restrict__ partial,
    int64_t outer, int64_t reduce_len, int64_t inner, int64_t split_k) {
  const int64_t m = outer * inner;
  const int64_t sk = blockIdx.y;
  const int64_t r_start = (reduce_len * sk) / split_k;
  const int64_t r_end = (reduce_len * (sk + 1)) / split_k;
  const int64_t ri = reduce_len * inner;
  const int64_t pos0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t pos = pos0; pos < m; pos += step) {
    const int64_t o = pos / inner;
    const int64_t i = pos - o * inner;
    const InT* base = in + o * ri + i;
    float acc = 0.0f;
    for (int64_t r = r_start; r < r_end; ++r) {
      acc += SumLoadFloat(base, r * inner);
    }
    partial[sk * m + pos] = acc;
  }
}

template <typename OutT>
__global__ void SumNonInnerSplitKFloatStage2(
    const float* __restrict__ partial, OutT* __restrict__ out,
    int64_t m, int64_t split_k, float scale) {
  const int64_t pos0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t pos = pos0; pos < m; pos += step) {
    float acc = 0.0f;
    for (int64_t sk = 0; sk < split_k; ++sk) {
      acc += partial[sk * m + pos];
    }
    out[pos] = SumStoreFloat<OutT>(acc * scale);
  }
}

template <typename InT, typename OutT>
__global__ void SumNonInnerI64Kernel(
    const InT* __restrict__ in, OutT* __restrict__ out,
    int64_t outer, int64_t reduce_len, int64_t inner) {
  const int64_t total = outer * inner;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t ri = reduce_len * inner;
  for (int64_t pos = idx0; pos < total; pos += step) {
    const int64_t o = pos / inner;
    const int64_t i = pos - o * inner;
    const InT* base = in + o * ri + i;
    int64_t acc = 0;
    for (int64_t r = 0; r < reduce_len; ++r) {
      acc += SumLoadI64(base, r * inner);
    }
    out[pos] = static_cast<OutT>(acc);
  }
}

template <typename InT, typename OutT>
static void LaunchSumFloat(
    const InT* in_ptr, OutT* out_ptr, int64_t outer, int64_t reduce_len, int64_t inner,
    bool reduce_all, float scale, const at::TensorOptions& f32_opts, cudaStream_t stream) {
  constexpr int threads = 256;
  if (reduce_all) {
    const int64_t n = reduce_len;
    const int64_t nblocks = std::min<int64_t>(std::max<int64_t>(1, (n + threads * 4 - 1) / (threads * 4)), 1024);
    auto partial = at::empty({nblocks}, f32_opts);
    SumAllFloatStage1Kernel<InT, OutT><<<static_cast<int>(nblocks), threads, 0, stream>>>(
        in_ptr, static_cast<float*>(partial.mutable_data_ptr()), n);
    SumAllFloatStage2Kernel<OutT><<<1, threads, 0, stream>>>(
        static_cast<const float*>(partial.const_data_ptr()), out_ptr, nblocks, scale);
  } else if (inner == 1) {
    const int blocks = static_cast<int>(std::min<int64_t>(outer, 65535));
    const int t = (reduce_len <= 64) ? 64 : ((reduce_len <= 128) ? 128 : 256);
    SumInnerFloatKernel<InT, OutT><<<blocks, t, 0, stream>>>(in_ptr, out_ptr, outer, reduce_len, scale);
  } else {
    const int64_t m = outer * inner;
    if (m < 8192 && reduce_len >= 128) {
      const int64_t split_k = std::min<int64_t>(32, std::max<int64_t>(2, reduce_len / 32));
      auto partial = at::empty({split_k, m}, f32_opts);
      const int bx = static_cast<int>(std::min<int64_t>((m + threads - 1) / threads, 65535));
      dim3 grid(bx, static_cast<unsigned int>(split_k));
      SumNonInnerSplitKFloatStage1<InT><<<grid, threads, 0, stream>>>(
          in_ptr, static_cast<float*>(partial.mutable_data_ptr()), outer, reduce_len, inner, split_k);
      SumNonInnerSplitKFloatStage2<OutT><<<bx, threads, 0, stream>>>(
          static_cast<const float*>(partial.const_data_ptr()), out_ptr, m, split_k, scale);
    } else {
      const int blocks = static_cast<int>(std::min<int64_t>((m + threads - 1) / threads, 65535));
      SumNonInnerFloatKernel<InT, OutT><<<blocks, threads, 0, stream>>>(in_ptr, out_ptr, outer, reduce_len, inner, scale);
    }
  }
}

template <typename InT, typename OutT>
static void LaunchSumI64(
    const InT* in_ptr, OutT* out_ptr, int64_t outer, int64_t reduce_len, int64_t inner,
    bool reduce_all, const at::TensorOptions& i64_opts, cudaStream_t stream) {
  constexpr int threads = 256;
  if (reduce_all) {
    const int64_t n = reduce_len;
    const int64_t nblocks = std::min<int64_t>(std::max<int64_t>(1, (n + threads * 4 - 1) / (threads * 4)), 1024);
    auto partial = at::empty({nblocks}, i64_opts);
    SumAllI64Stage1Kernel<InT, OutT><<<static_cast<int>(nblocks), threads, 0, stream>>>(
        in_ptr, static_cast<int64_t*>(partial.mutable_data_ptr()), n);
    SumAllI64Stage2Kernel<OutT><<<1, threads, 0, stream>>>(
        static_cast<const int64_t*>(partial.const_data_ptr()), out_ptr, nblocks);
  } else if (inner == 1) {
    const int blocks = static_cast<int>(std::min<int64_t>(outer, 65535));
    const int t = (reduce_len <= 64) ? 64 : ((reduce_len <= 128) ? 128 : 256);
    SumInnerI64Kernel<InT, OutT><<<blocks, t, 0, stream>>>(in_ptr, out_ptr, outer, reduce_len);
  } else {
    const int64_t m = outer * inner;
    const int blocks = static_cast<int>(std::min<int64_t>((m + threads - 1) / threads, 65535));
    SumNonInnerI64Kernel<InT, OutT><<<blocks, threads, 0, stream>>>(in_ptr, out_ptr, outer, reduce_len, inner);
  }
}

static at::Tensor TrySumOrMeanDimImpl(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim_opt,
    bool keepdim,
    std::optional<at::ScalarType> dtype_opt,
    bool is_mean) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names()) {
    return {};
  }
  const auto in_dt = self.scalar_type();
  const bool in_flt = (in_dt == at::kFloat || in_dt == at::kBFloat16 || in_dt == at::kHalf);
  const bool in_int = (in_dt == at::kLong || in_dt == at::kInt || in_dt == at::kBool);
  if (!in_flt && !in_int) return {};

  at::ScalarType out_dt = in_dt;
  if (dtype_opt.has_value()) {
    out_dt = *dtype_opt;
  } else if (is_mean) {
    if (!in_flt) return {};
  } else if (in_int) {
    out_dt = at::kLong;
  }
  const bool out_flt = (out_dt == at::kFloat || out_dt == at::kBFloat16 || out_dt == at::kHalf);
  const bool out_int = (out_dt == at::kLong || out_dt == at::kInt);
  if (!out_flt && !out_int) return {};
  if (is_mean && !out_flt) return {};
  if (in_flt && out_int) return {};

  const int64_t ndim = self.dim();
  std::vector<bool> reduce_mask(ndim, false);
  bool reduce_all = false;
  if (!dim_opt.has_value() || dim_opt->empty()) {
    reduce_all = true;
    std::fill(reduce_mask.begin(), reduce_mask.end(), true);
  } else {
    for (int64_t d : *dim_opt) {
      int64_t wd = at::maybe_wrap_dim(d, ndim);
      reduce_mask[wd] = true;
    }
    reduce_all = true;
    for (bool m : reduce_mask) if (!m) { reduce_all = false; break; }
  }

  std::vector<int64_t> out_sizes;
  for (int64_t d = 0; d < ndim; ++d) {
    if (reduce_mask[d]) {
      if (keepdim) out_sizes.push_back(1);
    } else {
      out_sizes.push_back(self.size(d));
    }
  }

  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  auto out = at::empty(out_sizes, self.options().dtype(out_dt));
  if (out.numel() == 0) return out;
  if (self.numel() == 0) {
    if (is_mean) return {};  // let fallback produce NaN for empty mean
    cudaMemsetAsync(out.mutable_data_ptr(), 0, static_cast<size_t>(out.numel()) * out.element_size(), stream);
    return out;
  }

  at::Tensor src;
  int64_t outer = 1, reduce_len = 1, inner = 1;
  if (reduce_all) {
    src = self.is_non_overlapping_and_dense() ? self : self.contiguous();
    reduce_len = src.numel();
  } else {
    // Check if reduced dims form a single contiguous block [first_r .. last_r]
    int64_t first_r = -1, last_r = -1;
    bool contiguous_r = true;
    for (int64_t d = 0; d < ndim; ++d) {
      if (reduce_mask[d]) {
        if (first_r == -1) first_r = d;
        else if (d != last_r + 1) contiguous_r = false;
        last_r = d;
      }
    }
    if (contiguous_r) {
      src = self.contiguous();
      for (int64_t d = 0; d < first_r; ++d) outer *= src.size(d);
      for (int64_t d = first_r; d <= last_r; ++d) reduce_len *= src.size(d);
      for (int64_t d = last_r + 1; d < ndim; ++d) inner *= src.size(d);
    } else {
      std::vector<int64_t> perm;
      perm.reserve(ndim);
      for (int64_t d = 0; d < ndim; ++d) if (!reduce_mask[d]) { perm.push_back(d); outer *= self.size(d); }
      for (int64_t d = 0; d < ndim; ++d) if (reduce_mask[d]) { perm.push_back(d); reduce_len *= self.size(d); }
      src = self.permute(perm).contiguous();
      inner = 1;
    }
  }

  if (out_flt) {
    const float scale = is_mean ? (1.0f / static_cast<float>(reduce_len)) : 1.0f;
    const auto f32_opts = self.options().dtype(at::kFloat);
    auto dispatch_out = [&](auto in_tag) {
      using InT = decltype(in_tag);
      const InT* in_p = reinterpret_cast<const InT*>(src.const_data_ptr());
      if (out_dt == at::kFloat) {
        LaunchSumFloat<InT, float>(in_p, static_cast<float*>(out.mutable_data_ptr()), outer, reduce_len, inner, reduce_all, scale, f32_opts, stream);
      } else if (out_dt == at::kBFloat16) {
        LaunchSumFloat<InT, __nv_bfloat16>(in_p, static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), outer, reduce_len, inner, reduce_all, scale, f32_opts, stream);
      } else {
        LaunchSumFloat<InT, __half>(in_p, static_cast<__half*>(out.mutable_data_ptr()), outer, reduce_len, inner, reduce_all, scale, f32_opts, stream);
      }
    };
    if (in_dt == at::kFloat) dispatch_out(float{});
    else if (in_dt == at::kBFloat16) dispatch_out(__nv_bfloat16{});
    else if (in_dt == at::kHalf) dispatch_out(__half{});
    else if (in_dt == at::kLong) dispatch_out(int64_t{});
    else if (in_dt == at::kInt) dispatch_out(int32_t{});
    else dispatch_out(bool{});
  } else {
    const auto i64_opts = self.options().dtype(at::kLong);
    auto dispatch_out = [&](auto in_tag) {
      using InT = decltype(in_tag);
      const InT* in_p = reinterpret_cast<const InT*>(src.const_data_ptr());
      if (out_dt == at::kLong) {
        LaunchSumI64<InT, int64_t>(in_p, static_cast<int64_t*>(out.mutable_data_ptr()), outer, reduce_len, inner, reduce_all, i64_opts, stream);
      } else {
        LaunchSumI64<InT, int32_t>(in_p, static_cast<int32_t*>(out.mutable_data_ptr()), outer, reduce_len, inner, reduce_all, i64_opts, stream);
      }
    };
    if (in_dt == at::kLong) dispatch_out(int64_t{});
    else if (in_dt == at::kInt) dispatch_out(int32_t{});
    else dispatch_out(bool{});
  }

  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TrySumOrMeanDim failed: ", cudaGetErrorString(err));
  return out;
}

at::Tensor TrySumDim(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim_opt,
    bool keepdim,
    std::optional<at::ScalarType> dtype_opt) {
  return TrySumOrMeanDimImpl(self, dim_opt, keepdim, dtype_opt, false);
}

at::Tensor TryMeanDim(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim_opt,
    bool keepdim,
    std::optional<at::ScalarType> dtype_opt) {
  return TrySumOrMeanDimImpl(self, dim_opt, keepdim, dtype_opt, true);
}


// --- V7: TrySilu, TryBitwiseAnd, TryBitwiseOr, TryCompareTensor, TryCompareScalar ---


// Helper: detect if tensor is 2D-collapsible [rows, cols] with stride(last)==1 and uniform row stride
static bool IsRowStrided2D(const at::Tensor& t, int64_t& rows, int64_t& cols, int64_t& row_stride) {
  const int64_t nd = t.dim();
  if (nd < 2 || t.stride(nd - 1) != 1) return false;
  cols = t.size(nd - 1);
  row_stride = t.stride(nd - 2);
  if (row_stride < cols) return false;
  rows = t.size(nd - 2);
  int64_t expected = rows * row_stride;
  for (int64_t d = nd - 3; d >= 0; --d) {
    if (t.size(d) > 1 && t.stride(d) != expected) return false;
    rows *= t.size(d);
    expected *= t.size(d);
  }
  return true;
}

__global__ void SiluBf16Vec8RowKernel(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
    int64_t rows, int64_t cols_vec, int64_t x_row_stride_vec) {
  const int64_t total = rows * cols_vec;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  uint4* ov = reinterpret_cast<uint4*>(out);
  for (int64_t pos = idx0; pos < total; pos += step) {
    const int64_t r = pos / cols_vec;
    const int64_t c = pos - r * cols_vec;
    uint4 v = xv[r * x_row_stride_vec + c];
    __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float f = __bfloat162float(p[k]);
      p[k] = __float2bfloat16(f / (1.0f + __expf(-f)));
    }
    ov[pos] = v;
  }
}

__global__ void SiluF32Vec4RowKernel(
    const float* __restrict__ x, float* __restrict__ out,
    int64_t rows, int64_t cols_vec, int64_t x_row_stride_vec) {
  const int64_t total = rows * cols_vec;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const float4* xv = reinterpret_cast<const float4*>(x);
  float4* ov = reinterpret_cast<float4*>(out);
  for (int64_t pos = idx0; pos < total; pos += step) {
    const int64_t r = pos / cols_vec;
    const int64_t c = pos - r * cols_vec;
    float4 v = xv[r * x_row_stride_vec + c];
    v.x = v.x / (1.0f + expf(-v.x));
    v.y = v.y / (1.0f + expf(-v.y));
    v.z = v.z / (1.0f + expf(-v.z));
    v.w = v.w / (1.0f + expf(-v.w));
    ov[pos] = v;
  }
}

template <typename T>
__global__ void FlatSiluKernel(const T* __restrict__ x, T* __restrict__ out, int64_t n) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    const float v = ToF32(x[i]);
    out[i] = FromF32<T>(v / (1.0f + expf(-v)));
  }
}

at::Tensor TrySilu(const at::Tensor& self) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names()) {
    return {};
  }
  const auto dt = self.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) return {};
  const int64_t n = self.numel();
  if (n == 0) return at::empty_like(self);
  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  constexpr int threads = 256;

  // Zero-copy vectorized fast path for contiguous OR 2D-row-strided (e.g., SwiGLU chunk(2, dim=-1))!
  int64_t rows = 1, cols = n, row_stride = n;
  const bool row_ok = self.is_contiguous() || IsRowStrided2D(self, rows, cols, row_stride);
  if (row_ok && (dt == at::kBFloat16 || dt == at::kFloat)) {
    const int vec = (dt == at::kBFloat16) ? 8 : 4;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(self.const_data_ptr());
    if ((cols % vec == 0) && (row_stride % vec == 0) && (pa % 16 == 0)) {
      auto out = at::empty(self.sizes(), self.options());
      const int64_t total_vec = rows * (cols / vec);
      const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
      if (dt == at::kBFloat16) {
        SiluBf16Vec8RowKernel<<<blocks, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(self.const_data_ptr()),
            static_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
            rows, cols / 8, row_stride / 8);
      } else {
        SiluF32Vec4RowKernel<<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(self.const_data_ptr()),
            static_cast<float*>(out.mutable_data_ptr()),
            rows, cols / 4, row_stride / 4);
      }
      auto err = cudaGetLastError();
      TORCH_CHECK(err == cudaSuccess, "NVIDIA TrySilu vec failed: ", cudaGetErrorString(err));
      return out;
    }
  }

  at::Tensor x = self.is_non_overlapping_and_dense() ? self : self.contiguous();
  auto out = at::empty_strided(x.sizes(), x.strides(), x.options());
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (dt == at::kFloat) {
    FlatSiluKernel<float><<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(x.const_data_ptr()), static_cast<float*>(out.mutable_data_ptr()), n);
  } else if (dt == at::kBFloat16) {
    FlatSiluKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.const_data_ptr()), static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n);
  } else {
    FlatSiluKernel<__half><<<blocks, threads, 0, stream>>>(
        static_cast<const __half*>(x.const_data_ptr()), static_cast<__half*>(out.mutable_data_ptr()), n);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TrySilu failed: ", cudaGetErrorString(err));
  return out;
}

template <typename T, bool IsOr, bool Flat>
__global__ void BitwiseBinKernel(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out,
    int64_t n, BinaryLayout layout) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    if constexpr (Flat) {
      if constexpr (IsOr) out[i] = static_cast<T>(a[i] | b[i]);
      else out[i] = static_cast<T>(a[i] & b[i]);
    } else {
      int64_t rem = i, oa = 0, ob = 0, oo = 0;
      for (int d = 0; d < layout.ndim; ++d) {
        const int64_t sz = layout.sizes[d];
        const int64_t coord = rem % sz;
        rem /= sz;
        oo += coord * layout.out_strides[d];
        oa += coord * layout.a_strides[d];
        ob += coord * layout.b_strides[d];
      }
      if constexpr (IsOr) out[oo] = static_cast<T>(a[oa] | b[ob]);
      else out[oo] = static_cast<T>(a[oa] & b[ob]);
    }
  }
}

template <bool IsOr>
at::Tensor TryBitwiseImpl(const at::Tensor& self_in, const at::Tensor& other_in) {
  if (!self_in.defined() || !other_in.defined() || !self_in.device().is_privateuseone() ||
      other_in.device() != self_in.device() || self_in.layout() != at::kStrided ||
      other_in.layout() != at::kStrided || self_in.is_neg() || other_in.is_neg() ||
      self_in.has_names() || other_in.has_names()) {
    return {};
  }
  const auto dt_l = self_in.scalar_type(), dt_r = other_in.scalar_type();
  const auto dt = (dt_l == dt_r) ? dt_l : c10::promoteTypes(dt_l, dt_r);
  if (dt != at::kBool && dt != at::kByte && dt != at::kInt && dt != at::kLong) return {};
  at::Tensor left = (dt_l == dt) ? self_in : self_in.to(dt);
  at::Tensor right = (dt_r == dt) ? other_in : other_in.to(dt);
  const c10::OptionalDeviceGuard guard(left.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(left.device().index()));
  at::Tensor output;
  auto iter = at::TensorIterator::binary_op(output, left, right);
  output = iter.output();
  const int64_t n = output.numel();
  if (n == 0) return output;
  BinaryLayout layout{};
  const bool flat = iter.is_contiguous();
  const int64_t es = left.element_size();
  if (!flat && !FillBinaryLayout(iter, layout, es, es, es)) return {};
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  void* po = iter.data_ptr(0);
  const void* pa = iter.data_ptr(1);
  const void* pb = iter.data_ptr(2);
  auto launch = [&](auto tag) {
    using T = decltype(tag);
    if (flat) BitwiseBinKernel<T, IsOr, true><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const T*>(pa), reinterpret_cast<const T*>(pb), reinterpret_cast<T*>(po), n, layout);
    else BitwiseBinKernel<T, IsOr, false><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const T*>(pa), reinterpret_cast<const T*>(pb), reinterpret_cast<T*>(po), n, layout);
  };
  if (dt == at::kBool || dt == at::kByte) launch(uint8_t{});
  else if (dt == at::kInt) launch(int32_t{});
  else launch(int64_t{});
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryBitwise failed: ", cudaGetErrorString(err));
  return output;
}

at::Tensor TryBitwiseAnd(const at::Tensor& self, const at::Tensor& other) {
  return TryBitwiseImpl<false>(self, other);
}
at::Tensor TryBitwiseOr(const at::Tensor& self, const at::Tensor& other) {
  return TryBitwiseImpl<true>(self, other);
}

template <typename T>
__device__ __forceinline__ bool EvalCmp(T a, T b, int op) {
  if (op == 0) return a == b;
  if (op == 1) return a != b;
  if (op == 2) return a < b;
  if (op == 3) return a <= b;
  if (op == 4) return a > b;
  return a >= b;
}

template <typename T, bool IsFloatLoad, bool Flat>
__global__ void CompareTensorKernel(
    const T* __restrict__ a, const T* __restrict__ b, uint8_t* __restrict__ out,
    int64_t n, int op, BinaryLayout layout) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    int64_t oa = i, ob = i, oo = i;
    if constexpr (!Flat) {
      int64_t rem = i;
      oa = 0; ob = 0; oo = 0;
      for (int d = 0; d < layout.ndim; ++d) {
        const int64_t sz = layout.sizes[d];
        const int64_t coord = rem % sz;
        rem /= sz;
        oo += coord * layout.out_strides[d];
        oa += coord * layout.a_strides[d];
        ob += coord * layout.b_strides[d];
      }
    }
    bool r;
    if constexpr (IsFloatLoad) {
      r = EvalCmp<float>(ToF32(a[oa]), ToF32(b[ob]), op);
    } else {
      r = EvalCmp<T>(a[oa], b[ob], op);
    }
    out[oo] = r ? 1 : 0;
  }
}

template <typename T, bool IsFloatLoad, typename ScalarT>
__global__ void CompareScalarKernel(
    const T* __restrict__ a, uint8_t* __restrict__ out,
    int64_t n, ScalarT s, int op) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    bool r;
    if constexpr (IsFloatLoad) {
      r = EvalCmp<float>(ToF32(a[i]), static_cast<float>(s), op);
    } else {
      r = EvalCmp<ScalarT>(static_cast<ScalarT>(a[i]), s, op);
    }
    out[i] = r ? 1 : 0;
  }
}

at::Tensor TryCompareScalar(const at::Tensor& self, const c10::Scalar& other, CmpOp op) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names() || other.isComplex()) {
    return {};
  }
  const auto dt = self.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf &&
      dt != at::kLong && dt != at::kInt && dt != at::kBool && dt != at::kByte) {
    return {};
  }
  at::Tensor x = self.is_non_overlapping_and_dense() ? self : self.contiguous();
  auto out = at::empty_strided(x.sizes(), x.strides(), x.options().dtype(at::kBool));
  const int64_t n = x.numel();
  if (n == 0) return out;
  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  auto* po = reinterpret_cast<uint8_t*>(out.mutable_data_ptr());
  const int op_i = static_cast<int>(op);
  if (dt == at::kFloat) {
    CompareScalarKernel<float, true, float><<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(x.const_data_ptr()), po, n, other.toFloat(), op_i);
  } else if (dt == at::kBFloat16) {
    CompareScalarKernel<__nv_bfloat16, true, float><<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.const_data_ptr()), po, n, other.toFloat(), op_i);
  } else if (dt == at::kHalf) {
    CompareScalarKernel<__half, true, float><<<blocks, threads, 0, stream>>>(
        static_cast<const __half*>(x.const_data_ptr()), po, n, other.toFloat(), op_i);
  } else if (other.isFloatingPoint()) {
    // Int/bool tensor compared to float scalar: promote to double/float
    auto xf = x.to(at::kFloat);
    CompareScalarKernel<float, true, float><<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(xf.const_data_ptr()), po, n, other.toFloat(), op_i);
  } else if (dt == at::kLong) {
    CompareScalarKernel<int64_t, false, int64_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int64_t*>(x.const_data_ptr()), po, n, other.toLong(), op_i);
  } else if (dt == at::kInt) {
    CompareScalarKernel<int32_t, false, int64_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int32_t*>(x.const_data_ptr()), po, n, other.toLong(), op_i);
  } else {
    CompareScalarKernel<uint8_t, false, int64_t><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(x.const_data_ptr()), po, n, other.toLong(), op_i);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryCompareScalar failed: ", cudaGetErrorString(err));
  return out;
}

at::Tensor TryCompareTensor(const at::Tensor& self_in, const at::Tensor& other_in, CmpOp op) {
  if (!self_in.defined() || !other_in.defined() || self_in.layout() != at::kStrided ||
      other_in.layout() != at::kStrided || self_in.is_neg() || other_in.is_neg() ||
      self_in.has_names() || other_in.has_names()) {
    return {};
  }
  if (other_in.dim() == 0 && other_in.is_cpu() && self_in.device().is_privateuseone()) {
    return TryCompareScalar(self_in, ReadCpuScalarFast(other_in), op);
  }
  if (self_in.dim() == 0 && self_in.is_cpu() && other_in.device().is_privateuseone()) {
    CmpOp flipped = op;
    if (op == CmpOp::Lt) flipped = CmpOp::Gt;
    else if (op == CmpOp::Le) flipped = CmpOp::Ge;
    else if (op == CmpOp::Gt) flipped = CmpOp::Lt;
    else if (op == CmpOp::Ge) flipped = CmpOp::Le;
    return TryCompareScalar(other_in, ReadCpuScalarFast(self_in), flipped);
  }
  if (!self_in.device().is_privateuseone() || other_in.device() != self_in.device()) return {};
  const auto dt_l = self_in.scalar_type(), dt_r = other_in.scalar_type();
  const auto dt = (dt_l == dt_r) ? dt_l : c10::promoteTypes(dt_l, dt_r);
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf &&
      dt != at::kLong && dt != at::kInt && dt != at::kBool && dt != at::kByte) {
    return {};
  }
  at::Tensor left = (dt_l == dt) ? self_in : self_in.to(dt);
  at::Tensor right = (dt_r == dt) ? other_in : other_in.to(dt);
  const c10::OptionalDeviceGuard guard(left.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(left.device().index()));
  at::Tensor output;
  auto iter = at::TensorIterator::comparison_op(output, left, right);
  output = iter.output();
  const int64_t n = output.numel();
  if (n == 0) return output;
  BinaryLayout layout{};
  const bool flat = iter.is_contiguous();
  const int64_t es = left.element_size();
  if (!flat && !FillBinaryLayout(iter, layout, 1, es, es)) return {};
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  auto* po = reinterpret_cast<uint8_t*>(iter.data_ptr(0));
  const void* pa = iter.data_ptr(1);
  const void* pb = iter.data_ptr(2);
  const int op_i = static_cast<int>(op);
  auto launch_flt = [&](auto tag) {
    using T = decltype(tag);
    if (flat) CompareTensorKernel<T, true, true><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const T*>(pa), reinterpret_cast<const T*>(pb), po, n, op_i, layout);
    else CompareTensorKernel<T, true, false><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const T*>(pa), reinterpret_cast<const T*>(pb), po, n, op_i, layout);
  };
  auto launch_int = [&](auto tag) {
    using T = decltype(tag);
    if (flat) CompareTensorKernel<T, false, true><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const T*>(pa), reinterpret_cast<const T*>(pb), po, n, op_i, layout);
    else CompareTensorKernel<T, false, false><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const T*>(pa), reinterpret_cast<const T*>(pb), po, n, op_i, layout);
  };
  if (dt == at::kFloat) launch_flt(float{});
  else if (dt == at::kBFloat16) launch_flt(__nv_bfloat16{});
  else if (dt == at::kHalf) launch_flt(__half{});
  else if (dt == at::kLong) launch_int(int64_t{});
  else if (dt == at::kInt) launch_int(int32_t{});
  else launch_int(uint8_t{});
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryCompareTensor failed: ", cudaGetErrorString(err));
  return output;
}


__global__ void WrapNegativeIndexKernel(
    const int64_t* __restrict__ in, int64_t* __restrict__ out,
    int64_t n, int64_t extent) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    int64_t v = in[i];
    if (v < 0) v += extent;
    out[i] = v;
  }
}

at::Tensor TryWrapNegativeIndex(const at::Tensor& index, int64_t extent, bool allow_negative) {
  if (!index.defined() || !index.device().is_privateuseone()) return {};
  auto positions = (index.scalar_type() == at::kLong && index.is_contiguous())
      ? index
      : index.to(at::kLong).contiguous();
  const int64_t n = positions.numel();
  if (n == 0 || !allow_negative) return positions;
  auto out = at::empty_like(positions);
  const c10::OptionalDeviceGuard guard(positions.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(positions.device().index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  WrapNegativeIndexKernel<<<blocks, threads, 0, stream>>>(
      static_cast<const int64_t*>(positions.const_data_ptr()),
      static_cast<int64_t*>(out.mutable_data_ptr()),
      n, extent);
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryWrapNegativeIndex failed: ", cudaGetErrorString(err));
  return out;
}


// --- V10: Vectorized SiluBwd, FastMul (SwiGLU), PowScalar, Rsqrt, Exp, Sigmoid ---

__global__ void SiluBwdBf16Vec8RowKernel(
    const uint4* __restrict__ go, const uint4* __restrict__ x, uint4* __restrict__ out,
    int64_t rows, int64_t cols_vec, int64_t go_rs_vec, int64_t x_rs_vec) {
  const int64_t total = rows * cols_vec;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t pos = idx0; pos < total; pos += step) {
    const int64_t r = pos / cols_vec;
    const int64_t c = pos - r * cols_vec;
    uint4 gv = go[r * go_rs_vec + c];
    uint4 xv = x[r * x_rs_vec + c];
    __nv_bfloat16* gp = reinterpret_cast<__nv_bfloat16*>(&gv);
    __nv_bfloat16* xp = reinterpret_cast<__nv_bfloat16*>(&xv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float fx = __bfloat162float(xp[k]);
      float fg = __bfloat162float(gp[k]);
      float sig = 1.0f / (1.0f + __expf(-fx));
      xp[k] = __float2bfloat16(fg * sig * (1.0f + fx * (1.0f - sig)));
    }
    out[pos] = xv;
  }
}

void LaunchSiluBwdBf16Vec8(
    const void* go, const void* x, void* out,
    int64_t rows, int64_t cols_vec, int64_t go_rs_vec, int64_t x_rs_vec, cudaStream_t stream) {
  constexpr int threads = 256;
  const int64_t total = rows * cols_vec;
  const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
  SiluBwdBf16Vec8RowKernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(go), reinterpret_cast<const uint4*>(x),
      reinterpret_cast<uint4*>(out), rows, cols_vec, go_rs_vec, x_rs_vec);
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA SiluBwdBf16Vec8 failed: ", cudaGetErrorString(err));
}

__global__ void MulBf16Vec8RowKernel(
    const uint4* __restrict__ a, const uint4* __restrict__ b, uint4* __restrict__ out,
    int64_t rows, int64_t cols_vec, int64_t a_rs_vec, int64_t b_rs_vec) {
  const int64_t total = rows * cols_vec;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t pos = idx0; pos < total; pos += step) {
    const int64_t r = pos / cols_vec;
    const int64_t c = pos - r * cols_vec;
    uint4 av = a[r * a_rs_vec + c];
    uint4 bv = b[r * b_rs_vec + c];
    __nv_bfloat162* ap = reinterpret_cast<__nv_bfloat162*>(&av);
    __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&bv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      ap[k] = __hmul2(ap[k], bp[k]);
    }
    out[pos] = av;
  }
}

__global__ void MulF32Vec4RowKernel(
    const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ out,
    int64_t rows, int64_t cols_vec, int64_t a_rs_vec, int64_t b_rs_vec) {
  const int64_t total = rows * cols_vec;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t pos = idx0; pos < total; pos += step) {
    const int64_t r = pos / cols_vec;
    const int64_t c = pos - r * cols_vec;
    float4 av = a[r * a_rs_vec + c];
    float4 bv = b[r * b_rs_vec + c];
    out[pos] = make_float4(av.x * bv.x, av.y * bv.y, av.z * bv.z, av.w * bv.w);
  }
}

at::Tensor TryFastMul(const at::Tensor& left, const at::Tensor& right) {
  if (!left.defined() || !right.defined() || !left.device().is_privateuseone() ||
      right.device() != left.device() || left.scalar_type() != right.scalar_type() ||
      !left.sizes().equals(right.sizes()) || left.layout() != at::kStrided ||
      right.layout() != at::kStrided || left.is_neg() || right.is_neg() ||
      left.has_names() || right.has_names()) {
    return {};
  }
  const auto dt = left.scalar_type();
  if (dt != at::kBFloat16 && dt != at::kFloat) return {};
  const int64_t n = left.numel();
  if (n == 0) return at::empty(left.sizes(), left.options());
  int64_t ar = 1, ac = n, as = n;
  int64_t br = 1, bc = n, bs = n;
  const bool a_ok = left.is_contiguous() || IsRowStrided2D(left, ar, ac, as);
  const bool b_ok = right.is_contiguous() || IsRowStrided2D(right, br, bc, bs);
  if (!a_ok || !b_ok) return {};
  int64_t rows = left.is_contiguous() ? br : ar;
  int64_t cols = left.is_contiguous() ? bc : ac;
  if (!left.is_contiguous() && !right.is_contiguous() && ar != br) return {};
  if (left.is_contiguous()) as = cols;
  if (right.is_contiguous()) bs = cols;
  if (rows * cols != n) return {};
  const int vec = (dt == at::kBFloat16) ? 8 : 4;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(left.const_data_ptr());
  const uintptr_t pb = reinterpret_cast<uintptr_t>(right.const_data_ptr());
  if ((cols % vec != 0) || (as % vec != 0) || (bs % vec != 0) || (pa % 16 != 0) || (pb % 16 != 0)) {
    return {};
  }
  const c10::OptionalDeviceGuard guard(left.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(left.device().index()));
  auto out = at::empty(left.sizes(), left.options());
  constexpr int threads = 256;
  const int64_t total_vec = rows * (cols / vec);
  const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
  if (dt == at::kBFloat16) {
    MulBf16Vec8RowKernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(left.const_data_ptr()),
        reinterpret_cast<const uint4*>(right.const_data_ptr()),
        reinterpret_cast<uint4*>(out.mutable_data_ptr()),
        rows, cols / 8, as / 8, bs / 8);
  } else {
    MulF32Vec4RowKernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(left.const_data_ptr()),
        reinterpret_cast<const float4*>(right.const_data_ptr()),
        reinterpret_cast<float4*>(out.mutable_data_ptr()),
        rows, cols / 4, as / 4, bs / 4);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryFastMul failed: ", cudaGetErrorString(err));
  return out;
}

__global__ void Pow2F32Vec4Kernel(const float4* __restrict__ a, float4* __restrict__ out, int64_t n4) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n4; i += step) {
    float4 v = a[i];
    out[i] = make_float4(v.x * v.x, v.y * v.y, v.z * v.z, v.w * v.w);
  }
}

template <typename T>
__global__ void PowScalarKernel(const T* __restrict__ a, T* __restrict__ out, int64_t n, float exp_v, bool is_sq) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    const float v = ToF32(a[i]);
    out[i] = FromF32<T>(is_sq ? (v * v) : powf(v, exp_v));
  }
}

at::Tensor TryPowScalar(const at::Tensor& self, const c10::Scalar& exponent) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names() || exponent.isComplex()) return {};
  const auto dt = self.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) return {};
  at::Tensor x = self.is_non_overlapping_and_dense() ? self : self.contiguous();
  auto out = at::empty_strided(x.sizes(), x.strides(), x.options());
  const int64_t n = x.numel();
  if (n == 0) return out;
  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  const float e = exponent.toFloat();
  const bool is_sq = (e == 2.0f);
  constexpr int threads = 256;
  if (is_sq && dt == at::kFloat && (n % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(out.mutable_data_ptr()) % 16 == 0)) {
    const int64_t n4 = n / 4;
    const int blocks = static_cast<int>(std::min<int64_t>((n4 + threads - 1) / threads, 65535));
    Pow2F32Vec4Kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr()),
        reinterpret_cast<float4*>(out.mutable_data_ptr()), n4);
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
    if (dt == at::kFloat) PowScalarKernel<float><<<blocks, threads, 0, stream>>>(static_cast<const float*>(x.const_data_ptr()), static_cast<float*>(out.mutable_data_ptr()), n, e, is_sq);
    else if (dt == at::kBFloat16) PowScalarKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.const_data_ptr()), static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n, e, is_sq);
    else PowScalarKernel<__half><<<blocks, threads, 0, stream>>>(static_cast<const __half*>(x.const_data_ptr()), static_cast<__half*>(out.mutable_data_ptr()), n, e, is_sq);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryPowScalar failed: ", cudaGetErrorString(err));
  return out;
}

template <typename T, int Op>
__global__ void UnaryMathKernel(const T* __restrict__ a, T* __restrict__ out, int64_t n) {
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n; i += step) {
    const float v = ToF32(a[i]);
    float r;
    if constexpr (Op == 0) r = rsqrtf(v);
    else if constexpr (Op == 1) r = expf(v);
    else r = 1.0f / (1.0f + expf(-v));
    out[i] = FromF32<T>(r);
  }
}

template <int Op>
at::Tensor TryUnaryMathImpl(const at::Tensor& self) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      self.is_neg() || self.has_names()) return {};
  const auto dt = self.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) return {};
  at::Tensor x = self.is_non_overlapping_and_dense() ? self : self.contiguous();
  auto out = at::empty_strided(x.sizes(), x.strides(), x.options());
  const int64_t n = x.numel();
  if (n == 0) return out;
  const c10::OptionalDeviceGuard guard(x.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (dt == at::kFloat) UnaryMathKernel<float, Op><<<blocks, threads, 0, stream>>>(static_cast<const float*>(x.const_data_ptr()), static_cast<float*>(out.mutable_data_ptr()), n);
  else if (dt == at::kBFloat16) UnaryMathKernel<__nv_bfloat16, Op><<<blocks, threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.const_data_ptr()), static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n);
  else UnaryMathKernel<__half, Op><<<blocks, threads, 0, stream>>>(static_cast<const __half*>(x.const_data_ptr()), static_cast<__half*>(out.mutable_data_ptr()), n);
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryUnaryMath failed: ", cudaGetErrorString(err));
  return out;
}

at::Tensor TryRsqrt(const at::Tensor& self) { return TryUnaryMathImpl<0>(self); }
at::Tensor TryExp(const at::Tensor& self) { return TryUnaryMathImpl<1>(self); }
at::Tensor TrySigmoid(const at::Tensor& self) { return TryUnaryMathImpl<2>(self); }

}  // namespace flagos::nvidia
