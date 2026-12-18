// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "zero_flaggems_ops.h"
#include "copy.h"
#include "runtime/functions.h"

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/ExpandUtils.h>
#include <ATen/native/Resize.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <cub/cub.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <flagos.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace flagos::nvidia {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxDims = 8;

inline int BlocksFor(int64_t n, int threads = kThreads) {
  if (n <= 0) return 0;
  return static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
}

inline cudaStream_t StreamFor(const c10::Device& dev) {
  return reinterpret_cast<cudaStream_t>(::GetCurrentStreamForDevice(dev.index()));
}

inline void CheckCuda(cudaError_t err, const char* what) {
  TORCH_CHECK(err == cudaSuccess, "NVIDIA zero_flaggems ", what, ": ", cudaGetErrorString(err));
}

inline c10::Device ResolveDevice(::std::optional<at::Device> device) {
  if (device.has_value()) {
    if (device->is_privateuseone() && !device->has_index()) {
      return c10::Device(c10::DeviceType::PrivateUse1, c10::flagos::CurrentDevice());
    }
    return *device;
  }
  return c10::Device(c10::DeviceType::PrivateUse1, c10::flagos::CurrentDevice());
}

inline c10::TensorOptions ResolveFactoryOpts(
    at::ScalarType default_dtype,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory) {
  return c10::TensorOptions()
      .dtype(dtype.value_or(default_dtype))
      .layout(layout.value_or(at::kStrided))
      .device(ResolveDevice(device))
      .pinned_memory(pin_memory);
}

inline at::ScalarType DefaultFloatDtype() {
  return c10::typeMetaToScalarType(at::get_default_dtype());
}

inline c10::Scalar ReadCpuScalar(const at::Tensor& t) {
  return t.item();
}

// Convert CPU 0-D scalar tensor or cross-dtype tensor to target device/dtype.
inline at::Tensor AlignTensor(const at::Tensor& t, const c10::Device& dev, at::ScalarType dt) {
  at::Tensor r = t;
  if (r.device() != dev) {
    if (r.dim() == 0 && r.is_cpu()) {
      auto out = at::empty({}, c10::TensorOptions().dtype(dt).device(dev));
      TryFillScalar(out, ReadCpuScalar(r));
      return out;
    }
    r = r.to(dev, dt);
    return r;
  }
  if (r.scalar_type() != dt) {
    r = r.to(dt);
  }
  return r;
}

template <typename T>
__device__ __forceinline__ bool IsNaNVal(T x) {
  if constexpr (std::is_same_v<T, float>) {
    return isnan(x);
  } else if constexpr (std::is_same_v<T, double>) {
    return isnan(x);
  } else if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
    return isnan(static_cast<float>(x));
  } else {
    return false;
  }
}

template <typename T>
__device__ __forceinline__ bool IsTruthy(T x) {
  if constexpr (std::is_same_v<T, bool>) {
    return x;
  } else if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
    return static_cast<float>(x) != 0.0f;
  } else {
    return x != static_cast<T>(0);
  }
}

struct Bcast2Desc {
  int ndim;
  int64_t sizes[kMaxDims];
  int64_t a_strides[kMaxDims];
  int64_t b_strides[kMaxDims];
  int64_t o_strides[kMaxDims];
};

struct Bcast3Desc {
  int ndim;
  int64_t sizes[kMaxDims];
  int64_t a_strides[kMaxDims];
  int64_t b_strides[kMaxDims];
  int64_t c_strides[kMaxDims];
  int64_t o_strides[kMaxDims];
};

bool BuildBcast2Desc(
    at::IntArrayRef out_shape,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& out,
    Bcast2Desc& desc) {
  const int nd = static_cast<int>(out_shape.size());
  if (nd > kMaxDims) return false;
  auto pad_strides = [&](const at::Tensor& t, int64_t* dst) {
    const int td = static_cast<int>(t.dim());
    const int offset = nd - td;
    for (int i = 0; i < nd; ++i) {
      if (i < offset) {
        dst[i] = 0;
      } else {
        const int ti = i - offset;
        dst[i] = (t.size(ti) == 1 && out_shape[i] != 1) ? 0 : t.stride(ti);
      }
    }
  };
  int64_t as[kMaxDims], bs[kMaxDims], os[kMaxDims];
  pad_strides(a, as);
  pad_strides(b, bs);
  pad_strides(out, os);
  int c = 0;
  for (int i = 0; i < nd; ++i) {
    if (out_shape[i] == 1) continue;
    desc.sizes[c] = out_shape[i];
    desc.a_strides[c] = as[i];
    desc.b_strides[c] = bs[i];
    desc.o_strides[c] = os[i];
    ++c;
  }
  if (c == 0) {
    desc.ndim = 1;
    desc.sizes[0] = 1;
    desc.a_strides[0] = 0;
    desc.b_strides[0] = 0;
    desc.o_strides[0] = 0;
  } else {
    desc.ndim = c;
  }
  return true;
}

bool BuildBcast3Desc(
    at::IntArrayRef out_shape,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& c_t,
    const at::Tensor& out,
    Bcast3Desc& desc) {
  const int nd = static_cast<int>(out_shape.size());
  if (nd > kMaxDims) return false;
  auto pad_strides = [&](const at::Tensor& t, int64_t* dst) {
    const int td = static_cast<int>(t.dim());
    const int offset = nd - td;
    for (int i = 0; i < nd; ++i) {
      if (i < offset) {
        dst[i] = 0;
      } else {
        const int ti = i - offset;
        dst[i] = (t.size(ti) == 1 && out_shape[i] != 1) ? 0 : t.stride(ti);
      }
    }
  };
  int64_t as[kMaxDims], bs[kMaxDims], cs[kMaxDims], os[kMaxDims];
  pad_strides(a, as);
  pad_strides(b, bs);
  pad_strides(c_t, cs);
  pad_strides(out, os);
  int cnt = 0;
  for (int i = 0; i < nd; ++i) {
    if (out_shape[i] == 1) continue;
    desc.sizes[cnt] = out_shape[i];
    desc.a_strides[cnt] = as[i];
    desc.b_strides[cnt] = bs[i];
    desc.c_strides[cnt] = cs[i];
    desc.o_strides[cnt] = os[i];
    ++cnt;
  }
  if (cnt == 0) {
    desc.ndim = 1;
    desc.sizes[0] = 1;
    desc.a_strides[0] = 0;
    desc.b_strides[0] = 0;
    desc.c_strides[0] = 0;
    desc.o_strides[0] = 0;
  } else {
    desc.ndim = cnt;
  }
  return true;
}

// ============================================================================
// 1. FACTORIES: arange, linspace, full, ones, scalar_tensor, fill_
// ============================================================================

template <typename T>
__global__ void ArangeKernel(T* __restrict__ out, int64_t n, double start, double step) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
      out[i] = static_cast<T>(static_cast<int64_t>(start) + i * static_cast<int64_t>(step));
    } else {
      out[i] = static_cast<T>(start + static_cast<double>(i) * step);
    }
  }
}

template <typename T>
__global__ void LinspaceKernel(T* __restrict__ out, int64_t steps, double start, double end) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  const double step = (steps > 1) ? (end - start) / static_cast<double>(steps - 1) : 0.0;
  const int64_t half = steps / 2;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < steps; i += stride) {
    double val;
    if (steps == 1) {
      val = start;
    } else if (i < half) {
      val = start + static_cast<double>(i) * step;
    } else {
      val = end - static_cast<double>(steps - 1 - i) * step;
    }
    out[i] = static_cast<T>(val);
  }
}

}  // namespace

at::Tensor ArangeStartStepNvidia(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory) {
  const bool all_int = start.isIntegral(false) && end.isIntegral(false) && step.isIntegral(false);
  const at::ScalarType dt = dtype.value_or(all_int ? at::kLong : DefaultFloatDtype());
  const bool is_int_dt = at::isIntegralType(dt, /*includeBool=*/false);

  int64_t size = 0;
  double dstart = start.toDouble();
  double dend = end.toDouble();
  double dstep = step.toDouble();
  TORCH_CHECK(dstep != 0.0, "step must be nonzero");
  TORCH_CHECK(!((dstep > 0 && dend < dstart) || (dstep < 0 && dend > dstart)),
              "upper bound and larger bound inconsistent with step sign");
  if (all_int && is_int_dt) {
    const int64_t istart = start.toLong();
    const int64_t iend = end.toLong();
    const int64_t istep = step.toLong();
    const int64_t diff = iend - istart;
    size = (diff + istep - (istep > 0 ? 1 : -1)) / istep;
    if (size < 0) size = 0;
    dstart = static_cast<double>(istart);
    dstep = static_cast<double>(istep);
  } else {
    double xsize = std::ceil((dend - dstart) / dstep);
    size = (xsize > 0.0) ? static_cast<int64_t>(xsize) : 0;
  }

  auto opts = ResolveFactoryOpts(dt, dt, layout, device, pin_memory);
  auto out = at::empty({size}, opts);
  if (size == 0) return out;
  const c10::DeviceGuard guard(out.device());
  auto stream = StreamFor(out.device());
  AT_DISPATCH_ALL_TYPES_AND2(at::kHalf, at::kBFloat16, dt, "flagos_nvidia_arange", [&] {
    ArangeKernel<scalar_t><<<BlocksFor(size), kThreads, 0, stream>>>(
        out.mutable_data_ptr<scalar_t>(), size, dstart, dstep);
  });
  CheckCuda(cudaGetLastError(), "arange");
  return out;
}

at::Tensor ArangeStartNvidia(
    const at::Scalar& start,
    const at::Scalar& end,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory) {
  return ArangeStartStepNvidia(start, end, c10::Scalar(int64_t{1}), dtype, layout, device, pin_memory);
}

at::Tensor ArangeNvidia(
    const at::Scalar& end,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory) {
  return ArangeStartStepNvidia(
      c10::Scalar(int64_t{0}), end, c10::Scalar(int64_t{1}), dtype, layout, device, pin_memory);
}

at::Tensor LinspaceNvidia(
    const at::Scalar& start,
    const at::Scalar& end,
    int64_t steps,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory) {
  TORCH_CHECK(steps >= 0, "number of steps must be non-negative");
  const at::ScalarType dt = dtype.value_or(DefaultFloatDtype());
  auto opts = ResolveFactoryOpts(dt, dt, layout, device, pin_memory);
  auto out = at::empty({steps}, opts);
  if (steps == 0) return out;
  const c10::DeviceGuard guard(out.device());
  auto stream = StreamFor(out.device());
  const double dstart = start.toDouble();
  const double dend = end.toDouble();
  AT_DISPATCH_ALL_TYPES_AND2(at::kHalf, at::kBFloat16, dt, "flagos_nvidia_linspace", [&] {
    LinspaceKernel<scalar_t><<<BlocksFor(steps), kThreads, 0, stream>>>(
        out.mutable_data_ptr<scalar_t>(), steps, dstart, dend);
  });
  CheckCuda(cudaGetLastError(), "linspace");
  return out;
}

at::Tensor& FillInplaceScalarNvidia(at::Tensor& self, const at::Scalar& value) {
  TORCH_CHECK(TryFillScalar(self, value), "NVIDIA fill_.Scalar failed for dtype ", self.scalar_type());
  return self;
}

at::Tensor FullNvidia(
    at::IntArrayRef size,
    const at::Scalar& fill_value,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory) {
  at::ScalarType inferred = DefaultFloatDtype();
  if (fill_value.isBoolean()) inferred = at::kBool;
  else if (fill_value.isIntegral(false)) inferred = at::kLong;
  auto opts = ResolveFactoryOpts(inferred, dtype, layout, device, pin_memory);
  auto out = at::empty(size, opts);
  TORCH_CHECK(TryFillScalar(out, fill_value), "NVIDIA full fill failed");
  return out;
}

at::Tensor FullLikeNvidia(
    const at::Tensor& self,
    const at::Scalar& fill_value,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory,
    ::std::optional<at::MemoryFormat> memory_format) {
  auto opts = self.options().merge_in(
      c10::TensorOptions().dtype(dtype).layout(layout).device(device).pinned_memory(pin_memory));
  auto out = at::empty_like(self, opts, memory_format);
  if (out.device().is_privateuseone()) {
    TORCH_CHECK(TryFillScalar(out, fill_value), "NVIDIA full_like fill failed");
  } else {
    out.fill_(fill_value);
  }
  return out;
}

at::Tensor OnesNvidia(
    at::IntArrayRef size,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory) {
  auto opts = ResolveFactoryOpts(DefaultFloatDtype(), dtype, layout, device, pin_memory);
  auto out = at::empty(size, opts);
  if (out.device().is_privateuseone()) {
    TORCH_CHECK(TryFillScalar(out, c10::Scalar(1)), "NVIDIA ones fill failed");
  } else {
    out.fill_(1);
  }
  return out;
}

at::Tensor OnesLikeNvidia(
    const at::Tensor& self,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory,
    ::std::optional<at::MemoryFormat> memory_format) {
  auto opts = self.options().merge_in(
      c10::TensorOptions().dtype(dtype).layout(layout).device(device).pinned_memory(pin_memory));
  auto out = at::empty_like(self, opts, memory_format);
  if (out.device().is_privateuseone()) {
    TORCH_CHECK(TryFillScalar(out, c10::Scalar(1)), "NVIDIA ones_like fill failed");
  } else {
    out.fill_(1);
  }
  return out;
}

at::Tensor NewOnesNvidia(
    const at::Tensor& self,
    at::IntArrayRef size,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory) {
  auto opts = self.options().merge_in(
      c10::TensorOptions().dtype(dtype).layout(layout).device(device).pinned_memory(pin_memory));
  auto out = at::empty(size, opts);
  if (out.device().is_privateuseone()) {
    TORCH_CHECK(TryFillScalar(out, c10::Scalar(1)), "NVIDIA new_ones fill failed");
  } else {
    out.fill_(1);
  }
  return out;
}

at::Tensor ScalarTensorNvidia(
    const at::Scalar& s,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory) {
  at::ScalarType inferred = DefaultFloatDtype();
  if (s.isBoolean()) inferred = at::kBool;
  else if (s.isIntegral(false)) inferred = at::kLong;
  auto opts = ResolveFactoryOpts(inferred, dtype, layout, device, pin_memory);
  auto out = at::empty({}, opts);
  TORCH_CHECK(TryFillScalar(out, s), "NVIDIA scalar_tensor fill failed");
  return out;
}

// ============================================================================
// 2. POINTWISE, INPLACE, ACTIVATIONS & LOSS
// ============================================================================

namespace {

enum class BinOp : int { Mul = 0, Add = 1, Sub = 2, Div = 3, FloorDiv = 4 };

template <typename T, BinOp Op>
__device__ __forceinline__ T ApplyBinOp(T a, T b, double alpha) {
  if constexpr (Op == BinOp::Mul) {
    if constexpr (std::is_same_v<T, bool>) {
      return a && b;
    } else if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
      return static_cast<T>(static_cast<float>(a) * static_cast<float>(b));
    } else {
      return static_cast<T>(a * b);
    }
  } else if constexpr (Op == BinOp::Add) {
    if constexpr (std::is_same_v<T, bool>) {
      return a || b;
    } else if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
      return static_cast<T>(static_cast<float>(a) + static_cast<float>(alpha) * static_cast<float>(b));
    } else if constexpr (std::is_integral_v<T>) {
      return static_cast<T>(a + static_cast<T>(alpha) * b);
    } else {
      return static_cast<T>(a + static_cast<T>(alpha) * b);
    }
  } else if constexpr (Op == BinOp::Sub) {
    if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
      return static_cast<T>(static_cast<float>(a) - static_cast<float>(alpha) * static_cast<float>(b));
    } else if constexpr (std::is_integral_v<T>) {
      return static_cast<T>(a - static_cast<T>(alpha) * b);
    } else {
      return static_cast<T>(a - static_cast<T>(alpha) * b);
    }
  } else if constexpr (Op == BinOp::Div) {
    if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
      return static_cast<T>(static_cast<float>(a) / static_cast<float>(b));
    } else if constexpr (std::is_same_v<T, bool>) {
      return b ? a : false;
    } else {
      return static_cast<T>(a / b);
    }
  } else {  // FloorDiv
    if constexpr (std::is_same_v<T, float>) {
      return floorf(a / b);
    } else if constexpr (std::is_same_v<T, double>) {
      return floor(a / b);
    } else if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
      return static_cast<T>(floorf(static_cast<float>(a) / static_cast<float>(b)));
    } else if constexpr (std::is_signed_v<T> && std::is_integral_v<T>) {
      T q = a / b;
      T r = a % b;
      if (r != 0 && ((a < 0) ^ (b < 0))) --q;
      return q;
    } else if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
      return a / b;
    } else {
      return a;
    }
  }
}

template <typename T, BinOp Op>
__global__ void BinContigKernel(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out, int64_t n, double alpha) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    out[i] = ApplyBinOp<T, Op>(a[i], b[i], alpha);
  }
}

template <typename T, BinOp Op>
__global__ void BinStridedKernel(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out,
    int64_t n, Bcast2Desc desc, double alpha) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    int64_t rem = i;
    int64_t oa = 0, ob = 0, oo = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.sizes[d];
      const int64_t coord = rem % sz;
      rem /= sz;
      oa += coord * desc.a_strides[d];
      ob += coord * desc.b_strides[d];
      oo += coord * desc.o_strides[d];
    }
    out[oo] = ApplyBinOp<T, Op>(a[oa], b[ob], alpha);
  }
}

template <BinOp Op>
void RunBinOpInto(
    const at::Tensor& a_in, const at::Tensor& b_in, at::Tensor& out,
    at::ScalarType compute_dt, double alpha) {
  const int64_t n = out.numel();
  if (n == 0) return;
  const c10::Device dev = out.device();
  const c10::DeviceGuard guard(dev);
  auto stream = StreamFor(dev);

  at::Tensor a = AlignTensor(a_in, dev, compute_dt);
  at::Tensor b = AlignTensor(b_in, dev, compute_dt);
  at::Tensor dst = (out.scalar_type() == compute_dt)
      ? out
      : at::empty(out.sizes(), out.options().dtype(compute_dt));

  // Guard aliasing if dst shares storage with a or b with different layout.
  if (dst.storage().data() == a.storage().data() &&
      (!dst.is_same(a) && !(dst.sizes().equals(a.sizes()) && dst.strides().equals(a.strides()) && dst.storage_offset() == a.storage_offset()))) {
    a = a.clone();
  }
  if (dst.storage().data() == b.storage().data() &&
      (!dst.is_same(b) && !(dst.sizes().equals(b.sizes()) && dst.strides().equals(b.strides()) && dst.storage_offset() == b.storage_offset()))) {
    b = b.clone();
  }

  const bool fast = a.is_contiguous() && b.is_contiguous() && dst.is_contiguous() &&
                    a.sizes().equals(dst.sizes()) && b.sizes().equals(dst.sizes());
  Bcast2Desc desc{};
  if (!fast) {
    TORCH_CHECK(BuildBcast2Desc(dst.sizes(), a, b, dst, desc),
                "NVIDIA binary op: >8 dims not supported");
  }
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, compute_dt, "flagos_nvidia_binop", [&] {
    if (fast) {
      BinContigKernel<scalar_t, Op><<<BlocksFor(n), kThreads, 0, stream>>>(
          a.const_data_ptr<scalar_t>(), b.const_data_ptr<scalar_t>(),
          dst.mutable_data_ptr<scalar_t>(), n, alpha);
    } else {
      BinStridedKernel<scalar_t, Op><<<BlocksFor(n), kThreads, 0, stream>>>(
          a.const_data_ptr<scalar_t>(), b.const_data_ptr<scalar_t>(),
          dst.mutable_data_ptr<scalar_t>(), n, desc, alpha);
    }
  });
  CheckCuda(cudaGetLastError(), "binop");
  if (!dst.is_same(out)) {
    out.copy_(dst);
  }
}

}  // namespace

at::Tensor MulTensorGeneralNvidia(const at::Tensor& self, const at::Tensor& other) {
  const c10::Device dev = self.device().is_privateuseone() ? self.device() : other.device();
  const auto dt = at::result_type(self, other);
  const auto out_shape = at::infer_size(self.sizes(), other.sizes());
  auto out = at::empty(out_shape, c10::TensorOptions().dtype(dt).device(dev));
  RunBinOpInto<BinOp::Mul>(self, other, out, dt, 1.0);
  return out;
}

at::Tensor& MulOutNvidia(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  const auto out_shape = at::infer_size(self.sizes(), other.sizes());
  at::native::resize_output(out, out_shape);
  const auto compute_dt = at::result_type(self, other);
  RunBinOpInto<BinOp::Mul>(self, other, out, compute_dt, 1.0);
  return out;
}

at::Tensor& AddInplaceTensorNvidia(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  TORCH_CHECK(at::is_expandable_to(other.sizes(), self.sizes()),
              "add_: other cannot be broadcast to self");
  RunBinOpInto<BinOp::Add>(self, other, self, self.scalar_type(), alpha.toDouble());
  return self;
}

at::Tensor& SubInplaceTensorNvidia(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  TORCH_CHECK(at::is_expandable_to(other.sizes(), self.sizes()),
              "sub_: other cannot be broadcast to self");
  RunBinOpInto<BinOp::Sub>(self, other, self, self.scalar_type(), alpha.toDouble());
  return self;
}

at::Tensor& DivInplaceTensorNvidia(at::Tensor& self, const at::Tensor& other) {
  TORCH_CHECK(at::is_expandable_to(other.sizes(), self.sizes()),
              "div_: other cannot be broadcast to self");
  RunBinOpInto<BinOp::Div>(self, other, self, self.scalar_type(), 1.0);
  return self;
}

at::Tensor& MulInplaceTensorNvidia(at::Tensor& self, const at::Tensor& other) {
  TORCH_CHECK(at::is_expandable_to(other.sizes(), self.sizes()),
              "mul_: other cannot be broadcast to self");
  RunBinOpInto<BinOp::Mul>(self, other, self, self.scalar_type(), 1.0);
  return self;
}

at::Tensor FloorDivideNvidia(const at::Tensor& self, const at::Tensor& other) {
  const c10::Device dev = self.device().is_privateuseone() ? self.device() : other.device();
  auto dt = at::result_type(self, other);
  if (dt == at::kBool) dt = at::kLong;
  const auto out_shape = at::infer_size(self.sizes(), other.sizes());
  auto out = at::empty(out_shape, c10::TensorOptions().dtype(dt).device(dev));
  RunBinOpInto<BinOp::FloorDiv>(self, other, out, dt, 1.0);
  return out;
}

at::Tensor FloorDivideScalarNvidia(const at::Tensor& self, const at::Scalar& other) {
  auto s_dt = other.isIntegral(false) ? at::kLong : DefaultFloatDtype();
  auto s_t = at::empty({}, self.options().dtype(s_dt));
  TryFillScalar(s_t, other);
  return FloorDivideNvidia(self, s_t);
}

// ---- Activations: GELU, SigmoidBackward, Softplus, LogSigmoid, Clamp, Cos, Sin, Reciprocal, BitwiseNot ----

namespace {

template <typename T, bool TanhApprox>
__global__ void GeluFwdKernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
  using M = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const M v = static_cast<M>(x[i]);
    M res;
    if constexpr (TanhApprox) {
      constexpr M kAlpha = static_cast<M>(0.79788456080286535588);  // sqrt(2/pi)
      constexpr M kBeta = static_cast<M>(0.044715);
      const M inner = kAlpha * (v + kBeta * v * v * v);
      if constexpr (std::is_same_v<M, double>) {
        res = static_cast<M>(0.5) * v * (static_cast<M>(1.0) + tanh(inner));
      } else {
        res = 0.5f * v * (1.0f + tanhf(inner));
      }
    } else {
      constexpr M kInvSqrt2 = static_cast<M>(0.70710678118654752440);
      if constexpr (std::is_same_v<M, double>) {
        res = static_cast<M>(0.5) * v * (static_cast<M>(1.0) + erf(v * kInvSqrt2));
      } else {
        res = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
      }
    }
    y[i] = static_cast<T>(res);
  }
}

template <typename T, bool TanhApprox>
__global__ void GeluBwdKernel(
    const T* __restrict__ dy, const T* __restrict__ x, T* __restrict__ dx, int64_t n) {
  using M = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const M g = static_cast<M>(dy[i]);
    const M v = static_cast<M>(x[i]);
    M d;
    if constexpr (TanhApprox) {
      constexpr M kAlpha = static_cast<M>(0.79788456080286535588);
      constexpr M kBeta = static_cast<M>(0.044715);
      const M v2 = v * v;
      const M inner = kAlpha * (v + kBeta * v2 * v);
      M t;
      if constexpr (std::is_same_v<M, double>) t = tanh(inner);
      else t = tanhf(inner);
      const M sech2 = static_cast<M>(1.0) - t * t;
      const M d_inner = kAlpha * (static_cast<M>(1.0) + static_cast<M>(3.0) * kBeta * v2);
      d = static_cast<M>(0.5) * (static_cast<M>(1.0) + t + v * sech2 * d_inner);
    } else {
      constexpr M kInvSqrt2 = static_cast<M>(0.70710678118654752440);
      constexpr M kInvSqrt2Pi = static_cast<M>(0.39894228040143267794);
      M cdf, pdf;
      if constexpr (std::is_same_v<M, double>) {
        cdf = 0.5 * (1.0 + erf(v * kInvSqrt2));
        pdf = exp(-0.5 * v * v) * kInvSqrt2Pi;
      } else {
        cdf = 0.5f * (1.0f + erff(v * kInvSqrt2));
        pdf = expf(-0.5f * v * v) * kInvSqrt2Pi;
      }
      d = cdf + v * pdf;
    }
    dx[i] = static_cast<T>(g * d);
  }
}

template <typename T>
__global__ void SigmoidBwdContigKernel(
    const T* __restrict__ dy, const T* __restrict__ y, T* __restrict__ dx, int64_t n) {
  using M = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const M g = static_cast<M>(dy[i]);
    const M o = static_cast<M>(y[i]);
    dx[i] = static_cast<T>(g * (static_cast<M>(1.0) - o) * o);
  }
}

template <typename T>
__global__ void SoftplusFwdKernel(
    const T* __restrict__ x, T* __restrict__ y, int64_t n, double beta, double threshold) {
  using M = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const M mb = static_cast<M>(beta);
  const M mt = static_cast<M>(threshold);
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const M v = static_cast<M>(x[i]);
    const M xb = v * mb;
    M res;
    if (xb > mt) {
      res = v;
    } else if constexpr (std::is_same_v<M, double>) {
      res = log1p(exp(xb)) / mb;
    } else {
      res = log1pf(expf(xb)) / mb;
    }
    y[i] = static_cast<T>(res);
  }
}

template <typename T>
__global__ void SoftplusBwdKernel(
    const T* __restrict__ dy, const T* __restrict__ x, T* __restrict__ dx,
    int64_t n, double beta, double threshold) {
  using M = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const M mb = static_cast<M>(beta);
  const M mt = static_cast<M>(threshold);
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const M g = static_cast<M>(dy[i]);
    const M v = static_cast<M>(x[i]);
    const M xb = v * mb;
    M res;
    if (xb > mt) {
      res = g;
    } else if constexpr (std::is_same_v<M, double>) {
      const M z = exp(xb);
      res = g * (z / (z + 1.0));
    } else {
      const M z = expf(xb);
      res = g * (z / (z + 1.0f));
    }
    dx[i] = static_cast<T>(res);
  }
}

template <typename T>
__global__ void LogSigmoidFwdKernel(
    const T* __restrict__ x, T* __restrict__ out, T* __restrict__ buf, int64_t n) {
  using M = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const M v = static_cast<M>(x[i]);
    const M m = v < static_cast<M>(0.0) ? v : static_cast<M>(0.0);
    M z, res;
    if constexpr (std::is_same_v<M, double>) {
      z = exp(-fabs(v));
      res = m - log1p(z);
    } else {
      z = expf(-fabsf(v));
      res = m - log1pf(z);
    }
    out[i] = static_cast<T>(res);
    buf[i] = static_cast<T>(z);
  }
}

template <typename T>
__global__ void LogSigmoidBwdKernel(
    const T* __restrict__ dy, const T* __restrict__ x, const T* __restrict__ buf,
    T* __restrict__ dx, int64_t n, bool has_buf) {
  using M = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const M g = static_cast<M>(dy[i]);
    const M v = static_cast<M>(x[i]);
    M z;
    if (has_buf) {
      z = static_cast<M>(buf[i]);
    } else if constexpr (std::is_same_v<M, double>) {
      z = exp(-fabs(v));
    } else {
      z = expf(-fabsf(v));
    }
    const M max_deriv = (v < static_cast<M>(0.0)) ? static_cast<M>(1.0) : static_cast<M>(0.0);
    const M sign = (v < static_cast<M>(0.0)) ? static_cast<M>(1.0) : static_cast<M>(-1.0);
    dx[i] = static_cast<T>(g * (max_deriv - sign * (z / (static_cast<M>(1.0) + z))));
  }
}

template <typename T>
__global__ void ClampScalarKernel(
    const T* __restrict__ x, T* __restrict__ y, int64_t n,
    bool has_min, double min_d, bool has_max, double max_d) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  const T lo = has_min ? static_cast<T>(min_d) : static_cast<T>(0);
  const T hi = has_max ? static_cast<T>(max_d) : static_cast<T>(0);
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    T v = x[i];
    if (!IsNaNVal(v)) {
      if (has_min) {
        if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
          if (static_cast<float>(v) < static_cast<float>(min_d)) v = static_cast<T>(static_cast<float>(min_d));
        } else {
          if (v < lo) v = lo;
        }
      }
      if (has_max) {
        if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
          if (static_cast<float>(v) > static_cast<float>(max_d)) v = static_cast<T>(static_cast<float>(max_d));
        } else {
          if (v > hi) v = hi;
        }
      }
    }
    y[i] = v;
  }
}

template <typename T>
__global__ void ClampTensorKernel(
    const T* __restrict__ x, const T* __restrict__ lo, const T* __restrict__ hi,
    T* __restrict__ y, int64_t n, Bcast3Desc desc, bool has_min, bool has_max) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    int64_t rem = i;
    int64_t ox = 0, olo = 0, ohi = 0, oy = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.sizes[d];
      const int64_t coord = rem % sz;
      rem /= sz;
      ox += coord * desc.a_strides[d];
      olo += coord * desc.b_strides[d];
      ohi += coord * desc.c_strides[d];
      oy += coord * desc.o_strides[d];
    }
    T v = x[ox];
    if (!IsNaNVal(v)) {
      if (has_min) {
        T l = lo[olo];
        if (IsNaNVal(l)) v = l;
        else if (static_cast<double>(v) < static_cast<double>(l)) v = l;
      }
      if (has_max && !IsNaNVal(v)) {
        T h = hi[ohi];
        if (IsNaNVal(h)) v = h;
        else if (static_cast<double>(v) > static_cast<double>(h)) v = h;
      }
    }
    y[oy] = v;
  }
}

enum class UnaryMathOp : int { Cos = 0, Sin = 1, Reciprocal = 2 };

template <typename T, UnaryMathOp Op>
__global__ void UnaryFloatKernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
  using M = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const M v = static_cast<M>(x[i]);
    M res;
    if constexpr (Op == UnaryMathOp::Cos) {
      if constexpr (std::is_same_v<M, double>) res = cos(v);
      else res = cosf(v);
    } else if constexpr (Op == UnaryMathOp::Sin) {
      if constexpr (std::is_same_v<M, double>) res = sin(v);
      else res = sinf(v);
    } else {
      res = static_cast<M>(1.0) / v;
    }
    y[i] = static_cast<T>(res);
  }
}

template <typename T>
__global__ void BitwiseNotKernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if constexpr (std::is_same_v<T, bool>) {
      y[i] = !x[i];
    } else {
      y[i] = static_cast<T>(~x[i]);
    }
  }
}

template <typename T>
__global__ void MaskedFillBcastKernel(
    const T* __restrict__ self, const bool* __restrict__ mask, T* __restrict__ out,
    int64_t n, Bcast2Desc desc, T val) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    int64_t rem = i;
    int64_t os = 0, om = 0, oo = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.sizes[d];
      const int64_t coord = rem % sz;
      rem /= sz;
      os += coord * desc.a_strides[d];
      om += coord * desc.b_strides[d];
      oo += coord * desc.o_strides[d];
    }
    out[oo] = mask[om] ? val : self[os];
  }
}

}  // namespace

at::Tensor GeluNvidia(const at::Tensor& self, c10::string_view approximate) {
  const bool tanh_approx = (approximate == "tanh");
  TORCH_CHECK(approximate == "none" || tanh_approx,
              "gelu: approximate must be 'none' or 'tanh', got ", approximate);
  auto x = self.contiguous();
  auto out = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return out;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flagos_nvidia_gelu", [&] {
    if (tanh_approx) {
      GeluFwdKernel<scalar_t, true><<<BlocksFor(n), kThreads, 0, stream>>>(
          x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), n);
    } else {
      GeluFwdKernel<scalar_t, false><<<BlocksFor(n), kThreads, 0, stream>>>(
          x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), n);
    }
  });
  CheckCuda(cudaGetLastError(), "gelu");
  return out;
}

at::Tensor GeluBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& self, c10::string_view approximate) {
  const bool tanh_approx = (approximate == "tanh");
  TORCH_CHECK(approximate == "none" || tanh_approx,
              "gelu_backward: approximate must be 'none' or 'tanh', got ", approximate);
  auto out_shape = at::infer_size(grad_output.sizes(), self.sizes());
  auto dy = grad_output.expand(out_shape).contiguous();
  auto x = self.expand(out_shape).contiguous();
  if (dy.scalar_type() != x.scalar_type()) dy = dy.to(x.scalar_type());
  auto dx = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return dx;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flagos_nvidia_gelu_bwd", [&] {
    if (tanh_approx) {
      GeluBwdKernel<scalar_t, true><<<BlocksFor(n), kThreads, 0, stream>>>(
          dy.const_data_ptr<scalar_t>(), x.const_data_ptr<scalar_t>(), dx.mutable_data_ptr<scalar_t>(), n);
    } else {
      GeluBwdKernel<scalar_t, false><<<BlocksFor(n), kThreads, 0, stream>>>(
          dy.const_data_ptr<scalar_t>(), x.const_data_ptr<scalar_t>(), dx.mutable_data_ptr<scalar_t>(), n);
    }
  });
  CheckCuda(cudaGetLastError(), "gelu_backward");
  return dx;
}

at::Tensor SigmoidBackwardNvidia(const at::Tensor& grad_output, const at::Tensor& output) {
  auto out_shape = at::infer_size(grad_output.sizes(), output.sizes());
  auto dy = grad_output.expand(out_shape).contiguous();
  auto y = output.expand(out_shape).contiguous();
  if (dy.scalar_type() != y.scalar_type()) dy = dy.to(y.scalar_type());
  auto dx = at::empty_like(y);
  const int64_t n = y.numel();
  if (n == 0) return dx;
  const c10::DeviceGuard guard(y.device());
  auto stream = StreamFor(y.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, y.scalar_type(), "flagos_nvidia_sigmoid_bwd", [&] {
    SigmoidBwdContigKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        dy.const_data_ptr<scalar_t>(), y.const_data_ptr<scalar_t>(), dx.mutable_data_ptr<scalar_t>(), n);
  });
  CheckCuda(cudaGetLastError(), "sigmoid_backward");
  return dx;
}

at::Tensor SoftplusNvidia(const at::Tensor& self, const at::Scalar& beta, const at::Scalar& threshold) {
  auto x = self.contiguous();
  auto y = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return y;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  const double db = beta.toDouble();
  const double dt = threshold.toDouble();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flagos_nvidia_softplus", [&] {
    SoftplusFwdKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), y.mutable_data_ptr<scalar_t>(), n, db, dt);
  });
  CheckCuda(cudaGetLastError(), "softplus");
  return y;
}

at::Tensor SoftplusBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& self,
    const at::Scalar& beta, const at::Scalar& threshold) {
  auto out_shape = at::infer_size(grad_output.sizes(), self.sizes());
  auto dy = grad_output.expand(out_shape).contiguous();
  auto x = self.expand(out_shape).contiguous();
  if (dy.scalar_type() != x.scalar_type()) dy = dy.to(x.scalar_type());
  auto dx = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return dx;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  const double db = beta.toDouble();
  const double dt = threshold.toDouble();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flagos_nvidia_softplus_bwd", [&] {
    SoftplusBwdKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        dy.const_data_ptr<scalar_t>(), x.const_data_ptr<scalar_t>(),
        dx.mutable_data_ptr<scalar_t>(), n, db, dt);
  });
  CheckCuda(cudaGetLastError(), "softplus_backward");
  return dx;
}

::std::tuple<at::Tensor, at::Tensor> LogSigmoidForwardNvidia(const at::Tensor& self) {
  auto x = self.contiguous();
  auto out = at::empty_like(x);
  auto buf = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return {out, buf};
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flagos_nvidia_log_sigmoid", [&] {
    LogSigmoidFwdKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(),
        buf.mutable_data_ptr<scalar_t>(), n);
  });
  CheckCuda(cudaGetLastError(), "log_sigmoid_forward");
  return {out, buf};
}

at::Tensor LogSigmoidBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& self, const at::Tensor& buffer) {
  auto dy = grad_output.contiguous();
  auto x = self.contiguous();
  if (dy.scalar_type() != x.scalar_type()) dy = dy.to(x.scalar_type());
  const bool has_buf = buffer.defined() && buffer.numel() == x.numel();
  auto b = has_buf ? buffer.contiguous() : at::Tensor();
  if (has_buf && b.scalar_type() != x.scalar_type()) b = b.to(x.scalar_type());
  auto dx = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return dx;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flagos_nvidia_log_sigmoid_bwd", [&] {
    LogSigmoidBwdKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        dy.const_data_ptr<scalar_t>(), x.const_data_ptr<scalar_t>(),
        has_buf ? b.const_data_ptr<scalar_t>() : nullptr,
        dx.mutable_data_ptr<scalar_t>(), n, has_buf);
  });
  CheckCuda(cudaGetLastError(), "log_sigmoid_backward");
  return dx;
}

at::Tensor ClampNvidia(
    const at::Tensor& self,
    const ::std::optional<at::Scalar>& min,
    const ::std::optional<at::Scalar>& max) {
  TORCH_CHECK(min.has_value() || max.has_value(), "clamp: at least one of min or max must be specified");
  auto dt = self.scalar_type();
  if ((min.has_value() && min->isFloatingPoint()) || (max.has_value() && max->isFloatingPoint())) {
    if (at::isIntegralType(dt, /*includeBool=*/true)) dt = DefaultFloatDtype();
  }
  auto x = (self.scalar_type() == dt ? self : self.to(dt)).contiguous();
  auto y = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return y;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  const double lo = min.has_value() ? min->toDouble() : 0.0;
  const double hi = max.has_value() ? max->toDouble() : 0.0;
  AT_DISPATCH_ALL_TYPES_AND2(at::kHalf, at::kBFloat16, dt, "flagos_nvidia_clamp", [&] {
    ClampScalarKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), y.mutable_data_ptr<scalar_t>(), n,
        min.has_value(), lo, max.has_value(), hi);
  });
  CheckCuda(cudaGetLastError(), "clamp");
  return y;
}

at::Tensor ClampMinNvidia(const at::Tensor& self, const at::Scalar& min) {
  return ClampNvidia(self, min, std::nullopt);
}

at::Tensor ClampMaxNvidia(const at::Tensor& self, const at::Scalar& max) {
  return ClampNvidia(self, std::nullopt, max);
}

at::Tensor& ClampInplaceNvidia(
    at::Tensor& self,
    const ::std::optional<at::Scalar>& min,
    const ::std::optional<at::Scalar>& max) {
  TORCH_CHECK(min.has_value() || max.has_value(), "clamp_: at least one of min or max must be specified");
  const int64_t n = self.numel();
  if (n == 0) return self;
  auto res = ClampNvidia(self, min, max);
  self.copy_(res);
  return self;
}

at::Tensor ClampTensorNvidia(
    const at::Tensor& self,
    const ::std::optional<at::Tensor>& min,
    const ::std::optional<at::Tensor>& max) {
  const bool has_min = min.has_value() && min->defined();
  const bool has_max = max.has_value() && max->defined();
  TORCH_CHECK(has_min || has_max, "clamp.Tensor: at least one of min or max must be specified");
  auto dt = self.scalar_type();
  auto shape = self.sizes().vec();
  if (has_min) {
    dt = at::promote_types(dt, min->scalar_type());
    shape = at::infer_size(shape, min->sizes());
  }
  if (has_max) {
    dt = at::promote_types(dt, max->scalar_type());
    shape = at::infer_size(shape, max->sizes());
  }
  const c10::Device dev = self.device();
  auto out = at::empty(shape, c10::TensorOptions().dtype(dt).device(dev));
  const int64_t n = out.numel();
  if (n == 0) return out;
  auto x = AlignTensor(self, dev, dt);
  auto lo = has_min ? AlignTensor(*min, dev, dt) : x;
  auto hi = has_max ? AlignTensor(*max, dev, dt) : x;
  Bcast3Desc desc{};
  TORCH_CHECK(BuildBcast3Desc(out.sizes(), x, lo, hi, out, desc), "clamp.Tensor: >8 dims");
  const c10::DeviceGuard guard(dev);
  auto stream = StreamFor(dev);
  AT_DISPATCH_ALL_TYPES_AND2(at::kHalf, at::kBFloat16, dt, "flagos_nvidia_clamp_tensor", [&] {
    ClampTensorKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), lo.const_data_ptr<scalar_t>(),
        hi.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(),
        n, desc, has_min, has_max);
  });
  CheckCuda(cudaGetLastError(), "clamp.Tensor");
  return out;
}

at::Tensor& ClampInplaceTensorNvidia(
    at::Tensor& self,
    const ::std::optional<at::Tensor>& min,
    const ::std::optional<at::Tensor>& max) {
  auto res = ClampTensorNvidia(self, min, max);
  self.copy_(res);
  return self;
}

namespace {
template <UnaryMathOp Op>
at::Tensor RunUnaryFloat(const at::Tensor& self, const char* name) {
  auto dt = at::isFloatingType(self.scalar_type()) ? self.scalar_type() : DefaultFloatDtype();
  auto x = (self.scalar_type() == dt ? self : self.to(dt)).contiguous();
  auto y = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return y;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dt, "flagos_nvidia_unary_flt", [&] {
    UnaryFloatKernel<scalar_t, Op><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), y.mutable_data_ptr<scalar_t>(), n);
  });
  CheckCuda(cudaGetLastError(), name);
  return y;
}
}  // namespace

at::Tensor CosNvidia(const at::Tensor& self) { return RunUnaryFloat<UnaryMathOp::Cos>(self, "cos"); }
at::Tensor SinNvidia(const at::Tensor& self) { return RunUnaryFloat<UnaryMathOp::Sin>(self, "sin"); }
at::Tensor ReciprocalNvidia(const at::Tensor& self) {
  return RunUnaryFloat<UnaryMathOp::Reciprocal>(self, "reciprocal");
}

at::Tensor BitwiseNotNvidia(const at::Tensor& self) {
  auto x = self.contiguous();
  auto y = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return y;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_INTEGRAL_TYPES_AND(at::kBool, x.scalar_type(), "flagos_nvidia_bitwise_not", [&] {
    BitwiseNotKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), y.mutable_data_ptr<scalar_t>(), n);
  });
  CheckCuda(cudaGetLastError(), "bitwise_not");
  return y;
}

at::Tensor MaskedFillScalarNvidia(
    const at::Tensor& self, const at::Tensor& mask, const at::Scalar& value) {
  auto shape = at::infer_size(self.sizes(), mask.sizes());
  const c10::Device dev = self.device();
  auto out = at::empty(shape, self.options());
  const int64_t n = out.numel();
  if (n == 0) return out;
  auto m_bool = AlignTensor(mask, dev, at::kBool);
  Bcast2Desc desc{};
  TORCH_CHECK(BuildBcast2Desc(out.sizes(), self, m_bool, out, desc), "masked_fill: >8 dims");
  const c10::DeviceGuard guard(dev);
  auto stream = StreamFor(dev);
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, self.scalar_type(), "flagos_nvidia_masked_fill", [&] {
    scalar_t v = value.to<scalar_t>();
    MaskedFillBcastKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        self.const_data_ptr<scalar_t>(), m_bool.const_data_ptr<bool>(),
        out.mutable_data_ptr<scalar_t>(), n, desc, v);
  });
  CheckCuda(cudaGetLastError(), "masked_fill.Scalar");
  return out;
}

at::Tensor MseLossNvidia(const at::Tensor& self, const at::Tensor& target, int64_t reduction) {
  auto diff = self - target;
  auto sq = diff * diff;
  if (reduction == 0) return sq;
  if (reduction == 1) return sq.mean();
  return sq.sum();
}

// ============================================================================
// 3. SOFTMAX & REDUCTIONS
// ============================================================================

namespace {

template <typename Acc>
__device__ __forceinline__ Acc WarpReduceMax(Acc v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    Acc other = __shfl_down_sync(0xffffffff, v, offset);
    v = (isnan(v) || isnan(other)) ? static_cast<Acc>(NAN) : (v > other ? v : other);
  }
  return v;
}

template <typename Acc>
__device__ __forceinline__ Acc WarpReduceSum(Acc v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, offset);
  }
  return v;
}

template <typename Acc, int BlockThreads>
__device__ __forceinline__ Acc BlockReduceMax(Acc v, Acc* smem) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = WarpReduceMax(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  if (wid == 0) {
    constexpr int kWarps = BlockThreads / 32;
    v = (lane < kWarps) ? smem[lane] : -std::numeric_limits<Acc>::infinity();
    v = WarpReduceMax(v);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  return smem[0];
}

template <typename Acc, int BlockThreads>
__device__ __forceinline__ Acc BlockReduceSum(Acc v, Acc* smem) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = WarpReduceSum(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  if (wid == 0) {
    constexpr int kWarps = BlockThreads / 32;
    v = (lane < kWarps) ? smem[lane] : static_cast<Acc>(0);
    v = WarpReduceSum(v);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  return smem[0];
}

template <typename InT, typename OutT, bool Log>
__global__ void SoftmaxLastDimFwdKernel(
    const InT* __restrict__ inp, OutT* __restrict__ out, int64_t rows, int64_t width) {
  using Acc = std::conditional_t<std::is_same_v<InT, double> || std::is_same_v<OutT, double>, double, float>;
  __shared__ Acc smem[kThreads / 32];
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const InT* x = inp + r * width;
    OutT* y = out + r * width;
    Acc local_max = -std::numeric_limits<Acc>::infinity();
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
      Acc v = static_cast<Acc>(x[j]);
      if (isnan(v) || isnan(local_max)) local_max = static_cast<Acc>(NAN);
      else if (v > local_max) local_max = v;
    }
    const Acc row_max = BlockReduceMax<Acc, kThreads>(local_max, smem);
    Acc local_sum = static_cast<Acc>(0);
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
      const Acc diff = static_cast<Acc>(x[j]) - row_max;
      if constexpr (std::is_same_v<Acc, double>) local_sum += exp(diff);
      else local_sum += expf(diff);
    }
    const Acc row_sum = BlockReduceSum<Acc, kThreads>(local_sum, smem);
    if constexpr (Log) {
      Acc log_sum;
      if constexpr (std::is_same_v<Acc, double>) log_sum = log(row_sum);
      else log_sum = logf(row_sum);
      for (int64_t j = threadIdx.x; j < width; j += kThreads) {
        y[j] = static_cast<OutT>((static_cast<Acc>(x[j]) - row_max) - log_sum);
      }
    } else {
      const Acc inv_sum = static_cast<Acc>(1.0) / row_sum;
      for (int64_t j = threadIdx.x; j < width; j += kThreads) {
        const Acc diff = static_cast<Acc>(x[j]) - row_max;
        Acc e;
        if constexpr (std::is_same_v<Acc, double>) e = exp(diff);
        else e = expf(diff);
        y[j] = static_cast<OutT>(e * inv_sum);
      }
    }
  }
}

template <typename GradT, typename OutT, typename DstT, bool Log>
__global__ void SoftmaxLastDimBwdKernel(
    const GradT* __restrict__ grad, const OutT* __restrict__ output,
    DstT* __restrict__ grad_input, int64_t rows, int64_t width) {
  using Acc = std::conditional_t<
      std::is_same_v<GradT, double> || std::is_same_v<OutT, double> || std::is_same_v<DstT, double>,
      double, float>;
  __shared__ Acc smem[kThreads / 32];
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const GradT* dy = grad + r * width;
    const OutT* y = output + r * width;
    DstT* dx = grad_input + r * width;
    Acc local_dot = static_cast<Acc>(0);
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
      if constexpr (Log) {
        local_dot += static_cast<Acc>(dy[j]);
      } else {
        local_dot += static_cast<Acc>(dy[j]) * static_cast<Acc>(y[j]);
      }
    }
    const Acc dot = BlockReduceSum<Acc, kThreads>(local_dot, smem);
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
      const Acc g = static_cast<Acc>(dy[j]);
      const Acc o = static_cast<Acc>(y[j]);
      if constexpr (Log) {
        Acc eo;
        if constexpr (std::is_same_v<Acc, double>) eo = exp(o);
        else eo = expf(o);
        dx[j] = static_cast<DstT>(g - eo * dot);
      } else {
        dx[j] = static_cast<DstT>(o * (g - dot));
      }
    }
  }
}

template <bool Log>
at::Tensor RunSoftmaxFwd(const at::Tensor& self, int64_t dim, bool half_to_float) {
  const auto ndim = self.dim();
  if (ndim == 0) {
    auto out_dt = half_to_float ? at::kFloat : self.scalar_type();
    auto out = at::empty({}, self.options().dtype(out_dt));
    TryFillScalar(out, c10::Scalar(Log ? 0.0 : 1.0));
    return out;
  }
  const int64_t d = at::maybe_wrap_dim(dim, ndim);
  const bool need_transpose = (d != ndim - 1);
  at::Tensor x = need_transpose ? self.transpose(d, ndim - 1).contiguous() : self.contiguous();
  const auto out_dt = half_to_float ? at::kFloat : x.scalar_type();
  auto y = at::empty(x.sizes(), x.options().dtype(out_dt));
  const int64_t width = x.size(-1);
  const int64_t rows = width > 0 ? (x.numel() / width) : 0;
  if (rows > 0 && width > 0) {
    const c10::DeviceGuard guard(x.device());
    auto stream = StreamFor(x.device());
    const int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flagos_nvidia_softmax", [&] {
      if (half_to_float) {
        SoftmaxLastDimFwdKernel<scalar_t, float, Log><<<blocks, kThreads, 0, stream>>>(
            x.const_data_ptr<scalar_t>(), y.mutable_data_ptr<float>(), rows, width);
      } else {
        SoftmaxLastDimFwdKernel<scalar_t, scalar_t, Log><<<blocks, kThreads, 0, stream>>>(
            x.const_data_ptr<scalar_t>(), y.mutable_data_ptr<scalar_t>(), rows, width);
      }
    });
    CheckCuda(cudaGetLastError(), Log ? "_log_softmax" : "_softmax");
  }
  return need_transpose ? y.transpose(d, ndim - 1).contiguous() : y;
}

template <bool Log>
at::Tensor RunSoftmaxBwd(
    const at::Tensor& grad_output, const at::Tensor& output,
    int64_t dim, at::ScalarType input_dtype) {
  const auto ndim = output.dim();
  if (ndim == 0) {
    auto out = at::empty({}, output.options().dtype(input_dtype));
    TryZeroInplace(out);
    return out;
  }
  const int64_t d = at::maybe_wrap_dim(dim, ndim);
  const bool need_transpose = (d != ndim - 1);
  at::Tensor dy = need_transpose ? grad_output.transpose(d, ndim - 1).contiguous() : grad_output.contiguous();
  at::Tensor y = need_transpose ? output.transpose(d, ndim - 1).contiguous() : output.contiguous();
  if (dy.scalar_type() != y.scalar_type()) dy = dy.to(y.scalar_type());
  auto dx = at::empty(y.sizes(), y.options().dtype(input_dtype));
  const int64_t width = y.size(-1);
  const int64_t rows = width > 0 ? (y.numel() / width) : 0;
  if (rows > 0 && width > 0) {
    const c10::DeviceGuard guard(y.device());
    auto stream = StreamFor(y.device());
    const int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, y.scalar_type(), "flagos_nvidia_softmax_bwd_y", [&] {
      using YScalar = scalar_t;
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input_dtype, "flagos_nvidia_softmax_bwd_dx", [&] {
        SoftmaxLastDimBwdKernel<YScalar, YScalar, scalar_t, Log><<<blocks, kThreads, 0, stream>>>(
            dy.const_data_ptr<YScalar>(), y.const_data_ptr<YScalar>(),
            dx.mutable_data_ptr<scalar_t>(), rows, width);
      });
    });
    CheckCuda(cudaGetLastError(), Log ? "_log_softmax_backward_data" : "_softmax_backward_data");
  }
  return need_transpose ? dx.transpose(d, ndim - 1).contiguous() : dx;
}

}  // namespace

at::Tensor SoftmaxNvidia(const at::Tensor& self, int64_t dim, bool half_to_float) {
  return RunSoftmaxFwd<false>(self, dim, half_to_float);
}
at::Tensor SoftmaxBackwardDataNvidia(
    const at::Tensor& grad_output, const at::Tensor& output,
    int64_t dim, at::ScalarType input_dtype) {
  return RunSoftmaxBwd<false>(grad_output, output, dim, input_dtype);
}
at::Tensor LogSoftmaxNvidia(const at::Tensor& self, int64_t dim, bool half_to_float) {
  return RunSoftmaxFwd<true>(self, dim, half_to_float);
}
at::Tensor LogSoftmaxBackwardDataNvidia(
    const at::Tensor& grad_output, const at::Tensor& output,
    int64_t dim, at::ScalarType input_dtype) {
  return RunSoftmaxBwd<true>(grad_output, output, dim, input_dtype);
}

// ---- MaxAll / MinAll / Amax / Amin / Any / AnyDim / IsAllTrue / LinalgVectorNorm ----

namespace {

template <typename T, bool IsMax>
__device__ __forceinline__ T CombineExtreme(T a, T b) {
  if (IsNaNVal(a)) return a;
  if (IsNaNVal(b)) return b;
  if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
    float fa = static_cast<float>(a), fb = static_cast<float>(b);
    if constexpr (IsMax) return fa >= fb ? a : b;
    else return fa <= fb ? a : b;
  } else {
    if constexpr (IsMax) return a >= b ? a : b;
    else return a <= b ? a : b;
  }
}

template <typename T, bool IsMax>
__global__ void ExtremeRowsKernel(
    const T* __restrict__ inp, T* __restrict__ out, int64_t rows, int64_t width) {
  __shared__ T smem[kThreads];
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const T* row = inp + r * width;
    bool has_val = false;
    T acc{};
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
      T v = row[j];
      acc = has_val ? CombineExtreme<T, IsMax>(acc, v) : v;
      has_val = true;
    }
    if (has_val) smem[threadIdx.x] = acc;
    __syncthreads();
    const int active = static_cast<int>(width < kThreads ? width : kThreads);
    for (int s = kThreads / 2; s > 0; s >>= 1) {
      if (threadIdx.x < s && threadIdx.x + s < active) {
        smem[threadIdx.x] = CombineExtreme<T, IsMax>(smem[threadIdx.x], smem[threadIdx.x + s]);
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) out[r] = smem[0];
    __syncthreads();
  }
}

template <typename T, bool IsMax>
__global__ void ExtremeStage1Kernel(const T* __restrict__ inp, T* __restrict__ partial, int64_t n) {
  __shared__ T smem[kThreads];
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  bool has_val = false;
  T acc{};
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    T v = inp[i];
    acc = has_val ? CombineExtreme<T, IsMax>(acc, v) : v;
    has_val = true;
  }
  const int64_t base = int64_t(blockIdx.x) * blockDim.x;
  const int active = static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(kThreads, n - base)));
  if (has_val) smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = kThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s && threadIdx.x + s < active) {
      smem[threadIdx.x] = CombineExtreme<T, IsMax>(smem[threadIdx.x], smem[threadIdx.x + s]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && active > 0) partial[blockIdx.x] = smem[0];
}

template <bool IsMax>
at::Tensor RunExtremeAll(const at::Tensor& self) {
  TORCH_CHECK(self.numel() > 0, "max/min: expected non-empty tensor");
  auto x = self.contiguous();
  auto out = at::empty({}, x.options());
  const int64_t n = x.numel();
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  const int blocks = static_cast<int>(std::min<int64_t>((n + kThreads - 1) / kThreads, 1024));
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_extreme_all", [&] {
    if (blocks == 1) {
      ExtremeStage1Kernel<scalar_t, IsMax><<<1, kThreads, 0, stream>>>(
          x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), n);
    } else {
      auto partial = at::empty({blocks}, x.options());
      ExtremeStage1Kernel<scalar_t, IsMax><<<blocks, kThreads, 0, stream>>>(
          x.const_data_ptr<scalar_t>(), partial.mutable_data_ptr<scalar_t>(), n);
      ExtremeStage1Kernel<scalar_t, IsMax><<<1, kThreads, 0, stream>>>(
          partial.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), blocks);
    }
  });
  CheckCuda(cudaGetLastError(), IsMax ? "max" : "min");
  return out;
}

template <bool IsMax>
at::Tensor RunExtremeDims(const at::Tensor& self, at::IntArrayRef dims, bool keepdim) {
  const int64_t ndim = self.dim();
  if (ndim == 0) {
    return self.clone();
  }
  std::vector<bool> reduce_mask(ndim, false);
  if (dims.empty()) {
    std::fill(reduce_mask.begin(), reduce_mask.end(), true);
  } else {
    for (int64_t d : dims) {
      reduce_mask[at::maybe_wrap_dim(d, ndim)] = true;
    }
  }
  bool all_reduced = true;
  for (bool b : reduce_mask) all_reduced &= b;
  if (all_reduced) {
    auto res = RunExtremeAll<IsMax>(self);
    if (keepdim) {
      std::vector<int64_t> shp(ndim, 1);
      return res.reshape(shp);
    }
    return res;
  }
  std::vector<int64_t> perm;
  std::vector<int64_t> out_shape;
  int64_t rows = 1, width = 1;
  for (int64_t i = 0; i < ndim; ++i) {
    if (!reduce_mask[i]) {
      perm.push_back(i);
      rows *= self.size(i);
      out_shape.push_back(self.size(i));
    } else if (keepdim) {
      out_shape.push_back(1);
    }
  }
  for (int64_t i = 0; i < ndim; ++i) {
    if (reduce_mask[i]) {
      perm.push_back(i);
      width *= self.size(i);
    }
  }
  TORCH_CHECK(width > 0, "amax/amin: cannot reduce empty dimension");
  auto x = self.permute(perm).contiguous();
  auto out = at::empty(out_shape, x.options());
  if (rows > 0) {
    const c10::DeviceGuard guard(x.device());
    auto stream = StreamFor(x.device());
    const int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
    AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_amax", [&] {
      ExtremeRowsKernel<scalar_t, IsMax><<<blocks, kThreads, 0, stream>>>(
          x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), rows, width);
    });
    CheckCuda(cudaGetLastError(), IsMax ? "amax" : "amin");
  }
  return out;
}

template <typename T>
__global__ void AnyAllKernel(const T* __restrict__ inp, bool* __restrict__ out, int64_t n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (IsTruthy(inp[i])) {
      *out = true;
      return;
    }
  }
}

template <typename T>
__global__ void AllTrueKernel(const T* __restrict__ inp, bool* __restrict__ out, int64_t n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (!IsTruthy(inp[i])) {
      *out = false;
      return;
    }
  }
}

template <typename T>
__global__ void AnyRowsKernel(
    const T* __restrict__ inp, bool* __restrict__ out, int64_t rows, int64_t width) {
  __shared__ int found;
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    if (threadIdx.x == 0) found = 0;
    __syncthreads();
    const T* row = inp + r * width;
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
      if (IsTruthy(row[j])) {
        found = 1;
        break;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) out[r] = (found != 0);
    __syncthreads();
  }
}

enum class NormKind : int { L2 = 0, L1 = 1, Inf = 2, NegInf = 3, Zero = 4, GeneralP = 5 };

template <typename InT, typename OutT, NormKind Kind>
__global__ void VectorNormRowsKernel(
    const InT* __restrict__ inp, OutT* __restrict__ out,
    int64_t rows, int64_t width, double ord) {
  using Acc = std::conditional_t<std::is_same_v<InT, double> || std::is_same_v<OutT, double>, double, float>;
  __shared__ Acc smem[kThreads / 32];
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const InT* row = inp + r * width;
    if constexpr (Kind == NormKind::Inf) {
      Acc acc = static_cast<Acc>(0);
      for (int64_t j = threadIdx.x; j < width; j += kThreads) {
        Acc v = fabs(static_cast<Acc>(row[j]));
        if (isnan(v) || isnan(acc)) acc = static_cast<Acc>(NAN);
        else if (v > acc) acc = v;
      }
      Acc res = BlockReduceMax<Acc, kThreads>(acc, smem);
      if (threadIdx.x == 0) out[r] = static_cast<OutT>(res);
    } else if constexpr (Kind == NormKind::NegInf) {
      Acc acc = -std::numeric_limits<Acc>::infinity();
      for (int64_t j = threadIdx.x; j < width; j += kThreads) {
        Acc v = -fabs(static_cast<Acc>(row[j]));
        if (isnan(v) || isnan(acc)) acc = static_cast<Acc>(NAN);
        else if (v > acc) acc = v;
      }
      Acc res = -BlockReduceMax<Acc, kThreads>(acc, smem);
      if (threadIdx.x == 0) out[r] = static_cast<OutT>(res);
    } else {
      Acc acc = static_cast<Acc>(0);
      const Acc p = static_cast<Acc>(ord);
      for (int64_t j = threadIdx.x; j < width; j += kThreads) {
        Acc v = static_cast<Acc>(row[j]);
        if constexpr (Kind == NormKind::L2) {
          acc += v * v;
        } else if constexpr (Kind == NormKind::L1) {
          acc += fabs(v);
        } else if constexpr (Kind == NormKind::Zero) {
          acc += (v != static_cast<Acc>(0)) ? static_cast<Acc>(1) : static_cast<Acc>(0);
        } else {
          if constexpr (std::is_same_v<Acc, double>) acc += pow(fabs(v), p);
          else acc += powf(fabsf(v), p);
        }
      }
      Acc sum = BlockReduceSum<Acc, kThreads>(acc, smem);
      if (threadIdx.x == 0) {
        Acc res = sum;
        if constexpr (Kind == NormKind::L2) {
          if constexpr (std::is_same_v<Acc, double>) res = sqrt(sum);
          else res = sqrtf(sum);
        } else if constexpr (Kind == NormKind::GeneralP) {
          if constexpr (std::is_same_v<Acc, double>) res = pow(sum, 1.0 / p);
          else res = powf(sum, 1.0f / p);
        }
        out[r] = static_cast<OutT>(res);
      }
    }
    __syncthreads();
  }
}

}  // namespace

at::Tensor MaxAllNvidia(const at::Tensor& self) { return RunExtremeAll<true>(self); }
at::Tensor MinAllNvidia(const at::Tensor& self) { return RunExtremeAll<false>(self); }
at::Tensor AmaxNvidia(const at::Tensor& self, at::IntArrayRef dim, bool keepdim) {
  return RunExtremeDims<true>(self, dim, keepdim);
}
at::Tensor AminNvidia(const at::Tensor& self, at::IntArrayRef dim, bool keepdim) {
  return RunExtremeDims<false>(self, dim, keepdim);
}

at::Tensor AnyAllNvidia(const at::Tensor& self) {
  auto out = at::empty({}, self.options().dtype(at::kBool));
  TryZeroInplace(out);
  const int64_t n = self.numel();
  if (n == 0) return out;
  auto x = self.contiguous();
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_any", [&] {
    AnyAllKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<bool>(), n);
  });
  CheckCuda(cudaGetLastError(), "any");
  return out;
}

at::Tensor IsAllTrueNvidia(const at::Tensor& self) {
  auto out = at::empty({}, self.options().dtype(at::kBool));
  TryFillScalar(out, c10::Scalar(true));
  const int64_t n = self.numel();
  if (n == 0) return out;
  auto x = self.contiguous();
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_is_all_true", [&] {
    AllTrueKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<bool>(), n);
  });
  CheckCuda(cudaGetLastError(), "_is_all_true");
  return out;
}

at::Tensor AnyDimNvidia(const at::Tensor& self, int64_t dim, bool keepdim) {
  const int64_t ndim = self.dim();
  if (ndim == 0) {
    return AnyAllNvidia(self);
  }
  const int64_t d = at::maybe_wrap_dim(dim, ndim);
  std::vector<int64_t> perm;
  std::vector<int64_t> out_shape;
  int64_t rows = 1;
  for (int64_t i = 0; i < ndim; ++i) {
    if (i != d) {
      perm.push_back(i);
      rows *= self.size(i);
      out_shape.push_back(self.size(i));
    } else if (keepdim) {
      out_shape.push_back(1);
    }
  }
  perm.push_back(d);
  const int64_t width = self.size(d);
  auto out = at::empty(out_shape, self.options().dtype(at::kBool));
  if (rows == 0) return out;
  if (width == 0) {
    TryZeroInplace(out);
    return out;
  }
  auto x = self.permute(perm).contiguous();
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  const int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_any_dim", [&] {
    AnyRowsKernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<bool>(), rows, width);
  });
  CheckCuda(cudaGetLastError(), "any.dim");
  return out;
}

at::Tensor LinalgVectorNormNvidia(
    const at::Tensor& self, const at::Scalar& ord_scalar,
    at::OptionalIntArrayRef dim_opt, bool keepdim,
    ::std::optional<at::ScalarType> dtype_opt) {
  const auto out_dt = dtype_opt.value_or(self.scalar_type());
  const double ord = ord_scalar.toDouble();
  const int64_t ndim = self.dim();
  std::vector<bool> reduce_mask(ndim, false);
  if (!dim_opt.has_value() || dim_opt->empty()) {
    std::fill(reduce_mask.begin(), reduce_mask.end(), true);
  } else {
    for (int64_t d : *dim_opt) {
      reduce_mask[at::maybe_wrap_dim(d, ndim)] = true;
    }
  }
  std::vector<int64_t> perm;
  std::vector<int64_t> out_shape;
  int64_t rows = 1, width = 1;
  for (int64_t i = 0; i < ndim; ++i) {
    if (!reduce_mask[i]) {
      perm.push_back(i);
      rows *= self.size(i);
      out_shape.push_back(self.size(i));
    } else if (keepdim) {
      out_shape.push_back(1);
    }
  }
  for (int64_t i = 0; i < ndim; ++i) {
    if (reduce_mask[i]) {
      perm.push_back(i);
      width *= self.size(i);
    }
  }
  auto out = at::empty(out_shape, self.options().dtype(out_dt));
  if (rows == 0) return out;
  if (width == 0) {
    if (std::isinf(ord) && ord < 0) TryFillScalar(out, c10::Scalar(std::numeric_limits<double>::infinity()));
    else TryZeroInplace(out);
    return out;
  }
  auto x = (ndim == 0) ? self.reshape({1}).contiguous() : self.permute(perm).contiguous();
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  const int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
  auto launch = [&](auto kind_tag) {
    constexpr NormKind Kind = decltype(kind_tag)::value;
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flagos_nvidia_vnorm_in", [&] {
      using InT = scalar_t;
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dt, "flagos_nvidia_vnorm_out", [&] {
        VectorNormRowsKernel<InT, scalar_t, Kind><<<blocks, kThreads, 0, stream>>>(
            x.const_data_ptr<InT>(), out.mutable_data_ptr<scalar_t>(), rows, width, ord);
      });
    });
  };
  if (ord == 2.0) launch(std::integral_constant<NormKind, NormKind::L2>{});
  else if (ord == 1.0) launch(std::integral_constant<NormKind, NormKind::L1>{});
  else if (std::isinf(ord) && ord > 0) launch(std::integral_constant<NormKind, NormKind::Inf>{});
  else if (std::isinf(ord) && ord < 0) launch(std::integral_constant<NormKind, NormKind::NegInf>{});
  else if (ord == 0.0) launch(std::integral_constant<NormKind, NormKind::Zero>{});
  else launch(std::integral_constant<NormKind, NormKind::GeneralP>{});
  CheckCuda(cudaGetLastError(), "linalg_vector_norm");
  return out;
}

// ============================================================================
// 4. INDEXING, SCAN, PADDING & SCATTER
// ============================================================================

namespace {

template <typename T>
__global__ void CumsumFiberKernel(
    const T* __restrict__ inp, T* __restrict__ out,
    int64_t outer, int64_t dim_size, int64_t inner) {
  using Acc = std::conditional_t<
      std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>, float, T>;
  const int64_t total_fibers = outer * inner;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t f = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; f < total_fibers; f += stride) {
    const int64_t o = f / inner;
    const int64_t in = f % inner;
    const int64_t base = o * dim_size * inner + in;
    Acc running = static_cast<Acc>(0);
    for (int64_t k = 0; k < dim_size; ++k) {
      running = static_cast<Acc>(running + static_cast<Acc>(inp[base + k * inner]));
      out[base + k * inner] = static_cast<T>(running);
    }
  }
}

template <typename T>
__global__ void TruthyFlagsKernel(const T* __restrict__ inp, int64_t* __restrict__ flags, int64_t n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    flags[i] = IsTruthy(inp[i]) ? 1 : 0;
  }
}

struct ShapeDesc {
  int ndim;
  int64_t sizes[kMaxDims];
};

__global__ void NonzeroUnpackKernel(
    const int64_t* __restrict__ flags, const int64_t* __restrict__ offsets,
    int64_t* __restrict__ out, int64_t n, ShapeDesc shape) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (flags[i]) {
      const int64_t row = offsets[i];
      int64_t rem = i;
      for (int d = shape.ndim - 1; d >= 0; --d) {
        out[row * shape.ndim + d] = rem % shape.sizes[d];
        rem /= shape.sizes[d];
      }
    }
  }
}

template <typename ValT, typename IdxT>
__global__ void EmbeddingFwdKernel(
    const ValT* __restrict__ weight, const IdxT* __restrict__ indices,
    ValT* __restrict__ out, int64_t num_indices, int64_t embed_dim, int64_t num_weights) {
  const int64_t total = num_indices * embed_dim;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t row = i / embed_dim;
    const int64_t col = i % embed_dim;
    const int64_t idx = static_cast<int64_t>(indices[row]);
    if (idx >= 0 && idx < num_weights) {
      out[i] = weight[idx * embed_dim + col];
    }
  }
}

template <typename IdxT>
__global__ void CountFreqKernel(
    const IdxT* __restrict__ indices, int32_t* __restrict__ counts,
    int64_t n, int64_t num_weights, int64_t padding_idx) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const int64_t idx = static_cast<int64_t>(indices[i]);
    if (idx >= 0 && idx < num_weights && idx != padding_idx) {
      atomicAdd(&counts[idx], 1);
    }
  }
}

template <typename ValT, typename AccT, typename IdxT>
__global__ void EmbeddingBwdAtomicKernel(
    const ValT* __restrict__ grad_out, const IdxT* __restrict__ indices,
    AccT* __restrict__ grad_weight, const int32_t* __restrict__ counts,
    int64_t num_indices, int64_t embed_dim, int64_t num_weights, int64_t padding_idx) {
  const int64_t total = num_indices * embed_dim;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t row = i / embed_dim;
    const int64_t col = i % embed_dim;
    const int64_t idx = static_cast<int64_t>(indices[row]);
    if (idx >= 0 && idx < num_weights && idx != padding_idx) {
      AccT val = static_cast<AccT>(grad_out[i]);
      if (counts != nullptr) {
        const int32_t c = counts[idx];
        if (c > 1) val /= static_cast<AccT>(c);
      }
      atomicAdd(&grad_weight[idx * embed_dim + col], val);
    }
  }
}

__global__ void RepeatInterleaveBSearchKernel(
    const int64_t* __restrict__ cumsum, int64_t num_repeats,
    int64_t* __restrict__ out, int64_t total) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    int64_t lo = 0, hi = num_repeats;
    while (lo < hi) {
      const int64_t mid = lo + ((hi - lo) >> 1);
      if (cumsum[mid] <= i) lo = mid + 1;
      else hi = mid;
    }
    out[i] = lo;
  }
}

template <typename T>
__global__ void MaskedSelectScatterKernel(
    const T* __restrict__ self, const int64_t* __restrict__ flags,
    const int64_t* __restrict__ offsets, T* __restrict__ out, int64_t n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (flags[i]) {
      out[offsets[i]] = self[i];
    }
  }
}

template <typename T>
__global__ void MaskedScatterKernel(
    const T* __restrict__ self, const int64_t* __restrict__ flags,
    const int64_t* __restrict__ offsets, const T* __restrict__ source,
    T* __restrict__ out, int64_t n, int64_t src_n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (flags[i]) {
      const int64_t off = offsets[i];
      out[i] = (off < src_n) ? source[off] : self[i];
    } else {
      out[i] = self[i];
    }
  }
}

__global__ void MaskedScatterRowsBytesVec16Kernel(
    const uint4* __restrict__ self,
    const bool* __restrict__ row_mask,
    const int64_t* __restrict__ row_offsets,
    const uint4* __restrict__ source,
    uint4* __restrict__ out,
    int64_t num_rows,
    int64_t vecs_per_row,
    int64_t src_rows) {
  for (int64_t r = blockIdx.x; r < num_rows; r += gridDim.x) {
    const bool take = row_mask[r];
    const uint4* src_ptr = self + r * vecs_per_row;
    if (take) {
      const int64_t sr = row_offsets[r];
      if (sr < src_rows) {
        src_ptr = source + sr * vecs_per_row;
      }
    }
    uint4* dst_ptr = out + r * vecs_per_row;
    for (int64_t v = threadIdx.x; v < vecs_per_row; v += blockDim.x) {
      dst_ptr[v] = src_ptr[v];
    }
  }
}

template <typename T>
__global__ void MaskedScatterRowsScalarKernel(
    const T* __restrict__ self,
    const bool* __restrict__ row_mask,
    const int64_t* __restrict__ row_offsets,
    const T* __restrict__ source,
    T* __restrict__ out,
    int64_t num_rows,
    int64_t row_elems,
    int64_t src_rows) {
  for (int64_t r = blockIdx.x; r < num_rows; r += gridDim.x) {
    const bool take = row_mask[r];
    const T* src_ptr = self + r * row_elems;
    if (take) {
      const int64_t sr = row_offsets[r];
      if (sr < src_rows) {
        src_ptr = source + sr * row_elems;
      }
    }
    T* dst_ptr = out + r * row_elems;
    for (int64_t c = threadIdx.x; c < row_elems; c += blockDim.x) {
      dst_ptr[c] = src_ptr[c];
    }
  }
}

template <typename T>
__device__ __forceinline__ void AtomicAddVal(T* addr, T val) {
  atomicAdd(addr, val);
}
template <>
__device__ __forceinline__ void AtomicAddVal<int64_t>(int64_t* addr, int64_t val) {
  atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val));
}
template <>
__device__ __forceinline__ void AtomicAddVal<c10::BFloat16>(c10::BFloat16* addr, c10::BFloat16 val) {
  atomicAdd(reinterpret_cast<__nv_bfloat16*>(addr), __float2bfloat16(static_cast<float>(val)));
}
template <>
__device__ __forceinline__ void AtomicAddVal<c10::Half>(c10::Half* addr, c10::Half val) {
  atomicAdd(reinterpret_cast<__half*>(addr), __float2half(static_cast<float>(val)));
}

struct ScatterAddDesc {
  int ndim;
  int dim;
  int64_t idx_sizes[kMaxDims];
  int64_t idx_strides[kMaxDims];
  int64_t src_strides[kMaxDims];
  int64_t self_strides[kMaxDims];
  int64_t self_dim_size;
};

template <typename T>
__global__ void ScatterAddKernel(
    T* __restrict__ self, const int64_t* __restrict__ index,
    const T* __restrict__ src, int64_t n, ScatterAddDesc desc) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    int64_t rem = i;
    int64_t o_idx = 0, o_src = 0, o_self = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.idx_sizes[d];
      const int64_t coord = rem % sz;
      rem /= sz;
      o_idx += coord * desc.idx_strides[d];
      o_src += coord * desc.src_strides[d];
      if (d != desc.dim) {
        o_self += coord * desc.self_strides[d];
      }
    }
    const int64_t target_idx = index[o_idx];
    if (target_idx >= 0 && target_idx < desc.self_dim_size) {
      o_self += target_idx * desc.self_strides[desc.dim];
      AtomicAddVal<T>(&self[o_self], src[o_src]);
    }
  }
}

void ExclusiveSumInt64Async(
    const at::Tensor& flags, at::Tensor& offsets, cudaStream_t stream) {
  const int64_t n = flags.numel();
  if (n == 0) return;
  size_t temp_bytes = 0;
  CheckCuda(
      cub::DeviceScan::ExclusiveSum(
          nullptr, temp_bytes,
          flags.const_data_ptr<int64_t>(), offsets.mutable_data_ptr<int64_t>(), n, stream),
      "cub ExclusiveSumAsync query");
  auto temp = at::empty({static_cast<int64_t>(std::max<size_t>(temp_bytes, 1))},
                        flags.options().dtype(at::kByte));
  CheckCuda(
      cub::DeviceScan::ExclusiveSum(
          temp.mutable_data_ptr(), temp_bytes,
          flags.const_data_ptr<int64_t>(), offsets.mutable_data_ptr<int64_t>(), n, stream),
      "cub ExclusiveSumAsync run");
}

void ExclusiveSumInt64(
    const at::Tensor& flags, at::Tensor& offsets, int64_t& total_out, cudaStream_t stream) {
  const int64_t n = flags.numel();
  if (n == 0) {
    total_out = 0;
    return;
  }
  size_t temp_bytes = 0;
  CheckCuda(
      cub::DeviceScan::ExclusiveSum(
          nullptr, temp_bytes,
          flags.const_data_ptr<int64_t>(), offsets.mutable_data_ptr<int64_t>(), n, stream),
      "cub ExclusiveSum query");
  auto temp = at::empty({static_cast<int64_t>(std::max<size_t>(temp_bytes, 1))},
                        flags.options().dtype(at::kByte));
  CheckCuda(
      cub::DeviceScan::ExclusiveSum(
          temp.mutable_data_ptr(), temp_bytes,
          flags.const_data_ptr<int64_t>(), offsets.mutable_data_ptr<int64_t>(), n, stream),
      "cub ExclusiveSum run");
  int64_t last_off = 0, last_flg = 0;
  CheckCuda(
      cudaMemcpyAsync(&last_off, offsets.const_data_ptr<int64_t>() + (n - 1),
                      sizeof(int64_t), cudaMemcpyDeviceToHost, stream),
      "ExclusiveSum copy last_off");
  CheckCuda(
      cudaMemcpyAsync(&last_flg, flags.const_data_ptr<int64_t>() + (n - 1),
                      sizeof(int64_t), cudaMemcpyDeviceToHost, stream),
      "ExclusiveSum copy last_flg");
  CheckCuda(cudaStreamSynchronize(stream), "ExclusiveSum sync");
  total_out = last_off + last_flg;
}

}  // namespace

at::Tensor CumsumNvidia(
    const at::Tensor& self, int64_t dim, ::std::optional<at::ScalarType> dtype_opt) {
  at::ScalarType out_dt = self.scalar_type();
  if (dtype_opt.has_value()) {
    out_dt = *dtype_opt;
  } else if (out_dt == at::kBool || out_dt == at::kByte || out_dt == at::kChar ||
             out_dt == at::kShort || out_dt == at::kInt) {
    out_dt = at::kLong;
  }
  auto x = (self.scalar_type() == out_dt ? self : self.to(out_dt)).contiguous();
  if (x.dim() == 0) {
    at::maybe_wrap_dim(dim, 1);
    return x.clone();
  }
  const int64_t d = at::maybe_wrap_dim(dim, x.dim());
  auto out = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return out;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());

  int64_t outer = 1, inner = 1;
  for (int64_t i = 0; i < d; ++i) outer *= x.size(i);
  const int64_t dim_size = x.size(d);
  for (int64_t i = d + 1; i < x.dim(); ++i) inner *= x.size(i);

  // Fast CUB DeviceScan::InclusiveSum for 1D (or outer*inner == 1)
  if (outer == 1 && inner == 1 &&
      (out_dt == at::kLong || out_dt == at::kInt || out_dt == at::kFloat || out_dt == at::kDouble)) {
    AT_DISPATCH_ALL_TYPES(out_dt, "flagos_nvidia_cumsum_cub", [&] {
      size_t temp_bytes = 0;
      CheckCuda(
          cub::DeviceScan::InclusiveSum(
              nullptr, temp_bytes,
              x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), dim_size, stream),
          "cumsum cub query");
      auto temp = at::empty({static_cast<int64_t>(std::max<size_t>(temp_bytes, 1))},
                            x.options().dtype(at::kByte));
      CheckCuda(
          cub::DeviceScan::InclusiveSum(
              temp.mutable_data_ptr(), temp_bytes,
              x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), dim_size, stream),
          "cumsum cub run");
    });
    return out;
  }

  const int64_t fibers = outer * inner;
  AT_DISPATCH_ALL_TYPES_AND2(at::kHalf, at::kBFloat16, out_dt, "flagos_nvidia_cumsum", [&] {
    CumsumFiberKernel<scalar_t><<<BlocksFor(fibers), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), outer, dim_size, inner);
  });
  CheckCuda(cudaGetLastError(), "cumsum");
  return out;
}

at::Tensor NonzeroNvidia(const at::Tensor& self) {
  const int64_t ndim = self.dim();
  const int64_t n = self.numel();
  auto idx_opts = self.options().dtype(at::kLong);
  if (n == 0) {
    return at::empty({0, ndim}, idx_opts);
  }
  auto x = self.contiguous();
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  auto flags = at::empty({n}, idx_opts);
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_nonzero", [&] {
    TruthyFlagsKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), flags.mutable_data_ptr<int64_t>(), n);
  });
  CheckCuda(cudaGetLastError(), "nonzero flags");
  auto offsets = at::empty({n}, idx_opts);
  int64_t nnz = 0;
  ExclusiveSumInt64(flags, offsets, nnz, stream);
  auto out = at::empty({nnz, ndim}, idx_opts);
  if (nnz == 0 || ndim == 0) return out;
  TORCH_CHECK(ndim <= kMaxDims, "nonzero: >8 dims not supported");
  ShapeDesc desc{};
  desc.ndim = static_cast<int>(ndim);
  for (int i = 0; i < desc.ndim; ++i) desc.sizes[i] = x.size(i);
  NonzeroUnpackKernel<<<BlocksFor(n), kThreads, 0, stream>>>(
      flags.const_data_ptr<int64_t>(), offsets.const_data_ptr<int64_t>(),
      out.mutable_data_ptr<int64_t>(), n, desc);
  CheckCuda(cudaGetLastError(), "nonzero unpack");
  return out;
}

at::Tensor EmbeddingNvidia(
    const at::Tensor& weight, const at::Tensor& indices,
    int64_t /*padding_idx*/, bool /*scale_grad_by_freq*/, bool /*sparse*/) {
  TORCH_CHECK(weight.dim() == 2, "embedding: weight must be 2D");
  auto w = weight.contiguous();
  auto idx = indices.contiguous();
  std::vector<int64_t> out_shape(idx.sizes().begin(), idx.sizes().end());
  const int64_t num_weights = w.size(0);
  const int64_t embed_dim = w.size(1);
  out_shape.push_back(embed_dim);
  auto out = at::empty(out_shape, w.options());
  const int64_t num_indices = idx.numel();
  if (num_indices == 0 || embed_dim == 0) return out;
  const c10::DeviceGuard guard(w.device());
  auto stream = StreamFor(w.device());
  const int64_t total = num_indices * embed_dim;
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, w.scalar_type(), "flagos_nvidia_embedding", [&] {
    if (idx.scalar_type() == at::kInt) {
      EmbeddingFwdKernel<scalar_t, int32_t><<<BlocksFor(total), kThreads, 0, stream>>>(
          w.const_data_ptr<scalar_t>(), idx.const_data_ptr<int32_t>(),
          out.mutable_data_ptr<scalar_t>(), num_indices, embed_dim, num_weights);
    } else {
      auto idx64 = (idx.scalar_type() == at::kLong) ? idx : idx.to(at::kLong);
      EmbeddingFwdKernel<scalar_t, int64_t><<<BlocksFor(total), kThreads, 0, stream>>>(
          w.const_data_ptr<scalar_t>(), idx64.const_data_ptr<int64_t>(),
          out.mutable_data_ptr<scalar_t>(), num_indices, embed_dim, num_weights);
    }
  });
  CheckCuda(cudaGetLastError(), "embedding");
  return out;
}

at::Tensor EmbeddingDenseBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& indices,
    int64_t num_weights, int64_t padding_idx, bool scale_grad_by_freq) {
  auto go = grad_output.contiguous();
  auto idx = indices.contiguous();
  const int64_t embed_dim = go.size(-1);
  const int64_t num_indices = idx.numel();
  auto out = at::empty({num_weights, embed_dim}, go.options());
  TryZeroInplace(out);
  if (num_indices == 0 || embed_dim == 0 || num_weights == 0) return out;

  const c10::DeviceGuard guard(go.device());
  auto stream = StreamFor(go.device());
  at::Tensor counts;
  const int32_t* counts_ptr = nullptr;
  if (scale_grad_by_freq) {
    counts = at::empty({num_weights}, go.options().dtype(at::kInt));
    TryZeroInplace(counts);
    if (idx.scalar_type() == at::kInt) {
      CountFreqKernel<int32_t><<<BlocksFor(num_indices), kThreads, 0, stream>>>(
          idx.const_data_ptr<int32_t>(), counts.mutable_data_ptr<int32_t>(),
          num_indices, num_weights, padding_idx);
    } else {
      auto idx64 = (idx.scalar_type() == at::kLong) ? idx : idx.to(at::kLong);
      CountFreqKernel<int64_t><<<BlocksFor(num_indices), kThreads, 0, stream>>>(
          idx64.const_data_ptr<int64_t>(), counts.mutable_data_ptr<int32_t>(),
          num_indices, num_weights, padding_idx);
    }
    counts_ptr = counts.const_data_ptr<int32_t>();
  }

  const auto dt = go.scalar_type();
  const bool use_fp32_acc = (dt == at::kHalf || dt == at::kBFloat16);
  at::Tensor acc_buf = use_fp32_acc
      ? at::empty({num_weights, embed_dim}, go.options().dtype(at::kFloat))
      : out;
  if (use_fp32_acc) TryZeroInplace(acc_buf);

  const int64_t total = num_indices * embed_dim;
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dt, "flagos_nvidia_embedding_bwd", [&] {
    using AccT = std::conditional_t<std::is_same_v<scalar_t, double>, double, float>;
    if (idx.scalar_type() == at::kInt) {
      EmbeddingBwdAtomicKernel<scalar_t, AccT, int32_t><<<BlocksFor(total), kThreads, 0, stream>>>(
          go.const_data_ptr<scalar_t>(), idx.const_data_ptr<int32_t>(),
          acc_buf.mutable_data_ptr<AccT>(), counts_ptr,
          num_indices, embed_dim, num_weights, padding_idx);
    } else {
      auto idx64 = (idx.scalar_type() == at::kLong) ? idx : idx.to(at::kLong);
      EmbeddingBwdAtomicKernel<scalar_t, AccT, int64_t><<<BlocksFor(total), kThreads, 0, stream>>>(
          go.const_data_ptr<scalar_t>(), idx64.const_data_ptr<int64_t>(),
          acc_buf.mutable_data_ptr<AccT>(), counts_ptr,
          num_indices, embed_dim, num_weights, padding_idx);
    }
  });
  CheckCuda(cudaGetLastError(), "embedding_dense_backward");
  if (use_fp32_acc) {
    out.copy_(acc_buf);
  }
  return out;
}

at::Tensor RepeatInterleaveTensorNvidia(
    const at::Tensor& repeats, ::std::optional<int64_t> output_size) {
  TORCH_CHECK(repeats.dim() == 1, "repeat_interleave.Tensor: repeats must be 1D");
  auto rep64 = (repeats.scalar_type() == at::kLong ? repeats : repeats.to(at::kLong)).contiguous();
  const int64_t n = rep64.numel();
  auto idx_opts = rep64.options();
  if (n == 0) {
    return at::empty({output_size.value_or(0)}, idx_opts);
  }
  const c10::DeviceGuard guard(rep64.device());
  auto stream = StreamFor(rep64.device());
  auto cumsum = at::empty({n}, idx_opts);
  size_t temp_bytes = 0;
  CheckCuda(
      cub::DeviceScan::InclusiveSum(
          nullptr, temp_bytes,
          rep64.const_data_ptr<int64_t>(), cumsum.mutable_data_ptr<int64_t>(), n, stream),
      "repeat_interleave cub query");
  auto temp = at::empty({static_cast<int64_t>(std::max<size_t>(temp_bytes, 1))},
                        rep64.options().dtype(at::kByte));
  CheckCuda(
      cub::DeviceScan::InclusiveSum(
          temp.mutable_data_ptr(), temp_bytes,
          rep64.const_data_ptr<int64_t>(), cumsum.mutable_data_ptr<int64_t>(), n, stream),
      "repeat_interleave cub run");

  int64_t total = 0;
  if (output_size.has_value()) {
    total = *output_size;
  } else {
    CheckCuda(
        cudaMemcpyAsync(&total, cumsum.const_data_ptr<int64_t>() + (n - 1),
                        sizeof(int64_t), cudaMemcpyDeviceToHost, stream),
        "repeat_interleave copy total");
    CheckCuda(cudaStreamSynchronize(stream), "repeat_interleave sync");
  }
  auto out = at::empty({total}, idx_opts);
  if (total == 0) return out;
  RepeatInterleaveBSearchKernel<<<BlocksFor(total), kThreads, 0, stream>>>(
      cumsum.const_data_ptr<int64_t>(), n, out.mutable_data_ptr<int64_t>(), total);
  CheckCuda(cudaGetLastError(), "repeat_interleave.Tensor");
  return out;
}

at::Tensor ConstantPadNdNvidia(
    const at::Tensor& self, at::IntArrayRef pad, const at::Scalar& value) {
  TORCH_CHECK(pad.size() % 2 == 0, "constant_pad_nd: pad length must be even");
  const int64_t l_pad = static_cast<int64_t>(pad.size()) / 2;
  const int64_t ndim = self.dim();
  TORCH_CHECK(l_pad <= ndim, "constant_pad_nd: pad dims exceed input dims");
  std::vector<int64_t> out_shape(self.sizes().begin(), self.sizes().end());
  for (int64_t i = 0; i < l_pad; ++i) {
    const int64_t d = ndim - 1 - i;
    const int64_t pad_l = pad[2 * i];
    const int64_t pad_r = pad[2 * i + 1];
    out_shape[d] = self.size(d) + pad_l + pad_r;
    TORCH_CHECK(out_shape[d] >= 0, "constant_pad_nd: resulting dim size is negative");
  }
  auto out = at::empty(out_shape, self.options());
  if (out.numel() == 0) return out;
  TORCH_CHECK(TryFillScalar(out, value), "constant_pad_nd: fill failed");

  at::Tensor src_view = self;
  at::Tensor dst_view = out;
  bool any_empty = false;
  for (int64_t i = 0; i < l_pad; ++i) {
    const int64_t d = ndim - 1 - i;
    const int64_t pad_l = pad[2 * i];
    const int64_t pad_r = pad[2 * i + 1];
    const int64_t src_start = std::max<int64_t>(0, -pad_l);
    const int64_t src_end = std::min<int64_t>(self.size(d), self.size(d) + pad_r);
    const int64_t len = src_end - src_start;
    if (len <= 0) {
      any_empty = true;
      break;
    }
    const int64_t dst_start = std::max<int64_t>(0, pad_l);
    src_view = src_view.narrow(d, src_start, len);
    dst_view = dst_view.narrow(d, dst_start, len);
  }
  if (!any_empty && dst_view.numel() > 0) {
    dst_view.copy_(src_view);
  }
  return out;
}

at::Tensor MaskedSelectNvidia(const at::Tensor& self, const at::Tensor& mask) {
  auto bcast = at::broadcast_tensors({self, mask.to(at::kBool)});
  auto x = bcast[0].contiguous();
  auto m = bcast[1].contiguous();
  const int64_t n = x.numel();
  if (n == 0) return at::empty({0}, x.options());
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  auto idx_opts = x.options().dtype(at::kLong);
  auto flags = at::empty({n}, idx_opts);
  TruthyFlagsKernel<bool><<<BlocksFor(n), kThreads, 0, stream>>>(
      m.const_data_ptr<bool>(), flags.mutable_data_ptr<int64_t>(), n);
  auto offsets = at::empty({n}, idx_opts);
  int64_t count = 0;
  ExclusiveSumInt64(flags, offsets, count, stream);
  auto out = at::empty({count}, x.options());
  if (count == 0) return out;
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_masked_select", [&] {
    MaskedSelectScatterKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), flags.const_data_ptr<int64_t>(),
        offsets.const_data_ptr<int64_t>(), out.mutable_data_ptr<scalar_t>(), n);
  });
  CheckCuda(cudaGetLastError(), "masked_select");
  return out;
}

at::Tensor MaskedScatterNvidia(
    const at::Tensor& self, const at::Tensor& mask, const at::Tensor& source) {
  auto bool_mask = (mask.scalar_type() == at::kBool) ? mask : mask.to(at::kBool);
  // Fast zero-host-sync row-broadcast path: when mask is uniform across the last
  // dimension (e.g. Qwen3.5 image_mask expanded across hidden_size=2560), scan only
  // num_rows = numel / D instead of all numel elements and copy whole rows with uint4.
  const bool mask_last_uniform =
      (bool_mask.dim() == 0) ||
      (bool_mask.size(-1) == 1) ||
      (bool_mask.stride(-1) == 0);
  if (self.dim() >= 2 && mask_last_uniform && self.size(-1) > 1 &&
      bool_mask.dim() <= self.dim() &&
      at::is_expandable_to(bool_mask.sizes(), self.sizes())) {
    const int64_t D = self.size(-1);
    if (source.numel() % D == 0) {
      auto x = self.contiguous();
      const int64_t n = x.numel();
      auto out = at::empty_like(x);
      if (n == 0) return out;
      const int64_t R = n / D;
      auto src = (source.scalar_type() == x.scalar_type()
                      ? source
                      : source.to(x.scalar_type()))
                     .contiguous();
      const int64_t src_rows = src.numel() / D;
      // Extract 1D contiguous row_mask of length R without expanding the last dim.
      at::Tensor m_lead = (bool_mask.dim() > 0) ? bool_mask.select(-1, 0) : bool_mask;
      std::vector<int64_t> row_shape(x.sizes().begin(), x.sizes().end() - 1);
      auto row_mask = m_lead.expand(row_shape).contiguous().view({R});
      const c10::DeviceGuard guard(x.device());
      auto stream = StreamFor(x.device());
      auto idx_opts = x.options().dtype(at::kLong);
      auto flags = at::empty({R}, idx_opts);
      TruthyFlagsKernel<bool><<<BlocksFor(R), kThreads, 0, stream>>>(
          row_mask.const_data_ptr<bool>(), flags.mutable_data_ptr<int64_t>(), R);
      auto offsets = at::empty({R}, idx_opts);
      ExclusiveSumInt64Async(flags, offsets, stream);
      const int64_t row_bytes = D * static_cast<int64_t>(x.element_size());
      const int blocks = static_cast<int>(std::min<int64_t>(R, 65535));
      if ((row_bytes & 15) == 0 &&
          (reinterpret_cast<uintptr_t>(x.const_data_ptr()) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(src.const_data_ptr()) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(out.mutable_data_ptr()) & 15u) == 0) {
        const int64_t vecs = row_bytes >> 4;
        const int threads = (vecs <= 128) ? 128 : 256;
        MaskedScatterRowsBytesVec16Kernel<<<blocks, threads, 0, stream>>>(
            static_cast<const uint4*>(x.const_data_ptr()),
            row_mask.const_data_ptr<bool>(),
            offsets.const_data_ptr<int64_t>(),
            static_cast<const uint4*>(src.const_data_ptr()),
            static_cast<uint4*>(out.mutable_data_ptr()),
            R, vecs, src_rows);
      } else {
        AT_DISPATCH_ALL_TYPES_AND3(
            at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(),
            "flagos_nvidia_masked_scatter_rows", [&] {
              MaskedScatterRowsScalarKernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
                  x.const_data_ptr<scalar_t>(),
                  row_mask.const_data_ptr<bool>(),
                  offsets.const_data_ptr<int64_t>(),
                  src.const_data_ptr<scalar_t>(),
                  out.mutable_data_ptr<scalar_t>(),
                  R, D, src_rows);
            });
      }
      CheckCuda(cudaGetLastError(), "masked_scatter_rows");
      return out;
    }
  }

  // General zero-host-sync fallback.
  auto bcast = at::broadcast_tensors({self, bool_mask});
  auto x = bcast[0].contiguous();
  auto m = bcast[1].contiguous();
  auto src = (source.scalar_type() == x.scalar_type() ? source : source.to(x.scalar_type())).contiguous();
  const int64_t n = x.numel();
  auto out = at::empty_like(x);
  if (n == 0) return out;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  auto idx_opts = x.options().dtype(at::kLong);
  auto flags = at::empty({n}, idx_opts);
  TruthyFlagsKernel<bool><<<BlocksFor(n), kThreads, 0, stream>>>(
      m.const_data_ptr<bool>(), flags.mutable_data_ptr<int64_t>(), n);
  auto offsets = at::empty({n}, idx_opts);
  ExclusiveSumInt64Async(flags, offsets, stream);
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_masked_scatter", [&] {
    MaskedScatterKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), flags.const_data_ptr<int64_t>(),
        offsets.const_data_ptr<int64_t>(), src.const_data_ptr<scalar_t>(),
        out.mutable_data_ptr<scalar_t>(), n, src.numel());
  });
  CheckCuda(cudaGetLastError(), "masked_scatter");
  return out;
}

at::Tensor& MaskedScatterInplaceNvidia(
    at::Tensor& self, const at::Tensor& mask, const at::Tensor& source) {
  TORCH_CHECK(at::is_expandable_to(mask.sizes(), self.sizes()),
              "masked_scatter_: mask must be broadcastable to self");
  auto res = MaskedScatterNvidia(self, mask.expand(self.sizes()), source);
  self.copy_(res);
  return self;
}

at::Tensor& ScatterAddInplaceNvidia(
    at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src) {
  const int64_t ndim = self.dim();
  const int64_t d = at::maybe_wrap_dim(dim, ndim);
  const int64_t n = index.numel();
  if (n == 0) return self;
  TORCH_CHECK(ndim <= kMaxDims, "scatter_add_: >8 dims not supported");
  auto idx64 = (index.scalar_type() == at::kLong) ? index : index.to(at::kLong);
  auto src_t = (src.scalar_type() == self.scalar_type()) ? src : src.to(self.scalar_type());
  ScatterAddDesc desc{};
  desc.ndim = static_cast<int>(ndim);
  desc.dim = static_cast<int>(d);
  desc.self_dim_size = self.size(d);
  for (int i = 0; i < desc.ndim; ++i) {
    desc.idx_sizes[i] = idx64.size(i);
    desc.idx_strides[i] = idx64.stride(i);
    desc.src_strides[i] = src_t.stride(i);
    desc.self_strides[i] = self.stride(i);
  }
  const c10::DeviceGuard guard(self.device());
  auto stream = StreamFor(self.device());
  const auto dt = self.scalar_type();
  if (dt == at::kFloat) {
    ScatterAddKernel<float><<<BlocksFor(n), kThreads, 0, stream>>>(
        self.mutable_data_ptr<float>(), idx64.const_data_ptr<int64_t>(),
        src_t.const_data_ptr<float>(), n, desc);
  } else if (dt == at::kDouble) {
    ScatterAddKernel<double><<<BlocksFor(n), kThreads, 0, stream>>>(
        self.mutable_data_ptr<double>(), idx64.const_data_ptr<int64_t>(),
        src_t.const_data_ptr<double>(), n, desc);
  } else if (dt == at::kBFloat16) {
    ScatterAddKernel<c10::BFloat16><<<BlocksFor(n), kThreads, 0, stream>>>(
        self.mutable_data_ptr<c10::BFloat16>(), idx64.const_data_ptr<int64_t>(),
        src_t.const_data_ptr<c10::BFloat16>(), n, desc);
  } else if (dt == at::kHalf) {
    ScatterAddKernel<c10::Half><<<BlocksFor(n), kThreads, 0, stream>>>(
        self.mutable_data_ptr<c10::Half>(), idx64.const_data_ptr<int64_t>(),
        src_t.const_data_ptr<c10::Half>(), n, desc);
  } else if (dt == at::kLong) {
    ScatterAddKernel<int64_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        self.mutable_data_ptr<int64_t>(), idx64.const_data_ptr<int64_t>(),
        src_t.const_data_ptr<int64_t>(), n, desc);
  } else if (dt == at::kInt) {
    ScatterAddKernel<int32_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        self.mutable_data_ptr<int32_t>(), idx64.const_data_ptr<int64_t>(),
        src_t.const_data_ptr<int32_t>(), n, desc);
  } else {
    TORCH_CHECK(false, "NVIDIA scatter_add_: unsupported dtype ", dt);
  }
  CheckCuda(cudaGetLastError(), "scatter_add_");
  return self;
}

// ============================================================================
// 5. EXTRA FP32 / --disable-fla / COMMON POINTWISE & MATRIX OPS
// ============================================================================

namespace {

enum class PredOp : int { IsNaN = 0, IsInf = 1, IsPosInf = 2, IsNegInf = 3 };

template <typename T, PredOp Op>
__global__ void FloatPredKernel(const T* __restrict__ x, bool* __restrict__ y, int64_t n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    bool res = false;
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
      const T v = x[i];
      if constexpr (Op == PredOp::IsNaN) res = isnan(v);
      else if constexpr (Op == PredOp::IsInf) res = isinf(v);
      else if constexpr (Op == PredOp::IsPosInf) res = isinf(v) && (v > static_cast<T>(0));
      else res = isinf(v) && (v < static_cast<T>(0));
    } else if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
      const float v = static_cast<float>(x[i]);
      if constexpr (Op == PredOp::IsNaN) res = isnan(v);
      else if constexpr (Op == PredOp::IsInf) res = isinf(v);
      else if constexpr (Op == PredOp::IsPosInf) res = isinf(v) && (v > 0.0f);
      else res = isinf(v) && (v < 0.0f);
    }
    y[i] = res;
  }
}

template <PredOp Op>
at::Tensor RunFloatPred(const at::Tensor& self, const char* name) {
  auto x = self.contiguous();
  auto out = at::empty(x.sizes(), x.options().dtype(at::kBool));
  const int64_t n = x.numel();
  if (n == 0) return out;
  if (!at::isFloatingType(x.scalar_type())) {
    TryZeroInplace(out);
    return out;
  }
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flagos_nvidia_pred", [&] {
    FloatPredKernel<scalar_t, Op><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<bool>(), n);
  });
  CheckCuda(cudaGetLastError(), name);
  return out;
}

template <typename T>
__global__ void AbsKernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if constexpr (std::is_same_v<T, float>) y[i] = fabsf(x[i]);
    else if constexpr (std::is_same_v<T, double>) y[i] = fabs(x[i]);
    else if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>)
      y[i] = static_cast<T>(fabsf(static_cast<float>(x[i])));
    else if constexpr (std::is_signed_v<T>) y[i] = x[i] < 0 ? static_cast<T>(-x[i]) : x[i];
    else y[i] = x[i];
  }
}

enum class ExtraUnaryOp : int { Log = 0, Tanh = 1, Exp = 2, Sqrt = 3, Rsqrt = 4 };

template <typename T, ExtraUnaryOp Op>
__global__ void ExtraUnaryKernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
  using M = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const M v = static_cast<M>(x[i]);
    M r;
    if constexpr (Op == ExtraUnaryOp::Log) {
      if constexpr (std::is_same_v<M, double>) r = log(v); else r = logf(v);
    } else if constexpr (Op == ExtraUnaryOp::Tanh) {
      if constexpr (std::is_same_v<M, double>) r = tanh(v); else r = tanhf(v);
    } else if constexpr (Op == ExtraUnaryOp::Exp) {
      if constexpr (std::is_same_v<M, double>) r = exp(v); else r = expf(v);
    } else if constexpr (Op == ExtraUnaryOp::Sqrt) {
      if constexpr (std::is_same_v<M, double>) r = sqrt(v); else r = sqrtf(v);
    } else {
      if constexpr (std::is_same_v<M, double>) r = rsqrt(v); else r = rsqrtf(v);
    }
    y[i] = static_cast<T>(r);
  }
}

template <typename T>
__global__ void TanhBwdKernel(const T* __restrict__ dy, const T* __restrict__ y, T* __restrict__ dx, int64_t n) {
  using M = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const M o = static_cast<M>(y[i]);
    dx[i] = static_cast<T>(static_cast<M>(dy[i]) * (static_cast<M>(1.0) - o * o));
  }
}

template <typename T>
__global__ void ThresholdBwdKernel(
    const T* __restrict__ dy, const T* __restrict__ x, T* __restrict__ dx, int64_t n, double thr) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    dx[i] = (static_cast<double>(x[i]) <= thr) ? static_cast<T>(0) : dy[i];
  }
}

template <typename T>
__global__ void LogicalNotKernel(const T* __restrict__ x, bool* __restrict__ y, int64_t n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    y[i] = !IsTruthy(x[i]);
  }
}

template <bool IsAnd>
__global__ void LogicalBinKernel(
    const bool* __restrict__ a, const bool* __restrict__ b, bool* __restrict__ out,
    int64_t n, Bcast2Desc desc) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    int64_t rem = i, oa = 0, ob = 0, oo = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.sizes[d];
      const int64_t c = rem % sz;
      rem /= sz;
      oa += c * desc.a_strides[d];
      ob += c * desc.b_strides[d];
      oo += c * desc.o_strides[d];
    }
    if constexpr (IsAnd) out[oo] = a[oa] && b[ob];
    else out[oo] = a[oa] || b[ob];
  }
}

template <typename T, bool IsUpper>
__global__ void TriKernel(
    const T* __restrict__ x, T* __restrict__ y, int64_t batches, int64_t rows, int64_t cols, int64_t diag) {
  const int64_t total = batches * rows * cols;
  const int64_t mat = rows * cols;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t rem = i % mat;
    const int64_t r = rem / cols;
    const int64_t c = rem % cols;
    const bool keep = IsUpper ? (c - r >= diag) : (c - r <= diag);
    y[i] = keep ? x[i] : static_cast<T>(0);
  }
}

template <typename T>
__global__ void PowTensorKernel(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out,
    int64_t n, Bcast2Desc desc) {
  using M = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    int64_t rem = i, oa = 0, ob = 0, oo = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.sizes[d];
      const int64_t c = rem % sz;
      rem /= sz;
      oa += c * desc.a_strides[d];
      ob += c * desc.b_strides[d];
      oo += c * desc.o_strides[d];
    }
    const M va = static_cast<M>(a[oa]);
    const M vb = static_cast<M>(b[ob]);
    M res;
    if constexpr (std::is_same_v<M, double>) res = pow(va, vb);
    else res = powf(va, vb);
    out[oo] = static_cast<T>(res);
  }
}

template <typename T>
__global__ void TruncDivKernel(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out,
    int64_t n, Bcast2Desc desc) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    int64_t rem = i, oa = 0, ob = 0, oo = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.sizes[d];
      const int64_t c = rem % sz;
      rem /= sz;
      oa += c * desc.a_strides[d];
      ob += c * desc.b_strides[d];
      oo += c * desc.o_strides[d];
    }
    if constexpr (std::is_same_v<T, float>) out[oo] = truncf(a[oa] / b[ob]);
    else if constexpr (std::is_same_v<T, double>) out[oo] = trunc(a[oa] / b[ob]);
    else if constexpr (std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>)
      out[oo] = static_cast<T>(truncf(static_cast<float>(a[oa]) / static_cast<float>(b[ob])));
    else if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) out[oo] = a[oa] / b[ob];
    else out[oo] = a[oa];
  }
}

template <ExtraUnaryOp Op>
at::Tensor RunExtraUnary(const at::Tensor& self, const char* name) {
  auto dt = at::isFloatingType(self.scalar_type()) ? self.scalar_type() : DefaultFloatDtype();
  auto x = (self.scalar_type() == dt ? self : self.to(dt)).contiguous();
  auto y = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return y;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dt, "flagos_nvidia_extra_unary", [&] {
    ExtraUnaryKernel<scalar_t, Op><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), y.mutable_data_ptr<scalar_t>(), n);
  });
  CheckCuda(cudaGetLastError(), name);
  return y;
}

}  // namespace

at::Tensor IsNaNNvidia(const at::Tensor& self) { return RunFloatPred<PredOp::IsNaN>(self, "isnan"); }
at::Tensor IsInfNvidia(const at::Tensor& self) { return RunFloatPred<PredOp::IsInf>(self, "isinf"); }
at::Tensor IsPosInfNvidia(const at::Tensor& self) { return RunFloatPred<PredOp::IsPosInf>(self, "isposinf"); }
at::Tensor IsNegInfNvidia(const at::Tensor& self) { return RunFloatPred<PredOp::IsNegInf>(self, "isneginf"); }

at::Tensor AbsNvidia(const at::Tensor& self) {
  auto x = self.contiguous();
  auto y = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return y;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_abs", [&] {
    AbsKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), y.mutable_data_ptr<scalar_t>(), n);
  });
  CheckCuda(cudaGetLastError(), "abs");
  return y;
}

at::Tensor LogNvidia(const at::Tensor& self) { return RunExtraUnary<ExtraUnaryOp::Log>(self, "log"); }
at::Tensor TanhNvidia(const at::Tensor& self) { return RunExtraUnary<ExtraUnaryOp::Tanh>(self, "tanh"); }

at::Tensor TanhBackwardNvidia(const at::Tensor& grad_output, const at::Tensor& output) {
  auto shape = at::infer_size(grad_output.sizes(), output.sizes());
  auto dy = grad_output.expand(shape).contiguous();
  auto y = output.expand(shape).contiguous();
  if (dy.scalar_type() != y.scalar_type()) dy = dy.to(y.scalar_type());
  auto dx = at::empty_like(y);
  const int64_t n = y.numel();
  if (n == 0) return dx;
  const c10::DeviceGuard guard(y.device());
  auto stream = StreamFor(y.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, y.scalar_type(), "flagos_nvidia_tanh_bwd", [&] {
    TanhBwdKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        dy.const_data_ptr<scalar_t>(), y.const_data_ptr<scalar_t>(), dx.mutable_data_ptr<scalar_t>(), n);
  });
  CheckCuda(cudaGetLastError(), "tanh_backward");
  return dx;
}

at::Tensor ThresholdBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& self, const at::Scalar& threshold) {
  auto shape = at::infer_size(grad_output.sizes(), self.sizes());
  auto dy = grad_output.expand(shape).contiguous();
  auto x = self.expand(shape).contiguous();
  if (dy.scalar_type() != x.scalar_type()) dy = dy.to(x.scalar_type());
  auto dx = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return dx;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  const double thr = threshold.toDouble();
  AT_DISPATCH_ALL_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "flagos_nvidia_threshold_bwd", [&] {
    ThresholdBwdKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        dy.const_data_ptr<scalar_t>(), x.const_data_ptr<scalar_t>(), dx.mutable_data_ptr<scalar_t>(), n, thr);
  });
  CheckCuda(cudaGetLastError(), "threshold_backward");
  return dx;
}

at::Tensor LogicalNotNvidia(const at::Tensor& self) {
  auto x = self.contiguous();
  auto y = at::empty(x.sizes(), x.options().dtype(at::kBool));
  const int64_t n = x.numel();
  if (n == 0) return y;
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_logical_not", [&] {
    LogicalNotKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), y.mutable_data_ptr<bool>(), n);
  });
  CheckCuda(cudaGetLastError(), "logical_not");
  return y;
}

at::Tensor LogicalAndNvidia(const at::Tensor& self, const at::Tensor& other) {
  const c10::Device dev = self.device().is_privateuseone() ? self.device() : other.device();
  auto shape = at::infer_size(self.sizes(), other.sizes());
  auto out = at::empty(shape, c10::TensorOptions().dtype(at::kBool).device(dev));
  const int64_t n = out.numel();
  if (n == 0) return out;
  auto a = AlignTensor(self, dev, at::kBool);
  auto b = AlignTensor(other, dev, at::kBool);
  Bcast2Desc desc{};
  TORCH_CHECK(BuildBcast2Desc(out.sizes(), a, b, out, desc), "logical_and: >8 dims");
  const c10::DeviceGuard guard(dev);
  auto stream = StreamFor(dev);
  LogicalBinKernel<true><<<BlocksFor(n), kThreads, 0, stream>>>(
      a.const_data_ptr<bool>(), b.const_data_ptr<bool>(), out.mutable_data_ptr<bool>(), n, desc);
  CheckCuda(cudaGetLastError(), "logical_and");
  return out;
}

at::Tensor LogicalOrNvidia(const at::Tensor& self, const at::Tensor& other) {
  const c10::Device dev = self.device().is_privateuseone() ? self.device() : other.device();
  auto shape = at::infer_size(self.sizes(), other.sizes());
  auto out = at::empty(shape, c10::TensorOptions().dtype(at::kBool).device(dev));
  const int64_t n = out.numel();
  if (n == 0) return out;
  auto a = AlignTensor(self, dev, at::kBool);
  auto b = AlignTensor(other, dev, at::kBool);
  Bcast2Desc desc{};
  TORCH_CHECK(BuildBcast2Desc(out.sizes(), a, b, out, desc), "logical_or: >8 dims");
  const c10::DeviceGuard guard(dev);
  auto stream = StreamFor(dev);
  LogicalBinKernel<false><<<BlocksFor(n), kThreads, 0, stream>>>(
      a.const_data_ptr<bool>(), b.const_data_ptr<bool>(), out.mutable_data_ptr<bool>(), n, desc);
  CheckCuda(cudaGetLastError(), "logical_or");
  return out;
}

at::Tensor TrilNvidia(const at::Tensor& self, int64_t diagonal) {
  TORCH_CHECK(self.dim() >= 2, "tril: expected at least 2D tensor");
  auto x = self.contiguous();
  auto y = at::empty_like(x);
  if (x.numel() == 0) return y;
  const int64_t rows = x.size(-2), cols = x.size(-1);
  const int64_t batches = x.numel() / (rows * cols);
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_tril", [&] {
    TriKernel<scalar_t, false><<<BlocksFor(x.numel()), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), y.mutable_data_ptr<scalar_t>(), batches, rows, cols, diagonal);
  });
  CheckCuda(cudaGetLastError(), "tril");
  return y;
}

at::Tensor TriuNvidia(const at::Tensor& self, int64_t diagonal) {
  TORCH_CHECK(self.dim() >= 2, "triu: expected at least 2D tensor");
  auto x = self.contiguous();
  auto y = at::empty_like(x);
  if (x.numel() == 0) return y;
  const int64_t rows = x.size(-2), cols = x.size(-1);
  const int64_t batches = x.numel() / (rows * cols);
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_triu", [&] {
    TriKernel<scalar_t, true><<<BlocksFor(x.numel()), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), y.mutable_data_ptr<scalar_t>(), batches, rows, cols, diagonal);
  });
  CheckCuda(cudaGetLastError(), "triu");
  return y;
}

at::Tensor PowTensorTensorNvidia(const at::Tensor& self, const at::Tensor& exponent) {
  const c10::Device dev = self.device().is_privateuseone() ? self.device() : exponent.device();
  auto dt = at::result_type(self, exponent);
  if (dt == at::kBool) dt = at::kLong;
  auto shape = at::infer_size(self.sizes(), exponent.sizes());
  auto out = at::empty(shape, c10::TensorOptions().dtype(dt).device(dev));
  const int64_t n = out.numel();
  if (n == 0) return out;
  auto a = AlignTensor(self, dev, dt);
  auto b = AlignTensor(exponent, dev, dt);
  Bcast2Desc desc{};
  TORCH_CHECK(BuildBcast2Desc(out.sizes(), a, b, out, desc), "pow.Tensor_Tensor: >8 dims");
  const c10::DeviceGuard guard(dev);
  auto stream = StreamFor(dev);
  AT_DISPATCH_ALL_TYPES_AND2(at::kHalf, at::kBFloat16, dt, "flagos_nvidia_pow_tt", [&] {
    PowTensorKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        a.const_data_ptr<scalar_t>(), b.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), n, desc);
  });
  CheckCuda(cudaGetLastError(), "pow.Tensor_Tensor");
  return out;
}

at::Tensor DivTensorModeNvidia(
    const at::Tensor& self, const at::Tensor& other,
    ::std::optional<c10::string_view> rounding_mode) {
  if (!rounding_mode.has_value()) {
    return at::div(self, other);
  }
  if (*rounding_mode == "floor") {
    return FloorDivideNvidia(self, other);
  }
  TORCH_CHECK(*rounding_mode == "trunc", "div.Tensor_mode: unsupported rounding_mode ", *rounding_mode);
  const c10::Device dev = self.device().is_privateuseone() ? self.device() : other.device();
  auto dt = at::result_type(self, other);
  if (dt == at::kBool) dt = at::kLong;
  auto shape = at::infer_size(self.sizes(), other.sizes());
  auto out = at::empty(shape, c10::TensorOptions().dtype(dt).device(dev));
  const int64_t n = out.numel();
  if (n == 0) return out;
  auto a = AlignTensor(self, dev, dt);
  auto b = AlignTensor(other, dev, dt);
  Bcast2Desc desc{};
  TORCH_CHECK(BuildBcast2Desc(out.sizes(), a, b, out, desc), "div.Tensor_mode: >8 dims");
  const c10::DeviceGuard guard(dev);
  auto stream = StreamFor(dev);
  AT_DISPATCH_ALL_TYPES_AND2(at::kHalf, at::kBFloat16, dt, "flagos_nvidia_trunc_div", [&] {
    TruncDivKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
        a.const_data_ptr<scalar_t>(), b.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), n, desc);
  });
  CheckCuda(cudaGetLastError(), "div.Tensor_mode");
  return out;
}

at::Tensor& ClampMinInplaceNvidia(at::Tensor& self, const at::Scalar& min) {
  return ClampInplaceNvidia(self, min, std::nullopt);
}
at::Tensor& ClampMaxInplaceNvidia(at::Tensor& self, const at::Scalar& max) {
  return ClampInplaceNvidia(self, std::nullopt, max);
}
at::Tensor& ExpInplaceNvidia(at::Tensor& self) {
  self.copy_(RunExtraUnary<ExtraUnaryOp::Exp>(self, "exp_"));
  return self;
}
at::Tensor& SqrtInplaceNvidia(at::Tensor& self) {
  self.copy_(RunExtraUnary<ExtraUnaryOp::Sqrt>(self, "sqrt_"));
  return self;
}
at::Tensor& RsqrtInplaceNvidia(at::Tensor& self) {
  self.copy_(RunExtraUnary<ExtraUnaryOp::Rsqrt>(self, "rsqrt_"));
  return self;
}

namespace {

template <typename T>
__global__ void AllRowsKernel(
    const T* __restrict__ inp, bool* __restrict__ out, int64_t rows, int64_t width) {
  __shared__ int all_ok;
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    if (threadIdx.x == 0) all_ok = 1;
    __syncthreads();
    const T* row = inp + r * width;
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
      if (!IsTruthy(row[j])) {
        all_ok = 0;
        break;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) out[r] = (all_ok != 0);
    __syncthreads();
  }
}

template <typename T>
__global__ void EyeDiagKernel(T* __restrict__ out, int64_t diag_len, int64_t cols) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < diag_len; i += stride) {
    out[i * cols + i] = static_cast<T>(1);
  }
}

struct FlipDesc {
  int ndim;
  int64_t sizes[kMaxDims];
  bool flip[kMaxDims];
};

template <typename T>
__global__ void FlipKernel(const T* __restrict__ inp, T* __restrict__ out, int64_t n, FlipDesc desc) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    int64_t rem = i;
    int64_t src_off = 0;
    int64_t mul = 1;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.sizes[d];
      int64_t c = rem % sz;
      rem /= sz;
      if (desc.flip[d]) c = sz - 1 - c;
      src_off += c * mul;
      mul *= sz;
    }
    out[i] = inp[src_off];
  }
}

__global__ void ScatterMarkKernel(
    uint8_t* __restrict__ touched, const int64_t* __restrict__ index,
    int64_t n, ScatterAddDesc desc) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    int64_t rem = i, o_idx = 0, o_self = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.idx_sizes[d];
      const int64_t c = rem % sz;
      rem /= sz;
      o_idx += c * desc.idx_strides[d];
      if (d != desc.dim) o_self += c * desc.self_strides[d];
    }
    const int64_t t = index[o_idx];
    if (t >= 0 && t < desc.self_dim_size) {
      touched[o_self + t * desc.self_strides[desc.dim]] = 1;
    }
  }
}

template <typename T>
__global__ void ZeroTouchedKernel(T* __restrict__ out, const uint8_t* __restrict__ touched, int64_t n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (touched[i]) out[i] = static_cast<T>(0);
  }
}

__device__ __forceinline__ float AtomicMaxFloat(float* addr, float val) {
  int* addr_i = reinterpret_cast<int*>(addr);
  int old = *addr_i, assumed;
  do {
    assumed = old;
    float old_f = __int_as_float(assumed);
    if (old_f >= val || isnan(old_f)) break;
    old = atomicCAS(addr_i, assumed, __float_as_int(val));
  } while (assumed != old);
  return __int_as_float(old);
}

__device__ __forceinline__ float AtomicMinFloat(float* addr, float val) {
  int* addr_i = reinterpret_cast<int*>(addr);
  int old = *addr_i, assumed;
  do {
    assumed = old;
    float old_f = __int_as_float(assumed);
    if (old_f <= val || isnan(old_f)) break;
    old = atomicCAS(addr_i, assumed, __float_as_int(val));
  } while (assumed != old);
  return __int_as_float(old);
}

template <bool IsMax>
__global__ void ScatterExtremeFloatKernel(
    float* __restrict__ out, const int64_t* __restrict__ index,
    const float* __restrict__ src, int64_t n, ScatterAddDesc desc) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    int64_t rem = i, o_idx = 0, o_src = 0, o_self = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.idx_sizes[d];
      const int64_t c = rem % sz;
      rem /= sz;
      o_idx += c * desc.idx_strides[d];
      o_src += c * desc.src_strides[d];
      if (d != desc.dim) o_self += c * desc.self_strides[d];
    }
    const int64_t t = index[o_idx];
    if (t >= 0 && t < desc.self_dim_size) {
      const int64_t dst = o_self + t * desc.self_strides[desc.dim];
      if constexpr (IsMax) AtomicMaxFloat(&out[dst], src[o_src]);
      else AtomicMinFloat(&out[dst], src[o_src]);
    }
  }
}

}  // namespace

at::Tensor AllDimNvidia(const at::Tensor& self, int64_t dim, bool keepdim) {
  const int64_t ndim = self.dim();
  if (ndim == 0) return IsAllTrueNvidia(self);
  const int64_t d = at::maybe_wrap_dim(dim, ndim);
  std::vector<int64_t> perm, out_shape;
  int64_t rows = 1;
  for (int64_t i = 0; i < ndim; ++i) {
    if (i != d) {
      perm.push_back(i);
      rows *= self.size(i);
      out_shape.push_back(self.size(i));
    } else if (keepdim) {
      out_shape.push_back(1);
    }
  }
  perm.push_back(d);
  const int64_t width = self.size(d);
  auto out = at::empty(out_shape, self.options().dtype(at::kBool));
  if (rows == 0) return out;
  if (width == 0) {
    TryFillScalar(out, c10::Scalar(true));
    return out;
  }
  auto x = self.permute(perm).contiguous();
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  const int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_all_dim", [&] {
    AllRowsKernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<bool>(), rows, width);
  });
  CheckCuda(cudaGetLastError(), "all.dim");
  return out;
}

at::Tensor& WhereSelfOutNvidia(
    const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  auto r = at::where(condition, self, other);
  at::native::resize_output(out, r.sizes());
  out.copy_(r);
  return out;
}

at::Tensor EyeMNvidia(
    int64_t n, int64_t m, ::std::optional<at::ScalarType> dtype, ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device, ::std::optional<bool> pin_memory) {
  TORCH_CHECK(n >= 0 && m >= 0, "eye: n and m must be non-negative");
  auto opts = ResolveFactoryOpts(DefaultFloatDtype(), dtype, layout, device, pin_memory);
  auto out = at::empty({n, m}, opts);
  if (out.numel() == 0) return out;
  if (!out.device().is_privateuseone()) {
    out.zero_();
    out.diagonal().fill_(1);
    return out;
  }
  TryZeroInplace(out);
  const int64_t diag = std::min(n, m);
  if (diag == 0) return out;
  const c10::DeviceGuard guard(out.device());
  auto stream = StreamFor(out.device());
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, out.scalar_type(), "flagos_nvidia_eye", [&] {
    EyeDiagKernel<scalar_t><<<BlocksFor(diag), kThreads, 0, stream>>>(
        out.mutable_data_ptr<scalar_t>(), diag, m);
  });
  CheckCuda(cudaGetLastError(), "eye");
  return out;
}

at::Tensor EyeNvidia(
    int64_t n, ::std::optional<at::ScalarType> dtype, ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device, ::std::optional<bool> pin_memory) {
  return EyeMNvidia(n, n, dtype, layout, device, pin_memory);
}

at::Tensor FlipNvidia(const at::Tensor& self, at::IntArrayRef dims) {
  if (self.numel() == 0 || dims.empty()) return self.clone();
  const int64_t ndim = self.dim();
  TORCH_CHECK(ndim <= kMaxDims, "flip: >8 dims not supported");
  auto x = self.contiguous();
  auto out = at::empty_like(x);
  FlipDesc desc{};
  desc.ndim = static_cast<int>(ndim);
  for (int i = 0; i < desc.ndim; ++i) {
    desc.sizes[i] = x.size(i);
    desc.flip[i] = false;
  }
  for (int64_t d : dims) {
    int64_t wd = at::maybe_wrap_dim(d, ndim);
    TORCH_CHECK(!desc.flip[wd], "flip: duplicate dim ", d);
    desc.flip[wd] = true;
  }
  const c10::DeviceGuard guard(x.device());
  auto stream = StreamFor(x.device());
  AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, x.scalar_type(), "flagos_nvidia_flip", [&] {
    FlipKernel<scalar_t><<<BlocksFor(x.numel()), kThreads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), x.numel(), desc);
  });
  CheckCuda(cudaGetLastError(), "flip");
  return out;
}

at::Tensor ScatterReduceTwoNvidia(
    const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src,
    c10::string_view reduce, bool include_self) {
  auto out = self.clone().contiguous();
  const int64_t n = index.numel();
  if (n == 0) return out;
  const int64_t ndim = out.dim();
  const int64_t d = at::maybe_wrap_dim(dim, ndim);
  auto idx64 = (index.scalar_type() == at::kLong ? index : index.to(at::kLong)).contiguous();
  auto src_t = (src.scalar_type() == out.scalar_type() ? src : src.to(out.scalar_type())).contiguous();

  ScatterAddDesc desc{};
  desc.ndim = static_cast<int>(ndim);
  desc.dim = static_cast<int>(d);
  desc.self_dim_size = out.size(d);
  for (int i = 0; i < desc.ndim; ++i) {
    desc.idx_sizes[i] = idx64.size(i);
    desc.idx_strides[i] = idx64.stride(i);
    desc.src_strides[i] = src_t.stride(i);
    desc.self_strides[i] = out.stride(i);
  }
  const c10::DeviceGuard guard(out.device());
  auto stream = StreamFor(out.device());

  if (reduce == "sum" || reduce == "mean") {
    if (!include_self) {
      auto touched = at::empty(out.sizes(), out.options().dtype(at::kByte));
      TryZeroInplace(touched);
      ScatterMarkKernel<<<BlocksFor(n), kThreads, 0, stream>>>(
          touched.mutable_data_ptr<uint8_t>(), idx64.const_data_ptr<int64_t>(), n, desc);
      AT_DISPATCH_ALL_TYPES_AND2(at::kHalf, at::kBFloat16, out.scalar_type(), "flagos_nvidia_sred_zero", [&] {
        ZeroTouchedKernel<scalar_t><<<BlocksFor(out.numel()), kThreads, 0, stream>>>(
            out.mutable_data_ptr<scalar_t>(), touched.const_data_ptr<uint8_t>(), out.numel());
      });
    }
    ScatterAddInplaceNvidia(out, d, idx64, src_t);
    if (reduce == "mean") {
      auto counts = at::empty(out.sizes(), out.options().dtype(at::kFloat));
      TryFillScalar(counts, c10::Scalar(include_self ? 1.0 : 0.0));
      auto ones = at::empty(idx64.sizes(), out.options().dtype(at::kFloat));
      TryFillScalar(ones, c10::Scalar(1.0));
      ScatterAddInplaceNvidia(counts, d, idx64, ones);
      counts = ClampMinNvidia(counts, c10::Scalar(1.0));
      out = (out.to(at::kFloat) / counts).to(self.scalar_type());
    }
    return out;
  }

  if (reduce == "amax" || reduce == "amin") {
    const bool is_max = (reduce == "amax");
    auto out_f = out.to(at::kFloat).contiguous();
    auto src_f = src_t.to(at::kFloat).contiguous();
    if (!include_self) {
      auto touched = at::empty(out.sizes(), out.options().dtype(at::kByte));
      TryZeroInplace(touched);
      ScatterMarkKernel<<<BlocksFor(n), kThreads, 0, stream>>>(
          touched.mutable_data_ptr<uint8_t>(), idx64.const_data_ptr<int64_t>(), n, desc);
      auto init_val = at::empty(out.sizes(), out.options().dtype(at::kFloat));
      TryFillScalar(init_val, c10::Scalar(is_max ? -std::numeric_limits<double>::infinity()
                                                 : std::numeric_limits<double>::infinity()));
      out_f = at::where(touched.to(at::kBool), init_val, out_f);
    }
    if (is_max) {
      ScatterExtremeFloatKernel<true><<<BlocksFor(n), kThreads, 0, stream>>>(
          out_f.mutable_data_ptr<float>(), idx64.const_data_ptr<int64_t>(),
          src_f.const_data_ptr<float>(), n, desc);
    } else {
      ScatterExtremeFloatKernel<false><<<BlocksFor(n), kThreads, 0, stream>>>(
          out_f.mutable_data_ptr<float>(), idx64.const_data_ptr<int64_t>(),
          src_f.const_data_ptr<float>(), n, desc);
    }
    CheckCuda(cudaGetLastError(), "scatter_reduce.two");
    return (out.scalar_type() == at::kFloat) ? out_f : out_f.to(out.scalar_type());
  }

  TORCH_CHECK(false, "NVIDIA scatter_reduce.two: unsupported reduce=", reduce);
}


// =====================================================================
// Mix14 RGBD / MoGe / Body Model Bank Native CUDA Kernels
// =====================================================================
namespace {

template <typename T>
__device__ __forceinline__ float ToF32(T v) {
  return static_cast<float>(v);
}
template <>
__device__ __forceinline__ float ToF32<at::Half>(at::Half v) {
  return __half2float(*reinterpret_cast<const __half*>(&v));
}
template <>
__device__ __forceinline__ float ToF32<at::BFloat16>(at::BFloat16 v) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v));
}

template <typename T>
__device__ __forceinline__ T FromF32(float v) {
  return static_cast<T>(v);
}
template <>
__device__ __forceinline__ at::Half FromF32<at::Half>(float v) {
  __half h = __float2half_rn(v);
  return *reinterpret_cast<at::Half*>(&h);
}
template <>
__device__ __forceinline__ at::BFloat16 FromF32<at::BFloat16>(float v) {
  __nv_bfloat16 b = __float2bfloat16_rn(v);
  return *reinterpret_cast<at::BFloat16*>(&b);
}

// 1) replication_pad2d (supports 3D [C,H,W] or 4D [N,C,H,W])
template <typename T>
__global__ void ReplicationPad2dKernel(
    const T* __restrict__ in, T* __restrict__ out,
    int64_t NC, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int64_t pad_l, int64_t pad_t) {
  int64_t total = NC * oH * oW;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    int64_t ow = idx % oW;
    int64_t tmp = idx / oW;
    int64_t oh = tmp % oH;
    int64_t nc = tmp / oH;
    int64_t ih = oh - pad_t;
    int64_t iw = ow - pad_l;
    if (ih < 0) ih = 0; else if (ih >= H) ih = H - 1;
    if (iw < 0) iw = 0; else if (iw >= W) iw = W - 1;
    out[idx] = in[(nc * H + ih) * W + iw];
  }
}

// 2) upsample_nearest2d (exact PyTorch nearest mapping)
template <typename T>
__global__ void UpsampleNearest2dKernel(
    const T* __restrict__ in, T* __restrict__ out,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    float scale_h, float scale_w) {
  int64_t total = NC * oH * oW;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    int64_t ow = idx % oW;
    int64_t tmp = idx / oW;
    int64_t oh = tmp % oH;
    int64_t nc = tmp / oH;
    int64_t ih = min(static_cast<int64_t>(floorf(static_cast<float>(oh) * scale_h)), H - 1);
    int64_t iw = min(static_cast<int64_t>(floorf(static_cast<float>(ow) * scale_w)), W - 1);
    out[idx] = in[(nc * H + ih) * W + iw];
  }
}

__device__ __forceinline__ float AreaPixelComputeSourceIndex(
    float scale, int64_t dst_index, bool align_corners) {
  if (align_corners) {
    return scale * static_cast<float>(dst_index);
  }
  float src_idx = scale * (static_cast<float>(dst_index) + 0.5f) - 0.5f;
  return src_idx < 0.0f ? 0.0f : src_idx;
}

__device__ __forceinline__ float AreaPixelComputeSourceIndexUnclamped(
    float scale, int64_t dst_index, bool align_corners) {
  if (align_corners) {
    return scale * static_cast<float>(dst_index);
  }
  return scale * (static_cast<float>(dst_index) + 0.5f) - 0.5f;
}

// 3) upsample_bilinear2d (exact PyTorch bilinear)
template <typename T>
__global__ void UpsampleBilinear2dKernel(
    const T* __restrict__ in, T* __restrict__ out,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    float rheight, float rwidth, bool align_corners) {
  int64_t total = NC * oH * oW;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    int64_t ow = idx % oW;
    int64_t tmp = idx / oW;
    int64_t oh = tmp % oH;
    int64_t nc = tmp / oH;
    float h1r = AreaPixelComputeSourceIndex(rheight, oh, align_corners);
    int64_t h1 = static_cast<int64_t>(h1r);
    int64_t h1p = (h1 < H - 1) ? 1 : 0;
    float h1lambda = h1r - static_cast<float>(h1);
    float h0lambda = 1.0f - h1lambda;

    float w1r = AreaPixelComputeSourceIndex(rwidth, ow, align_corners);
    int64_t w1 = static_cast<int64_t>(w1r);
    int64_t w1p = (w1 < W - 1) ? 1 : 0;
    float w1lambda = w1r - static_cast<float>(w1);
    float w0lambda = 1.0f - w1lambda;

    const T* base = in + nc * H * W;
    float v00 = ToF32(base[h1 * W + w1]);
    float v01 = ToF32(base[h1 * W + (w1 + w1p)]);
    float v10 = ToF32(base[(h1 + h1p) * W + w1]);
    float v11 = ToF32(base[(h1 + h1p) * W + (w1 + w1p)]);
    float val = h0lambda * (w0lambda * v00 + w1lambda * v01) +
                h1lambda * (w0lambda * v10 + w1lambda * v11);
    out[idx] = FromF32<T>(val);
  }
}

// 4) upsample_bicubic2d (exact PyTorch Keys cubic convolution a=-0.75)
__device__ __forceinline__ float CubicConv1(float x, float A) {
  return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
}
__device__ __forceinline__ float CubicConv2(float x, float A) {
  return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
}
__device__ __forceinline__ void GetCubicCoeffs(float s, float coeffs[4]) {
  constexpr float A = -0.75f;
  coeffs[0] = CubicConv2(s + 1.0f, A);
  coeffs[1] = CubicConv1(s, A);
  coeffs[2] = CubicConv1(1.0f - s, A);
  coeffs[3] = CubicConv2(2.0f - s, A);
}

template <typename T>
__global__ void UpsampleBicubic2dKernel(
    const T* __restrict__ in, T* __restrict__ out,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    float rheight, float rwidth, bool align_corners) {
  int64_t total = NC * oH * oW;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    int64_t ow = idx % oW;
    int64_t tmp = idx / oW;
    int64_t oh = tmp % oH;
    int64_t nc = tmp / oH;
    float real_y = AreaPixelComputeSourceIndexUnclamped(rheight, oh, align_corners);
    float real_x = AreaPixelComputeSourceIndexUnclamped(rwidth, ow, align_corners);
    int64_t iy = static_cast<int64_t>(floorf(real_y));
    int64_t ix = static_cast<int64_t>(floorf(real_x));
    float ty = real_y - static_cast<float>(iy);
    float tx = real_x - static_cast<float>(ix);
    float wy[4], wx[4];
    GetCubicCoeffs(ty, wy);
    GetCubicCoeffs(tx, wx);
    const T* base = in + nc * H * W;
    float acc = 0.0f;
    #pragma unroll
    for (int dy = 0; dy < 4; ++dy) {
      int64_t sy = iy - 1 + dy;
      if (sy < 0) sy = 0; else if (sy >= H) sy = H - 1;
      float row_acc = 0.0f;
      #pragma unroll
      for (int dx = 0; dx < 4; ++dx) {
        int64_t sx = ix - 1 + dx;
        if (sx < 0) sx = 0; else if (sx >= W) sx = W - 1;
        row_acc += wx[dx] * ToF32(base[sy * W + sx]);
      }
      acc += wy[dy] * row_acc;
    }
    out[idx] = FromF32<T>(acc);
  }
}

// 5) _upsample_bilinear2d_aa (exact PyTorch Pillow-compatible antialiased bilinear tent filter)
template <typename T>
__global__ void UpsampleBilinear2dAaKernel(
    const T* __restrict__ in, T* __restrict__ out,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    float scale_h, float scale_w, bool align_corners) {
  const float support_h = (scale_h >= 1.0f) ? scale_h : 1.0f;
  const float support_w = (scale_w >= 1.0f) ? scale_w : 1.0f;
  const float invscale_h = 1.0f / support_h;
  const float invscale_w = 1.0f / support_w;
  int64_t total = NC * oH * oW;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    int64_t ow = idx % oW;
    int64_t tmp = idx / oW;
    int64_t oh = tmp % oH;
    int64_t nc = tmp / oH;

    float center_y = align_corners ? (scale_h * static_cast<float>(oh) + 0.5f)
                                   : (scale_h * (static_cast<float>(oh) + 0.5f));
    float center_x = align_corners ? (scale_w * static_cast<float>(ow) + 0.5f)
                                   : (scale_w * (static_cast<float>(ow) + 0.5f));

    int64_t ymin = max(static_cast<int64_t>(0), static_cast<int64_t>(floorf(center_y - support_h + 0.5f)));
    int64_t ymax = min(H, static_cast<int64_t>(floorf(center_y + support_h + 0.5f)));
    int64_t xmin = max(static_cast<int64_t>(0), static_cast<int64_t>(floorf(center_x - support_w + 0.5f)));
    int64_t xmax = min(W, static_cast<int64_t>(floorf(center_x + support_w + 0.5f)));

    const T* base = in + nc * H * W;
    float sum_val = 0.0f;
    float sum_w = 0.0f;
    for (int64_t sy = ymin; sy < ymax; ++sy) {
      float dy = fabsf((static_cast<float>(sy) + 0.5f - center_y) * invscale_h);
      float wy = (dy < 1.0f) ? (1.0f - dy) : 0.0f;
      if (wy == 0.0f) continue;
      float row_val = 0.0f;
      float row_w = 0.0f;
      for (int64_t sx = xmin; sx < xmax; ++sx) {
        float dx = fabsf((static_cast<float>(sx) + 0.5f - center_x) * invscale_w);
        float wx = (dx < 1.0f) ? (1.0f - dx) : 0.0f;
        if (wx == 0.0f) continue;
        row_val += wx * ToF32(base[sy * W + sx]);
        row_w += wx;
      }
      sum_val += wy * row_val;
      sum_w += wy * row_w;
    }
    float res = (sum_w > 0.0f) ? (sum_val / sum_w) : 0.0f;
    out[idx] = FromF32<T>(res);
  }
}

// 6) smooth_l1_loss & smooth_l1_loss_backward
template <typename T>
__global__ void SmoothL1LossElemKernel(
    const T* __restrict__ self, const T* __restrict__ target, T* __restrict__ out,
    int64_t n, float beta) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float z = fabsf(ToF32(self[i]) - ToF32(target[i]));
    float val = (z < beta) ? (0.5f * z * z / beta) : (z - 0.5f * beta);
    out[i] = FromF32<T>(val);
  }
}

template <typename T>
__global__ void SmoothL1LossBwdElemKernel(
    const T* __restrict__ grad_out, const T* __restrict__ self, const T* __restrict__ target,
    T* __restrict__ grad_in, int64_t n, float beta, float norm_scale, bool scalar_grad) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float x = ToF32(self[i]) - ToF32(target[i]);
    float g = ToF32(scalar_grad ? grad_out[0] : grad_out[i]) * norm_scale;
    float d;
    if (x < -beta) {
      d = -g;
    } else if (x > beta) {
      d = g;
    } else {
      d = (beta > 0.0f) ? (g * x / beta) : 0.0f;
    }
    grad_in[i] = FromF32<T>(d);
  }
}

// 7) sgn
template <typename T>
__global__ void SgnKernel(const T* __restrict__ in, T* __restrict__ out, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float v = ToF32(in[i]);
    float r = isnan(v) ? v : ((v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f));
    out[i] = FromF32<T>(r);
  }
}

// 8) index_add_ (float32 atomicAdd on contiguous [outer, dim_size, inner])
__global__ void IndexAddFloatKernel(
    float* __restrict__ self, const int64_t* __restrict__ idx,
    const float* __restrict__ src,
    int64_t outer, int64_t self_dim, int64_t src_dim, int64_t inner, float alpha) {
  int64_t total = outer * src_dim * inner;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
    int64_t inn = i % inner;
    int64_t tmp = i / inner;
    int64_t sd = tmp % src_dim;
    int64_t out_i = tmp / src_dim;
    int64_t dst_d = idx[sd];
    if (dst_d < 0) dst_d += self_dim;
    if (dst_d >= 0 && dst_d < self_dim) {
      atomicAdd(&self[(out_i * self_dim + dst_d) * inner + inn], src[i] * alpha);
    }
  }
}

// 9) linalg_inv_ex (batched Gauss-Jordan with partial pivoting in FP64 for small N<=32)
__global__ void BatchedSmallInvKernel(
    const float* __restrict__ A, float* __restrict__ inv, int32_t* __restrict__ info,
    int64_t batches, int N) {
  int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= batches) return;
  double M[32][64];
  const float* src = A + b * N * N;
  for (int r = 0; r < N; ++r) {
    for (int c = 0; c < N; ++c) {
      M[r][c] = static_cast<double>(src[r * N + c]);
      M[r][N + c] = (r == c) ? 1.0 : 0.0;
    }
  }
  int32_t err = 0;
  for (int col = 0; col < N; ++col) {
    int piv = col;
    double best = fabs(M[col][col]);
    for (int r = col + 1; r < N; ++r) {
      double v = fabs(M[r][col]);
      if (v > best) { best = v; piv = r; }
    }
    if (best == 0.0) {
      err = col + 1;
      break;
    }
    if (piv != col) {
      for (int c = 0; c < 2 * N; ++c) {
        double t = M[col][c]; M[col][c] = M[piv][c]; M[piv][c] = t;
      }
    }
    double diag = M[col][col];
    for (int c = 0; c < 2 * N; ++c) M[col][c] /= diag;
    for (int r = 0; r < N; ++r) {
      if (r == col) continue;
      double factor = M[r][col];
      if (factor == 0.0) continue;
      for (int c = 0; c < 2 * N; ++c) M[r][c] -= factor * M[col][c];
    }
  }
  info[b] = err;
  float* dst = inv + b * N * N;
  for (int r = 0; r < N; ++r) {
    for (int c = 0; c < N; ++c) {
      dst[r * N + c] = static_cast<float>(M[r][N + c]);
    }
  }
}

inline float ComputeScale(int64_t input_size, int64_t output_size, bool align_corners, ::std::optional<double> scale) {
  if (align_corners) {
    return (output_size > 1) ? static_cast<float>(input_size - 1) / static_cast<float>(output_size - 1) : 0.0f;
  }
  if (scale.has_value() && *scale > 0.0) {
    return static_cast<float>(1.0 / *scale);
  }
  return static_cast<float>(input_size) / static_cast<float>(output_size);
}

}  // namespace

at::Tensor& ReplicationPad2dOutNvidia(const at::Tensor& self, at::IntArrayRef padding, at::Tensor& out) {
  TORCH_CHECK(padding.size() == 4, "replication_pad2d expects 4 padding values");
  TORCH_CHECK(self.dim() == 3 || self.dim() == 4, "replication_pad2d expects 3D or 4D tensor");
  const c10::DeviceGuard guard(self.device());
  auto x = self.contiguous();
  const int64_t pad_l = padding[0], pad_r = padding[1], pad_t = padding[2], pad_b = padding[3];
  const int64_t H = x.size(-2), W = x.size(-1);
  const int64_t oH = H + pad_t + pad_b, oW = W + pad_l + pad_r;
  const int64_t NC = (x.dim() == 4) ? (x.size(0) * x.size(1)) : x.size(0);
  std::vector<int64_t> out_sizes = x.sizes().vec();
  out_sizes[out_sizes.size() - 2] = oH;
  out_sizes[out_sizes.size() - 1] = oW;
  at::native::resize_output(out, out_sizes);
  auto dst = out.is_contiguous() ? out : at::empty(out_sizes, out.options());
  const int64_t total = NC * oH * oW;
  if (total > 0) {
    auto stream = StreamFor(self.device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "replication_pad2d", [&] {
      ReplicationPad2dKernel<scalar_t><<<BlocksFor(total), kThreads, 0, stream>>>(
          x.const_data_ptr<scalar_t>(), dst.mutable_data_ptr<scalar_t>(),
          NC, H, W, oH, oW, pad_l, pad_t);
    });
    CheckCuda(cudaGetLastError(), "replication_pad2d");
  }
  if (!out.is_same(dst)) out.copy_(dst);
  return out;
}

at::Tensor ReplicationPad2dNvidia(const at::Tensor& self, at::IntArrayRef padding) {
  auto out = at::empty({0}, self.options());
  return ReplicationPad2dOutNvidia(self, padding, out);
}

at::Tensor& UpsampleNearest2dOutNvidia(
    const at::Tensor& self, at::IntArrayRef output_size,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w, at::Tensor& out) {
  TORCH_CHECK(self.dim() == 4 && output_size.size() == 2, "upsample_nearest2d expects 4D tensor");
  const c10::DeviceGuard guard(self.device());
  auto x = self.contiguous();
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  const int64_t oH = output_size[0], oW = output_size[1];
  at::native::resize_output(out, {N, C, oH, oW});
  auto dst = out.is_contiguous() ? out : at::empty({N, C, oH, oW}, out.options());
  const float sh = (scales_h.has_value() && *scales_h > 0.0) ? static_cast<float>(1.0 / *scales_h) : (static_cast<float>(H) / static_cast<float>(oH));
  const float sw = (scales_w.has_value() && *scales_w > 0.0) ? static_cast<float>(1.0 / *scales_w) : (static_cast<float>(W) / static_cast<float>(oW));
  const int64_t total = N * C * oH * oW;
  if (total > 0) {
    auto stream = StreamFor(self.device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "upsample_nearest2d", [&] {
      UpsampleNearest2dKernel<scalar_t><<<BlocksFor(total), kThreads, 0, stream>>>(
          x.const_data_ptr<scalar_t>(), dst.mutable_data_ptr<scalar_t>(),
          N * C, H, W, oH, oW, sh, sw);
    });
    CheckCuda(cudaGetLastError(), "upsample_nearest2d");
  }
  if (!out.is_same(dst)) out.copy_(dst);
  return out;
}

at::Tensor UpsampleNearest2dNvidia(
    const at::Tensor& self, at::IntArrayRef output_size,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w) {
  auto out = at::empty({0}, self.options());
  return UpsampleNearest2dOutNvidia(self, output_size, scales_h, scales_w, out);
}

at::Tensor& UpsampleBilinear2dOutNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w, at::Tensor& out) {
  TORCH_CHECK(self.dim() == 4 && output_size.size() == 2, "upsample_bilinear2d expects 4D tensor");
  const c10::DeviceGuard guard(self.device());
  auto x = self.contiguous();
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  const int64_t oH = output_size[0], oW = output_size[1];
  at::native::resize_output(out, {N, C, oH, oW});
  auto dst = out.is_contiguous() ? out : at::empty({N, C, oH, oW}, out.options());
  const float rh = ComputeScale(H, oH, align_corners, scales_h);
  const float rw = ComputeScale(W, oW, align_corners, scales_w);
  const int64_t total = N * C * oH * oW;
  if (total > 0) {
    auto stream = StreamFor(self.device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "upsample_bilinear2d", [&] {
      UpsampleBilinear2dKernel<scalar_t><<<BlocksFor(total), kThreads, 0, stream>>>(
          x.const_data_ptr<scalar_t>(), dst.mutable_data_ptr<scalar_t>(),
          N * C, H, W, oH, oW, rh, rw, align_corners);
    });
    CheckCuda(cudaGetLastError(), "upsample_bilinear2d");
  }
  if (!out.is_same(dst)) out.copy_(dst);
  return out;
}

at::Tensor UpsampleBilinear2dNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w) {
  auto out = at::empty({0}, self.options());
  return UpsampleBilinear2dOutNvidia(self, output_size, align_corners, scales_h, scales_w, out);
}

at::Tensor& UpsampleBicubic2dOutNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w, at::Tensor& out) {
  TORCH_CHECK(self.dim() == 4 && output_size.size() == 2, "upsample_bicubic2d expects 4D tensor");
  const c10::DeviceGuard guard(self.device());
  auto x = self.contiguous();
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  const int64_t oH = output_size[0], oW = output_size[1];
  at::native::resize_output(out, {N, C, oH, oW});
  auto dst = out.is_contiguous() ? out : at::empty({N, C, oH, oW}, out.options());
  const float rh = ComputeScale(H, oH, align_corners, scales_h);
  const float rw = ComputeScale(W, oW, align_corners, scales_w);
  const int64_t total = N * C * oH * oW;
  if (total > 0) {
    auto stream = StreamFor(self.device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "upsample_bicubic2d", [&] {
      UpsampleBicubic2dKernel<scalar_t><<<BlocksFor(total), kThreads, 0, stream>>>(
          x.const_data_ptr<scalar_t>(), dst.mutable_data_ptr<scalar_t>(),
          N * C, H, W, oH, oW, rh, rw, align_corners);
    });
    CheckCuda(cudaGetLastError(), "upsample_bicubic2d");
  }
  if (!out.is_same(dst)) out.copy_(dst);
  return out;
}

at::Tensor UpsampleBicubic2dNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w) {
  auto out = at::empty({0}, self.options());
  return UpsampleBicubic2dOutNvidia(self, output_size, align_corners, scales_h, scales_w, out);
}

at::Tensor& UpsampleBilinear2dAaOutNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w, at::Tensor& out) {
  TORCH_CHECK(self.dim() == 4 && output_size.size() == 2, "_upsample_bilinear2d_aa expects 4D tensor");
  const c10::DeviceGuard guard(self.device());
  auto x = self.contiguous();
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  const int64_t oH = output_size[0], oW = output_size[1];
  at::native::resize_output(out, {N, C, oH, oW});
  auto dst = out.is_contiguous() ? out : at::empty({N, C, oH, oW}, out.options());
  const float sh = ComputeScale(H, oH, align_corners, scales_h);
  const float sw = ComputeScale(W, oW, align_corners, scales_w);
  const int64_t total = N * C * oH * oW;
  if (total > 0) {
    auto stream = StreamFor(self.device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "_upsample_bilinear2d_aa", [&] {
      UpsampleBilinear2dAaKernel<scalar_t><<<BlocksFor(total), kThreads, 0, stream>>>(
          x.const_data_ptr<scalar_t>(), dst.mutable_data_ptr<scalar_t>(),
          N * C, H, W, oH, oW, sh, sw, align_corners);
    });
    CheckCuda(cudaGetLastError(), "_upsample_bilinear2d_aa");
  }
  if (!out.is_same(dst)) out.copy_(dst);
  return out;
}

at::Tensor UpsampleBilinear2dAaNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w) {
  auto out = at::empty({0}, self.options());
  return UpsampleBilinear2dAaOutNvidia(self, output_size, align_corners, scales_h, scales_w, out);
}

at::Tensor SmoothL1LossNvidia(
    const at::Tensor& self, const at::Tensor& target, int64_t reduction, double beta) {
  const c10::DeviceGuard guard(self.device());
  auto [a, b] = at::expand_outplace(self, target);
  auto ac = (*a).contiguous();
  auto bc = (*b).to(ac.scalar_type()).contiguous();
  auto elem = at::empty_like(ac);
  const int64_t n = ac.numel();
  if (n > 0) {
    auto stream = StreamFor(self.device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ac.scalar_type(), "smooth_l1_loss", [&] {
      SmoothL1LossElemKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
          ac.const_data_ptr<scalar_t>(), bc.const_data_ptr<scalar_t>(),
          elem.mutable_data_ptr<scalar_t>(), n, static_cast<float>(beta));
    });
    CheckCuda(cudaGetLastError(), "smooth_l1_loss");
  }
  if (reduction == 0) return elem;
  if (reduction == 1) return elem.mean();
  return elem.sum();
}

at::Tensor& SmoothL1LossOutNvidia(
    const at::Tensor& self, const at::Tensor& target, int64_t reduction, double beta, at::Tensor& out) {
  auto res = SmoothL1LossNvidia(self, target, reduction, beta);
  at::native::resize_output(out, res.sizes());
  return out.copy_(res);
}

at::Tensor& SmoothL1LossBackwardGradInputNvidia(
    const at::Tensor& grad_output, const at::Tensor& self, const at::Tensor& target,
    int64_t reduction, double beta, at::Tensor& grad_input) {
  const c10::DeviceGuard guard(self.device());
  auto [a, b] = at::expand_outplace(self, target);
  auto ac = (*a).contiguous();
  auto bc = (*b).to(ac.scalar_type()).contiguous();
  at::native::resize_output(grad_input, ac.sizes());
  auto dst = grad_input.is_contiguous() ? grad_input : at::empty_like(ac);
  const int64_t n = ac.numel();
  const bool scalar_grad = (reduction != 0) || (grad_output.numel() == 1);
  auto gc = (scalar_grad ? grad_output.reshape({1}) : grad_output.expand_as(ac)).to(ac.scalar_type()).contiguous();
  const float norm_scale = (reduction == 1 && n > 0) ? (1.0f / static_cast<float>(n)) : 1.0f;
  if (n > 0) {
    auto stream = StreamFor(self.device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ac.scalar_type(), "smooth_l1_loss_backward", [&] {
      SmoothL1LossBwdElemKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
          gc.const_data_ptr<scalar_t>(), ac.const_data_ptr<scalar_t>(), bc.const_data_ptr<scalar_t>(),
          dst.mutable_data_ptr<scalar_t>(), n, static_cast<float>(beta), norm_scale, scalar_grad);
    });
    CheckCuda(cudaGetLastError(), "smooth_l1_loss_backward");
  }
  if (!grad_input.is_same(dst)) grad_input.copy_(dst);
  return grad_input;
}

at::Tensor SmoothL1LossBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& self, const at::Tensor& target,
    int64_t reduction, double beta) {
  auto out = at::empty({0}, self.options());
  return SmoothL1LossBackwardGradInputNvidia(grad_output, self, target, reduction, beta, out);
}

at::Tensor& SgnOutNvidia(const at::Tensor& self, at::Tensor& out) {
  const c10::DeviceGuard guard(self.device());
  auto x = self.contiguous();
  at::native::resize_output(out, x.sizes());
  auto dst = out.is_contiguous() ? out : at::empty_like(x);
  const int64_t n = x.numel();
  if (n > 0) {
    auto stream = StreamFor(self.device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "sgn", [&] {
      SgnKernel<scalar_t><<<BlocksFor(n), kThreads, 0, stream>>>(
          x.const_data_ptr<scalar_t>(), dst.mutable_data_ptr<scalar_t>(), n);
    });
    CheckCuda(cudaGetLastError(), "sgn");
  }
  if (!out.is_same(dst)) out.copy_(dst);
  return out;
}

at::Tensor SgnNvidia(const at::Tensor& self) {
  auto out = at::empty_like(self);
  return SgnOutNvidia(self, out);
}

at::Tensor& IndexAddInplaceNvidia(
    at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source,
    const at::Scalar& alpha) {
  const c10::DeviceGuard guard(self.device());
  dim = at::maybe_wrap_dim(dim, self.dim());
  if (source.numel() == 0) return self;
  auto idx64 = index.to(at::kLong).reshape({-1}).contiguous();
  auto src_f = source.to(at::kFloat).contiguous();
  auto self_f = (self.scalar_type() == at::kFloat && self.is_contiguous()) ? self : self.to(at::kFloat).contiguous();
  int64_t outer = 1, inner = 1;
  for (int64_t d = 0; d < dim; ++d) outer *= self_f.size(d);
  for (int64_t d = dim + 1; d < self_f.dim(); ++d) inner *= self_f.size(d);
  const int64_t self_dim = self_f.size(dim);
  const int64_t src_dim = src_f.size(dim);
  const int64_t total = outer * src_dim * inner;
  auto stream = StreamFor(self.device());
  IndexAddFloatKernel<<<BlocksFor(total), kThreads, 0, stream>>>(
      self_f.mutable_data_ptr<float>(), idx64.const_data_ptr<int64_t>(),
      src_f.const_data_ptr<float>(), outer, self_dim, src_dim, inner, alpha.to<float>());
  CheckCuda(cudaGetLastError(), "index_add_");
  if (!self.is_same(self_f)) self.copy_(self_f.to(self.scalar_type()));
  return self;
}

at::Tensor IndexAddNvidia(
    const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source,
    const at::Scalar& alpha) {
  auto out = self.clone();
  return IndexAddInplaceNvidia(out, dim, index, source, alpha);
}

at::Tensor& IndexAddOutNvidia(
    const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source,
    const at::Scalar& alpha, at::Tensor& out) {
  at::native::resize_output(out, self.sizes());
  out.copy_(self);
  return IndexAddInplaceNvidia(out, dim, index, source, alpha);
}

::std::tuple<at::Tensor&, at::Tensor&> LinalgInvExInverseNvidia(
    const at::Tensor& A, bool check_errors, at::Tensor& inverse, at::Tensor& info) {
  TORCH_CHECK(A.dim() >= 2 && A.size(-1) == A.size(-2), "linalg_inv_ex expects square matrices");
  const int64_t N = A.size(-1);
  TORCH_CHECK(N <= 32, "NVIDIA linalg_inv_ex native kernel currently supports N <= 32, got ", N);
  const c10::DeviceGuard guard(A.device());
  auto Ac = A.to(at::kFloat).contiguous();
  std::vector<int64_t> batch_sizes(Ac.sizes().begin(), Ac.sizes().end() - 2);
  int64_t batches = 1;
  for (auto s : batch_sizes) batches *= s;
  at::native::resize_output(inverse, A.sizes());
  at::native::resize_output(info, batch_sizes);
  auto inv_f = (inverse.scalar_type() == at::kFloat && inverse.is_contiguous())
      ? inverse : at::empty(A.sizes(), Ac.options());
  auto info_i = (info.scalar_type() == at::kInt && info.is_contiguous())
      ? info : at::empty(batch_sizes, A.options().dtype(at::kInt));
  if (batches > 0 && N > 0) {
    auto stream = StreamFor(A.device());
    BatchedSmallInvKernel<<<BlocksFor(batches), kThreads, 0, stream>>>(
        Ac.const_data_ptr<float>(), inv_f.mutable_data_ptr<float>(),
        info_i.mutable_data_ptr<int32_t>(), batches, static_cast<int>(N));
    CheckCuda(cudaGetLastError(), "linalg_inv_ex");
  }
  if (!inverse.is_same(inv_f)) inverse.copy_(inv_f.to(inverse.scalar_type()));
  if (!info.is_same(info_i)) info.copy_(info_i.to(info.scalar_type()));
  return {inverse, info};
}

::std::tuple<at::Tensor, at::Tensor> LinalgInvExNvidia(const at::Tensor& A, bool check_errors) {
  std::vector<int64_t> batch_sizes(A.sizes().begin(), A.sizes().end() - 2);
  auto inverse = at::empty(A.sizes(), A.options());
  auto info = at::empty(batch_sizes, A.options().dtype(at::kInt));
  LinalgInvExInverseNvidia(A, check_errors, inverse, info);
  return {inverse, info};
}

}  // namespace flagos::nvidia
