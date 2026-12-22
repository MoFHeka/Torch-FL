// Copyright (c) 2026, BAAI. All rights reserved.
//
// Adopted from https://github.com/pytorch/pytorch/tree/main/test/cpp_extensions/open_registration_extension/torch_openreg
// Below is the original copyright:
// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "empty.h"
#include "strided_ops.h"
#include "copy_ops.h"
#include "copy_dispatcher.h"
#include "set_ops.h"
#include "contiguous_ops.h"
#include "fallback.h"

// Generated dispatcher headers
#include "generated/ops.h"

#if defined(FLAGOS_NATIVE_HOSTS) && defined(FLAGOS_ACCEL_CUDA)
#include "generated/register_native_vendor_nvidia.inc"
#include "native_host/backends/nvidia/indexing.h"
#include "native_host/backends/nvidia/reduction.h"
#endif
#if defined(FLAGOS_NATIVE_HOSTS) && defined(USE_DCU)
#include "generated/register_native_vendor_hygon.inc"
#endif
#if defined(FLAGOS_NATIVE_THEAD_VENDOR)
#include "generated/register_native_vendor_thead.inc"
#endif

#include <ATen/core/LegacyTypeDispatch.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/matmul_native.h>
#include <ATen/ops/_conj_native.h>
#include <ATen/Functions.h>
#include <ATen/ops/add_native.h>
#include <ATen/ops/div_native.h>
#include <ATen/SDPBackend.h>
#include <torch/library.h>
#include <c10/core/ScalarType.h>
#include <c10/util/Optional.h>
#include "common.h"
#include <ATen/ScalarOps.h>
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
#include "native_host/backends/nvidia/convolution.h"
#include "native_host/backends/nvidia/extra_pointwise.h"
#include "native_host/backends/nvidia/sort.h"
#include "native_host/backends/nvidia/layer_norm.h"
#include "native_host/backends/nvidia/fused_ops.h"
#include "native_host/backends/nvidia/sdpa_fp32.h"
#include <ATen/ops/isfinite_native.h>
#include "native_host/backends/nvidia/copy.h"
#include "native_host/backends/nvidia/pointwise.h"
#include "native_host/backends/nvidia/linalg.h"
#include "native_host/backends/nvidia/random.h"
#include "native_host/backends/nvidia/zero_flaggems_ops.h"
#if defined(FLAGOS_HAVE_NVIDIA_CUDNN)
#include "native_host/backends/nvidia/cudnn_attention.h"
#endif
#include "runtime/functions.h"
#endif

#include "index_bounds.h"
#include "backends/soft_lowp/format.h"
#include "backends/soft_lowp/ops.h"
#if defined(FLAGOS_FLAGGEMS_PYTHON) && (defined(FLAGOS_ACCEL_CUDA) || \
    (defined(FLAGOS_ACCEL_DCU) && defined(FLAGOS_NATIVE_HOSTS)))
#include <ATen/Context.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/native/IndexingUtils.h>
#include <ATen/native/Resize.h>
#include "backends/flagos/python_op_caller.h"
#include "device_equal.h"
#if defined(FLAGOS_ACCEL_CUDA)
#include <ATen/native/UpSample.h>
#if defined(FLAGOS_NATIVE_HOSTS)
#include <ATen/TensorIterator.h>
#include <ATen/ops/view_as_real_native.h>
#endif
#else
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/DistributionTemplates.h>
#include <ATen/native/ScatterGatherChecks.h>
#include <ATen/ops/view_as_complex_native.h>
#include <ATen/ops/view_as_real_native.h>
#endif
#endif
// TsingMicro's RNG kernels are claimed directly below rather than through a
// generated list, so their declarations have to be visible here.
#if defined(USE_TSINGMICRO)
#include "backends/tsingmicro/rng.h"
#endif
#include "runtime/allocator/caching_device_allocator.h"
#include "dispatcher.h"

#include <c10/core/impl/LocalDispatchKeySet.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>

#if defined(FLAGOS_NATIVE_HOSTS) && defined(FLAGOS_ACCEL_CUDA)
namespace at::native::flagos {
REGISTER_IMPL_TO_DISPATCHER(GatherFn, gather_dispatcher, Backend::kNvidia,
                            ::flagos::nvidia::Gather)
REGISTER_IMPL_TO_DISPATCHER(MaxDimFn, max_dim_dispatcher, Backend::kNvidia,
                            ::flagos::nvidia::MaxDim)
REGISTER_IMPL_TO_DISPATCHER(MinDimFn, min_dim_dispatcher, Backend::kNvidia,
                            ::flagos::nvidia::MinDim)
REGISTER_IMPL_TO_DISPATCHER(ArgminFn, argmin_dispatcher, Backend::kNvidia,
                            ::flagos::nvidia::ArgMin)
REGISTER_IMPL_TO_DISPATCHER(ViewAsComplexFn, view_as_complex_dispatcher,
                            Backend::kNvidia, view_as_complex)
REGISTER_IMPL_TO_DISPATCHER(ScatterSrcFn, scatter_src_dispatcher, Backend::kNvidia,
                            ::flagos::nvidia::Scatter)
REGISTER_IMPL_TO_DISPATCHER(ScatterInplaceSrcFn, scatter_inplace_src_dispatcher,
                            Backend::kNvidia, ::flagos::nvidia::ScatterInplace)
}  // namespace at::native::flagos
#endif

// True when a convolution cannot be served by either a native kernel or a
// FlagGems route, so it has to take the CPU crossing from
// FlagosWrapperConvolutionOverrideable below.
//
// Stated here, next to the wrapper, because the wrapper is defined well before
// the registration arm and a macro that arm defined afterwards would not reach
// it. It is derived from the accelerator discriminator alone, which CMake sets
// for every platform (csrc/CMakeLists.txt), so it needs no other build state.
//
// The per-platform reasoning, all measured on the CUDA-ABI lanes:
//   * dcu -- the generated FlagGems list claims neither convolution direction.
//   * cuda -- the conf-derived list claims a guarded FlagGems forward.
//   * metax, ppu -- the conf-derived list claims the FlagGems forward.
//     Nothing claims `convolution_backward_overrideable` that way, so the
//     backward still needs the crossing (the same shape as the Iluvatar
//     exception).
//
// BPU, Kunlunxin, TsingMicro and Iluvatar select the wrapper through their own
// USE_* macros in the guard below, so they are deliberately not listed again.
#if defined(FLAGOS_ACCEL_CUDA) || defined(FLAGOS_ACCEL_DCU) || \
    defined(FLAGOS_ACCEL_METAX) || defined(FLAGOS_ACCEL_PPU)
#define FLAGOS_CONV_NEEDS_CPU_CROSSING 1
#endif

// Forward declarations for the Ascend matmul kernels (csrc/aten/backends/ascend/matmul.cc).
// That file is only compiled when USE_ASCEND is on, so BOTH declarations must be
// guarded the same way: a .so links fine with an undefined symbol and only fails
// at dlopen, so an unguarded reference here builds a CUDA wheel that dies on
// `import torch_fl` with "undefined symbol: ...MatmulKernelAscend...".
#if defined(USE_ASCEND)
#include "backends/ascend/generated/ascend_register.inc"
namespace at::native::flagos {
  at::Tensor MatmulKernelAscend(const at::Tensor& self, const at::Tensor& other);
  std::tuple<at::Tensor, at::Tensor> MatmulBackwardKernelAscend(
      const at::Tensor& grad, const at::Tensor& self, const at::Tensor& other,
      ::std::array<bool, 2> mask);
}
#endif

#if defined(USE_BPU)
#include "backends/bpu/generated/bpu_kernels.h"
#endif

#if defined(USE_CAMBRICON) && defined(FLAGOS_CAMBRICON_KERNEL)
#include "aten/backends/cambricon/attention.h"
#endif

// `clone` is served through this table by a vendor backend, and by ATen
// everywhere else. It has no dispatcher slot of its own -- register.cc installs
// WrapperClone unconditionally -- so a backend that can gather a view faster
// installs its kernel here, from a static initialiser in its own object file.
//
// Global scope on purpose: inside at::flagos below, both names would get
// internal linkage and no other object could set them.
using CloneVendorFn = ::std::optional<at::Tensor> (*)(
    const at::Tensor&, ::std::optional<at::MemoryFormat>);

// A weak *definition*, not a weak declaration. On ELF `extern` plus `weak`
// leaves an undefined-but-null symbol, which is what a backend overrides; on
// Darwin (the MPS lane, clang) the same declaration is an ordinary undefined
// symbol and the link fails outright when no backend defines it -- which is
// exactly the MPS build, since Cambricon is the only platform that fills it in.
// Defining it weak here costs one pointer-sized null and works on both.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak, visibility("default"))) CloneVendorFn g_clone_vendor =
    nullptr;
#else
CloneVendorFn g_clone_vendor = nullptr;
#endif

namespace at::flagos {

namespace {

at::Tensor WrapperEmptyMemoryFormat(
    c10::IntArrayRef size,
    ::std::optional<at::ScalarType> dtype_opt,
    ::std::optional<at::Layout> layout_opt,
    ::std::optional<at::Device> device_opt,
    ::std::optional<bool> pin_memory_opt,
    ::std::optional<at::MemoryFormat> memory_format_opt) {
  return at::native::flagos::empty_memory_format(
      size, dtype_opt, layout_opt, device_opt, pin_memory_opt, memory_format_opt);
}

at::Tensor WrapperEmptyStrided(
    c10::IntArrayRef size,
    c10::IntArrayRef stride,
    ::std::optional<at::ScalarType> dtype_opt,
    ::std::optional<at::Layout> layout_opt,
    ::std::optional<at::Device> device_opt,
    ::std::optional<bool> pin_memory_opt) {
  return at::native::flagos::empty_strided(
      size, stride, dtype_opt, layout_opt, device_opt, pin_memory_opt);
}

at::Tensor WrapperAsStrided(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride,
    ::std::optional<c10::SymInt> storage_offset) {
  return at::native::flagos::as_strided(self, size, stride, storage_offset);
}

const at::Tensor& WrapperResize(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    ::std::optional<at::MemoryFormat> memory_format) {
  return at::native::flagos::resize_(self, size, memory_format);
}

at::Tensor WrapperReshapeAlias(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride) {
  return at::native::flagos::_reshape_alias(self, size, stride);
}

at::Tensor WrapperCopyFrom(
    const at::Tensor& self, const at::Tensor& src, bool non_blocking) {
  return at::native::flagos::_copy_from(self, src, non_blocking);
}

at::Tensor WrapperCopyFromAndResize(
    const at::Tensor& self, const at::Tensor& dst) {
  return at::native::flagos::_copy_from_and_resize(self, dst);
}

at::Tensor& WrapperCopy_(
    at::Tensor& self, const at::Tensor& src, bool non_blocking) {
  at::native::flagos::_copy_from(src, self, non_blocking);
  return self;
}

at::Scalar WrapperLocalScalarDense(const at::Tensor& self) {
  return at::native::flagos::_local_scalar_dense(self);
}

at::Tensor& WrapperSetSourceTensor(
    at::Tensor& self, const at::Tensor& source) {
  return at::native::flagos::set_source_Tensor_(self, source);
}

at::Tensor& WrapperSetSourceStorage(at::Tensor& self, at::Storage source) {
  return at::native::flagos::set_source_Storage_(self, source);
}

at::Tensor& WrapperSetSourceStorageOffset(
    at::Tensor& self,
    at::Storage source,
    int64_t storage_offset,
    c10::IntArrayRef size,
    c10::IntArrayRef stride) {
  return at::native::flagos::set_source_Storage_storage_offset_(
      self, source, storage_offset, size, stride);
}

at::Tensor WrapperView(const at::Tensor& self, c10::SymIntArrayRef size) {
  return at::native::flagos::view(self, size);
}

at::Tensor WrapperExpand(const at::Tensor& self, c10::SymIntArrayRef size, bool implicit) {
  return at::native::flagos::expand(self, size, implicit);
}

at::Tensor WrapperNarrow(const at::Tensor& self, int64_t dim, int64_t start, int64_t length) {
  return at::native::flagos::narrow(self, dim, start, length);
}

at::Tensor WrapperUnfold(const at::Tensor& self, int64_t dimension, int64_t size, int64_t step) {
  return at::native::flagos::unfold(self, dimension, size, step);
}

at::Tensor WrapperContiguous(
    const at::Tensor& self, at::MemoryFormat memory_format) {
  return at::native::flagos::contiguous(self, memory_format);
}

at::Tensor WrapperClone(
    const at::Tensor& self,
    ::std::optional<at::MemoryFormat> memory_format) {
  // A vendor kernel may serve this for tensors it owns, which is why the hook
  // exists at all: on Cambricon a clone of a transposed view is the gather
  // sdpa's attention forward performs around its kernel, and aten's route
  // through flagos::clone spends 14803 us on it against 1937 us for the same
  // copy through cnnlCopy_v2. The hook is null everywhere else, so every other
  // platform keeps the route it had.
  if (self.is_privateuseone()) {
    if (auto* vendor_clone = g_clone_vendor) {
      if (auto vendored = vendor_clone(self, memory_format)) {
        return *vendored;
      }
    }
  }
  return at::native::flagos::clone(self, memory_format);
}

at::Tensor WrapperToCopy(
    const at::Tensor& self,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory,
    bool non_blocking,
    ::std::optional<at::MemoryFormat> memory_format) {
  return at::native::flagos::_to_copy(
      self, dtype, layout, device, pin_memory, non_blocking, memory_format);
}

#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_FLAGGEMS_PYTHON)
#if defined(FLAGOS_NATIVE_HOSTS)
at::Tensor& DeviceConjPhysicalOut(const at::Tensor& self, at::Tensor& out) {
  at::TensorIterator::unary_op(out, self);
  if (!self.is_complex()) return out.copy_(self);

  // Read the physical storage through an alias with both math bits cleared.
  const bool conjugate = !self.is_conj();
  const bool negative = self.is_neg();
  auto source = self.is_conj() ? self.conj() : self;
  if (negative) source = source._neg_view();

  auto result = source.clone();
  auto components = at::native::view_as_real(result);
  if (negative) {
    auto real = components.select(-1, 0);
    real.copy_(at::neg(real));
  }
  if (conjugate != negative) {
    auto imaginary = components.select(-1, 1);
    imaginary.copy_(at::neg(imaginary));
  }
  return out.copy_(result);
}
#endif

at::Tensor& DeviceAdvancedIndexPut(
    at::Tensor& self, const c10::List<std::optional<at::Tensor>>& indices,
    const at::Tensor& values, bool accumulate);
#endif

at::Tensor& WrapperIndexPut_(
    at::Tensor& self,
    const c10::List<::std::optional<at::Tensor>>& indices,
    const at::Tensor& values,
    bool accumulate) {
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_FLAGGEMS_PYTHON)
  if (!at::native::flagos::CpuFallbackAllowed()) {
    return DeviceAdvancedIndexPut(self, indices, values, accumulate);
  }
#endif
  TORCH_CHECK(at::native::flagos::CpuFallbackAllowed(),
              "native FlagGems hosts do not permit CPU fallback: aten::index_put_");
  at::Tensor self_cpu = self.cpu();
  at::Tensor values_cpu = values.cpu();
  c10::List<::std::optional<at::Tensor>> indices_cpu;
  for (int64_t i = 0; i < static_cast<int64_t>(indices.size()); ++i) {
    auto opt = indices.get(i);
    if (opt.has_value() && opt->defined()) {
      indices_cpu.push_back(opt->cpu());
    } else {
      indices_cpu.push_back(std::nullopt);
    }
  }
  at::index_put_(self_cpu, indices_cpu, values_cpu, accumulate);
  self.copy_(self_cpu);
  return self;
}

at::Tensor& WrapperIndexPutImpl_(
    at::Tensor& self,
    const c10::List<::std::optional<at::Tensor>>& indices,
    const at::Tensor& values,
    bool accumulate,
    bool unsafe) {
  (void)unsafe;
  return WrapperIndexPut_(self, indices, values, accumulate);
}

void WrapperRecordStream(at::Tensor& self, at::Stream s) {
  if (!c10::flagos::CachingDeviceAllocator::is_enabled()) {
    // No-op when caching allocator is disabled.
    return;
  }
  auto* alloc = c10::flagos::GetCachingAllocator();
  if (!alloc) {
    // No-op when caching allocator is not available on this platform.
    return;
  }
  // Convert at::Stream to flagos Stream_t.
  // The stream id encodes the underlying device stream pointer.
  Stream_t stream = reinterpret_cast<Stream_t>(s.id());
#if (defined(FLAGOS_ACCEL_CUDA) || defined(USE_CUDA) || defined(USE_DCU))
  c10::OptionalDeviceGuard device_guard(s.device());
#endif
  alloc->record_stream(self.storage().data_ptr(), stream);
}

#if defined(FLAGOS_FLAGGEMS_PYTHON) && (defined(FLAGOS_ACCEL_CUDA) || \
    (defined(FLAGOS_ACCEL_DCU) && defined(FLAGOS_NATIVE_HOSTS)))
#if defined(FLAGOS_ACCEL_DCU)
at::Tensor ComplexComponents(const at::Tensor& self) {
  return at::native::view_as_real(self.resolve_conj().resolve_neg());
}

at::Tensor& HygonConjPhysicalOut(const at::Tensor& self, at::Tensor& out) {
  // Apply ATen's unary output checks and resize before writing to out.
  at::TensorIterator::unary_op(out, self);
  if (!self.is_complex()) return out.copy_(self);

  const bool negative = self.is_neg();
  const bool conjugate = !self.is_conj();
  auto source = self.is_conj() ? self.conj() : self;
  if (negative) source = source._neg_view();
  auto result = source.clone();
  at::native::flagos::ApplyHygonComplexMathBits(result, conjugate, negative);
  return out.copy_(result);
}

at::Tensor& HygonScatterAddOut(
    const at::Tensor& self, int64_t dim, const at::Tensor& index,
    const at::Tensor& source, at::Tensor& out) {
  TORCH_CHECK(index.device() == self.device() && source.device() == self.device() &&
                  out.device() == self.device(),
              "scatter_add(): tensors must share the input device");
  TORCH_CHECK(out.scalar_type() == self.scalar_type(),
              "scatter_add(): output dtype must match the input");
  dim = at::maybe_wrap_dim(dim, self.dim());
  at::native::scatter_gather_dtype_check("scatter", self, index, source);
  at::native::scatter_shape_check(self, dim, index, source);
  at::assert_no_internal_overlap(out);
  at::assert_no_overlap(out, index);
  at::assert_no_overlap(out, source);
  at::assert_no_partial_overlap(out, self);
  if (index.numel() == 0) {
    at::native::resize_output(out, self.sizes());
    return out.copy_(self);
  }

  auto input = self.dim() == 0 ? self.unsqueeze(0) : self;
  auto updates = source.dim() == 0 ? source.unsqueeze(0) : source;
  auto positions = index.dim() == 0 ? index.unsqueeze(0) : index;
  positions = positions.to(at::kLong).contiguous();
  const auto [minimum, maximum] = at::aminmax(positions);
  const auto lower = minimum.item<int64_t>();
  const auto upper = maximum.item<int64_t>();
  const auto extent = input.size(dim);
  TORCH_CHECK(lower >= 0 && upper < extent,
              at::native::flagos::IndexBoundsMessage(
                  lower < 0 ? lower : upper, dim, extent));
  if (self.is_floating_point() || self.is_complex()) {
    at::globalContext().alertNotDeterministic("scatter_add_hygon");
  }

  if (self.is_complex()) {
    input = ComplexComponents(input);
    updates = ComplexComponents(updates);
    auto shape = positions.sizes().vec();
    shape.push_back(2);
    positions = positions.unsqueeze(-1).expand(shape).contiguous();
  }
  auto dtype = input.scalar_type();
  // The Hygon compiler rejects the packed BF16 atomic used by the small
  // scatter kernel. Accumulate reduced floats in FP32 before casting back.
  if (at::isReducedFloatingType(dtype)) dtype = at::kFloat;
  if (dtype == at::kBool || dtype == at::kByte ||
      dtype == at::kChar || dtype == at::kShort) {
    dtype = at::kInt;
  }
  auto result = at::native::flagos::CallPythonOp_Generic(
      "flag_gems.scatter_add",
      {input.to(dtype).contiguous(), dim, positions, updates.to(dtype).contiguous()});
  TORCH_CHECK(result.device() == self.device(),
              "scatter_add(): FlagGems changed the output device");
  if (self.is_complex()) result = at::native::view_as_complex(result);
  at::native::resize_output(out, self.sizes());
  return out.copy_(result.reshape(self.sizes()));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> HygonBatchNorm(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_var,
    bool training, double momentum, double eps) {
  TORCH_CHECK(input.dim() >= 2, "batch_norm(): expected at least two dimensions");
  const auto channels = input.size(1);
  const auto input_dtype = input.scalar_type();
  const bool reduced = input_dtype == at::kHalf || input_dtype == at::kBFloat16;
  TORCH_CHECK(input_dtype == at::kFloat || reduced,
              "batch_norm(): the Hygon host requires float32, float16 or bfloat16");
  std::array<at::Tensor, 4> parameters{
      weight.value_or(at::Tensor()), bias.value_or(at::Tensor()),
      running_mean.value_or(at::Tensor()), running_var.value_or(at::Tensor())};
  const bool mixed = reduced &&
      std::any_of(parameters.begin(), parameters.end(), [](const auto& tensor) {
        return tensor.defined() && tensor.scalar_type() == at::kFloat;
      });
  const auto dtype = mixed ? at::kFloat : input_dtype;
  for (auto& parameter : parameters) {
    if (!parameter.defined()) continue;
    TORCH_CHECK(parameter.device() == input.device() && parameter.scalar_type() == dtype,
                "batch_norm(): parameters must match the input device and parameter dtype");
    TORCH_CHECK(parameter.dim() == 1 && parameter.numel() == channels,
                "batch_norm(): parameters must contain one value per channel");
    parameter = parameter.contiguous();
  }
  auto options = input.options().dtype(dtype);
  if (training) {
    TORCH_CHECK(input.numel() != 0, "batch_norm(): training requires a nonempty input");
    // The published host uses the input tensor as writable storage when
    // statistics are omitted. Use independent buffers for untracked stats.
    if (!parameters[2].defined()) parameters[2] = at::zeros({channels}, options);
    if (!parameters[3].defined()) parameters[3] = at::ones({channels}, options);
  } else {
    TORCH_CHECK(parameters[2].defined() && parameters[3].defined(),
                "batch_norm(): evaluation requires running mean and variance");
    if (input.numel() == 0) {
      return {at::empty_like(input), at::empty({0}, options), at::empty({0}, options)};
    }
  }

  auto outputs = at::native::flagos::CallPythonOp_GenericTuple(
      "flag_gems.batch_norm",
      {input.to(dtype), parameters[0], parameters[1], parameters[2], parameters[3],
       training, momentum, eps}, 3);
  auto output = outputs[0].to(input_dtype);
  if (!training) {
    return {output, at::empty({0}, options), at::empty({0}, options)};
  }
  if (running_mean && running_mean->defined() && !parameters[2].is_same(*running_mean)) {
    running_mean->copy_(parameters[2]);
  }
  if (running_var && running_var->defined() && !parameters[3].is_same(*running_var)) {
    running_var->copy_(parameters[3]);
  }
  return {output, outputs[1], outputs[2]};
}

std::tuple<at::Tensor&, at::Tensor&> HygonAminmaxOut(
    const at::Tensor& self, std::optional<int64_t> dim, bool keepdim,
    at::Tensor& min, at::Tensor& max) {
  TORCH_CHECK(min.device() == self.device() && max.device() == self.device(),
              "aminmax(): output devices must match the input");
  TORCH_CHECK(min.scalar_type() == self.scalar_type() && max.scalar_type() == self.scalar_type(),
              "aminmax(): output dtypes must match the input");
  at::assert_no_internal_overlap(min);
  at::assert_no_internal_overlap(max);
  at::assert_no_overlap(min, max);

  const auto [minimum, maximum] = at::aminmax(self, dim, keepdim);
  at::native::resize_output(min, minimum.sizes());
  at::native::resize_output(max, maximum.sizes());
  min.copy_(minimum);
  max.copy_(maximum);
  return {min, max};
}

at::Scalar HygonIndexFillValue(const at::Scalar& value, at::ScalarType dtype) {
  return AT_DISPATCH_ALL_TYPES_AND3(
      at::kHalf, at::kBFloat16, at::kBool, dtype, "hygon_index_fill", [&] {
        return at::Scalar(value.to<scalar_t>());
      });
}

void HygonFillIndexedView(const at::Tensor& output, int64_t dim,
                         const at::Tensor& index, const at::Scalar& value) {
  const auto result = at::native::flagos::CallPythonOp_Generic(
      "flag_gems.index_fill_", {output, dim, index, value});
  TORCH_CHECK(result.is_same(output), "index_fill_(): FlagGems changed the output");
}

at::Tensor& HygonIndexFillScalar(at::Tensor& self, int64_t dim,
                               const at::Tensor& index, const at::Scalar& value) {
  at::NoNamesGuard guard;
  TORCH_CHECK_INDEX(index.scalar_type() == at::kLong,
                    "index_fill_(): Expected dtype int64 for index.");
  at::assert_no_overlap(self, index);
  if (at::has_internal_overlap(self) == at::MemOverlap::Yes) {
    TORCH_WARN("Use of index_fill_ on expanded tensors is deprecated. "
               "Please clone() the tensor before performing this operation.");
  }
  TORCH_CHECK(self.is_complex() || !value.isComplex(),
              "index_fill_(): Converting complex Scalar to non-complex type is not supported");
  auto output = self.dim() == 0 ? self.unsqueeze(0) : self;
  dim = at::maybe_wrap_dim(dim, output.dim());
  TORCH_CHECK(index.dim() <= 1, "Index has to be a vector/scalar");
  TORCH_CHECK(index.is_cpu() || index.device() == self.device(),
              "index_fill_(): index must be on the CPU or input device");
  const auto positions = index.to(self.device()).contiguous();
  // The published device kernel masks out-of-range stores. Preserve ATen's
  // error before launching it and check the index against the addressed axis.
  at::native::flagos::CheckIndexTensorInRange(output, dim, positions);
  if (self.is_complex()) {
    const auto number = value.toComplexDouble();
    auto components = at::native::view_as_real(output.is_conj() ? output.conj() : output);
    const auto real = HygonIndexFillValue(number.real(), components.scalar_type());
    const auto imag = HygonIndexFillValue(
        output.is_conj() ? -number.imag() : number.imag(), components.scalar_type());
    HygonFillIndexedView(components.select(-1, 0), dim, positions, real);
    HygonFillIndexedView(components.select(-1, 1), dim, positions, imag);
  } else {
    HygonFillIndexedView(output, dim, positions, HygonIndexFillValue(value, self.scalar_type()));
  }
  return self;
}

at::Tensor& HygonIndexFillTensor(at::Tensor& self, int64_t dim, const at::Tensor& index,
                               const at::Tensor& value) {
  TORCH_CHECK(value.dim() == 0,
              "index_fill_ only supports a 0-dimensional value tensor, but got tensor ",
              "with ", value.dim(), " dimension(s).");
  return HygonIndexFillScalar(self, dim, index, value.item());
}

at::Tensor& HygonRandom(at::Tensor& self, std::optional<at::Generator> generator) {
  return self.random_(0, std::nullopt, generator);
}

at::Tensor& HygonRandomTo(at::Tensor& self, int64_t to,
                          std::optional<at::Generator> generator) {
  return self.random_(0, to, generator);
}

template <typename Generator>
struct HygonNormalDraw {
  void operator()(at::Tensor& out, double mean, double stddev,
                  const std::optional<Generator>& generator) const {
    out.normal_(mean, stddev, generator);
  }
};

at::Tensor HygonNormalTensorFloat(const at::Tensor& mean, double stddev,
                                  std::optional<at::Generator> generator) {
  return at::native::templates::normal_impl<HygonNormalDraw, at::Generator>(
      mean, stddev, generator);
}

at::Tensor HygonNormalTensorTensor(const at::Tensor& mean,
                                   const at::Tensor& stddev,
                                   std::optional<at::Generator> generator) {
  return at::native::templates::normal_impl<HygonNormalDraw, at::Generator>(
      mean, stddev, generator);
}
#endif

#if defined(FLAGOS_ACCEL_DCU)
bool WrapperEqual(const at::Tensor& self, const at::Tensor& other) {
  if (!at::namedinference::are_names_equal(self.unsafeGetTensorImpl(),
                                         other.unsafeGetTensorImpl())) {
    return false;
  }
  TORCH_CHECK(self.device() == other.device(),
              "Cannot compare tensors on different devices: ", self.device(),
              " and ", other.device());
  if (!self.sizes().equals(other.sizes())) return false;
  if (self.numel() == 0) return true;
  at::NoNamesGuard guard;
  if (self.is_complex() && other.is_complex()) {
    return at::eq(ComplexComponents(self), ComplexComponents(other))
        .all().item<bool>();
  }
  if (self.is_complex() || other.is_complex()) {
    const auto parts = ComplexComponents(self.is_complex() ? self : other);
    const auto& real = self.is_complex() ? other : self;
    return at::eq(parts.select(-1, 0), real)
        .logical_and(parts.select(-1, 1).eq(0)).all().item<bool>();
  }
  return at::eq(self, other).all().item<bool>();
}

#endif

#if defined(FLAGOS_ACCEL_CUDA)
at::Tensor& DeviceProdDimOut(const at::Tensor& self, int64_t dim, bool keepdim,
                            std::optional<at::ScalarType> dtype, at::Tensor& out) {
  TORCH_CHECK(self.device() == out.device(),
              "prod(): output device must match the input");
  TORCH_CHECK(!dtype || *dtype == out.scalar_type(),
              "prod(): dtype must match the output tensor");
  at::assert_no_internal_overlap(out);
  at::assert_no_overlap(out, self);
  dim = at::maybe_wrap_dim(dim, self.dim());
  if (self.dim() == 0) {
    at::native::resize_output(out, {});
    return out.copy_(self);
  }
  auto shape = self.sizes().vec();
  if (keepdim) shape[dim] = 1;
  else shape.erase(shape.begin() + dim);
  at::native::resize_output(out, shape);
  if (out.numel() == 0) return out;
  if (self.size(dim) == 0) return out.fill_(1);

  // Reduce through FlagGems multiplication and keep the output's integer
  // precision. The published reduction converts all inputs to float32.
  auto dtype_out = out.scalar_type();
  auto accumulation = dtype_out == at::kHalf || dtype_out == at::kBFloat16
      ? at::kFloat : dtype_out;
  auto values = self.to(accumulation);
  while (values.size(dim) > 1) {
    auto size = values.size(dim);
    auto half = size / 2;
    auto next = at::mul(values.narrow(dim, 0, half), values.narrow(dim, half, half));
    if (size % 2) {
      auto first = next.narrow(dim, 0, 1);
      first.copy_(at::mul(first, values.narrow(dim, size - 1, 1)));
    }
    values = std::move(next);
  }
  return out.copy_(keepdim ? values : values.squeeze(dim));
}
#endif

at::Tensor NormalizeDeviceIndex(const at::Tensor& index, int64_t extent,
                                bool allow_negative, int64_t message_dim = -1) {
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  static const bool fast_index = []() {
    const char* v = std::getenv("FLAGOS_FAST_INDEX");
    return !(v && (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N'));
  }();
  if (fast_index && index.device().is_privateuseone()) {
    if (auto wrapped = ::flagos::nvidia::TryWrapNegativeIndex(index, extent, allow_negative);
        wrapped.defined()) {
      return wrapped;
    }
  }
#endif
  auto positions = index.to(at::kLong).contiguous();
  if (!positions.numel()) return positions;
  const auto [minimum, maximum] = at::aminmax(positions);
  const auto lower = minimum.item<int64_t>();
  const auto upper = maximum.item<int64_t>();
  if (lower < (allow_negative ? -extent : 0) || upper >= extent) {
    if (message_dim >= 0) {
      TORCH_CHECK_INDEX(
          false, at::native::flagos::IndexBoundsMessage(
                     upper >= extent ? upper : lower, message_dim, extent));
    }
    TORCH_CHECK_INDEX(false, "index out of range for dimension of size ", extent);
  }
  return lower < 0
      ? at::where(positions.lt(0), positions.add(extent), positions)
      : positions;
}

at::Tensor SelectDevicePositions(const at::Tensor& self, int64_t dim,
                                 const at::Tensor& positions) {
  auto shape = self.sizes().vec();
  shape[dim] = positions.numel();
  if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
    return at::empty(shape, self.options());
  }
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  if (auto r = ::flagos::nvidia::TryIndexSelect(self, dim, positions); r.defined()) {
    return r;
  }
#endif
#if defined(FLAGOS_ACCEL_DCU)
  const auto source = self.is_complex() ? ComplexComponents(self) : self;
#else
  const auto& source = self;
#endif
  auto result = at::native::flagos::CallPythonOp_Generic(
      "flag_gems.index_select", {source, dim, positions.contiguous()});
  TORCH_CHECK(result.device() == self.device(),
              "index_select(): FlagGems changed the device");
#if defined(FLAGOS_ACCEL_DCU)
  if (self.is_complex()) return at::native::view_as_complex(result.contiguous());
#endif
  return result;
}

at::Tensor DeviceIndexSelect(const at::Tensor& self, int64_t dim,
                             const at::Tensor& index) {
  TORCH_CHECK(index.device() == self.device(),
              "index_select(): index device must match input");
  const auto index_type = index.scalar_type();
  TORCH_CHECK_INDEX(
      index.dim() <= 1 && (index_type == at::kInt || index_type == at::kLong),
      "index_select(): expected a vector of int32 or int64 indices");
  dim = at::maybe_wrap_dim(dim, self.dim());
  if (self.dim() == 0) {
    TORCH_CHECK_INDEX(index.numel() == 1,
                      "index_select(): scalar input requires one index");
    NormalizeDeviceIndex(index, 1, false);
    return self.clone();
  }
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  if (auto r = ::flagos::nvidia::TryIndexSelect(self, dim, index); r.defined()) {
    return r;
  }
#endif
  return SelectDevicePositions(
      self, dim, NormalizeDeviceIndex(index, self.size(dim), false));
}

struct IndexedAxes {
  at::Tensor input;
  at::Tensor flattened;
  at::Tensor positions;
  int64_t axis;
  std::vector<int64_t> output_shape;
};

IndexedAxes PrepareDeviceIndices(
    const at::Tensor& self, const c10::List<std::optional<at::Tensor>>& raw,
    const at::Tensor& destination) {
  auto indices_ref = at::IOptTensorListRef(raw);
  at::native::checkIndexTensorTypes(indices_ref, /*allow_int=*/true);
  for (const auto& index : indices_ref) {
    if (!index || !index->defined()) continue;
    TORCH_CHECK_INDEX(index->is_cpu() || index->device() == self.device(),
                      "index(): indices must be on the CPU or input device");
    at::assert_no_overlap(destination, *index);
  }
  auto indices = at::native::expandTensors(
      self, indices_ref, /*ensure_same_device=*/true);
  TORCH_CHECK_INDEX(static_cast<int64_t>(indices.size()) <= self.dim(),
                    "too many indices for tensor of dimension ", self.dim());
  indices = at::expand_outplace(indices);
  indices.resize(self.dim());
  auto input = self;
  if (!at::native::hasContiguousSubspace(indices)) {
    std::tie(input, indices) = at::native::transposeToFront(self, indices);
  }
  auto first = std::find_if(indices.begin(), indices.end(),
                            [](const auto& tensor) { return tensor.defined(); });
  if (first == indices.end()) {
    return {input, input, {}, 0, input.sizes().vec()};
  }
  auto before = std::distance(indices.begin(), first);
  auto end = before;
  at::Tensor linear;
  while (end < input.dim() && indices[end].defined()) {
    auto extent = input.size(end);
#if defined(FLAGOS_ACCEL_DCU)
    // ATen counts the advanced axes when reporting an index value error.
    const auto message_dim = end - before;
#else
    const int64_t message_dim = -1;
#endif
    auto current = NormalizeDeviceIndex(indices[end], extent, true, message_dim);
    linear = linear.defined() ? linear.mul(extent).add(current) : current;
    ++end;
  }
  // One gather along the flattened indexed axes also covers indices with
  // different broadcast shapes and separates them from untouched axes.
  auto flattened = input.flatten(before, end - 1);
  auto shape = input.sizes().slice(0, before).vec();
  shape.insert(shape.end(), linear.sizes().begin(), linear.sizes().end());
  shape.insert(shape.end(), input.sizes().begin() + end, input.sizes().end());
  return {std::move(input), std::move(flattened), linear.flatten(), before,
          std::move(shape)};
}

at::Tensor& DeviceAdvancedIndexOut(const at::Tensor& self,
                                   const c10::List<std::optional<at::Tensor>>& raw,
                                   at::Tensor& out) {
  TORCH_CHECK(out.device() == self.device() && out.scalar_type() == self.scalar_type(),
              "index(): output must match input device and dtype");
  at::assert_no_internal_overlap(out);
  at::assert_no_overlap(out, self);
  auto plan = PrepareDeviceIndices(self, raw, out);
  at::native::resize_output(out, plan.output_shape);
  if (!plan.positions.defined()) return out.copy_(plan.input);
  auto selected = SelectDevicePositions(plan.flattened, plan.axis, plan.positions);
  return out.copy_(selected.reshape(plan.output_shape));
}

at::Tensor ReplaceDevicePositions(const at::Tensor& input, int64_t dim,
                                  const at::Tensor& positions, const at::Tensor& updates) {
  // Pick the last value for repeated positions using an integer max. The
  // remaining operations only gather or copy the original value bits.
  auto extent = input.size(dim);
  auto ordinals = at::arange(positions.numel(), positions.options());
  auto missing = at::full({extent}, -1, positions.options());
  auto mapping = at::scatter_reduce(missing, 0, positions, ordinals, "amax");
  auto selected = SelectDevicePositions(updates, dim, mapping.clamp_min(0));
  std::vector<int64_t> broadcast_shape(input.dim(), 1);
  broadcast_shape[dim] = extent;
  return at::where(mapping.ge(0).reshape(broadcast_shape), selected, input);
}

at::Tensor& DeviceIndexCopyOut(const at::Tensor& self, int64_t dim,
                               const at::Tensor& index, const at::Tensor& source,
                               at::Tensor& out) {
  TORCH_CHECK(out.device() == self.device() && source.device() == self.device() &&
              index.device() == self.device(), "index_copy(): tensors must share a device");
  TORCH_CHECK(out.scalar_type() == self.scalar_type() &&
              source.scalar_type() == self.scalar_type(),
              "index_copy(): input, source and output must have the same dtype");
  TORCH_CHECK_INDEX(index.dim() <= 1 && index.scalar_type() == at::kLong,
                    "index_copy(): expected a scalar or vector of int64 indices");
  dim = at::maybe_wrap_dim(dim, self.dim());
  auto input = self.dim() == 0 ? self.unsqueeze(0) : self;
  auto updates = source.dim() == 0 ? source.unsqueeze(0) : source;
  auto expected = input.sizes().vec();
  expected[dim] = index.numel();
  TORCH_CHECK_INDEX(updates.sizes().equals(expected),
                    "index_copy(): source must match the indexed slice shape");
  at::native::resize_output(out, self.sizes());
  at::assert_no_internal_overlap(out);
  at::assert_no_overlap(out, index);
  at::assert_no_overlap(out, source);
  at::assert_no_partial_overlap(out, self);
  auto positions = NormalizeDeviceIndex(index.reshape({-1}), input.size(dim), false);
  if (updates.numel() == 0) return out.copy_(self);
  auto result = ReplaceDevicePositions(input, dim, positions, updates);
  return out.copy_(result.reshape(self.sizes()));
}

#if defined(FLAGOS_ACCEL_CUDA)
at::Tensor& DeviceAdvancedIndexPut(
    at::Tensor& self, const c10::List<std::optional<at::Tensor>>& raw,
    const at::Tensor& values, bool accumulate) {
  TORCH_CHECK(values.scalar_type() == self.scalar_type(),
              "index_put(): input and assigned values must have the same dtype");
  TORCH_CHECK(values.device() == self.device() ||
              (values.is_cpu() && values.dim() == 0),
              "index_put(): values must be on the input device or a CPU scalar");
  at::assert_no_internal_overlap(self);
  at::assert_no_overlap(self, values);
  auto plan = PrepareDeviceIndices(self, raw, self);
  auto expanded = values.to(self.device()).expand(plan.output_shape);
  if (!plan.positions.defined()) {
    return accumulate ? self.add_(expanded) : self.copy_(expanded);
  }
  auto update_shape = plan.flattened.sizes().vec();
  update_shape[plan.axis] = plan.positions.numel();
  auto updates = expanded.reshape(update_shape);
  if (!updates.numel()) return self;

  at::Tensor result;
  if (accumulate) {
    std::vector<int64_t> index_shape(plan.flattened.dim(), 1);
    index_shape[plan.axis] = plan.positions.numel();
    auto scatter_indices = plan.positions.reshape(index_shape).expand(update_shape);
    result = at::native::flagos::CallPythonOp_Generic(
        "flag_gems.scatter_reduce",
        {plan.flattened, plan.axis, scatter_indices.contiguous(), updates, "sum"});
  } else {
    result = ReplaceDevicePositions(plan.flattened, plan.axis, plan.positions, updates);
  }
  plan.input.copy_(result.reshape(plan.input.sizes()));
  return self;
}

at::Tensor& DeviceUpsampleNearestExact2dOut(
    const at::Tensor& self, at::IntArrayRef size,
    std::optional<double> scale_h, std::optional<double> scale_w, at::Tensor& out) {
  const auto shape = at::native::upsample_2d_common_check(self.sizes(), size);
  TORCH_CHECK(self.size(1) > 0,
              "nearest-exact: input must have a nonempty channel dimension");
  TORCH_CHECK(out.device() == self.device() && out.scalar_type() == self.scalar_type(),
              "nearest-exact: output must match input device and dtype");
  at::assert_no_internal_overlap(out);
  at::assert_no_overlap(out, self);
  auto result = self;
  const auto resize_axis = [&](int64_t axis, std::optional<double> scale) {
    if (shape[axis] == self.size(axis)) return;
    const auto ratio = at::native::compute_scales_value<float>(
        scale, self.size(axis), shape[axis]);
    auto positions = at::arange(shape[axis], self.options().dtype(at::kFloat));
    positions = positions.add(0.5f).mul(ratio).floor().to(at::kLong);
    positions.clamp_max_(self.size(axis) - 1);
    result = SelectDevicePositions(result, axis, positions);
  };
  resize_axis(2, scale_h);
  resize_axis(3, scale_w);
  at::native::resize_output(out, shape);
  return out.copy_(result);
}

std::optional<float> NvidiaScalarReciprocal(const at::Tensor& self,
                                             const at::Scalar& divisor,
                                             const char* op) {
  if (self.scalar_type() != at::kFloat || self.layout() != at::kStrided ||
      divisor.isComplex() || at::native::flagos::GetBackendForOp(op) !=
          at::native::flagos::Backend::kFlagGems) {
    return std::nullopt;
  }
  const auto value = divisor.toDouble();
  if (value == 0.0 || !std::isfinite(value)) return std::nullopt;
  // Match NVIDIA true division by a host scalar. CUDA computes its reciprocal
  // in double precision and rounds it to the FP32 multiplication type.
  const auto reciprocal = static_cast<float>(1.0 / value);
  return std::isnormal(reciprocal) ? std::optional(reciprocal) : std::nullopt;
}

std::optional<float> NvidiaScalarReciprocal(const at::Tensor& self,
                                             const at::Tensor& divisor,
                                             const char* op) {
  if (self.scalar_type() != at::kFloat || !divisor.device().is_cpu() ||
      divisor.dim() != 0 || divisor.is_complex() ||
      at::result_type(self, divisor) != at::kFloat) {
    return std::nullopt;
  }
  return NvidiaScalarReciprocal(self, divisor.item(), op);
}

at::Tensor FlagosNvidiaDivScalar(const at::Tensor& self, const at::Scalar& divisor) {
  if (const auto reciprocal = NvidiaScalarReciprocal(self, divisor, "div.Scalar")) {
    return at::mul(self, at::Scalar(*reciprocal));
  }
  return at::native::flagos::div_scalar_dispatcher(self, divisor);
}

at::Tensor FlagosNvidiaDivTensor(const at::Tensor& self, const at::Tensor& divisor) {
  if (const auto reciprocal = NvidiaScalarReciprocal(self, divisor, "div.Tensor")) {
    return at::mul(self, at::Scalar(*reciprocal));
  }
  return at::native::flagos::div_tensor_dispatcher(self, divisor);
}

at::Tensor& FlagosNvidiaDivInplaceScalar(at::Tensor& self, const at::Scalar& divisor) {
  if (const auto reciprocal = NvidiaScalarReciprocal(self, divisor, "div_.Scalar")) {
    return self.copy_(at::mul(self, at::Scalar(*reciprocal)));
  }
  return at::native::flagos::div_inplace_scalar_dispatcher(self, divisor);
}

at::Tensor& FlagosNvidiaDivInplaceTensor(at::Tensor& self, const at::Tensor& divisor) {
  if (const auto reciprocal = NvidiaScalarReciprocal(self, divisor, "div_.Tensor")) {
    return self.copy_(at::mul(self, at::Scalar(*reciprocal)));
  }
  return at::native::flagos::div_inplace_tensor_dispatcher(self, divisor);
}
#endif
#endif

// _fused_sdp_choice: tells PyTorch's scaled_dot_product_attention which fused
// backend to use for PrivateUse1 tensors. Returning efficient_attention (2)
// routes to _scaled_dot_product_efficient_attention, which has an Ascend
// aclnnFlashAttentionScore kernel. Without this, SDPA falls back to the math
// decomposition path (_safe_softmax etc.), which is slower and needs many more
// ops registered.
int64_t WrapperFusedSdpChoice(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const std::optional<at::Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa) {
  return static_cast<int64_t>(at::SDPBackend::efficient_attention);
}

// Convolution on a device whose vendor SDK exposes no conv operator.
//
// aten::convolution dispatches PrivateUse1 to convolution_overrideable, and the
// only other kernel registered for that op is a CompositeExplicitAutograd stub
// that raises NotImplementedError. So the boxed cpu_fallback cannot help here:
// it moves the arguments to CPU and redispatches the *same* op, which lands back
// on the stub. These wrappers cross to CPU and then call at::convolution -- a
// different op, and the one that actually has a CPU kernel -- and move the
// result back.
//
// Shared by every platform in that position: BPU (no per-op kernels at all),
// Kunlunxin (the xdnn op library covers only the runtime-conformance set) and
// TsingMicro (FlagGems-primary -- its registration is the conf-derived FlagGems
// list, which names no conv). The three had byte-identical copies of this; one
// definition is the same code with one less place to drift. A vendor that later
// gains a native conv should register that instead, not fork this.
//
// Iluvatar joins for the backward only. Its `convolution_overrideable` is
// FlagGems-claimed, its forward reaches ixdnn, and nothing claims
// `convolution_backward_overrideable` -- no native backward exists in
// codegen_iluvatar.py -- so the backward of every conv hit
// "NotImplementedError" (measured 2026-10-20 on the CI lane,
// test_conv1d_dispatch.py::TestConv1dBackward). The USE_ILUVATAR arm registers
// the backward wrapper below and deliberately not the forward one.
//
// The CUDA-ABI platforms reach this through FLAGOS_ACCEL_*, not a USE_* macro:
// their USE_* macro is empty (they re-tag a vendor CUDA build rather than own
// one), and since CUDA boxing became opt-in (#520) their default wheel is
// FlagGems-primary, which compiles the conf-derived FlagGems list. On dcu that
// list names no conv, so the forward needs this wrapper too. NVIDIA uses it
// for inputs outside the FlagGems forward contract.
// FLAGOS_CONV_NEEDS_CPU_CROSSING below is the single place that decides.
#if defined(USE_BPU) || defined(USE_KUNLUNXIN) || defined(USE_TSINGMICRO) || \
    defined(USE_ILUVATAR) || defined(FLAGOS_CONV_NEEDS_CPU_CROSSING)
at::Tensor FlagosWrapperConvolutionOverrideable(
    const at::Tensor& input,
    const at::Tensor& weight,
    const ::std::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation,
    bool transposed,
    c10::SymIntArrayRef output_padding,
    c10::SymInt groups) {
  TORCH_CHECK(at::native::flagos::CpuFallbackAllowed(),
              "native FlagGems hosts do not permit CPU fallback: aten::convolution_overrideable");
  auto out = at::convolution_symint(
      input.cpu(),
      weight.cpu(),
      bias.has_value() && bias->defined()
          ? ::std::optional<at::Tensor>(bias->cpu())
          : ::std::nullopt,
      stride,
      padding,
      dilation,
      transposed,
      output_padding,
      groups);
  return out.to(input.device());
}

#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_FLAGGEMS_PYTHON)
at::Tensor FlagosNvidiaConvolutionOverrideable(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation,
    bool transposed,
    c10::SymIntArrayRef output_padding,
    c10::SymInt groups) {
  const auto dtype = input.scalar_type();
  const bool supported_dtype =
      dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16;
  const bool compatible_bias = !bias || !bias->defined() ||
      (bias->device() == input.device() && bias->scalar_type() == dtype);
#if defined(FLAGOS_NATIVE_HOSTS)
  if (auto native_out = ::flagos::nvidia::TryConvolution(
          input, weight, bias, C10_AS_INTARRAYREF_SLOW(stride),
          C10_AS_INTARRAYREF_SLOW(padding), C10_AS_INTARRAYREF_SLOW(dilation),
          transposed, C10_AS_INTARRAYREF_SLOW(output_padding), groups.expect_int());
      native_out.defined()) {
    return native_out;
  }
#endif
  if (!transposed && supported_dtype && compatible_bias && input.dim() >= 3 &&
      input.dim() <= 5 && input.dim() == weight.dim() && input.numel() && weight.numel() &&
      input.layout() == at::kStrided && weight.layout() == at::kStrided &&
      input.device() == weight.device() && dtype == weight.scalar_type()) {
    return at::native::flagos::convolution_overrideable_dispatcher(
        input, weight, bias, C10_AS_INTARRAYREF_SLOW(stride),
        C10_AS_INTARRAYREF_SLOW(padding), C10_AS_INTARRAYREF_SLOW(dilation),
        transposed, C10_AS_INTARRAYREF_SLOW(output_padding), groups.expect_int());
  }
  return FlagosWrapperConvolutionOverrideable(
      input, weight, bias, stride, padding, dilation, transposed, output_padding, groups);
}
#endif

::std::tuple<at::Tensor, at::Tensor, at::Tensor>
FlagosWrapperConvolutionBackwardOverrideable(
    const at::Tensor& grad_output,
    const at::Tensor& input,
    const at::Tensor& weight,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation,
    bool transposed,
    c10::SymIntArrayRef output_padding,
    c10::SymInt groups,
    ::std::array<bool, 3> output_mask) {
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  {
    ::std::tuple<at::Tensor, at::Tensor, at::Tensor> native_res;
    if (::flagos::nvidia::TryConvolutionBackward(
            grad_output, input, weight, C10_AS_INTARRAYREF_SLOW(stride),
            C10_AS_INTARRAYREF_SLOW(padding), C10_AS_INTARRAYREF_SLOW(dilation),
            transposed, C10_AS_INTARRAYREF_SLOW(output_padding), groups.expect_int(),
            output_mask, native_res)) {
      return native_res;
    }
  }
#endif
  TORCH_CHECK(at::native::flagos::CpuFallbackAllowed(),
              "native FlagGems hosts do not permit CPU fallback: aten::convolution_backward_overrideable");
  // convolution_backward wants the forward bias *sizes*, not the bias, and only
  // to shape grad_bias -- which is a plain sum over the non-channel dims, so the
  // channel count is all it needs.
  ::std::optional<c10::SymIntArrayRef> bias_sizes = ::std::nullopt;
  c10::SymInt out_channels =
      transposed ? weight.sym_size(1) * groups : weight.sym_size(0);
  ::std::vector<c10::SymInt> bias_shape{out_channels};
  if (output_mask[2]) {
    bias_sizes = c10::SymIntArrayRef(bias_shape);
  }

  auto out = at::convolution_backward_symint(
      grad_output.cpu(),
      input.cpu(),
      weight.cpu(),
      bias_sizes,
      stride,
      padding,
      dilation,
      transposed,
      output_padding,
      groups,
      output_mask);

  auto to_dev = [&](const at::Tensor& t) {
    return t.defined() ? t.to(input.device()) : t;
  };
  return ::std::make_tuple(
      to_dev(::std::get<0>(out)),
      to_dev(::std::get<1>(out)),
      to_dev(::std::get<2>(out)));
}
#endif // USE_BPU || USE_KUNLUNXIN || USE_TSINGMICRO || USE_ILUVATAR

// ============================================================
// Generated wrappers for 71 CUDA operators
// ============================================================
#define FLAGOS_GEN_WRAPPERS
#include "generated/register.inc"
#undef FLAGOS_GEN_WRAPPERS

// matmul: intercept aten::matmul at PrivateUse1 for the Ascend backend so it
// routes to aclnnMatmul directly instead of decomposing via
// CompositeImplicitAutograd into mm + bmm + view. Non-Ascend backends (MetaX
// etc.) call at::native::matmul directly so PyTorch's composite decomposition
// runs and mm/bmm reach the appropriate backend kernels.
static at::Tensor WrapperMatmul(
    const at::Tensor& self, const at::Tensor& other) {
#if !defined(USE_ASCEND)
  // Symbolic inference must reach Python/FakeTensor dispatch before the C++
  // composite reads concrete sizes. Real tensors keep the existing path.
  if (!c10::GradMode::is_enabled() &&
      (self.unsafeGetTensorImpl()->has_symbolic_sizes_strides() ||
       other.unsafeGetTensorImpl()->has_symbolic_sizes_strides())) {
    c10::impl::ExcludeDispatchKeyGuard guard(c10::DispatchKey::AutogradPrivateUse1);
    return at::matmul(self, other);
  }
#endif
#if defined(USE_ASCEND)
  // aten::matmul is CompositeImplicitAutograd: normally it decomposes into
  // mm/bmm/view, and autograd records the backward through those sub-ops. Taking
  // the fused aclnnMatmul kernel stops that decomposition, so autograd binds the
  // op's real derivative, aten::matmul_backward -- which is registered for
  // PrivateUse1 below (WrapperMatmulBackward). The generated
  // AutogradPrivateUse1 kernel (csrc/aten/generated/variable_type.cc) builds the
  // MatmulBackward0 node and redispatches here, so the fused path is used for
  // training as well as inference.
  //
  // The runtime GetBackendForOp check still matters on an Ascend build: the conf
  // can route matmul elsewhere. But it must sit INSIDE the #if -- a runtime
  // branch does not remove the link-time reference, and MatmulKernelAscend is
  // only compiled when USE_ASCEND is on.
  if (at::native::flagos::GetBackendForOp("matmul") ==
      at::native::flagos::Backend::kAscend) {
    return at::native::flagos::MatmulKernelAscend(self, other);
  }
#endif
  // Fall through to the composite decomposition (mm/bmm/view) by calling the
  // CompositeImplicitAutograd implementation directly. This avoids re-entering
  // WrapperMatmul (no recursion) while letting the decomposed sub-ops dispatch
  // normally to their PrivateUse1 kernels, which have working autograd. Used by
  // non-Ascend backends, which have no fused matmul kernel.
  return at::native::matmul(self, other);
}

// matmul_backward: the derivative aten::matmul binds to once a backend owns the
// forward op (see WrapperMatmul). Only Ascend has a fused kernel; other backends
// never reach here, since without a concrete matmul kernel autograd keeps
// recording the mm/bmm decomposition instead.
#if defined(USE_ASCEND)
static std::tuple<at::Tensor, at::Tensor> WrapperMatmulBackward(
    const at::Tensor& grad, const at::Tensor& self, const at::Tensor& other,
    ::std::array<bool, 2> mask) {
  return at::native::flagos::MatmulBackwardKernelAscend(
      grad, self, other, mask);
}
#endif

#if defined(USE_ILUVATAR)
// _conj is the lazy-view half of aten::conj: an alias of self carrying the
// Conjugate bit, storage untouched. csrc/aten/strided_ops.cc implements it
// through the GENERATED FlagGems dispatcher, which only answers a `flaggems`
// route; iluvatar's conf routes `_conj` to `iluvatar` (FlagGems' `_conj` is an
// eager kernel), so that slot is unpopulated and the call raised "backend not
// registered". Answer it here, the way the conf says it runs.
//
// There is no cpu_fallback alternative: `_conj` is a view, and ATen's ViewOp
// fallback refuses every view ("View operators don't support falling back to
// run on the CPU, since the tensor's storage cannot be shared across devices").
// Measured on u180, before these registrations existed: `torch.conj` on a
// PrivateUse1 tensor raised, which took down every path that resolves a
// Conjugate bit (copy_, clone, contiguous, resolve_conj, arithmetic) -- the
// tests/integration/test_math_bits_contract.py group.
//
// `_conj_copy.out` is the materializing half of the same pair and keeps the
// `none` route with the other out= copies: `at::conj_physical` writes the same
// bytes with the bit cleared. It is registered here rather than left to the
// shared cpu_fallback so that the view and its materialization are answered by
// one platform, so a fallback contract change cannot split them. Both stay out
// of the FLAGOS_ILUVATAR_KERNEL-gated native .inc because a FlagGems-only
// build needs this answer too.
//
// Both are ordinary (non-CatchAll, non-Autograd) PrivateUse1 kernels. The
// registration makes the op a genuine PrivateUse1 op, so a CatchAll entry would
// simply never be reached: `torch.conj(z)` on PrivateUse1 resolves its autograd
// group first, and the boxed `cpu_fallback` object -- which every unclaimed op
// gets from the CatchAll arm near the bottom of this file -- would carry the
// inner `_conj` to CPU with a device mismatch.
at::Tensor FlagosWrapperPrivConj(const at::Tensor& self) {
  return at::native::_conj(self);
}

at::Tensor& FlagosWrapperPrivConjCopyOut(
    const at::Tensor& self, at::Tensor& out) {
  out.copy_(at::conj_physical(self));
  return out;
}

// add/div are the consumer ops the Conjugate contract measures in
// tests/integration/test_math_bits_contract.py. FlagGems' complex path
// decomposes both operands with view_as_real and then runs its own kernel,
// and on iluvatar that kernel returns zeros for complex128 in `add` and
// raises for complex64 in `div`, so the conf routes these overloads here
// instead (see the entries in NATIVE_TRITON_GAPS).
//
// The conf names these three in-place schemas, not add.Tensor, for a
// registration reason: an m.impl on the PrivateUse1 key belongs to the schema's
// own C++ signature, so a four-argument out= kernel under add.Tensor aborts at
// load with "Mismatch in kernel C++ signatures" (measured on u180). ATen's
// `add` lowers the out-of-place spelling to add_.Tensor, so `z + t`, `z + 1`
// and the conjugated `z + 0` reach these kernels through that lowering.
//
// They return Tensor& because ATen's add_.Tensor family (CPU, meta) does, and
// the registrar matches signatures exactly. add_ calls the operator
// (at::add_out), not a lower-level kernel: ATen registers the complex out=
// kernel through its structured meta/decomposition path, which only a call
// through at:: picks up. `at::native::add_out` does not exist in this build
// (measured: "not a member of at::native").
at::Tensor& FlagosWrapperPrivAddTensorInplace(
    at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  return at::add_out(self, self, other, alpha);
}

at::Tensor& FlagosWrapperPrivAddScalarInplace(
    at::Tensor& self, const at::Scalar& other, const at::Scalar& alpha) {
  return at::add_out(self, self, other, alpha);
}

at::Tensor& FlagosWrapperPrivDivInplace(
    at::Tensor& self, const at::Tensor& other) {
  // ATen's complex div kernel writes its destination before it reads its
  // sources, so the destination must not alias a source. `self` is a source,
  // and the spelling `x.div_(y)` hands it the operand itself: measured on
  // u180, the quotient of complex128 by a complex128 divisor came back as the
  // unchanged operand, and complex64 came back as zeros. Divide on the host
  // and copy the result back.
  //
  // The host round trip is the cpu_fallback shape, but the fallback writes to
  // a host copy and never to `self` -- which is the defect this route exists
  // to fix. `at::reciprocal` would sidestep the kernel, but FlagGems has no
  // complex route for it, and computing the reciprocal in Triton for a
  // 2-element divide is the worse trade.
  at::Tensor source = self;
  if (self.is_conj()) {
    source = self.resolve_conj();
  }
  const auto cpu_self = source.to(c10::kCPU);
  const auto cpu_other = other.to(c10::kCPU);
  const auto cpu_out = at::div(cpu_self, cpu_other);
  self.copy_(cpu_out);
  return self;
}

// The landing the runtime dtype escape sends `add.Tensor`/`add.Scalar`'s
// complex operands to (FlagGemsRejectsDtype, USE_ILUVATAR): FlagGems' complex
// `add` returns zeros for complex128. These are out-of-place kernels, not the
// in-place pair above -- add.Tensor's schema returns a new tensor, and an out=
// m.impl under it aborts at load with "Mismatch in kernel C++ signatures"
// (measured on u180) -- so they compute on the host and copy the result back.
// That is the answer cpu_fallback would have produced, reached without the
// boxed fallback's problem of writing into a CPU copy.
//
// They are registered in the kIluvatar dispatcher slot rather than as an
// m.impl: the op's m.impl on PrivateUse1 belongs to the FlagGems wrapper (the
// conf routes it there), and a second one for the same op and key is a
// duplicate registration.
at::Tensor FlagosPrivAddTensor(
    const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  const auto cpu_out = at::add(self.to(c10::kCPU), other.to(c10::kCPU), alpha);
  return cpu_out.to(self.device());
}

at::Tensor FlagosPrivAddScalar(
    const at::Tensor& self, const at::Scalar& other, const at::Scalar& alpha) {
  const auto cpu_out = at::add(self.to(c10::kCPU), other, alpha);
  return cpu_out.to(self.device());
}
#endif

bool HasCompatibleShallowCopyType(
    const at::Tensor& self, const at::Tensor& from) {
  const auto self_keys = self.key_set();
  const auto from_keys = from.key_set();
  const auto is_dense = [](c10::DispatchKeySet keys) {
    return keys.has(c10::DispatchKey::CPU) ||
        keys.has(c10::DispatchKey::PrivateUse1);
  };
  return self_keys == from_keys || (is_dense(self_keys) && is_dense(from_keys));
}

} // namespace

TORCH_LIBRARY_IMPL(aten, CatchAll, m) {
  m.impl(
      "_has_compatible_shallow_copy_type",
      TORCH_FN(HasCompatibleShallowCopyType));
}

// Register basic operators for PrivateUse1 dispatch key
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)

at::Tensor& DeviceMulInplaceScalar(at::Tensor& self, const at::Scalar& other) {
  if (::flagos::nvidia::TryMulScalarInplace(self, other)) return self;
  return at::native::flagos::mul_inplace_scalar_dispatcher(self, other);
}

at::Tensor& DeviceAddInplaceScalar(at::Tensor& self, const at::Scalar& other, const at::Scalar& alpha) {
  if (::flagos::nvidia::TryAddScalarInplace(self, other, alpha)) return self;
  return at::native::flagos::add_inplace_scalar_dispatcher(self, other, alpha);
}

at::Tensor DeviceSubScalar(const at::Tensor& self, const at::Scalar& other, const at::Scalar& alpha) {
  if (auto r = ::flagos::nvidia::TrySubScalar(self, other, alpha); r.defined()) return r;
  auto wrapped = c10::scalar_to_tensor(other);
  wrapped.unsafeGetTensorImpl()->set_wrapped_number(true);
  return at::native::flagos::sub_tensor_dispatcher(self, wrapped, alpha);
}

at::Tensor& DeviceSubInplaceScalar(at::Tensor& self, const at::Scalar& other, const at::Scalar& alpha) {
  if (::flagos::nvidia::TrySubScalarInplace(self, other, alpha)) return self;
  return at::native::flagos::sub_inplace_scalar_dispatcher(self, other, alpha);
}

at::Tensor DeviceDivScalar(const at::Tensor& self, const at::Scalar& other) {
  if (auto r = ::flagos::nvidia::TryDivScalar(self, other); r.defined()) return r;
  return at::native::flagos::div_scalar_dispatcher(self, other);
}

at::Tensor& DeviceDivInplaceScalar(at::Tensor& self, const at::Scalar& other) {
  if (::flagos::nvidia::TryDivScalarInplace(self, other)) return self;
  return at::native::flagos::div_inplace_scalar_dispatcher(self, other);
}

at::Tensor DeviceDivTensor(const at::Tensor& self, const at::Tensor& other) {
  if (auto r = ::flagos::nvidia::TryDivTensor(self, other); r.defined()) return r;
  return at::native::flagos::div_tensor_dispatcher(self, other);
}

at::Tensor DeviceNeg(const at::Tensor& self) {
  if (auto r = ::flagos::nvidia::TryNeg(self); r.defined()) return r;
  return at::native::flagos::neg_dispatcher(self);
}

at::Tensor DeviceRelu(const at::Tensor& self) {
  if (auto r = ::flagos::nvidia::TryRelu(self); r.defined()) return r;
  return at::native::flagos::relu_dispatcher(self);
}

at::Tensor DeviceSqrt(const at::Tensor& self) {
  if (auto r = ::flagos::nvidia::TrySqrt(self); r.defined()) return r;
  return at::native::flagos::sqrt_dispatcher(self);
}

at::Tensor DeviceIsFinite(const at::Tensor& self) {
  if (auto r = ::flagos::nvidia::TryIsFinite(self); r.defined()) return r;
  return at::native::isfinite(self);
}

at::Tensor& DeviceMaskedFillInplaceScalar(at::Tensor& self, const at::Tensor& mask, const at::Scalar& value) {
  if (::flagos::nvidia::TryMaskedFillInplace(self, mask, value)) return self;
  return at::native::flagos::masked_fill_inplace_scalar_dispatcher(self, mask, value);
}

at::Tensor& DeviceLerpInplaceScalar(at::Tensor& self, const at::Tensor& end, const at::Scalar& weight) {
  if (::flagos::nvidia::TryLerpInplaceScalar(self, end, weight)) return self;
  return at::native::flagos::lerp_inplace_scalar_dispatcher(self, end, weight);
}

at::Tensor& DeviceAddcmulInplace(at::Tensor& self, const at::Tensor& t1, const at::Tensor& t2, const at::Scalar& value) {
  if (::flagos::nvidia::TryAddcmulInplace(self, t1, t2, value)) return self;
  return at::native::flagos::addcmul_inplace_dispatcher(self, t1, t2, value);
}

at::Tensor& DeviceAddcdivInplace(at::Tensor& self, const at::Tensor& t1, const at::Tensor& t2, const at::Scalar& value) {
  if (::flagos::nvidia::TryAddcdivInplace(self, t1, t2, value)) return self;
  return at::native::flagos::addcdiv_inplace_dispatcher(self, t1, t2, value);
}

::std::tuple<at::Tensor, at::Tensor, at::Tensor> DeviceNativeLayerNorm(
    const at::Tensor& input,
    at::IntArrayRef normalized_shape,
    const ::std::optional<at::Tensor>& weight,
    const ::std::optional<at::Tensor>& bias,
    double eps) {
  ::std::tuple<at::Tensor, at::Tensor, at::Tensor> res;
  if (::flagos::nvidia::TryLayerNormForward(input, normalized_shape, weight, bias, eps, res)) {
    return res;
  }
  return at::native::flagos::native_layer_norm_dispatcher(input, normalized_shape, weight, bias, eps);
}

::std::tuple<at::Tensor, at::Tensor, at::Tensor> DeviceNativeLayerNormBackward(
    const at::Tensor& grad_out,
    const at::Tensor& input,
    at::IntArrayRef normalized_shape,
    const at::Tensor& mean,
    const at::Tensor& rstd,
    const ::std::optional<at::Tensor>& weight,
    const ::std::optional<at::Tensor>& bias,
    ::std::array<bool, 3> output_mask) {
  ::std::tuple<at::Tensor, at::Tensor, at::Tensor> res;
  if (::flagos::nvidia::TryLayerNormBackward(
          grad_out, input, normalized_shape, mean, rstd, weight, bias, output_mask, res)) {
    return res;
  }
  return at::native::flagos::native_layer_norm_backward_dispatcher(
      grad_out, input, normalized_shape, mean, rstd, weight, bias, output_mask);
}

at::Tensor DeviceMulScalar(const at::Tensor& self, const at::Scalar& other) {
  if (auto r = ::flagos::nvidia::TryMulScalar(self, other); r.defined()) return r;
  auto wrapped = c10::scalar_to_tensor(other);
  wrapped.unsafeGetTensorImpl()->set_wrapped_number(true);
  return at::native::flagos::mul_tensor_dispatcher(self, wrapped);
}

at::Tensor DeviceAddScalar(const at::Tensor& self, const at::Scalar& other, const at::Scalar& alpha) {
  if (auto r = ::flagos::nvidia::TryAddScalar(self, other, alpha); r.defined()) return r;
  auto wrapped = c10::scalar_to_tensor(other);
  wrapped.unsafeGetTensorImpl()->set_wrapped_number(true);
  return at::native::flagos::add_tensor_dispatcher(self, wrapped, alpha);
}

at::Tensor& DeviceAddInplaceTensor(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  if (::flagos::nvidia::TryAddInplace(self, other, alpha)) return self;
  return ::flagos::nvidia::AddInplaceTensorNvidia(self, other, alpha);
}

at::Tensor DeviceZeros(
    at::IntArrayRef size,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory) {
  auto dt = dtype.value_or(c10::typeMetaToScalarType(at::get_default_dtype()));
  auto dev = device.value_or(c10::Device(c10::DeviceType::PrivateUse1, c10::flagos::CurrentDevice()));
  auto options = c10::TensorOptions().dtype(dt).layout(layout.value_or(at::kStrided)).device(dev).pinned_memory(pin_memory);
  auto out = at::empty(size, options);
  if (out.device().is_privateuseone() && ::flagos::nvidia::TryZeroInplace(out)) return out;
  return out.zero_();
}

at::Tensor DeviceZerosLike(
    const at::Tensor& self,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory,
    ::std::optional<at::MemoryFormat> memory_format) {
  auto options = self.options().merge_in(
      c10::TensorOptions().dtype(dtype).layout(layout).device(device).pinned_memory(pin_memory));
  auto out = at::empty_like(self, options, memory_format);
  if (out.device().is_privateuseone() && ::flagos::nvidia::TryZeroInplace(out)) return out;
  return out.zero_();
}


at::Tensor DevicePowTensorScalar(const at::Tensor& self, const at::Scalar& exponent) {
  if (auto r = ::flagos::nvidia::TryPowScalar(self, exponent); r.defined()) return r;
  return at::native::flagos::pow_tensor_scalar_dispatcher(self, exponent);
}
at::Tensor DeviceRsqrt(const at::Tensor& self) {
  if (auto r = ::flagos::nvidia::TryRsqrt(self); r.defined()) return r;
  return at::native::flagos::rsqrt_dispatcher(self);
}
at::Tensor DeviceExp(const at::Tensor& self) {
  if (auto r = ::flagos::nvidia::TryExp(self); r.defined()) return r;
  return at::native::flagos::exp_dispatcher(self);
}
at::Tensor DeviceSigmoid(const at::Tensor& self) {
  if (auto r = ::flagos::nvidia::TrySigmoid(self); r.defined()) return r;
  return at::native::flagos::sigmoid_dispatcher(self);
}

at::Tensor DeviceSilu(const at::Tensor& self) {
  if (auto r = ::flagos::nvidia::TrySilu(self); r.defined()) return r;
  return at::native::flagos::silu_dispatcher(self);
}

at::Tensor DeviceBitwiseAndTensor(const at::Tensor& self, const at::Tensor& other) {
  if (auto r = ::flagos::nvidia::TryBitwiseAnd(self, other); r.defined()) return r;
  return at::native::flagos::bitwise_and_tensor_dispatcher(self, other);
}

at::Tensor DeviceBitwiseOrTensor(const at::Tensor& self, const at::Tensor& other) {
  if (auto r = ::flagos::nvidia::TryBitwiseOr(self, other); r.defined()) return r;
  return at::native::flagos::bitwise_or_tensor_dispatcher(self, other);
}

::std::tuple<at::Tensor, at::Tensor> DeviceSort(const at::Tensor& self, int64_t dim, bool descending) {
  auto r = ::flagos::nvidia::TrySort(self, dim, descending, std::nullopt);
  if (std::get<0>(r).defined()) return r;
  return at::native::flagos::sort_dispatcher(self, dim, descending);
}

::std::tuple<at::Tensor, at::Tensor> DeviceSortStable(
    const at::Tensor& self, ::std::optional<bool> stable, int64_t dim, bool descending) {
  auto r = ::flagos::nvidia::TrySort(self, dim, descending, stable);
  if (std::get<0>(r).defined()) return r;
  return at::native::flagos::sort_stable_dispatcher(self, stable, dim, descending);
}

at::Tensor DeviceEqTensor(const at::Tensor& a, const at::Tensor& b) {
  if (auto r = ::flagos::nvidia::TryCompareTensor(a, b, ::flagos::nvidia::CmpOp::Eq); r.defined()) return r;
  return at::native::flagos::eq_tensor_dispatcher(a, b);
}
at::Tensor DeviceNeTensor(const at::Tensor& a, const at::Tensor& b) {
  if (auto r = ::flagos::nvidia::TryCompareTensor(a, b, ::flagos::nvidia::CmpOp::Ne); r.defined()) return r;
  return at::native::flagos::ne_tensor_dispatcher(a, b);
}
at::Tensor DeviceLtTensor(const at::Tensor& a, const at::Tensor& b) {
  if (auto r = ::flagos::nvidia::TryCompareTensor(a, b, ::flagos::nvidia::CmpOp::Lt); r.defined()) return r;
  return at::native::flagos::lt_tensor_dispatcher(a, b);
}
at::Tensor DeviceLeTensor(const at::Tensor& a, const at::Tensor& b) {
  if (auto r = ::flagos::nvidia::TryCompareTensor(a, b, ::flagos::nvidia::CmpOp::Le); r.defined()) return r;
  return at::native::flagos::le_tensor_dispatcher(a, b);
}
at::Tensor DeviceGtTensor(const at::Tensor& a, const at::Tensor& b) {
  if (auto r = ::flagos::nvidia::TryCompareTensor(a, b, ::flagos::nvidia::CmpOp::Gt); r.defined()) return r;
  return at::native::flagos::gt_tensor_dispatcher(a, b);
}
at::Tensor DeviceGeTensor(const at::Tensor& a, const at::Tensor& b) {
  if (auto r = ::flagos::nvidia::TryCompareTensor(a, b, ::flagos::nvidia::CmpOp::Ge); r.defined()) return r;
  return at::native::flagos::ge_tensor_dispatcher(a, b);
}

at::Tensor DeviceEqScalar(const at::Tensor& a, const at::Scalar& b) {
  if (auto r = ::flagos::nvidia::TryCompareScalar(a, b, ::flagos::nvidia::CmpOp::Eq); r.defined()) return r;
  return at::native::flagos::eq_scalar_dispatcher(a, b);
}
at::Tensor DeviceNeScalar(const at::Tensor& a, const at::Scalar& b) {
  if (auto r = ::flagos::nvidia::TryCompareScalar(a, b, ::flagos::nvidia::CmpOp::Ne); r.defined()) return r;
  return at::native::flagos::ne_scalar_dispatcher(a, b);
}
at::Tensor DeviceLtScalar(const at::Tensor& a, const at::Scalar& b) {
  if (auto r = ::flagos::nvidia::TryCompareScalar(a, b, ::flagos::nvidia::CmpOp::Lt); r.defined()) return r;
  return at::native::flagos::lt_scalar_dispatcher(a, b);
}
at::Tensor DeviceLeScalar(const at::Tensor& a, const at::Scalar& b) {
  if (auto r = ::flagos::nvidia::TryCompareScalar(a, b, ::flagos::nvidia::CmpOp::Le); r.defined()) return r;
  return at::native::flagos::le_scalar_dispatcher(a, b);
}
at::Tensor DeviceGtScalar(const at::Tensor& a, const at::Scalar& b) {
  if (auto r = ::flagos::nvidia::TryCompareScalar(a, b, ::flagos::nvidia::CmpOp::Gt); r.defined()) return r;
  return at::native::flagos::gt_scalar_dispatcher(a, b);
}
at::Tensor DeviceGeScalar(const at::Tensor& a, const at::Scalar& b) {
  if (auto r = ::flagos::nvidia::TryCompareScalar(a, b, ::flagos::nvidia::CmpOp::Ge); r.defined()) return r;
  return at::native::flagos::ge_scalar_dispatcher(a, b);
}

at::Tensor DeviceRsubScalar(const at::Tensor& self, const at::Scalar& other, const at::Scalar& alpha) {
  if (auto r = ::flagos::nvidia::TryRsubScalar(self, other, alpha); r.defined()) return r;
  return at::native::flagos::rsub_scalar_dispatcher(self, other, alpha);
}

at::Tensor DeviceNewZeros(
    const at::Tensor& self,
    at::IntArrayRef size,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory) {
  auto options = self.options();
  if (dtype.has_value()) options = options.dtype(*dtype);
  if (layout.has_value()) options = options.layout(*layout);
  if (device.has_value()) options = options.device(*device);
  if (pin_memory.has_value()) options = options.pinned_memory(*pin_memory);
  if (options.device().is_privateuseone() && options.layout() == at::kStrided) {
    auto out = at::empty(size, options);
    if (::flagos::nvidia::TryZeroInplace(out)) return out;
  }
  return at::empty(size, options).zero_();
}

at::Tensor DeviceSliceBackward(
    const at::Tensor& grad_output,
    at::IntArrayRef input_sizes,
    int64_t dim,
    int64_t start,
    int64_t end,
    int64_t step) {
  auto out = at::empty(input_sizes, grad_output.options());
  if (!::flagos::nvidia::TryZeroInplace(out)) {
    out.zero_();
  }
  auto dst = out.slice(dim, start, end, step);
  if (dst.numel() > 0) {
    if (!::flagos::nvidia::TryDeviceCopy(grad_output, dst)) {
      dst.copy_(grad_output);
    }
  }
  return out;
}

at::Tensor DeviceAllDefault(const at::Tensor& self) {
  if (auto r = ::flagos::nvidia::TryAll(self); r.defined()) return r;
  return at::native::flagos::all_dispatcher(self);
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

at::Tensor DeviceMeanDefault(const at::Tensor& self, ::std::optional<at::ScalarType> dtype) {
  if (auto r = ::flagos::nvidia::TryMeanDim(self, std::nullopt, false, dtype); r.defined()) return r;
  return at::native::flagos::mean_dispatcher(self, dtype);
}

at::Tensor DeviceMeanDim(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim,
    bool keepdim,
    ::std::optional<at::ScalarType> dtype) {
  if (auto r = ::flagos::nvidia::TryMeanDim(self, dim, keepdim, dtype); r.defined()) return r;
  return at::native::flagos::mean_dim_dispatcher(self, dim, keepdim, dtype);
}

at::Tensor DeviceSumDefault(const at::Tensor& self, ::std::optional<at::ScalarType> dtype) {
  if (auto r = ::flagos::nvidia::TrySumDim(self, std::nullopt, false, dtype); r.defined()) return r;
  return at::native::flagos::sum_dispatcher(self, dtype);
}

at::Tensor DeviceSumDimIntList(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim,
    bool keepdim,
    ::std::optional<at::ScalarType> dtype) {
  if (auto r = ::flagos::nvidia::TrySumDim(self, dim, keepdim, dtype); r.defined()) return r;
  return at::native::flagos::sum_dim_intlist_dispatcher(self, dim, keepdim, dtype);
}

at::Tensor DeviceMulTensor(const at::Tensor& self, const at::Tensor& other) {
  if (other.dim() == 0 && other.is_cpu() && self.device().is_privateuseone()) {
    if (auto r = ::flagos::nvidia::TryMulScalar(self, ReadCpuScalarFast(other)); r.defined()) return r;
  }
  if (self.dim() == 0 && self.is_cpu() && other.device().is_privateuseone()) {
    if (auto r = ::flagos::nvidia::TryMulScalar(other, ReadCpuScalarFast(self)); r.defined()) return r;
  }
  if (auto r = ::flagos::nvidia::TryFastMul(self, other); r.defined()) return r;
  if (auto r = ::flagos::nvidia::TryMultiply(self, other); r.defined()) return r;
  return ::flagos::nvidia::MulTensorGeneralNvidia(self, other);
}

at::Tensor DeviceMm(const at::Tensor& self, const at::Tensor& mat2) {
  if (auto r = ::flagos::nvidia::TryMatrixProduct(self, mat2); r.defined()) return r;
  return at::native::flagos::mm_dispatcher(self, mat2);
}

at::Tensor& DeviceMmOut(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
  if (auto r = ::flagos::nvidia::TryMatrixProduct(self, mat2, &out); r.defined()) return out;
  return at::native::flagos::mm_out_dispatcher(self, mat2, out);
}

at::Tensor DeviceAddmm(
    const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
    const at::Scalar& beta, const at::Scalar& alpha) {
  if (!beta.isComplex() && !alpha.isComplex()) {
    if (auto r = ::flagos::nvidia::TryMatrixProduct(
            mat1, mat2, nullptr, &self, beta.toFloat(), alpha.toFloat()); r.defined()) {
      return r;
    }
  }
  return at::native::flagos::addmm_dispatcher(self, mat1, mat2, beta, alpha);
}

at::Tensor& DeviceAddmmOut(
    const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
    const at::Scalar& beta, const at::Scalar& alpha, at::Tensor& out) {
  if (!beta.isComplex() && !alpha.isComplex()) {
    if (auto r = ::flagos::nvidia::TryMatrixProduct(
            mat1, mat2, &out, &self, beta.toFloat(), alpha.toFloat()); r.defined()) {
      return out;
    }
  }
  return at::native::flagos::addmm_out_dispatcher(self, mat1, mat2, beta, alpha, out);
}

at::Tensor DeviceBmm(const at::Tensor& self, const at::Tensor& mat2) {
  if (auto r = ::flagos::nvidia::TryMatrixProduct(self, mat2); r.defined()) return r;
  return at::native::flagos::bmm_dispatcher(self, mat2);
}

at::Tensor& DeviceBmmOut(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
  if (auto r = ::flagos::nvidia::TryMatrixProduct(self, mat2, &out); r.defined()) return out;
  return at::native::flagos::bmm_out_dispatcher(self, mat2, out);
}

at::Tensor DeviceAddTensor(const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  if (other.dim() == 0 && other.is_cpu() && self.device().is_privateuseone()) {
    if (auto r = ::flagos::nvidia::TryAddScalar(self, ReadCpuScalarFast(other), alpha); r.defined()) return r;
  }
  if (self.dim() == 0 && self.is_cpu() && other.device().is_privateuseone()) {
    at::Tensor rhs = (!alpha.isComplex() && alpha.toDouble() == 1.0) ? other : ::flagos::nvidia::TryMulScalar(other, alpha);
    if (rhs.defined()) {
      if (auto r = ::flagos::nvidia::TryAddScalar(rhs, ReadCpuScalarFast(self), c10::Scalar(1)); r.defined()) return r;
    }
  }
  if (auto r = ::flagos::nvidia::TryAdd(self, other, alpha); r.defined()) return r;
  return at::native::flagos::add_tensor_dispatcher(self, other, alpha);
}

at::Tensor DeviceSubTensor(const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  if (other.dim() == 0 && other.is_cpu() && self.device().is_privateuseone()) {
    if (auto r = ::flagos::nvidia::TrySubScalar(self, ReadCpuScalarFast(other), alpha); r.defined()) return r;
  }
  if (self.dim() == 0 && self.is_cpu() && other.device().is_privateuseone()) {
    if (auto r = ::flagos::nvidia::TryRsubScalar(other, ReadCpuScalarFast(self), alpha); r.defined()) return r;
  }
  if (auto r = ::flagos::nvidia::TrySub(self, other, alpha); r.defined()) return r;
  return at::native::flagos::sub_tensor_dispatcher(self, other, alpha);
}

at::Tensor DeviceWhereSelf(const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other) {
  if (auto r = ::flagos::nvidia::TryWhere(condition, self, other); r.defined()) return r;
  return at::native::flagos::where_self_dispatcher(condition, self, other);
}

at::Tensor DeviceSiluBackward(const at::Tensor& grad_output, const at::Tensor& self) {
  if (auto r = ::flagos::nvidia::TrySiluBackward(grad_output, self); r.defined()) return r;
  return at::native::flagos::silu_backward_dispatcher(grad_output, self);
}

at::Tensor DeviceCat(const at::ITensorListRef& tensors, int64_t dim) {
  if (auto r = ::flagos::nvidia::TryCat(tensors, dim); r.defined()) return r;
  return at::native::flagos::cat_dispatcher(tensors, dim);
}

at::Tensor& DeviceZeroInplace(at::Tensor& self) {
  if (::flagos::nvidia::TryZeroInplace(self)) return self;
  return at::native::flagos::zero_inplace_dispatcher(self);
}

at::Tensor DeviceChunkCat(at::TensorList tensors, int64_t dim, int64_t num_chunks) {
  auto out = ::flagos::nvidia::TryChunkCat(tensors, dim, num_chunks);
  TORCH_CHECK(out.defined(), "NVIDIA DeviceChunkCat failed");
  return out;
}

at::Tensor& DeviceChunkCatOut(
    at::TensorList tensors, int64_t dim, int64_t num_chunks, at::Tensor& out) {
  TORCH_CHECK(::flagos::nvidia::TryChunkCatOut(tensors, dim, num_chunks, out),
              "NVIDIA DeviceChunkCatOut failed");
  return out;
}

void DeviceForeachCopyInplace(at::TensorList self, at::TensorList src, bool non_blocking) {
  ::flagos::nvidia::TryForeachCopyInplace(self, src, non_blocking);
}

::std::tuple<at::Tensor, at::Tensor> DeviceNllLossForward(
    const at::Tensor& self,
    const at::Tensor& target,
    const ::std::optional<at::Tensor>& weight,
    int64_t reduction,
    int64_t ignore_index) {
  ::std::tuple<at::Tensor, at::Tensor> res;
  if (::flagos::nvidia::TryNllLossForward(self, target, weight, reduction, ignore_index, res)) {
    return res;
  }
  return at::native::flagos::nll_loss_forward_dispatcher(self, target, weight, reduction, ignore_index);
}

at::Tensor DeviceNllLossBackward(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    const at::Tensor& target,
    const ::std::optional<at::Tensor>& weight,
    int64_t reduction,
    int64_t ignore_index,
    const at::Tensor& total_weight) {
  if (auto gx = ::flagos::nvidia::TryNllLossBackward(
          grad_output, self, target, weight, reduction, ignore_index, total_weight);
      gx.defined()) {
    return gx;
  }
  return at::native::flagos::nll_loss_backward_dispatcher(
      grad_output, self, target, weight, reduction, ignore_index, total_weight);
}
#endif


#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)

#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
static at::Tensor& DeviceBitwiseAndInplaceTensorNvidia(at::Tensor& self, const at::Tensor& other) {
  return self.copy_(at::bitwise_and(self, other));
}
static at::Tensor& DeviceBitwiseOrInplaceTensorNvidia(at::Tensor& self, const at::Tensor& other) {
  return self.copy_(at::bitwise_or(self, other));
}
static at::Tensor& DeviceBitwiseNotInplaceNvidia(at::Tensor& self) {
  return self.copy_(::flagos::nvidia::BitwiseNotNvidia(self));
}
#endif

static at::Tensor& DeviceReluInplaceNvidia(at::Tensor& self) {
  return ::flagos::nvidia::ClampMinInplaceNvidia(self, at::Scalar(0));
}

static at::Tensor& DeviceIndexFillInplaceScalarNvidia(
    at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Scalar& value) {
  dim = at::maybe_wrap_dim(dim, self.dim());
  auto idx = index.reshape({-1}).to(self.device(), at::kLong);
  if (idx.numel() == 0) return self;
  auto src_sizes = self.sizes().vec();
  src_sizes[dim] = idx.numel();
  auto src = at::full(src_sizes, value, self.options());
  return DeviceIndexCopyOut(self, dim, idx, src, self);
}

static at::Tensor DeviceIndexFillScalarNvidia(
    const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Scalar& value) {
  auto out = self.clone();
  return DeviceIndexFillInplaceScalarNvidia(out, dim, index, value);
}

static ::std::tuple<at::Tensor, at::Tensor> DeviceNativeDropoutNvidia(
    const at::Tensor& input, double p, ::std::optional<bool> train) {
  bool is_train = train.value_or(true);
  if (!is_train || p == 0.0 || input.numel() == 0) {
    auto mask = at::ones(input.sizes(), input.options().dtype(at::kBool));
    return {input.clone(), mask};
  }
  if (p == 1.0) {
    auto mask = at::zeros(input.sizes(), input.options().dtype(at::kBool));
    return {at::zeros_like(input), mask};
  }
  double keep = 1.0 - p;
  auto mask = at::rand_like(input, input.options().dtype(at::kFloat)).lt(keep);
  auto out = input.mul(mask.to(input.scalar_type())).mul(1.0 / keep);
  return {out, mask};
}

static at::Tensor DeviceNativeDropoutBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& mask, double scale) {
  return grad_output.mul(mask.to(grad_output.scalar_type())).mul(scale);
}
#endif

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", WrapperEmptyMemoryFormat);
  m.impl("empty_strided", WrapperEmptyStrided);
  m.impl("as_strided", WrapperAsStrided);
  m.impl("resize_", WrapperResize);
  m.impl("_reshape_alias", WrapperReshapeAlias);
  m.impl("_copy_from", WrapperCopyFrom);
  m.impl("_copy_from_and_resize", WrapperCopyFromAndResize);
  m.impl("copy_", WrapperCopy_);
  m.impl("_local_scalar_dense", WrapperLocalScalarDense);
  m.impl("set_.source_Tensor", WrapperSetSourceTensor);
  m.impl("set_.source_Storage", WrapperSetSourceStorage);
  m.impl(
      "set_.source_Storage_storage_offset", WrapperSetSourceStorageOffset);
  m.impl("view", WrapperView);
  m.impl("expand", WrapperExpand);
  m.impl("narrow", WrapperNarrow);
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  m.impl("isfinite", DeviceIsFinite);
#endif
  m.impl("unfold", WrapperUnfold);
  m.impl("contiguous", WrapperContiguous);
  m.impl("clone", WrapperClone);
  m.impl("_to_copy", WrapperToCopy);
  m.impl("index_put_", WrapperIndexPut_);
  m.impl("_index_put_impl_", WrapperIndexPutImpl_);
  m.impl("record_stream", WrapperRecordStream);
  m.impl("_fused_sdp_choice", WrapperFusedSdpChoice);
  // matmul: on Ascend, claim the fused aclnnMatmul kernel here on plain
  // PrivateUse1. The generated AutogradPrivateUse1 kernel
  // (csrc/aten/generated/variable_type.cc) intercepts above this, builds the
  // MatmulBackward0 node and redispatches down to us, so training and inference
  // both take the fused path. Its derivative, matmul_backward, is a normal
  // backend op and is registered right below.
#if defined(USE_ASCEND)
  m.impl("matmul", WrapperMatmul);
  m.impl("matmul_backward", WrapperMatmulBackward);
#endif

  // The generated list selects this build's routes and adds the complex
  // metadata views where a selected fragment does not claim them.
#define FLAGOS_GEN_IMPLS
#include "register_ops.inc"
#undef FLAGOS_GEN_IMPLS

#if defined(USE_KUNLUNXIN) || defined(USE_BPU)
  // ATen's default convolution override kernels raise. Neither backend
  // supplies an implementation, so both directions need the CPU crossing.
  m.impl("convolution_overrideable", FlagosWrapperConvolutionOverrideable);
  m.impl("convolution_backward_overrideable",
      FlagosWrapperConvolutionBackwardOverrideable);
#elif defined(USE_ILUVATAR)
  // No convolution backward exists on this platform and the boxed fallback
  // cannot reach one (see the shared wrapper above), so every conv backward
  // takes the CPU crossing. Unconditional: the wrapper needs no vendor or
  // FlagGems kernel. Only the backward -- the forward keeps its FlagGems /
  // ixdnn routes.
  m.impl("convolution_backward_overrideable",
      FlagosWrapperConvolutionBackwardOverrideable);
  // See FlagosWrapperPrivConj above. Unconditional like the conv pair
  // above: the metadata kernel needs neither a vendor nor a FlagGems slot, and both
  // op names carry no CPU fallback to reach instead.
  m.impl("_conj", FlagosWrapperPrivConj);
  m.impl("_conj_copy.out", FlagosWrapperPrivConjCopyOut);
  // See FlagosWrapperPrivAddTensorInplace above: FlagGems' complex kernel is
  // wrong for add (complex128) and raises for div (complex64) here, so these
  // run ATen's kernels instead.
  m.impl("add_.Tensor", FlagosWrapperPrivAddTensorInplace);
  m.impl("add_.Scalar", FlagosWrapperPrivAddScalarInplace);
  m.impl("div_.Tensor", FlagosWrapperPrivDivInplace);
  // The landing for the runtime dtype escape `add.Tensor`/`add.Scalar` rely
  // on after moving to the FlagGems route; see FlagosPrivAddTensor above and
  // the USE_ILUVATAR arm of FlagGemsRejectsDtype. The dispatcher names have to
  // be brought in unqualified: REGISTER_IMPL_TO_DISPATCHER pastes them into
  // the registrar's identifier, which a qualified-id cannot be.
  using at::native::flagos::AddScalarFn;
  using at::native::flagos::AddTensorFn;
  using at::native::flagos::add_scalar_dispatcher;
  using at::native::flagos::add_tensor_dispatcher;
  REGISTER_IMPL_TO_DISPATCHER(
      AddTensorFn,
      add_tensor_dispatcher,
      at::native::flagos::Backend::kIluvatar,
      FlagosPrivAddTensor);
  REGISTER_IMPL_TO_DISPATCHER(
      AddScalarFn,
      add_scalar_dispatcher,
      at::native::flagos::Backend::kIluvatar,
      FlagosPrivAddScalar);
#endif

#if defined(FLAGOS_FLAGGEMS_PYTHON) && \
    !defined(FLAGOS_REGISTER_TILEOPS)
#if defined(FLAGOS_ACCEL_METAX) || defined(FLAGOS_ACCEL_DCU)
  // Keep the low-precision prelude reachable for the forms the generated
  // FlagGems list leaves unclaimed. Hygon needs the plain mm and bmm
  // wrappers. MetaX leaves mm unclaimed for ordinary dtypes and already has
  // bmm in its generated list. The software-scaled forms use their own
  // wrappers on both platforms.
#if !defined(FLAGOS_ACCEL_METAX)
  m.impl("mm", WrapperMm);
  m.impl("bmm", WrapperBmm);
#endif
  m.impl("_scaled_mm", WrapperPrivScaledMm);
  m.impl("_scaled_mm.out", WrapperPrivScaledMmOut);
  m.impl("_scaled_mm_v2", WrapperPrivScaledMmV2);
  m.impl("_scaled_grouped_mm", WrapperPrivScaledGroupedMm);
  m.impl("_scaled_grouped_mm_v2", WrapperPrivScaledGroupedMmV2);
#endif

  // Keep the generated forward on NVIDIA, MetaX and PPU. Registering the CPU
  // crossing again would shadow that GPU kernel.
#if defined(FLAGOS_ACCEL_TSINGMICRO) || defined(FLAGOS_ACCEL_DCU)
  m.impl("convolution_overrideable", FlagosWrapperConvolutionOverrideable);
  m.impl("convolution_backward_overrideable",
      FlagosWrapperConvolutionBackwardOverrideable);
#elif defined(FLAGOS_ACCEL_CUDA) || defined(FLAGOS_ACCEL_METAX) || \
    defined(FLAGOS_ACCEL_PPU)
  m.impl("convolution_backward_overrideable",
      FlagosWrapperConvolutionBackwardOverrideable);
#endif
#if defined(FLAGOS_ACCEL_CUDA)
  m.impl("equal", at::native::flagos::DeviceTensorEqual);
#elif defined(FLAGOS_ACCEL_DCU) && defined(FLAGOS_NATIVE_HOSTS)
  // Hygon's Native Host driver binds the FlagGems launches to the active stream.
  m.impl("equal", WrapperEqual);
#endif
#if defined(FLAGOS_ACCEL_CUDA) || \
    (defined(FLAGOS_ACCEL_DCU) && defined(FLAGOS_NATIVE_HOSTS))
  m.impl("index.Tensor_out", DeviceAdvancedIndexOut);
  m.impl("index_select", DeviceIndexSelect);
#endif
#if defined(FLAGOS_ACCEL_CUDA)
  m.impl("_upsample_nearest_exact2d.out", DeviceUpsampleNearestExact2dOut);
  m.impl("index_copy.out", DeviceIndexCopyOut);
  m.impl("prod.int_out", DeviceProdDimOut);
#if defined(FLAGOS_FLAGGEMS_PYTHON) && defined(FLAGOS_NATIVE_HOSTS)
  m.impl("_conj_physical.out", DeviceConjPhysicalOut);
  m.impl("conj_physical.out", DeviceConjPhysicalOut);
  m.impl("mul.Scalar", DeviceMulScalar);
  m.impl("mul_.Scalar", DeviceMulInplaceScalar);
  m.impl("add_.Scalar", DeviceAddInplaceScalar);
  m.impl("sub.Scalar", DeviceSubScalar);
  m.impl("sub_.Scalar", DeviceSubInplaceScalar);
  m.impl("div.Scalar", DeviceDivScalar);
  m.impl("div_.Scalar", DeviceDivInplaceScalar);
  m.impl("div.Tensor", DeviceDivTensor);
  m.impl("neg", DeviceNeg);
  m.impl("relu", DeviceRelu);
  m.impl("sqrt", DeviceSqrt);
  m.impl("isfinite", DeviceIsFinite);
  m.impl("masked_fill_.Scalar", DeviceMaskedFillInplaceScalar);
  m.impl("lerp_.Scalar", DeviceLerpInplaceScalar);
  m.impl("addcmul_", DeviceAddcmulInplace);
  m.impl("addcdiv_", DeviceAddcdivInplace);
  m.impl("native_layer_norm", DeviceNativeLayerNorm);
  m.impl("native_layer_norm_backward", DeviceNativeLayerNormBackward);
  m.impl("add.Scalar", DeviceAddScalar);
  m.impl("add_.Tensor", DeviceAddInplaceTensor);
  m.impl("zeros", DeviceZeros);
  m.impl("zeros_like", DeviceZerosLike);
  m.impl("new_zeros", DeviceNewZeros);
  m.impl("rsub.Scalar", DeviceRsubScalar);
  m.impl("slice_backward", DeviceSliceBackward);
  m.impl("all", DeviceAllDefault);
  m.impl("sum", DeviceSumDefault);
  m.impl("sum.dim_IntList", DeviceSumDimIntList);
  m.impl("mean", DeviceMeanDefault);
  m.impl("mean.dim", DeviceMeanDim);
  m.impl("silu", DeviceSilu);
  m.impl("pow.Tensor_Scalar", DevicePowTensorScalar);
  m.impl("rsqrt", DeviceRsqrt);
  m.impl("exp", DeviceExp);
  m.impl("sigmoid", DeviceSigmoid);
  m.impl("bitwise_and.Tensor", DeviceBitwiseAndTensor);
  m.impl("bitwise_or.Tensor", DeviceBitwiseOrTensor);
  m.impl("sort", DeviceSort);
  m.impl("sort.stable", DeviceSortStable);
  m.impl("eq.Tensor", DeviceEqTensor);
  m.impl("ne.Tensor", DeviceNeTensor);
  m.impl("lt.Tensor", DeviceLtTensor);
  m.impl("le.Tensor", DeviceLeTensor);
  m.impl("gt.Tensor", DeviceGtTensor);
  m.impl("ge.Tensor", DeviceGeTensor);
  m.impl("eq.Scalar", DeviceEqScalar);
  m.impl("ne.Scalar", DeviceNeScalar);
  m.impl("lt.Scalar", DeviceLtScalar);
  m.impl("le.Scalar", DeviceLeScalar);
  m.impl("gt.Scalar", DeviceGtScalar);
  m.impl("ge.Scalar", DeviceGeScalar);
  m.impl("mul.Tensor", DeviceMulTensor);
  m.impl("add.Tensor", DeviceAddTensor);
  m.impl("sub.Tensor", DeviceSubTensor);
  m.impl("where.self", DeviceWhereSelf);
  m.impl("silu_backward", DeviceSiluBackward);
  m.impl("cat", DeviceCat);
  m.impl("zero_", DeviceZeroInplace);
  m.impl("_chunk_cat", DeviceChunkCat);
  m.impl("_chunk_cat.out", DeviceChunkCatOut);
  m.impl("_foreach_copy_", DeviceForeachCopyInplace);
  m.impl("_foreach_mul_.Scalar", ::flagos::nvidia::TryForeachMulScalarInplace);
  m.impl("_foreach_mul_.ScalarList", ::flagos::nvidia::TryForeachMulScalarListInplace);
  m.impl("_foreach_mul_.Tensor", ::flagos::nvidia::TryForeachMulTensorInplace);
  m.impl("_foreach_add_.Scalar", ::flagos::nvidia::TryForeachAddScalarInplace);
  m.impl("_foreach_add_.ScalarList", ::flagos::nvidia::TryForeachAddScalarListInplace);
  m.impl("_foreach_add_.List", ::flagos::nvidia::TryForeachAddListInplace);
  m.impl("_foreach_div_.Scalar", ::flagos::nvidia::TryForeachDivScalarInplace);
  m.impl("_foreach_div_.ScalarList", ::flagos::nvidia::TryForeachDivScalarListInplace);
  m.impl("_foreach_lerp_.Scalar", ::flagos::nvidia::TryForeachLerpScalarInplace);
  m.impl("_foreach_lerp_.ScalarList", ::flagos::nvidia::TryForeachLerpScalarListInplace);
  m.impl("_foreach_addcmul_.Scalar", ::flagos::nvidia::TryForeachAddcmulScalarInplace);
  m.impl("_foreach_addcmul_.ScalarList", ::flagos::nvidia::TryForeachAddcmulScalarListInplace);
  m.impl("_foreach_addcdiv_.Scalar", ::flagos::nvidia::TryForeachAddcdivScalarInplace);
  m.impl("_foreach_addcdiv_.ScalarList", ::flagos::nvidia::TryForeachAddcdivScalarListInplace);
  m.impl("_foreach_sqrt", ::flagos::nvidia::TryForeachSqrt);
  m.impl("nll_loss_forward", DeviceNllLossForward);
  m.impl("nll_loss_backward", DeviceNllLossBackward);
  m.impl("mse_loss_backward",
         [](const at::Tensor& grad_output, const at::Tensor& self,
            const at::Tensor& target, int64_t reduction) -> at::Tensor {
           if (auto res = ::flagos::nvidia::TryMseLossBackward(grad_output, self, target, reduction);
               res.defined()) {
             return res;
           }
           return at::mse_loss_backward(grad_output.cpu(), self.cpu(), target.cpu(), reduction).to(self.device());
         });

  // ---- Zero-FlagGems 100% Native NVIDIA CUDA/cuBLAS/cuRAND Registrations ----
  m.impl("slice.Tensor", at::native::flagos::slice_tensor);
  m.impl("mm", DeviceMm);
  m.impl("mm.out", DeviceMmOut);
  m.impl("addmm", DeviceAddmm);
  m.impl("addmm.out", DeviceAddmmOut);
  m.impl("bmm", DeviceBmm);
  m.impl("bmm.out", DeviceBmmOut);

  // Factories & fill
  m.impl("arange", ::flagos::nvidia::ArangeNvidia);
  m.impl("arange.start", ::flagos::nvidia::ArangeStartNvidia);
  m.impl("arange.start_step", ::flagos::nvidia::ArangeStartStepNvidia);
  m.impl("linspace", ::flagos::nvidia::LinspaceNvidia);
  m.impl("full", ::flagos::nvidia::FullNvidia);
  m.impl("full_like", ::flagos::nvidia::FullLikeNvidia);
  m.impl("ones", ::flagos::nvidia::OnesNvidia);
  m.impl("ones_like", ::flagos::nvidia::OnesLikeNvidia);
  m.impl("new_ones", ::flagos::nvidia::NewOnesNvidia);
  m.impl("scalar_tensor", ::flagos::nvidia::ScalarTensorNvidia);
  m.impl("fill_.Scalar", ::flagos::nvidia::FillInplaceScalarNvidia);

  // Pointwise, inplace, activations & loss
  m.impl("mul.out", ::flagos::nvidia::MulOutNvidia);
  m.impl("sub_.Tensor", ::flagos::nvidia::SubInplaceTensorNvidia);
  m.impl("div_.Tensor", ::flagos::nvidia::DivInplaceTensorNvidia);
  m.impl("mul_.Tensor", ::flagos::nvidia::MulInplaceTensorNvidia);
  m.impl("floor_divide", ::flagos::nvidia::FloorDivideNvidia);
  m.impl("floor_divide.Scalar", ::flagos::nvidia::FloorDivideScalarNvidia);
  m.impl("gelu", ::flagos::nvidia::GeluNvidia);
  m.impl("gelu_backward", ::flagos::nvidia::GeluBackwardNvidia);
  m.impl("sigmoid_backward", ::flagos::nvidia::SigmoidBackwardNvidia);
  m.impl("softplus", ::flagos::nvidia::SoftplusNvidia);
  m.impl("softplus_backward", ::flagos::nvidia::SoftplusBackwardNvidia);
  m.impl("log_sigmoid_forward", ::flagos::nvidia::LogSigmoidForwardNvidia);
  m.impl("log_sigmoid_backward", ::flagos::nvidia::LogSigmoidBackwardNvidia);
  m.impl("clamp", ::flagos::nvidia::ClampNvidia);
  m.impl("clamp_min", ::flagos::nvidia::ClampMinNvidia);
  m.impl("clamp_max", ::flagos::nvidia::ClampMaxNvidia);
  m.impl("clamp_", ::flagos::nvidia::ClampInplaceNvidia);
  m.impl("clamp.Tensor", ::flagos::nvidia::ClampTensorNvidia);
  m.impl("clamp_.Tensor", ::flagos::nvidia::ClampInplaceTensorNvidia);
  m.impl("cos", ::flagos::nvidia::CosNvidia);
  m.impl("sin", ::flagos::nvidia::SinNvidia);
  m.impl("reciprocal", ::flagos::nvidia::ReciprocalNvidia);
  m.impl("bitwise_not", ::flagos::nvidia::BitwiseNotNvidia);
  m.impl("masked_fill.Scalar", ::flagos::nvidia::MaskedFillScalarNvidia);
  m.impl("mse_loss", ::flagos::nvidia::MseLossNvidia);

  // Softmax & reductions
  m.impl("_softmax", ::flagos::nvidia::SoftmaxNvidia);
  m.impl("_softmax_backward_data", ::flagos::nvidia::SoftmaxBackwardDataNvidia);
  m.impl("_log_softmax", ::flagos::nvidia::LogSoftmaxNvidia);
  m.impl("_log_softmax_backward_data", ::flagos::nvidia::LogSoftmaxBackwardDataNvidia);
  m.impl("max", ::flagos::nvidia::MaxAllNvidia);
  m.impl("min", ::flagos::nvidia::MinAllNvidia);
  m.impl("amax", ::flagos::nvidia::AmaxNvidia);
  m.impl("amin", ::flagos::nvidia::AminNvidia);
  m.impl("any", ::flagos::nvidia::AnyAllNvidia);
  m.impl("any.dim", ::flagos::nvidia::AnyDimNvidia);
  m.impl("_is_all_true", ::flagos::nvidia::IsAllTrueNvidia);
  m.impl("linalg_vector_norm", ::flagos::nvidia::LinalgVectorNormNvidia);

  // Indexing, scan, padding & scatter
  m.impl("cumsum", ::flagos::nvidia::CumsumNvidia);
  m.impl("nonzero", ::flagos::nvidia::NonzeroNvidia);
  m.impl("embedding", ::flagos::nvidia::EmbeddingNvidia);
  m.impl("embedding_dense_backward", ::flagos::nvidia::EmbeddingDenseBackwardNvidia);
  m.impl("repeat_interleave.Tensor", ::flagos::nvidia::RepeatInterleaveTensorNvidia);
  m.impl("constant_pad_nd", ::flagos::nvidia::ConstantPadNdNvidia);
  m.impl("masked_select", ::flagos::nvidia::MaskedSelectNvidia);
  m.impl("masked_scatter", ::flagos::nvidia::MaskedScatterNvidia);
  m.impl("masked_scatter_", ::flagos::nvidia::MaskedScatterInplaceNvidia);
  m.impl("scatter_add_", ::flagos::nvidia::ScatterAddInplaceNvidia);

  // cuRAND RNG (all backed by the single C++ flagos generator)
  m.impl("uniform_", at::native::flagos::UniformInplaceNvidia);
  m.impl("normal_", at::native::flagos::NormalInplaceNvidia);
  m.impl("rand", at::native::flagos::RandNvidia);
  m.impl("rand.generator", at::native::flagos::RandGeneratorNvidia);
  m.impl("randn", at::native::flagos::RandnNvidia);
  m.impl("randn.generator", at::native::flagos::RandnGeneratorNvidia);
  m.impl("rand_like", at::native::flagos::RandLikeNvidia);
  m.impl("randn_like", at::native::flagos::RandnLikeNvidia);

  // Extra FP32 / --disable-fla / common pointwise & matrix ops
  m.impl("isnan", ::flagos::nvidia::IsNaNNvidia);
  m.impl("isinf", ::flagos::nvidia::IsInfNvidia);
  m.impl("isposinf", ::flagos::nvidia::IsPosInfNvidia);
  m.impl("isneginf", ::flagos::nvidia::IsNegInfNvidia);
  m.impl("abs", ::flagos::nvidia::AbsNvidia);
  m.impl("log", ::flagos::nvidia::LogNvidia);
  m.impl("tanh", ::flagos::nvidia::TanhNvidia);
  m.impl("tanh_backward", ::flagos::nvidia::TanhBackwardNvidia);
  m.impl("threshold_backward", ::flagos::nvidia::ThresholdBackwardNvidia);
  m.impl("logical_not", ::flagos::nvidia::LogicalNotNvidia);
  m.impl("logical_and", ::flagos::nvidia::LogicalAndNvidia);
  m.impl("logical_or", ::flagos::nvidia::LogicalOrNvidia);
  m.impl("tril", ::flagos::nvidia::TrilNvidia);
  m.impl("triu", ::flagos::nvidia::TriuNvidia);
  m.impl("pow.Tensor_Tensor", ::flagos::nvidia::PowTensorTensorNvidia);
  m.impl("div.Tensor_mode", ::flagos::nvidia::DivTensorModeNvidia);
  m.impl("clamp_min_", ::flagos::nvidia::ClampMinInplaceNvidia);
  m.impl("clamp_max_", ::flagos::nvidia::ClampMaxInplaceNvidia);
  m.impl("exp_", ::flagos::nvidia::ExpInplaceNvidia);
  m.impl("sqrt_", ::flagos::nvidia::SqrtInplaceNvidia);
  m.impl("rsqrt_", ::flagos::nvidia::RsqrtInplaceNvidia);
  m.impl("all.dim", ::flagos::nvidia::AllDimNvidia);
  m.impl("where.self_out", ::flagos::nvidia::WhereSelfOutNvidia);
  m.impl("eye", ::flagos::nvidia::EyeNvidia);
  m.impl("eye.m", ::flagos::nvidia::EyeMNvidia);
  m.impl("flip", ::flagos::nvidia::FlipNvidia);
  m.impl("scatter_reduce.two", ::flagos::nvidia::ScatterReduceTwoNvidia);
  // Mix14 RGBD / MoGe / Body Model Bank native CUDA ops
  m.impl("replication_pad2d", ::flagos::nvidia::ReplicationPad2dNvidia);
  m.impl("replication_pad2d.out", ::flagos::nvidia::ReplicationPad2dOutNvidia);
  m.impl("upsample_nearest2d", ::flagos::nvidia::UpsampleNearest2dNvidia);
  m.impl("upsample_nearest2d.out", ::flagos::nvidia::UpsampleNearest2dOutNvidia);
  m.impl("upsample_bilinear2d", ::flagos::nvidia::UpsampleBilinear2dNvidia);
  m.impl("upsample_bilinear2d.out", ::flagos::nvidia::UpsampleBilinear2dOutNvidia);
  m.impl("upsample_bicubic2d", ::flagos::nvidia::UpsampleBicubic2dNvidia);
  m.impl("upsample_bicubic2d.out", ::flagos::nvidia::UpsampleBicubic2dOutNvidia);
  m.impl("_upsample_bilinear2d_aa", ::flagos::nvidia::UpsampleBilinear2dAaNvidia);
  m.impl("_upsample_bilinear2d_aa.out", ::flagos::nvidia::UpsampleBilinear2dAaOutNvidia);
  m.impl("smooth_l1_loss", ::flagos::nvidia::SmoothL1LossNvidia);
  m.impl("smooth_l1_loss.out", ::flagos::nvidia::SmoothL1LossOutNvidia);
  m.impl("smooth_l1_loss_backward", ::flagos::nvidia::SmoothL1LossBackwardNvidia);
  m.impl("smooth_l1_loss_backward.grad_input", ::flagos::nvidia::SmoothL1LossBackwardGradInputNvidia);
  m.impl("sgn", ::flagos::nvidia::SgnNvidia);
  m.impl("sgn.out", ::flagos::nvidia::SgnOutNvidia);
  m.impl("index_add", ::flagos::nvidia::IndexAddNvidia);
  m.impl("index_add_", ::flagos::nvidia::IndexAddInplaceNvidia);
  m.impl("index_add.out", ::flagos::nvidia::IndexAddOutNvidia);
  m.impl("linalg_inv_ex", ::flagos::nvidia::LinalgInvExNvidia);
  m.impl("linalg_inv_ex.inverse", ::flagos::nvidia::LinalgInvExInverseNvidia);
  m.impl("relu_", DeviceReluInplaceNvidia);
  m.impl("bitwise_and_.Tensor", DeviceBitwiseAndInplaceTensorNvidia);
  m.impl("bitwise_or_.Tensor", DeviceBitwiseOrInplaceTensorNvidia);
  m.impl("bitwise_not_", DeviceBitwiseNotInplaceNvidia);
  m.impl("index_fill_.int_Scalar", DeviceIndexFillInplaceScalarNvidia);
  m.impl("index_fill.int_Scalar", DeviceIndexFillScalarNvidia);
  m.impl("native_dropout", DeviceNativeDropoutNvidia);
  m.impl("native_dropout_backward", DeviceNativeDropoutBackwardNvidia);

#endif
#endif
#if defined(FLAGOS_ACCEL_DCU) && defined(FLAGOS_NATIVE_HOSTS)
  m.impl("aminmax.out", HygonAminmaxOut);
  m.impl("conj_physical.out", HygonConjPhysicalOut);
  m.impl("scatter_add.out", HygonScatterAddOut);
  m.impl("native_batch_norm", HygonBatchNorm);
  m.impl("index_copy.out", DeviceIndexCopyOut);
  m.impl("index_fill_.int_Scalar", HygonIndexFillScalar);
  m.impl("index_fill_.int_Tensor", HygonIndexFillTensor);
  m.impl("random_", HygonRandom);
  m.impl("random_.to", HygonRandomTo);
  m.impl("normal.Tensor_float", HygonNormalTensorFloat);
  m.impl("normal.Tensor_Tensor", HygonNormalTensorTensor);
#endif

#if defined(USE_TSINGMICRO)
  // Host draws consume the FlagOS generator. The generic CPU fallback would
  // pass that generator to an ATen kernel that expects a CPU generator.
  m.impl("rand", at::native::flagos::RandKernelTsingMicro);
  m.impl("rand.generator", at::native::flagos::RandGeneratorKernelTsingMicro);
  m.impl("rand.out", at::native::flagos::RandOutKernelTsingMicro);
  m.impl("rand.names_out", at::native::flagos::RandNamesOutKernelTsingMicro);
  m.impl("rand_like", at::native::flagos::RandLikeKernelTsingMicro);
  m.impl("rand_like.generator", at::native::flagos::RandLikeGeneratorKernelTsingMicro);
  m.impl("rand_like.out", at::native::flagos::RandLikeOutKernelTsingMicro);
  m.impl("uniform_", at::native::flagos::UniformInplaceKernelTsingMicro);
  m.impl("normal_", at::native::flagos::NormalInplaceKernelTsingMicro);
  m.impl("normal.float_float", at::native::flagos::NormalFloatFloatKernelTsingMicro);
  m.impl("normal.Tensor_float", at::native::flagos::NormalTensorFloatKernelTsingMicro);
  m.impl("normal.Tensor_Tensor", at::native::flagos::NormalTensorTensorKernelTsingMicro);
  m.impl("randint", at::native::flagos::RandintKernelTsingMicro);
  m.impl("randint.low", at::native::flagos::RandintLowKernelTsingMicro);
  m.impl("randint.out", at::native::flagos::RandintOutKernelTsingMicro);
  m.impl("randint.low_out", at::native::flagos::RandintLowOutKernelTsingMicro);
  m.impl("randint_like", at::native::flagos::RandintLikeKernelTsingMicro);
  m.impl("randint_like.low_dtype", at::native::flagos::RandintLikeLowDtypeKernelTsingMicro);
  m.impl("randint_like.out", at::native::flagos::RandintLikeOutKernelTsingMicro);
  m.impl("randint_like.low_dtype_out", at::native::flagos::RandintLikeLowDtypeOutKernelTsingMicro);
  m.impl("randperm", at::native::flagos::RandpermKernelTsingMicro);
  m.impl("randperm.out", at::native::flagos::RandpermOutKernelTsingMicro);
  m.impl("randn_like", at::native::flagos::RandnLikeKernelTsingMicro);
  m.impl("randn_like.out", at::native::flagos::RandnLikeOutKernelTsingMicro);
  m.impl("randn.names_out", at::native::flagos::RandnNamesOutKernelTsingMicro);
  m.impl("random_.from", at::native::flagos::RandomInplaceFromKernelTsingMicro);
  m.impl("native_dropout", at::native::flagos::NativeDropoutKernelTsingMicro);
  m.impl("native_dropout_backward", at::native::flagos::NativeDropoutBackwardKernelTsingMicro);
  m.impl("bernoulli_.Tensor", at::native::flagos::BernoulliInplaceTensorKernelTsingMicro);
  m.impl("binomial", at::native::flagos::BinomialKernelTsingMicro);
  m.impl("_standard_gamma", at::native::flagos::PrivStandardGammaKernelTsingMicro);
  m.impl("_sample_dirichlet", at::native::flagos::PrivSampleDirichletKernelTsingMicro);
  m.impl("randn", at::native::flagos::RandnKernelTsingMicro);
  m.impl("randn.generator", at::native::flagos::RandnGeneratorKernelTsingMicro);
  m.impl("randn_like.generator", at::native::flagos::RandnLikeGeneratorKernelTsingMicro);
  m.impl("randn_like.generator_out", at::native::flagos::RandnLikeGeneratorOutKernelTsingMicro);
  m.impl("randint.generator", at::native::flagos::RandintGeneratorKernelTsingMicro);
  m.impl("randint.low_generator", at::native::flagos::RandintLowGeneratorKernelTsingMicro);
  m.impl("randperm.generator", at::native::flagos::RandpermGeneratorKernelTsingMicro);
  m.impl("random_", at::native::flagos::RandomInplaceKernelTsingMicro);
  m.impl("random_.to", at::native::flagos::RandomInplaceToKernelTsingMicro);
  m.impl("bernoulli", at::native::flagos::BernoulliKernelTsingMicro);
  m.impl("bernoulli_.float", at::native::flagos::BernoulliInplaceFloatKernelTsingMicro);
  m.impl("exponential", at::native::flagos::ExponentialKernelTsingMicro);
  m.impl("exponential_", at::native::flagos::ExponentialInplaceKernelTsingMicro);
  m.impl("multinomial", at::native::flagos::MultinomialKernelTsingMicro);
  m.impl("poisson", at::native::flagos::PoissonKernelTsingMicro);
#endif
#endif
}

#if defined(FLAGOS_SOFT_LOWP) && defined(FLAGOS_FLAGGEMS_PYTHON) && \
    !defined(FLAGOS_REGISTER_TILEOPS)
TORCH_LIBRARY_FRAGMENT(flagos, m) {
  m.def("_has_software_scaled_mm() -> bool", [] { return true; });
}
#endif

#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
TORCH_LIBRARY_FRAGMENT(flagos, m) {
  m.def("qwen_rmsnorm_fwd(Tensor x, Tensor weight, float eps) -> (Tensor, Tensor)");
  m.def("qwen_rmsnorm_bwd(Tensor dy, Tensor x, Tensor weight, Tensor rstd) -> (Tensor, Tensor)");
  m.def("qwen_gated_rmsnorm_fwd(Tensor x, Tensor gate, Tensor weight, float eps) -> (Tensor, Tensor)");
  m.def("qwen_gated_rmsnorm_bwd(Tensor dy, Tensor x, Tensor gate, Tensor weight, Tensor rstd) -> (Tensor, Tensor, Tensor)");
  m.def("fused_silu_mul_fwd(Tensor gate, Tensor up) -> Tensor");
  m.def("fused_silu_mul_bwd(Tensor dout, Tensor gate, Tensor up) -> (Tensor, Tensor)");
  m.def("causal_conv1d_fwd(Tensor x, Tensor weight, Tensor? bias, Tensor? seq_idx, bool silu_activation) -> Tensor");
  m.def("causal_conv1d_bwd(Tensor dout, Tensor x, Tensor weight, Tensor? bias, Tensor? seq_idx, bool silu_activation) -> (Tensor, Tensor, Tensor)");
  m.def("flash_attn_tf32_d64_fwd(Tensor query, Tensor key, Tensor value, float scale) -> (Tensor, Tensor)");
  m.def("flash_attn_tf32_d64_bwd(Tensor grad_output, Tensor query, Tensor key, Tensor value, Tensor output, Tensor lse, float scale) -> (Tensor, Tensor, Tensor)");
  m.def("flash_attn_bf16x6_d64_fwd(Tensor query, Tensor key, Tensor value, float scale, *, bool save_stats=False) -> (Tensor, Tensor)");
  m.def("flash_attn_bf16x6_d64_bwd(Tensor grad_output, Tensor query, Tensor key, Tensor value, Tensor output, Tensor lse, float scale, *, bool? deterministic=None, int? head_batch=None) -> (Tensor, Tensor, Tensor)");
  m.def("fused_adamw_step(Tensor[] params, Tensor[] grads, Tensor[] exp_avgs, Tensor[] exp_avg_sqs, int step, float lr, float beta1, float beta2, float weight_decay, float eps) -> ()");
#if defined(FLAGOS_HAVE_NVIDIA_CUDNN)
  m.def("cudnn_flash_attn_padded_fwd(Tensor query, Tensor key, Tensor value, Tensor? seq_len, Tensor? left_pad, bool causal, float scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("cudnn_flash_attn_padded_bwd(Tensor grad_out_bshd, Tensor q_p, Tensor k_p, Tensor v_p, Tensor out_p, Tensor stats, Tensor sl_q, Tensor? left_pad, int sq_orig, int sk_orig, bool causal, float scale) -> (Tensor, Tensor, Tensor)");
  m.def("cudnn_flash_attn_varlen_fwd(Tensor query, Tensor key, Tensor value, Tensor cu_seqlens, int max_seqlen, bool causal, float scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("cudnn_flash_attn_varlen_bwd(Tensor grad_out_bshd, Tensor q_p, Tensor k_p, Tensor v_p, Tensor out_p, Tensor stats, Tensor sl_q, Tensor cu_seqlens, int total_s, bool causal, float scale) -> (Tensor, Tensor, Tensor)");
#endif
}

TORCH_LIBRARY_IMPL(flagos, PrivateUse1, m) {
  m.impl("qwen_rmsnorm_fwd", &::flagos::nvidia::QwenRMSNormFwd);
  m.impl("qwen_rmsnorm_bwd", &::flagos::nvidia::QwenRMSNormBwd);
  m.impl("qwen_gated_rmsnorm_fwd", &::flagos::nvidia::QwenGatedRMSNormFwd);
  m.impl("qwen_gated_rmsnorm_bwd", &::flagos::nvidia::QwenGatedRMSNormBwd);
  m.impl("fused_silu_mul_fwd", &::flagos::nvidia::FusedSiluMulFwd);
  m.impl("fused_silu_mul_bwd", &::flagos::nvidia::FusedSiluMulBwd);
  m.impl("causal_conv1d_fwd", &::flagos::nvidia::CausalConv1dFwd);
  m.impl("causal_conv1d_bwd", &::flagos::nvidia::CausalConv1dBwd);
  m.impl("flash_attn_tf32_d64_fwd", &::flagos::nvidia::FlashAttnTf32D64Fwd);
  m.impl("flash_attn_tf32_d64_bwd", &::flagos::nvidia::FlashAttnTf32D64Bwd);
  m.impl("flash_attn_bf16x6_d64_fwd", &::flagos::nvidia::FlashAttnBf16x6D64Fwd);
  m.impl("flash_attn_bf16x6_d64_bwd", &::flagos::nvidia::FlashAttnBf16x6D64Bwd);
  m.impl("fused_adamw_step", &::flagos::nvidia::FusedAdamWStep);
#if defined(FLAGOS_HAVE_NVIDIA_CUDNN)
  m.impl("cudnn_flash_attn_padded_fwd", &::flagos::nvidia::CuDnnFlashAttnPaddedFwd);
  m.impl("cudnn_flash_attn_padded_bwd", &::flagos::nvidia::CuDnnFlashAttnPaddedBwd);
  m.impl("cudnn_flash_attn_varlen_fwd", &::flagos::nvidia::CuDnnFlashAttnVarlenFwd);
  m.impl("cudnn_flash_attn_varlen_bwd", &::flagos::nvidia::CuDnnFlashAttnVarlenBwd);
#endif
}
#endif

// Register fallback for all unimplemented operators
TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  m.fallback(
      torch::CppFunction::makeFromBoxedFunction<&at::native::flagos::cpu_fallback>());
}

// The AutocastPrivateUse1 policies and fallback live in aten/autocast.cc.
// A dispatch key accepts only one backend fallback, so they must not be
// registered here as well.

// Register AutogradPrivateUse1 fallback to dispatch to PrivateUse1
// This ensures operators like where.ScalarSelf work correctly through autograd dispatch
TORCH_LIBRARY_IMPL(_, AutogradPrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFallthrough());
}

// Register autograd-aware contiguous for PrivateUse1 tensors.
//
// Problem: contiguous registered on PrivateUse1 bypasses autograd recording
// (AutogradPrivateUse1 is fallthrough), causing grad_fn=None on the output
// and breaking gradient propagation (e.g., in attention layers that use
// transpose().contiguous()). On CUDA, contiguous() returns a tensor with
// CloneBackward0 grad_fn; on flagos it returned grad_fn=None.
//
// Solution: Register contiguous on AutogradPrivateUse1 so it intercepts
// the call before fallthrough. When the tensor actually needs copying
// (is non-contiguous), we use clone(memory_format) which properly records
// autograd operations. clone dispatches to PrivateUse1::clone which
// handles the actual data copy.
TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
  m.impl("contiguous", [](const at::Tensor& self, c10::MemoryFormat memory_format) -> at::Tensor {
    if (self.is_contiguous(memory_format)) {
      return self;
    }
    // clone(memory_format) creates a contiguous copy with autograd tracking.
    // This dispatches to PrivateUse1::clone (which uses empty + copy_),
    // and autograd records CloneBackward0 for gradient propagation.
    return self.clone(memory_format);
  });

  // narrow: same shape of problem as contiguous. aten::narrow is
  // CompositeImplicitAutograd upstream, and the dispatcher only falls back to
  // that math kernel for an autograd key when the matching backend slot is
  // empty. Claiming `narrow` on PrivateUse1 above fills that slot, so
  // AutogradPrivateUse1 stopped resolving to the composite and landed on
  // torchgen's Autograd[alias] stub -- "derivative for aten::narrow is not
  // implemented" -- as soon as the input required grad. The forward view still
  // worked, so only backward regressed (flagos-ai/Torch-FL#205).
  //
  // The same WrapperNarrow body run one key higher fixes it: narrow_symint
  // normalizes the bounds and calls at::slice_symint, a *dispatched* call that
  // re-enters autograd from here and records SliceBackward0 -- exactly the graph
  // PyTorch's composite builds, and the reason `x[:, 1:4]` never had this
  // problem. slice_backward is itself differentiable, so double backward works.
  //
  // No AutoDispatchBelowADInplaceOrView guard here: the inner slice must keep
  // its ADInplaceOrView kernel so the result carries proper view metadata.
  m.impl("narrow", WrapperNarrow);

  // matmul: on Ascend the fused aclnnMatmul kernel is claimed on plain
  // PrivateUse1 (above), and the generated AutogradPrivateUse1 kernel
  // (csrc/aten/generated/variable_type.cc) sits in front of it to build the
  // autograd graph. Other backends have no fused kernel, so they keep PyTorch's
  // composite decomposition; intercepting here lets them reach it without the
  // autograd key binding aten::matmul_backward, which they cannot implement.
#if !defined(USE_ASCEND)
  m.impl("matmul", WrapperMatmul);
#endif
}

} // namespace at::flagos
