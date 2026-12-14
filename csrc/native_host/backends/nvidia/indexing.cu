// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "indexing.h"

#include <ATen/Context.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/native/Resize.h>
#include <ATen/native/ScatterGatherChecks.h>
#include <ATen/ops/broadcast_tensors.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/full.h>
#include <ATen/ops/zeros.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/accumulate.h>
#include "aten/generated/ops.h"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <ATen/ExpandUtils.h>
#include <cuda_runtime.h>
#include <flagos.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform.h>
#include <torch/library.h>

#include <algorithm>
#include <limits>
#include <type_traits>

namespace flagos::nvidia {
namespace {

constexpr int kMaxRank = 64;
constexpr int64_t kScatterChunkSize = 1 << 20;

// Copy storage words without converting the tensor's dtype or losing payload bits.
struct Word16 { uint64_t first, second; };

struct IndexLayout {
  int rank;
  int axis;
  int64_t axis_size;
  int64_t shape[kMaxRank];
  int64_t input_stride[kMaxRank];
  int64_t index_stride[kMaxRank];
};

template <typename Index>
struct IndexedOffset {
  const Index* index;
  IndexLayout layout;

  __host__ __device__ int64_t operator()(int64_t linear) const {
    int64_t input_offset = 0;
    int64_t index_offset = 0;
    for (int dim = layout.rank - 1; dim >= 0; --dim) {
      if (layout.shape[dim] == 1) continue;
      const auto coordinate = linear % layout.shape[dim];
      linear /= layout.shape[dim];
      if (dim != layout.axis) input_offset += coordinate * layout.input_stride[dim];
      index_offset += coordinate * layout.index_stride[dim];
    }
    const auto selected = int64_t(index[index_offset]);
    CUDA_KERNEL_ASSERT(selected >= 0 && selected < layout.axis_size);
    return input_offset + selected * layout.input_stride[layout.axis];
  }
};

template <typename Word>
struct SourceAt {
  const Word* data;
  const int64_t* sorted_positions;
  int rank;
  int64_t shape[kMaxRank]{};
  int64_t stride[kMaxRank]{};

  __host__ __device__ Word operator()(int64_t position) const {
    auto linear = sorted_positions ? sorted_positions[position] : position;
    int64_t offset = 0;
    for (int dim = rank - 1; dim >= 0; --dim) {
      if (shape[dim] == 1) continue;
      offset += (linear % shape[dim]) * stride[dim];
      linear /= shape[dim];
    }
    return data[offset];
  }
};

struct LastScatterWrite {
  const int64_t* offsets;
  int64_t count;

  __host__ __device__ bool operator()(int64_t i) const {
    return i == count - 1 || offsets[i] != offsets[i + 1];
  }
};

void CheckCuda(cudaError_t status, const char* operation) {
  TORCH_CHECK(status == cudaSuccess, operation, ": ", cudaGetErrorString(status));
}

void CheckTensor(const at::Tensor& tensor, c10::Device device, const char* op) {
  TORCH_CHECK(device.is_privateuseone() && tensor.device() == device &&
                  tensor.layout() == at::kStrided && !tensor.is_quantized(),
              op, "(): expected non-quantized strided tensors on the same FlagOS device");
}

IndexLayout MakeLayout(const at::Tensor& input, int64_t axis, const at::Tensor& index) {
  const auto rank = std::max<int64_t>(1, input.dim());
  TORCH_CHECK(rank <= kMaxRank, "NVIDIA indexing supports up to ", kMaxRank, " dimensions");
  IndexLayout layout{};
  layout.rank = static_cast<int>(rank);
  layout.axis = static_cast<int>(axis);
  layout.axis_size = input.dim() ? input.size(axis) : 1;
  TORCH_CHECK_INDEX(layout.axis_size > 0, "NVIDIA indexing cannot select from an empty dimension");
  for (int dim = 0; dim < layout.rank; ++dim) {
    layout.shape[dim] = index.dim() ? index.size(dim) : 1;
    layout.input_stride[dim] = input.dim() ? input.stride(dim) : 0;
    layout.index_stride[dim] = index.dim() ? index.stride(dim) : 0;
  }
  return layout;
}

template <typename Function>
void DispatchCopy(const at::Tensor& input, const at::Tensor& index, Function launch) {
  const auto dispatch_index = [&](auto word) {
    if (index.scalar_type() == at::kInt) {
      launch(word, index.const_data_ptr<int32_t>());
    } else {
      launch(word, index.const_data_ptr<int64_t>());
    }
  };
  switch (input.element_size()) {
    case 1: dispatch_index(static_cast<uint8_t*>(nullptr)); break;
    case 2: dispatch_index(static_cast<uint16_t*>(nullptr)); break;
    case 4: dispatch_index(static_cast<uint32_t*>(nullptr)); break;
    case 8: dispatch_index(static_cast<uint64_t*>(nullptr)); break;
    case 16: dispatch_index(static_cast<Word16*>(nullptr)); break;
    default: TORCH_CHECK(false, "Unsupported NVIDIA indexing element size");
  }
  CheckCuda(cudaGetLastError(), "NVIDIA indexing");
}

struct SortedOffsets {
  at::Tensor offsets;
  at::Tensor positions;
};

constexpr int kEmbeddingTile = 32;
constexpr int kEmbeddingPartSize = 10;

template <typename Index>
__global__ void PrepareEmbeddingSort(const Index* indices, int* keys, int* positions,
                                     int count, int num_weights) {
  const int position = blockIdx.x * blockDim.x + threadIdx.x;
  if (position >= count) return;
  const auto token = indices[position];
  CUDA_KERNEL_ASSERT(token >= 0 && token < num_weights);
  keys[position] = static_cast<int>(token);
  positions[position] = position;
}

__device__ int EmbeddingBoundary(const int* tokens, int begin, int end, int target) {
  while (begin < end) {
    const int mid = begin + (end - begin) / 2;
    if (tokens[mid] < target) begin = mid + 1;
    else end = mid;
  }
  return begin;
}

template <typename T>
__global__ void EmbeddingPartials(const T* gradient, const int* tokens, const int* positions,
                                  float* partials, int count, int width, int64_t padding_idx) {
  const int start = blockIdx.x;
  const int token = tokens[start];
  if (token == padding_idx) return;
  __shared__ int length;
  if (threadIdx.x == 0) {
    const int first = EmbeddingBoundary(tokens, 0, start, token);
    length = (start - first) % kEmbeddingPartSize == 0
        ? EmbeddingBoundary(tokens, start + 1, min(start + kEmbeddingPartSize, count), token + 1) - start
        : 0;
  }
  __syncthreads();
  if (!length) return;
  for (int feature = threadIdx.x; feature < width; feature += blockDim.x) {
    float partial = 0;
    for (int row = start; row < start + length; ++row)
      partial += static_cast<float>(gradient[int64_t(positions[row]) * width + feature]);
    partials[int64_t(start) * width + feature] = partial;
  }
}

template <typename T, bool Small>
__global__ void FinishEmbedding(const T* gradient, const int* tokens, const int* positions,
                                 const float* partials, T* output, int count, int width,
                                 int64_t padding_idx) {
  const int first = blockIdx.x;
  const int token = tokens[first];
  if (token == padding_idx || (first && tokens[first - 1] == token)) return;
  const int feature = blockIdx.y * blockDim.x + threadIdx.x;
  if (feature >= width) return;
  const int end = EmbeddingBoundary(tokens, first + 1, count, token + 1);
  T result = static_cast<T>(0.0f);
  if constexpr (Small) {
    // CUDA rounds each 32-row tile's partial to the output dtype before
    // adding it to the embedding row, whose accumulator has that same dtype.
    for (int row = first; row < end;) {
      const int tile = positions[row] / kEmbeddingTile;
      float partial = static_cast<float>(gradient[int64_t(positions[row]) * width + feature]);
      ++row;
      for (; row < end && positions[row] / kEmbeddingTile == tile; ++row)
        partial += static_cast<float>(gradient[int64_t(positions[row]) * width + feature]);
      result = result + static_cast<T>(partial);
    }
  } else {
    float sum = 0;
    for (int row = first; row < end; row += kEmbeddingPartSize)
      sum += partials[int64_t(row) * width + feature];
    result = static_cast<T>(sum);
  }
  output[int64_t(token) * width + feature] = result;
}

SortedOffsets SortEmbeddingIndices(const at::Tensor& indices, int num_weights, cudaStream_t stream) {
  const int count = indices.numel();
  const auto options = indices.options().dtype(at::kInt);
  auto keys = at::empty({count}, options);
  auto positions = at::empty({count}, options);
  SortedOffsets sorted{at::empty({count}, options), at::empty({count}, options)};
  constexpr int threads = 128;
  const int blocks = (count - 1) / threads + 1;
  const auto prepare = [&](const auto* data) {
    PrepareEmbeddingSort<<<blocks, threads, 0, stream>>>(
        data, keys.mutable_data_ptr<int>(), positions.mutable_data_ptr<int>(), count, num_weights);
  };
  if (indices.scalar_type() == at::kLong) prepare(indices.const_data_ptr<int64_t>());
  else prepare(indices.const_data_ptr<int>());
  CheckCuda(cudaGetLastError(), "prepare embedding gradient sort");
  int end_bit = 1;
  for (int highest = num_weights - 1; highest > 1; highest >>= 1) ++end_bit;
  size_t workspace_bytes = 0;
  const auto sort = [&](void* workspace) {
    CheckCuda(cub::DeviceRadixSort::SortPairs(
                  workspace, workspace_bytes, keys.const_data_ptr<int>(), sorted.offsets.mutable_data_ptr<int>(),
                  positions.const_data_ptr<int>(), sorted.positions.mutable_data_ptr<int>(),
                  count, 0, end_bit, stream), "sort embedding gradient indices");
  };
  sort(nullptr);
  auto workspace = at::empty({static_cast<int64_t>(std::max(size_t{1}, workspace_bytes))},
                             options.dtype(at::kByte));
  sort(workspace.mutable_data_ptr());
  return sorted;
}

template <typename Index>
SortedOffsets SortScatterOffsets(int64_t begin, int count, const at::TensorOptions& options,
                                 IndexedOffset<Index> offset, cudaStream_t stream) {
  auto keys = at::empty({count}, options.dtype(at::kLong));
  auto positions = at::empty_like(keys);
  SortedOffsets sorted{at::empty_like(keys), at::empty_like(positions)};
  const auto policy = thrust::cuda::par_nosync.on(stream);
  const auto first = thrust::make_counting_iterator(begin);
  thrust::transform(policy, first, first + count, keys.data_ptr<int64_t>(), offset);
  thrust::sequence(policy, positions.data_ptr<int64_t>(), positions.data_ptr<int64_t>() + count, begin);

  size_t workspace_bytes = 0;
  const auto sort = [&](void* workspace) {
    CheckCuda(cub::DeviceRadixSort::SortPairs(
                  workspace, workspace_bytes, keys.const_data_ptr<int64_t>(),
                  sorted.offsets.data_ptr<int64_t>(), positions.const_data_ptr<int64_t>(),
                  sorted.positions.data_ptr<int64_t>(), count, 0, 64, stream),
              "CUB scatter offset sort");
  };
  sort(nullptr);
  auto workspace = at::empty({static_cast<int64_t>(workspace_bytes)}, options.dtype(at::kByte));
  sort(workspace.mutable_data_ptr());
  return sorted;
}

int64_t CheckScatter(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                     const at::Tensor& source) {
  CheckTensor(input, input.device(), "scatter");
  CheckTensor(index, input.device(), "scatter");
  CheckTensor(source, input.device(), "scatter");
  const auto axis = at::maybe_wrap_dim(dim, input.dim());
  at::native::scatter_gather_dtype_check("scatter", input, index, source);
  at::native::scatter_shape_check(input, axis, index, source);
  return axis;
}

void ScatterChecked(at::Tensor& input, int64_t axis, const at::Tensor& index,
                    const at::Tensor& source) {
  if (!index.numel()) return;
  const auto layout = MakeLayout(input, axis, index);
  const auto count = index.numel();
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto policy = thrust::cuda::par_nosync.on(stream);
  const auto first = thrust::make_counting_iterator(int64_t{0});
  DispatchCopy(input, index, [&](auto word, const auto* indices) {
    using Word = std::remove_pointer_t<decltype(word)>;
    using Index = std::remove_cv_t<std::remove_pointer_t<decltype(indices)>>;
    auto* out = static_cast<Word*>(input.mutable_data_ptr());
    SourceAt<Word> read{static_cast<const Word*>(source.const_data_ptr()), nullptr, layout.rank};
    for (int dim = 0; dim < layout.rank; ++dim) {
      read.shape[dim] = layout.shape[dim];
      read.stride[dim] = source.dim() ? source.stride(dim) : 0;
    }
    const IndexedOffset<Index> offset{indices, layout};
    if (layout.shape[axis] == 1) {
      // Separate slices address distinct destinations without sorting.
      const auto src = thrust::make_transform_iterator(first, read);
      const auto dst = thrust::make_transform_iterator(first, offset);
      thrust::scatter(policy, src, src + count, dst, out);
    } else {
      // Bound the workspace by sorting chunks. The stable sort preserves the
      // order within each chunk, and the stream preserves it across chunks.
      for (int64_t begin = 0; begin < count;) {
        const auto size = static_cast<int>(std::min(count - begin, kScatterChunkSize));
        const SortedOffsets sorted = SortScatterOffsets(begin, size, input.options(), offset, stream);
        const auto* dst = sorted.offsets.const_data_ptr<int64_t>();
        read.sorted_positions = sorted.positions.const_data_ptr<int64_t>();
        const auto src = thrust::make_transform_iterator(first, read);
        thrust::scatter_if(policy, src, src + size, dst, first, out, LastScatterWrite{dst, size});
        begin += size;
      }
    }
  });
}

}  // namespace

at::Tensor TryOrderedEmbeddingBackward(const at::Tensor& gradient, const at::Tensor& indices,
                                       int64_t num_weights, int64_t padding_idx, bool scale_by_freq) {
  const auto device = gradient.device();
  const auto dtype = gradient.scalar_type();
  if (!at::globalContext().deterministicAlgorithms() || scale_by_freq ||
      !device.is_privateuseone() || device != indices.device() ||
      (dtype != at::kFloat && dtype != at::kHalf) || gradient.layout() != at::kStrided ||
      (indices.scalar_type() != at::kInt && indices.scalar_type() != at::kLong) ||
      indices.layout() != at::kStrided || gradient.is_neg() || indices.is_neg() ||
      gradient.has_names() || indices.has_names() || gradient.dim() != indices.dim() + 1 ||
      !gradient.sizes().slice(0, indices.dim()).equals(indices.sizes()) ||
      num_weights <= 0 || num_weights > std::numeric_limits<int>::max() ||
      indices.numel() > 65536 || gradient.size(-1) > 65536) return {};
  const c10::DeviceGuard guard(device);
  const auto width = gradient.size(-1);
  const auto count = indices.numel();
  auto output = at::empty({num_weights, width}, gradient.options());
  if (!output.numel()) return output;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  CheckCuda(cudaMemsetAsync(output.mutable_data_ptr(), 0, output.nbytes(), stream),
            "initialize embedding gradient");
  if (!count) return output;
  const auto data = gradient.contiguous();
  const auto sorted = SortEmbeddingIndices(indices.contiguous(), num_weights, stream);
  const auto* tables = sorted.offsets.const_data_ptr<int>();
  const auto* positions = sorted.positions.const_data_ptr<int>();
  constexpr int threads = 128;
  const dim3 grid(count, (width - 1) / threads + 1);
  auto launch = [&](auto scalar) {
    using T = decltype(scalar);
    const auto* values = data.const_data_ptr<T>();
    auto* out = output.mutable_data_ptr<T>();
    if (count <= 3072) {
      FinishEmbedding<T, true><<<grid, threads, 0, stream>>>(
          values, tables, positions, nullptr, out, count, width, padding_idx);
    } else {
      auto storage = at::empty({count, width}, data.options().dtype(at::kFloat));
      auto* partials = storage.mutable_data_ptr<float>();
      EmbeddingPartials<<<count, 256, 0, stream>>>(
          values, tables, positions, partials, count, width, padding_idx);
      CheckCuda(cudaGetLastError(), "ordered embedding gradient partial sums");
      FinishEmbedding<T, false><<<grid, threads, 0, stream>>>(
          values, tables, positions, partials, out, count, width, padding_idx);
    }
    CheckCuda(cudaGetLastError(), "ordered embedding gradient");
  };
  if (dtype == at::kHalf) launch(c10::Half{});
  else launch(float{});
  return output;
}

at::Tensor Gather(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                  bool /*sparse_grad*/) {
  CheckTensor(input, input.device(), "gather");
  CheckTensor(index, input.device(), "gather");
  const auto axis = at::maybe_wrap_dim(dim, input.dim());
  const c10::DeviceGuard guard(input.device());
  if (!index.numel()) return at::empty(index.sizes(), input.options());
  at::native::scatter_gather_dtype_check("gather", input, index);
  at::native::gather_shape_check(input, axis, index);
  const auto layout = MakeLayout(input, axis, index);
  auto output = at::empty(index.sizes(), input.options());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto policy = thrust::cuda::par_nosync.on(stream);
  const auto first = thrust::make_counting_iterator(int64_t{0});
  DispatchCopy(input, index, [&](auto word, const auto* indices) {
    using Word = std::remove_pointer_t<decltype(word)>;
    using Index = std::remove_cv_t<std::remove_pointer_t<decltype(indices)>>;
    const auto gather_indices = thrust::make_transform_iterator(first, IndexedOffset<Index>{indices, layout});
    thrust::gather(policy, gather_indices, gather_indices + index.numel(),
                   static_cast<const Word*>(input.const_data_ptr()),
                   static_cast<Word*>(output.mutable_data_ptr()));
  });
  return output;
}

at::Tensor Scatter(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                   const at::Tensor& source) {
  const auto axis = CheckScatter(input, dim, index, source);
  const c10::DeviceGuard guard(input.device());
  auto output = input.clone(at::MemoryFormat::Preserve);
  ScatterChecked(output, axis, index, source);
  return output;
}

at::Tensor& ScatterInplace(at::Tensor& input, int64_t dim, const at::Tensor& index,
                           const at::Tensor& source) {
  const auto axis = CheckScatter(input, dim, index, source);
  at::assert_no_internal_overlap(input);
  at::assert_no_overlap(input, index);
  at::assert_no_overlap(input, source);
  const c10::DeviceGuard guard(input.device());
  // Overlap analysis can be inconclusive for non-dense views of the same storage.
  const auto stable_index = index.is_alias_of(input) ? index.clone() : index;
  const auto stable_source = source.is_alias_of(input) ? source.clone() : source;
  ScatterChecked(input, axis, stable_index, stable_source);
  return input;
}

namespace {

at::Tensor ScatterValue(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                        const at::Scalar& value) {
  const auto source = at::full({}, value, input.options()).expand(index.sizes());
  return Scatter(input, dim, index, source);
}

at::Tensor& ScatterValueOut(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                            const at::Scalar& value, at::Tensor& output) {
  CheckTensor(output, input.device(), "scatter");
  TORCH_CHECK(output.scalar_type() == input.scalar_type(), "scatter: out dtype must match self");
  at::assert_no_internal_overlap(output);
  at::assert_no_partial_overlap(output, input);
  at::assert_no_overlap(output, index);
  const c10::DeviceGuard guard(input.device());
  const auto source = at::full({}, value, input.options()).expand(index.sizes());
  const auto axis = CheckScatter(input, dim, index, source);
  at::native::resize_output(output, input.sizes());
  if (!output.is_same(input)) output.copy_(input);
  ScatterChecked(output, axis, index, source);
  return output;
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("scatter.value", ScatterValue);
  m.impl("scatter.value_out", ScatterValueOut);
}

}  // namespace flagos::nvidia

namespace at::native::flagos {
namespace {

__global__ void MsbTruthyFlagsKernel(const bool* __restrict__ mask, int64_t* __restrict__ flags, int64_t n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    flags[i] = mask[i] ? 1 : 0;
  }
}

__global__ void MsbRowsVec16Kernel(
    const uint4* __restrict__ grad_out,
    const bool* __restrict__ row_mask,
    const int64_t* __restrict__ row_offsets,
    uint4* __restrict__ out,
    int64_t num_rows,
    int64_t vecs_per_row,
    int64_t dst_rows) {
  for (int64_t r = blockIdx.x; r < num_rows; r += gridDim.x) {
    if (!row_mask[r]) continue;
    const int64_t dr = row_offsets[r];
    if (dr >= dst_rows) continue;
    const uint4* src_ptr = grad_out + r * vecs_per_row;
    uint4* dst_ptr = out + dr * vecs_per_row;
    for (int64_t v = threadIdx.x; v < vecs_per_row; v += blockDim.x) {
      dst_ptr[v] = src_ptr[v];
    }
  }
}

template <typename T>
__global__ void MsbRowsScalarKernel(
    const T* __restrict__ grad_out,
    const bool* __restrict__ row_mask,
    const int64_t* __restrict__ row_offsets,
    T* __restrict__ out,
    int64_t num_rows,
    int64_t row_elems,
    int64_t dst_rows) {
  for (int64_t r = blockIdx.x; r < num_rows; r += gridDim.x) {
    if (!row_mask[r]) continue;
    const int64_t dr = row_offsets[r];
    if (dr >= dst_rows) continue;
    const T* src_ptr = grad_out + r * row_elems;
    T* dst_ptr = out + dr * row_elems;
    for (int64_t c = threadIdx.x; c < row_elems; c += blockDim.x) {
      dst_ptr[c] = src_ptr[c];
    }
  }
}

template <typename T>
__global__ void MsbGeneralKernel(
    const T* __restrict__ grad_out,
    const int64_t* __restrict__ flags,
    const int64_t* __restrict__ offsets,
    T* __restrict__ out,
    int64_t n,
    int64_t dst_numel) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (flags[i]) {
      const int64_t off = offsets[i];
      if (off < dst_numel) {
        out[off] = grad_out[i];
      }
    }
  }
}

void MsbExclusiveSumAsync(
    const at::Tensor& flags, at::Tensor& offsets, cudaStream_t stream) {
  const int64_t n = flags.numel();
  if (n == 0) return;
  size_t temp_bytes = 0;
  TORCH_CHECK(
      cub::DeviceScan::ExclusiveSum(
          nullptr, temp_bytes,
          flags.const_data_ptr<int64_t>(), offsets.mutable_data_ptr<int64_t>(), n, stream) == cudaSuccess,
      "masked_scatter_backward: cub ExclusiveSum query failed");
  auto temp = at::empty({static_cast<int64_t>(std::max<size_t>(temp_bytes, 1))},
                        flags.options().dtype(at::kByte));
  TORCH_CHECK(
      cub::DeviceScan::ExclusiveSum(
          temp.mutable_data_ptr(), temp_bytes,
          flags.const_data_ptr<int64_t>(), offsets.mutable_data_ptr<int64_t>(), n, stream) == cudaSuccess,
      "masked_scatter_backward: cub ExclusiveSum run failed");
}

at::Tensor MaskedScatterBackwardNvidia(
    const at::Tensor& grad_output,
    const at::Tensor& mask,
    at::IntArrayRef sizes) {
  const c10::DeviceGuard guard(grad_output.device());
  const int64_t numel = c10::multiply_integers(sizes);
  if (numel == 0 || grad_output.numel() == 0 || mask.numel() == 0) {
    return at::zeros(sizes, grad_output.options());
  }
  const auto bool_mask = mask.scalar_type() == at::kBool ? mask : mask.to(at::kBool);
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(grad_output.device().index()));
  constexpr int kT = 256;
  auto blocks_for = [](int64_t n) -> int {
    return static_cast<int>(std::min<int64_t>((n + kT - 1) / kT, 65535));
  };

  // Zero-host-sync row-broadcast fast path.
  const bool mask_last_uniform =
      (bool_mask.dim() == 0) ||
      (bool_mask.size(-1) == 1) ||
      (bool_mask.stride(-1) == 0);
  if (grad_output.dim() >= 2 && mask_last_uniform && grad_output.size(-1) > 1 &&
      bool_mask.dim() <= grad_output.dim() &&
      at::is_expandable_to(bool_mask.sizes(), grad_output.sizes()) &&
      (numel % grad_output.size(-1) == 0)) {
    const int64_t D = grad_output.size(-1);
    auto g = grad_output.contiguous();
    const int64_t R = g.numel() / D;
    const int64_t dst_rows = numel / D;
    at::Tensor m_lead = (bool_mask.dim() > 0) ? bool_mask.select(-1, 0) : bool_mask;
    std::vector<int64_t> row_shape(g.sizes().begin(), g.sizes().end() - 1);
    auto row_mask = m_lead.expand(row_shape).contiguous().view({R});
    auto idx_opts = g.options().dtype(at::kLong);
    auto flags = at::empty({R}, idx_opts);
    MsbTruthyFlagsKernel<<<blocks_for(R), kT, 0, stream>>>(
        row_mask.const_data_ptr<bool>(), flags.mutable_data_ptr<int64_t>(), R);
    auto offsets = at::empty({R}, idx_opts);
    MsbExclusiveSumAsync(flags, offsets, stream);
    auto out = at::zeros({numel}, g.options());
    const int64_t row_bytes = D * static_cast<int64_t>(g.element_size());
    const int blocks = static_cast<int>(std::min<int64_t>(R, 65535));
    if ((row_bytes & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(g.const_data_ptr()) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(out.mutable_data_ptr()) & 15u) == 0) {
      const int64_t vecs = row_bytes >> 4;
      const int threads = (vecs <= 128) ? 128 : 256;
      MsbRowsVec16Kernel<<<blocks, threads, 0, stream>>>(
          static_cast<const uint4*>(g.const_data_ptr()),
          row_mask.const_data_ptr<bool>(),
          offsets.const_data_ptr<int64_t>(),
          static_cast<uint4*>(out.mutable_data_ptr()),
          R, vecs, dst_rows);
    } else {
      AT_DISPATCH_ALL_TYPES_AND3(
          at::kHalf, at::kBFloat16, at::kBool, g.scalar_type(),
          "flagos_nvidia_masked_scatter_bwd_rows", [&] {
            MsbRowsScalarKernel<scalar_t><<<blocks, kT, 0, stream>>>(
                g.const_data_ptr<scalar_t>(),
                row_mask.const_data_ptr<bool>(),
                offsets.const_data_ptr<int64_t>(),
                out.mutable_data_ptr<scalar_t>(),
                R, D, dst_rows);
          });
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "masked_scatter_backward_rows failed");
    return out.view(sizes);
  }

  // Zero-host-sync general fallback.
  auto bcast = at::broadcast_tensors({grad_output, bool_mask});
  auto g = bcast[0].contiguous();
  auto m = bcast[1].contiguous();
  const int64_t n = g.numel();
  auto idx_opts = g.options().dtype(at::kLong);
  auto flags = at::empty({n}, idx_opts);
  MsbTruthyFlagsKernel<<<blocks_for(n), kT, 0, stream>>>(
      m.const_data_ptr<bool>(), flags.mutable_data_ptr<int64_t>(), n);
  auto offsets = at::empty({n}, idx_opts);
  MsbExclusiveSumAsync(flags, offsets, stream);
  auto out = at::zeros({numel}, g.options());
  AT_DISPATCH_ALL_TYPES_AND3(
      at::kHalf, at::kBFloat16, at::kBool, g.scalar_type(),
      "flagos_nvidia_masked_scatter_bwd", [&] {
        MsbGeneralKernel<scalar_t><<<blocks_for(n), kT, 0, stream>>>(
            g.const_data_ptr<scalar_t>(),
            flags.const_data_ptr<int64_t>(),
            offsets.const_data_ptr<int64_t>(),
            out.mutable_data_ptr<scalar_t>(),
            n, numel);
      });
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "masked_scatter_backward failed");
  return out.view(sizes);
}

}  // namespace

REGISTER_IMPL_TO_DISPATCHER(
    MaskedScatterBackwardFn,
    masked_scatter_backward_dispatcher,
    Backend::kNvidia,
    MaskedScatterBackwardNvidia)

}  // namespace at::native::flagos
