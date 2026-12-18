// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "convolution.h"

#include <ATen/Context.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/mm.h>
#include <ATen/ops/addmm.h>
#include <ATen/ops/add.h>
#include <ATen/ops/sum.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/hash.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <flagos.h>

#if defined(FLAGOS_HAVE_NVIDIA_CUDNN)
#include <cudnn.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace flagos::nvidia {
namespace {

template <typename T>
__device__ __forceinline__ float LoadF32(const T* ptr, int64_t idx);
template <>
__device__ __forceinline__ float LoadF32<float>(const float* ptr, int64_t idx) {
  return ptr[idx];
}
template <>
__device__ __forceinline__ float LoadF32<__nv_bfloat16>(const __nv_bfloat16* ptr, int64_t idx) {
  return __bfloat162float(ptr[idx]);
}
template <>
__device__ __forceinline__ float LoadF32<__half>(const __half* ptr, int64_t idx) {
  return __half2float(ptr[idx]);
}

template <typename T>
__device__ __forceinline__ void StoreF32(T* ptr, int64_t idx, float val);
template <>
__device__ __forceinline__ void StoreF32<float>(float* ptr, int64_t idx, float val) {
  ptr[idx] = val;
}
template <>
__device__ __forceinline__ void StoreF32<__nv_bfloat16>(__nv_bfloat16* ptr, int64_t idx, float val) {
  ptr[idx] = __float2bfloat16(val);
}
template <>
__device__ __forceinline__ void StoreF32<__half>(__half* ptr, int64_t idx, float val) {
  ptr[idx] = __float2half(val);
}

template <typename T>
__global__ void DepthwiseConv1dFwdKernel(
    const T* __restrict__ x,
    const T* __restrict__ w,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int64_t N, int64_t C, int64_t L_in, int64_t L_out,
    int64_t K, int64_t pad) {
  const int64_t total = N * C * L_out;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t t_out = idx % L_out;
    const int64_t nc = idx / L_out;
    const int64_t c = nc % C;
    const int64_t x_base = nc * L_in;
    const int64_t w_base = c * K;
    float acc = bias ? LoadF32(bias, c) : 0.0f;
    for (int64_t k = 0; k < K; ++k) {
      const int64_t t_in = t_out - pad + k;
      if (t_in >= 0 && t_in < L_in) {
        acc = fmaf(LoadF32(x, x_base + t_in), LoadF32(w, w_base + k), acc);
      }
    }
    StoreF32(y, idx, acc);
  }
}

template <typename T>
__global__ void DepthwiseConv1dBwdInputKernel(
    const T* __restrict__ dy,
    const T* __restrict__ w,
    T* __restrict__ dx,
    int64_t N, int64_t C, int64_t L_in, int64_t L_out,
    int64_t K, int64_t pad) {
  const int64_t total = N * C * L_in;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t t_in = idx % L_in;
    const int64_t nc = idx / L_in;
    const int64_t c = nc % C;
    const int64_t dy_base = nc * L_out;
    const int64_t w_base = c * K;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
      const int64_t t_out = t_in + pad - k;
      if (t_out >= 0 && t_out < L_out) {
        acc = fmaf(LoadF32(dy, dy_base + t_out), LoadF32(w, w_base + k), acc);
      }
    }
    StoreF32(dx, idx, acc);
  }
}

template <typename T>
__global__ void DepthwiseConv1dBwdWeightKernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    T* __restrict__ dw,
    int64_t N, int64_t C, int64_t L_in, int64_t L_out,
    int64_t K, int64_t pad) {
  const int64_t ck = blockIdx.x;
  const int64_t c = ck / K;
  const int64_t k = ck % K;
  const int64_t total_nt = N * L_out;
  float sum = 0.0f;
  for (int64_t i = threadIdx.x; i < total_nt; i += blockDim.x) {
    const int64_t n = i / L_out;
    const int64_t t_out = i % L_out;
    const int64_t t_in = t_out - pad + k;
    if (t_in >= 0 && t_in < L_in) {
      const int64_t nc = n * C + c;
      sum = fmaf(LoadF32(dy, nc * L_out + t_out), LoadF32(x, nc * L_in + t_in), sum);
    }
  }
  __shared__ float smem[256];
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) smem[threadIdx.x] += smem[threadIdx.x + offset];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    StoreF32(dw, ck, smem[0]);
  }
}

template <typename T>
__global__ void DepthwiseConv1dBwdBiasKernel(
    const T* __restrict__ dy,
    T* __restrict__ db,
    int64_t N, int64_t C, int64_t L_out) {
  const int64_t c = blockIdx.x;
  const int64_t total_nt = N * L_out;
  float sum = 0.0f;
  for (int64_t i = threadIdx.x; i < total_nt; i += blockDim.x) {
    const int64_t n = i / L_out;
    const int64_t t_out = i % L_out;
    sum += LoadF32(dy, (n * C + c) * L_out + t_out);
  }
  __shared__ float smem[256];
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) smem[threadIdx.x] += smem[threadIdx.x + offset];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    StoreF32(db, c, smem[0]);
  }
}

bool IsDepthwiseConv1d(
    const at::Tensor& input,
    const at::Tensor& weight,
    at::IntArrayRef stride,
    at::IntArrayRef dilation,
    bool transposed,
    int64_t groups) {
  if (transposed || input.dim() != 3 || weight.dim() != 3) return false;
  if (stride.size() != 1 || dilation.size() != 1) return false;
  if (stride[0] != 1 || dilation[0] != 1) return false;
  const int64_t C = input.size(1);
  if (groups != C || weight.size(0) != C || weight.size(1) != 1) return false;
  const auto dt = input.scalar_type();
  return (dt == at::kFloat || dt == at::kBFloat16 || dt == at::kHalf) &&
         weight.scalar_type() == dt;
}

template <typename T>
void LaunchDepthwiseFwd(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor* b,
    at::Tensor& y, int64_t pad, cudaStream_t stream) {
  const int64_t N = x.size(0), C = x.size(1), L_in = x.size(2);
  const int64_t K = w.size(2), L_out = y.size(2);
  const int64_t total = N * C * L_out;
  if (total == 0) return;
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
  DepthwiseConv1dFwdKernel<T><<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const T*>(x.const_data_ptr()),
      reinterpret_cast<const T*>(w.const_data_ptr()),
      b ? reinterpret_cast<const T*>(b->const_data_ptr()) : nullptr,
      reinterpret_cast<T*>(y.mutable_data_ptr()),
      N, C, L_in, L_out, K, pad);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "DepthwiseConv1dFwdKernel failed");
}

template <typename T>
void LaunchDepthwiseBwd(
    const at::Tensor& dy, const at::Tensor& x, const at::Tensor& w,
    int64_t pad, std::array<bool, 3> output_mask,
    at::Tensor& dx, at::Tensor& dw, at::Tensor& db, cudaStream_t stream) {
  const int64_t N = x.size(0), C = x.size(1), L_in = x.size(2);
  const int64_t K = w.size(2), L_out = dy.size(2);
  if (output_mask[0]) {
    dx = at::empty(x.sizes(), x.options());
    const int64_t total = N * C * L_in;
    if (total > 0) {
      constexpr int threads = 256;
      const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
      DepthwiseConv1dBwdInputKernel<T><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const T*>(dy.const_data_ptr()),
          reinterpret_cast<const T*>(w.const_data_ptr()),
          reinterpret_cast<T*>(dx.mutable_data_ptr()),
          N, C, L_in, L_out, K, pad);
      TORCH_CHECK(cudaGetLastError() == cudaSuccess, "DepthwiseConv1dBwdInputKernel failed");
    }
  }
  if (output_mask[1]) {
    dw = at::empty(w.sizes(), w.options());
    if (C * K > 0) {
      DepthwiseConv1dBwdWeightKernel<T><<<static_cast<unsigned>(C * K), 256, 0, stream>>>(
          reinterpret_cast<const T*>(dy.const_data_ptr()),
          reinterpret_cast<const T*>(x.const_data_ptr()),
          reinterpret_cast<T*>(dw.mutable_data_ptr()),
          N, C, L_in, L_out, K, pad);
      TORCH_CHECK(cudaGetLastError() == cudaSuccess, "DepthwiseConv1dBwdWeightKernel failed");
    }
  }
  if (output_mask[2]) {
    db = at::empty({C}, x.options());
    if (C > 0) {
      DepthwiseConv1dBwdBiasKernel<T><<<static_cast<unsigned>(C), 256, 0, stream>>>(
          reinterpret_cast<const T*>(dy.const_data_ptr()),
          reinterpret_cast<T*>(db.mutable_data_ptr()),
          N, C, L_out);
      TORCH_CHECK(cudaGetLastError() == cudaSuccess, "DepthwiseConv1dBwdBiasKernel failed");
    }
  }
}

#if defined(FLAGOS_HAVE_NVIDIA_CUDNN)

cudnnDataType_t ToCudnnDtype(at::ScalarType dt) {
  switch (dt) {
    case at::kFloat: return CUDNN_DATA_FLOAT;
    case at::kBFloat16: return CUDNN_DATA_BFLOAT16;
    case at::kHalf: return CUDNN_DATA_HALF;
    default: TORCH_CHECK(false, "Unsupported cuDNN conv dtype: ", dt);
  }
}

struct ConvKey {
  int kind;  // 0=fwd, 1=bwd_data, 2=bwd_filter
  int dtype;
  int deterministic;
  int tf32;
  int groups;
  int nb_dims;
  std::array<int, 5> x_dims{};
  std::array<int, 5> w_dims{};
  std::array<int, 3> pad{};
  std::array<int, 3> stride{};
  std::array<int, 3> dilation{};

  bool operator==(const ConvKey& o) const {
    return kind == o.kind && dtype == o.dtype && deterministic == o.deterministic &&
           tf32 == o.tf32 && groups == o.groups && nb_dims == o.nb_dims &&
           x_dims == o.x_dims && w_dims == o.w_dims &&
           pad == o.pad && stride == o.stride && dilation == o.dilation;
  }
};

struct ConvKeyHash {
  size_t operator()(const ConvKey& k) const {
    size_t h = 0;
    auto mix = [&](int v) { h = c10::hash_combine(h, std::hash<int>{}(v)); };
    mix(k.kind); mix(k.dtype); mix(k.deterministic); mix(k.tf32); mix(k.groups); mix(k.nb_dims);
    for (int v : k.x_dims) mix(v);
    for (int v : k.w_dims) mix(v);
    for (int v : k.pad) mix(v);
    for (int v : k.stride) mix(v);
    for (int v : k.dilation) mix(v);
    return h;
  }
};

struct CudnnConvState {
  CudnnConvState() {
    if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) handle = nullptr;
  }
  ~CudnnConvState() {
    handle = nullptr;
  }
  cudnnHandle_t handle = nullptr;
  cudaStream_t stream = nullptr;
  std::unordered_map<ConvKey, int, ConvKeyHash> algo_cache;
};

CudnnConvState& GetConvState(c10::DeviceIndex device_idx, cudaStream_t stream) {
  static thread_local auto* states = new std::unordered_map<c10::DeviceIndex, CudnnConvState>();
  auto& st = states->try_emplace(device_idx).first->second;
  if (st.handle && st.stream != stream) {
    cudnnSetStream(st.handle, stream);
    st.stream = stream;
  }
  return st;
}

struct TensorDescGuard {
  cudnnTensorDescriptor_t desc = nullptr;
  TensorDescGuard() { cudnnCreateTensorDescriptor(&desc); }
  ~TensorDescGuard() { if (desc) cudnnDestroyTensorDescriptor(desc); }
};
struct FilterDescGuard {
  cudnnFilterDescriptor_t desc = nullptr;
  FilterDescGuard() { cudnnCreateFilterDescriptor(&desc); }
  ~FilterDescGuard() { if (desc) cudnnDestroyFilterDescriptor(desc); }
};
struct ConvDescGuard {
  cudnnConvolutionDescriptor_t desc = nullptr;
  ConvDescGuard() { cudnnCreateConvolutionDescriptor(&desc); }
  ~ConvDescGuard() { if (desc) cudnnDestroyConvolutionDescriptor(desc); }
};

void FillCudnnLayout(
    const at::Tensor& x, const at::Tensor& w,
    at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation,
    int& nb_dims, std::array<int, 5>& x_dims, std::array<int, 5>& w_dims,
    std::array<int, 5>& y_dims, std::array<int, 3>& padA,
    std::array<int, 3>& strideA, std::array<int, 3>& dilationA) {
  const int raw_dim = static_cast<int>(x.dim());
  const bool promote_1d = (raw_dim == 3);
  nb_dims = promote_1d ? 4 : raw_dim;
  x_dims.fill(1); w_dims.fill(1); y_dims.fill(1);
  padA.fill(0); strideA.fill(1); dilationA.fill(1);
  x_dims[0] = static_cast<int>(x.size(0));
  x_dims[1] = static_cast<int>(x.size(1));
  w_dims[0] = static_cast<int>(w.size(0));
  w_dims[1] = static_cast<int>(w.size(1));
  y_dims[0] = x_dims[0];
  y_dims[1] = w_dims[0];
  if (promote_1d) {
    x_dims[2] = 1; x_dims[3] = static_cast<int>(x.size(2));
    w_dims[2] = 1; w_dims[3] = static_cast<int>(w.size(2));
    padA[0] = 0; padA[1] = static_cast<int>(padding[0]);
    strideA[0] = 1; strideA[1] = static_cast<int>(stride[0]);
    dilationA[0] = 1; dilationA[1] = static_cast<int>(dilation[0]);
  } else {
    for (int i = 0; i < raw_dim - 2; ++i) {
      x_dims[2 + i] = static_cast<int>(x.size(2 + i));
      w_dims[2 + i] = static_cast<int>(w.size(2 + i));
      padA[i] = static_cast<int>(padding[i]);
      strideA[i] = static_cast<int>(stride[i]);
      dilationA[i] = static_cast<int>(dilation[i]);
    }
  }
  const int conv_dim = nb_dims - 2;
  for (int i = 0; i < conv_dim; ++i) {
    y_dims[2 + i] = (x_dims[2 + i] + 2 * padA[i] - dilationA[i] * (w_dims[2 + i] - 1) - 1) / strideA[i] + 1;
  }
}

void SetContiguousTensorDesc(cudnnTensorDescriptor_t desc, cudnnDataType_t dt, int nb_dims, const std::array<int, 5>& dims) {
  int strides[5];
  strides[nb_dims - 1] = 1;
  for (int i = nb_dims - 2; i >= 0; --i) strides[i] = strides[i + 1] * dims[i + 1];
  auto st = cudnnSetTensorNdDescriptor(desc, dt, nb_dims, dims.data(), strides);
  TORCH_CHECK(st == CUDNN_STATUS_SUCCESS, "cudnnSetTensorNdDescriptor failed: ", cudnnGetErrorString(st));
}

bool CheckCudnnConvSupport(
    const at::Tensor& input, const at::Tensor& weight,
    bool transposed) {
  if (transposed || !input.device().is_privateuseone() ||
      input.device() != weight.device() ||
      input.dim() < 3 || input.dim() > 5 || input.dim() != weight.dim()) {
    return false;
  }
  const auto dt = input.scalar_type();
  return (dt == at::kFloat || dt == at::kBFloat16 || dt == at::kHalf) &&
         weight.scalar_type() == dt && input.numel() > 0 && weight.numel() > 0;
}

#endif  // FLAGOS_HAVE_NVIDIA_CUDNN

bool IsPatchEmbedGemmConv(
    const at::Tensor& input,
    const at::Tensor& weight,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    bool transposed,
    int64_t groups) {
  if (transposed || groups != 1) return false;
  const int64_t nd = input.dim();
  if (nd < 3 || nd > 5 || weight.dim() != nd) return false;
  if (input.numel() == 0 || weight.numel() == 0) return false;
  const auto dt = input.scalar_type();
  if ((dt != at::kFloat && dt != at::kBFloat16 && dt != at::kHalf) ||
      weight.scalar_type() != dt) return false;
  const int64_t sdims = nd - 2;
  if (static_cast<int64_t>(padding.size()) != sdims ||
      static_cast<int64_t>(dilation.size()) != sdims) return false;
  for (int64_t i = 0; i < sdims; ++i) {
    if (padding[i] != 0 || dilation[i] != 1) return false;
    if (input.size(2 + i) != weight.size(2 + i)) return false;
  }
  return true;
}

}  // namespace

at::Tensor TryConvolution(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    bool transposed,
    at::IntArrayRef output_padding,
    int64_t groups) {
  if (!input.device().is_privateuseone() || input.device() != weight.device()) return {};
  if (bias && bias->defined() && (bias->device() != input.device() || bias->scalar_type() != input.scalar_type())) {
    return {};
  }

  // Fast path 1: Custom CUDA depthwise Conv1D (Qwen3.5 GatedDeltaNet)
  if (IsDepthwiseConv1d(input, weight, stride, dilation, transposed, groups) &&
      padding.size() == 1) {
    const c10::OptionalDeviceGuard guard(input.device());
    auto x = input.contiguous();
    auto w = weight.contiguous();
    at::Tensor b;
    const at::Tensor* b_ptr = nullptr;
    if (bias && bias->defined()) {
      b = bias->contiguous();
      b_ptr = &b;
    }
    const int64_t L_out = x.size(2) + 2 * padding[0] - w.size(2) + 1;
    auto y = at::empty({x.size(0), x.size(1), L_out}, x.options());
    const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
    switch (x.scalar_type()) {
      case at::kFloat: LaunchDepthwiseFwd<float>(x, w, b_ptr, y, padding[0], stream); break;
      case at::kBFloat16: LaunchDepthwiseFwd<__nv_bfloat16>(x, w, b_ptr, y, padding[0], stream); break;
      case at::kHalf: LaunchDepthwiseFwd<__half>(x, w, b_ptr, y, padding[0], stream); break;
      default: return {};
    }
    return y;
  }

  // Fast path 2: Patch-embedding / 1x1x1-output conv via cuBLAS GEMM (handles 5D BF16 ViT conv3d cleanly)
  if (IsPatchEmbedGemmConv(input, weight, padding, dilation, transposed, groups)) {
    const int64_t N = input.size(0);
    const int64_t C_out = weight.size(0);
    const int64_t K = input.numel() / N;
    auto x2 = input.contiguous().reshape({N, K});
    auto w2 = weight.contiguous().reshape({C_out, K});
    at::Tensor y2;
    if (bias && bias->defined()) {
      y2 = at::addmm(bias->contiguous(), x2, w2.t());
    } else {
      y2 = at::mm(x2, w2.t());
    }
    std::vector<int64_t> out_shape(input.dim(), 1);
    out_shape[0] = N;
    out_shape[1] = C_out;
    return y2.reshape(out_shape);
  }


#if defined(FLAGOS_HAVE_NVIDIA_CUDNN)
  if (transposed && input.device().is_privateuseone() &&
      input.device() == weight.device() &&
      input.scalar_type() == weight.scalar_type() &&
      (input.dim() == 4 || input.dim() == 5) &&
      input.dim() == weight.dim() &&
      (input.scalar_type() == at::kFloat || input.scalar_type() == at::kHalf ||
       input.scalar_type() == at::kBFloat16)) {
    const c10::OptionalDeviceGuard guard(input.device());
    const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
    auto& state = GetConvState(input.device().index(), stream);
    if (state.handle) {
      auto x = input.contiguous();
      auto w = weight.contiguous();
      const int nb_dims = static_cast<int>(x.dim());
      const int sp = nb_dims - 2;
      std::array<int, 5> x_dims{1, 1, 1, 1, 1}, w_dims{1, 1, 1, 1, 1}, y_dims{1, 1, 1, 1, 1};
      std::array<int, 3> padA{0, 0, 0}, strideA{1, 1, 1}, dilationA{1, 1, 1};
      x_dims[0] = static_cast<int>(x.size(0));
      x_dims[1] = static_cast<int>(x.size(1));
      w_dims[0] = static_cast<int>(w.size(0));  // C_in
      w_dims[1] = static_cast<int>(w.size(1));  // C_out / groups
      y_dims[0] = x_dims[0];
      y_dims[1] = static_cast<int>(w.size(1) * groups);
      std::vector<int64_t> out_sizes(nb_dims);
      out_sizes[0] = y_dims[0];
      out_sizes[1] = y_dims[1];
      for (int i = 0; i < sp; ++i) {
        const int in_d = static_cast<int>(x.size(2 + i));
        const int k_d = static_cast<int>(w.size(2 + i));
        const int s_d = static_cast<int>(stride[i]);
        const int p_d = static_cast<int>(padding[i]);
        const int d_d = static_cast<int>(dilation[i]);
        const int op_d = (i < static_cast<int>(output_padding.size())) ? static_cast<int>(output_padding[i]) : 0;
        x_dims[2 + i] = in_d;
        w_dims[2 + i] = k_d;
        strideA[i] = s_d;
        padA[i] = p_d;
        dilationA[i] = d_d;
        const int out_d = (in_d - 1) * s_d - 2 * p_d + d_d * (k_d - 1) + op_d + 1;
        y_dims[2 + i] = out_d;
        out_sizes[2 + i] = out_d;
      }
      auto y = at::empty(out_sizes, x.options());
      const auto dt = ToCudnnDtype(x.scalar_type());
      const bool deterministic = at::globalContext().deterministicAlgorithms() ||
                                 at::globalContext().deterministicCuDNN();
      const bool allow_tf32 = at::globalContext().allowTF32CuDNN();
      TensorDescGuard x_desc, y_desc;
      FilterDescGuard w_desc;
      ConvDescGuard conv_desc;
      SetContiguousTensorDesc(x_desc.desc, dt, nb_dims, x_dims);
      SetContiguousTensorDesc(y_desc.desc, dt, nb_dims, y_dims);
      TORCH_CHECK(cudnnSetFilterNdDescriptor(w_desc.desc, dt, CUDNN_TENSOR_NCHW, nb_dims, w_dims.data()) == CUDNN_STATUS_SUCCESS,
                  "cudnnSetFilterNdDescriptor (transposed) failed");
      TORCH_CHECK(cudnnSetConvolutionNdDescriptor(
                      conv_desc.desc, sp, padA.data(), strideA.data(), dilationA.data(),
                      CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT) == CUDNN_STATUS_SUCCESS,
                  "cudnnSetConvolutionNdDescriptor (transposed) failed");
      TORCH_CHECK(cudnnSetConvolutionGroupCount(conv_desc.desc, static_cast<int>(groups)) == CUDNN_STATUS_SUCCESS,
                  "cudnnSetConvolutionGroupCount (transposed) failed");
      const cudnnMathType_t math_type = (x.scalar_type() == at::kFloat && !allow_tf32)
          ? CUDNN_FMA_MATH : CUDNN_TENSOR_OP_MATH;
      cudnnSetConvolutionMathType(conv_desc.desc, math_type);

      // ConvTranspose forward == cuDNN BackwardData (w_desc, x_desc -> y_desc)
      ConvKey key{3, static_cast<int>(x.scalar_type()), deterministic ? 1 : 0, allow_tf32 ? 1 : 0,
                  static_cast<int>(groups), nb_dims, y_dims, w_dims, padA, strideA, dilationA};
      cudnnConvolutionBwdDataAlgo_t algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
      auto it = state.algo_cache.find(key);
      if (it != state.algo_cache.end()) {
        algo = static_cast<cudnnConvolutionBwdDataAlgo_t>(it->second);
      } else {
        int returned = 0;
        cudnnConvolutionBwdDataAlgoPerf_t perfs[8];
        auto st = cudnnGetConvolutionBackwardDataAlgorithm_v7(
            state.handle, w_desc.desc, x_desc.desc, conv_desc.desc, y_desc.desc, 8, &returned, perfs);
        bool found = false;
        if (st == CUDNN_STATUS_SUCCESS) {
          for (int i = 0; i < returned; ++i) {
            if (perfs[i].status == CUDNN_STATUS_SUCCESS &&
                (!deterministic || perfs[i].determinism == CUDNN_DETERMINISTIC)) {
              algo = perfs[i].algo;
              found = true;
              break;
            }
          }
        }
        if (!found) return {};
        if (state.algo_cache.size() >= 256) state.algo_cache.clear();
        state.algo_cache[key] = static_cast<int>(algo);
      }
      size_t ws_bytes = 0;
      TORCH_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
                      state.handle, w_desc.desc, x_desc.desc, conv_desc.desc, y_desc.desc, algo, &ws_bytes) == CUDNN_STATUS_SUCCESS,
                  "cudnnGetConvolutionBackwardDataWorkspaceSize (transposed) failed");
      at::Tensor ws;
      if (ws_bytes > 0) ws = at::empty({static_cast<int64_t>(ws_bytes)}, x.options().dtype(at::kByte));
      const float alpha = 1.0f, beta = 0.0f;
      auto st = cudnnConvolutionBackwardData(
          state.handle, &alpha, w_desc.desc, w.const_data_ptr(),
          x_desc.desc, x.const_data_ptr(), conv_desc.desc, algo,
          ws_bytes ? ws.mutable_data_ptr() : nullptr, ws_bytes,
          &beta, y_desc.desc, y.mutable_data_ptr());
      if (st != CUDNN_STATUS_SUCCESS) return {};
      if (bias && bias->defined()) {
        auto b = bias->contiguous();
        TensorDescGuard b_desc;
        std::array<int, 5> b_dims{1, y_dims[1], 1, 1, 1};
        SetContiguousTensorDesc(b_desc.desc, dt, nb_dims, b_dims);
        const float one = 1.0f;
        TORCH_CHECK(cudnnAddTensor(state.handle, &one, b_desc.desc, b.const_data_ptr(),
                                   &one, y_desc.desc, y.mutable_data_ptr()) == CUDNN_STATUS_SUCCESS,
                    "cudnnAddTensor (transposed) failed");
      }
      return y;
    }
  }
#endif

#if defined(FLAGOS_HAVE_NVIDIA_CUDNN)
  if (!CheckCudnnConvSupport(input, weight, transposed)) return {};
  const c10::OptionalDeviceGuard guard(input.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  auto& state = GetConvState(input.device().index(), stream);
  if (!state.handle) return {};

  auto x = input.contiguous();
  auto w = weight.contiguous();
  int nb_dims = 0;
  std::array<int, 5> x_dims{}, w_dims{}, y_dims{};
  std::array<int, 3> padA{}, strideA{}, dilationA{};
  FillCudnnLayout(x, w, stride, padding, dilation, nb_dims, x_dims, w_dims, y_dims, padA, strideA, dilationA);

  std::vector<int64_t> out_sizes(x.dim());
  out_sizes[0] = y_dims[0];
  out_sizes[1] = y_dims[1];
  if (x.dim() == 3) {
    out_sizes[2] = y_dims[3];
  } else {
    for (int i = 2; i < x.dim(); ++i) out_sizes[i] = y_dims[i];
  }
  auto y = at::empty(out_sizes, x.options());
  const auto dt = ToCudnnDtype(x.scalar_type());
  const bool deterministic = at::globalContext().deterministicAlgorithms() ||
                             at::globalContext().deterministicCuDNN();
  const bool allow_tf32 = at::globalContext().allowTF32CuDNN();

  TensorDescGuard x_desc, y_desc;
  FilterDescGuard w_desc;
  ConvDescGuard conv_desc;
  SetContiguousTensorDesc(x_desc.desc, dt, nb_dims, x_dims);
  SetContiguousTensorDesc(y_desc.desc, dt, nb_dims, y_dims);
  TORCH_CHECK(cudnnSetFilterNdDescriptor(w_desc.desc, dt, CUDNN_TENSOR_NCHW, nb_dims, w_dims.data()) == CUDNN_STATUS_SUCCESS,
              "cudnnSetFilterNdDescriptor failed");
  TORCH_CHECK(cudnnSetConvolutionNdDescriptor(
                  conv_desc.desc, nb_dims - 2, padA.data(), strideA.data(), dilationA.data(),
                  CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT) == CUDNN_STATUS_SUCCESS,
              "cudnnSetConvolutionNdDescriptor failed");
  TORCH_CHECK(cudnnSetConvolutionGroupCount(conv_desc.desc, static_cast<int>(groups)) == CUDNN_STATUS_SUCCESS,
              "cudnnSetConvolutionGroupCount failed");
  const cudnnMathType_t math_type = (x.scalar_type() == at::kFloat && !allow_tf32)
      ? CUDNN_FMA_MATH : CUDNN_TENSOR_OP_MATH;
  cudnnSetConvolutionMathType(conv_desc.desc, math_type);

  ConvKey key{0, static_cast<int>(x.scalar_type()), deterministic ? 1 : 0, allow_tf32 ? 1 : 0,
              static_cast<int>(groups), nb_dims, x_dims, w_dims, padA, strideA, dilationA};
  cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
  auto it = state.algo_cache.find(key);
  if (it != state.algo_cache.end()) {
    algo = static_cast<cudnnConvolutionFwdAlgo_t>(it->second);
  } else {
    int returned = 0;
    cudnnConvolutionFwdAlgoPerf_t perfs[8];
    auto st = cudnnGetConvolutionForwardAlgorithm_v7(
        state.handle, x_desc.desc, w_desc.desc, conv_desc.desc, y_desc.desc, 8, &returned, perfs);
    bool found = false;
    if (st == CUDNN_STATUS_SUCCESS) {
      for (int i = 0; i < returned; ++i) {
        if (perfs[i].status == CUDNN_STATUS_SUCCESS &&
            (!deterministic || perfs[i].determinism == CUDNN_DETERMINISTIC)) {
          algo = perfs[i].algo;
          found = true;
          break;
        }
      }
    }
    if (!found) return {};
    if (state.algo_cache.size() >= 256) state.algo_cache.clear();
    state.algo_cache[key] = static_cast<int>(algo);
  }

  size_t ws_bytes = 0;
  TORCH_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
                  state.handle, x_desc.desc, w_desc.desc, conv_desc.desc, y_desc.desc, algo, &ws_bytes) == CUDNN_STATUS_SUCCESS,
              "cudnnGetConvolutionForwardWorkspaceSize failed");
  at::Tensor ws;
  if (ws_bytes > 0) ws = at::empty({static_cast<int64_t>(ws_bytes)}, x.options().dtype(at::kByte));
  const float alpha = 1.0f, beta = 0.0f;
  auto st = cudnnConvolutionForward(
      state.handle, &alpha, x_desc.desc, x.const_data_ptr(),
      w_desc.desc, w.const_data_ptr(), conv_desc.desc, algo,
      ws_bytes ? ws.mutable_data_ptr() : nullptr, ws_bytes,
      &beta, y_desc.desc, y.mutable_data_ptr());
  if (st != CUDNN_STATUS_SUCCESS) return {};

  if (bias && bias->defined()) {
    auto b = bias->contiguous();
    TensorDescGuard b_desc;
    std::array<int, 5> b_dims{1, y_dims[1], 1, 1, 1};
    SetContiguousTensorDesc(b_desc.desc, dt, nb_dims, b_dims);
    const float one = 1.0f;
    TORCH_CHECK(cudnnAddTensor(state.handle, &one, b_desc.desc, b.const_data_ptr(),
                               &one, y_desc.desc, y.mutable_data_ptr()) == CUDNN_STATUS_SUCCESS,
                "cudnnAddTensor failed");
  }
  return y;
#else
  return {};
#endif
}

bool TryConvolutionBackward(
    const at::Tensor& grad_output,
    const at::Tensor& input,
    const at::Tensor& weight,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    bool transposed,
    at::IntArrayRef output_padding,
    int64_t groups,
    std::array<bool, 3> output_mask,
    std::tuple<at::Tensor, at::Tensor, at::Tensor>& result) {
  if (!input.device().is_privateuseone() ||
      input.device() != weight.device() ||
      input.device() != grad_output.device()) {
    return false;
  }

  // Fast path 1: Custom CUDA depthwise Conv1D backward
  if (IsDepthwiseConv1d(input, weight, stride, dilation, transposed, groups) &&
      padding.size() == 1 && grad_output.scalar_type() == input.scalar_type()) {
    const c10::OptionalDeviceGuard guard(input.device());
    auto dy = grad_output.contiguous();
    auto x = input.contiguous();
    auto w = weight.contiguous();
    at::Tensor dx, dw, db;
    const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
    switch (x.scalar_type()) {
      case at::kFloat: LaunchDepthwiseBwd<float>(dy, x, w, padding[0], output_mask, dx, dw, db, stream); break;
      case at::kBFloat16: LaunchDepthwiseBwd<__nv_bfloat16>(dy, x, w, padding[0], output_mask, dx, dw, db, stream); break;
      case at::kHalf: LaunchDepthwiseBwd<__half>(dy, x, w, padding[0], output_mask, dx, dw, db, stream); break;
      default: return false;
    }
    result = std::make_tuple(std::move(dx), std::move(dw), std::move(db));
    return true;
  }

  // Fast path 2: Patch-embedding / 1x1x1-output conv backward via cuBLAS GEMM
  if (IsPatchEmbedGemmConv(input, weight, padding, dilation, transposed, groups) &&
      grad_output.scalar_type() == input.scalar_type()) {
    const int64_t N = input.size(0);
    const int64_t C_out = weight.size(0);
    const int64_t K = input.numel() / N;
    auto dy2 = grad_output.contiguous().reshape({N, C_out});
    at::Tensor dx, dw, db;
    if (output_mask[0]) {
      auto w2 = weight.contiguous().reshape({C_out, K});
      dx = at::mm(dy2, w2).reshape(input.sizes());
    }
    if (output_mask[1]) {
      auto x2 = input.contiguous().reshape({N, K});
      dw = at::mm(dy2.t(), x2).reshape(weight.sizes());
    }
    if (output_mask[2]) {
      db = dy2.sum(0);
    }
    result = std::make_tuple(std::move(dx), std::move(dw), std::move(db));
    return true;
  }

#if defined(FLAGOS_HAVE_NVIDIA_CUDNN)
  if (!CheckCudnnConvSupport(input, weight, transposed) ||
      grad_output.scalar_type() != input.scalar_type()) {
    return false;
  }
  const c10::OptionalDeviceGuard guard(input.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  auto& state = GetConvState(input.device().index(), stream);
  if (!state.handle) return false;

  auto dy = grad_output.contiguous();
  auto x = input.contiguous();
  auto w = weight.contiguous();
  int nb_dims = 0;
  std::array<int, 5> x_dims{}, w_dims{}, y_dims{};
  std::array<int, 3> padA{}, strideA{}, dilationA{};
  FillCudnnLayout(x, w, stride, padding, dilation, nb_dims, x_dims, w_dims, y_dims, padA, strideA, dilationA);

  const auto dt = ToCudnnDtype(x.scalar_type());
  const bool deterministic = at::globalContext().deterministicAlgorithms() ||
                             at::globalContext().deterministicCuDNN();
  const bool allow_tf32 = at::globalContext().allowTF32CuDNN();

  TensorDescGuard x_desc, y_desc;
  FilterDescGuard w_desc;
  ConvDescGuard conv_desc;
  SetContiguousTensorDesc(x_desc.desc, dt, nb_dims, x_dims);
  SetContiguousTensorDesc(y_desc.desc, dt, nb_dims, y_dims);
  TORCH_CHECK(cudnnSetFilterNdDescriptor(w_desc.desc, dt, CUDNN_TENSOR_NCHW, nb_dims, w_dims.data()) == CUDNN_STATUS_SUCCESS,
              "cudnnSetFilterNdDescriptor failed");
  TORCH_CHECK(cudnnSetConvolutionNdDescriptor(
                  conv_desc.desc, nb_dims - 2, padA.data(), strideA.data(), dilationA.data(),
                  CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT) == CUDNN_STATUS_SUCCESS,
              "cudnnSetConvolutionNdDescriptor failed");
  TORCH_CHECK(cudnnSetConvolutionGroupCount(conv_desc.desc, static_cast<int>(groups)) == CUDNN_STATUS_SUCCESS,
              "cudnnSetConvolutionGroupCount failed");
  const cudnnMathType_t math_type = (x.scalar_type() == at::kFloat && !allow_tf32)
      ? CUDNN_FMA_MATH : CUDNN_TENSOR_OP_MATH;
  cudnnSetConvolutionMathType(conv_desc.desc, math_type);

  at::Tensor dx, dw, db;
  const float alpha = 1.0f, beta = 0.0f;

  if (output_mask[0]) {
    ConvKey key{1, static_cast<int>(x.scalar_type()), deterministic ? 1 : 0, allow_tf32 ? 1 : 0,
                static_cast<int>(groups), nb_dims, x_dims, w_dims, padA, strideA, dilationA};
    cudnnConvolutionBwdDataAlgo_t algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
    auto it = state.algo_cache.find(key);
    if (it != state.algo_cache.end()) {
      algo = static_cast<cudnnConvolutionBwdDataAlgo_t>(it->second);
    } else {
      int returned = 0;
      cudnnConvolutionBwdDataAlgoPerf_t perfs[8];
      auto st = cudnnGetConvolutionBackwardDataAlgorithm_v7(
          state.handle, w_desc.desc, y_desc.desc, conv_desc.desc, x_desc.desc, 8, &returned, perfs);
      bool found = false;
      if (st == CUDNN_STATUS_SUCCESS) {
        for (int i = 0; i < returned; ++i) {
          if (perfs[i].status == CUDNN_STATUS_SUCCESS &&
              (!deterministic || perfs[i].determinism == CUDNN_DETERMINISTIC)) {
            algo = perfs[i].algo;
            found = true;
            break;
          }
        }
      }
      if (!found) return false;
      if (state.algo_cache.size() >= 256) state.algo_cache.clear();
      state.algo_cache[key] = static_cast<int>(algo);
    }
    size_t ws_bytes = 0;
    TORCH_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
                    state.handle, w_desc.desc, y_desc.desc, conv_desc.desc, x_desc.desc, algo, &ws_bytes) == CUDNN_STATUS_SUCCESS,
                "cudnnGetConvolutionBackwardDataWorkspaceSize failed");
    at::Tensor ws;
    if (ws_bytes > 0) ws = at::empty({static_cast<int64_t>(ws_bytes)}, x.options().dtype(at::kByte));
    dx = at::empty(x.sizes(), x.options());
    auto st = cudnnConvolutionBackwardData(
        state.handle, &alpha, w_desc.desc, w.const_data_ptr(),
        y_desc.desc, dy.const_data_ptr(), conv_desc.desc, algo,
        ws_bytes ? ws.mutable_data_ptr() : nullptr, ws_bytes,
        &beta, x_desc.desc, dx.mutable_data_ptr());
    if (st != CUDNN_STATUS_SUCCESS) return false;
  }

  if (output_mask[1]) {
    ConvKey key{2, static_cast<int>(x.scalar_type()), deterministic ? 1 : 0, allow_tf32 ? 1 : 0,
                static_cast<int>(groups), nb_dims, x_dims, w_dims, padA, strideA, dilationA};
    cudnnConvolutionBwdFilterAlgo_t algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
    auto it = state.algo_cache.find(key);
    if (it != state.algo_cache.end()) {
      algo = static_cast<cudnnConvolutionBwdFilterAlgo_t>(it->second);
    } else {
      int returned = 0;
      cudnnConvolutionBwdFilterAlgoPerf_t perfs[8];
      auto st = cudnnGetConvolutionBackwardFilterAlgorithm_v7(
          state.handle, x_desc.desc, y_desc.desc, conv_desc.desc, w_desc.desc, 8, &returned, perfs);
      bool found = false;
      if (st == CUDNN_STATUS_SUCCESS) {
        for (int i = 0; i < returned; ++i) {
          if (perfs[i].status == CUDNN_STATUS_SUCCESS &&
              (!deterministic || perfs[i].determinism == CUDNN_DETERMINISTIC)) {
            algo = perfs[i].algo;
            found = true;
            break;
          }
        }
      }
      if (!found) return false;
      if (state.algo_cache.size() >= 256) state.algo_cache.clear();
      state.algo_cache[key] = static_cast<int>(algo);
    }
    size_t ws_bytes = 0;
    TORCH_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
                    state.handle, x_desc.desc, y_desc.desc, conv_desc.desc, w_desc.desc, algo, &ws_bytes) == CUDNN_STATUS_SUCCESS,
                "cudnnGetConvolutionBackwardFilterWorkspaceSize failed");
    at::Tensor ws;
    if (ws_bytes > 0) ws = at::empty({static_cast<int64_t>(ws_bytes)}, x.options().dtype(at::kByte));
    dw = at::empty(w.sizes(), w.options());
    auto st = cudnnConvolutionBackwardFilter(
        state.handle, &alpha, x_desc.desc, x.const_data_ptr(),
        y_desc.desc, dy.const_data_ptr(), conv_desc.desc, algo,
        ws_bytes ? ws.mutable_data_ptr() : nullptr, ws_bytes,
        &beta, w_desc.desc, dw.mutable_data_ptr());
    if (st != CUDNN_STATUS_SUCCESS) return false;
  }

  if (output_mask[2]) {
    db = at::empty({w.size(0)}, x.options());
    TensorDescGuard db_desc;
    std::array<int, 5> db_dims{1, y_dims[1], 1, 1, 1};
    SetContiguousTensorDesc(db_desc.desc, dt, nb_dims, db_dims);
    auto st = cudnnConvolutionBackwardBias(
        state.handle, &alpha, y_desc.desc, dy.const_data_ptr(),
        &beta, db_desc.desc, db.mutable_data_ptr());
    if (st != CUDNN_STATUS_SUCCESS) return false;
  }

  result = std::make_tuple(std::move(dx), std::move(dw), std::move(db));
  return true;
#else
  return false;
#endif
}

}  // namespace flagos::nvidia
