// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "copy.h"

#include <ATen/ExpandUtils.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/ScalarType.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <flagos.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace flagos::nvidia {
namespace {

constexpr int kCopyMaxDims = 16;

struct FastDivmod32 {
  uint32_t divisor;
  uint32_t multiplier;
  uint32_t shift;

  __host__ static FastDivmod32 Make(uint32_t d) {
    FastDivmod32 fd{d, 0u, 0u};
    if (d <= 1u) {
      fd.divisor = 1u;
      return fd;
    }
    uint32_t l = 0u;
    while ((1ULL << l) < static_cast<uint64_t>(d)) ++l;
    if ((1ULL << l) == static_cast<uint64_t>(d)) {
      fd.multiplier = 0u;
      fd.shift = l;
    } else {
      uint64_t m = ((1ULL << 32) * ((1ULL << l) - d)) / d + 1ULL;
      fd.multiplier = static_cast<uint32_t>(m);
      fd.shift = l - 1u;
    }
    return fd;
  }

  __device__ __forceinline__ uint32_t DivMod(uint32_t n, uint32_t& rem) const {
    if (divisor == 1u) {
      rem = 0u;
      return n;
    }
    if (multiplier == 0u) {
      rem = n & (divisor - 1u);
      return n >> shift;
    }
    uint32_t t = __umulhi(multiplier, n);
    uint32_t q = (t + ((n - t) >> 1)) >> shift;
    rem = n - q * divisor;
    return q;
  }
};

struct StridedCopyDesc {
  int ndim;
  int64_t sizes[kCopyMaxDims];
  int64_t src_strides[kCopyMaxDims];
  int64_t dst_strides[kCopyMaxDims];
};

struct FastNDDesc {
  int ndim;
  FastDivmod32 div[kCopyMaxDims];
  int64_t src_strides[kCopyMaxDims];
  int64_t dst_strides[kCopyMaxDims];
};

template <typename T>
__device__ __forceinline__ double ToDouble(T v) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return static_cast<double>(__bfloat162float(v));
  else if constexpr (std::is_same_v<T, __half>) return static_cast<double>(__half2float(v));
  else return static_cast<double>(v);
}

template <typename T>
__device__ __forceinline__ float ToFloat(T v) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(v);
  else if constexpr (std::is_same_v<T, __half>) return __half2float(v);
  else return static_cast<float>(v);
}

template <typename DstT, typename SrcT>
__device__ __forceinline__ DstT CastElem(SrcT v) {
  if constexpr (std::is_same_v<DstT, SrcT>) {
    return v;
  } else if constexpr (std::is_same_v<DstT, bool>) {
    if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) return __bfloat162float(v) != 0.0f;
    else if constexpr (std::is_same_v<SrcT, __half>) return __half2float(v) != 0.0f;
    else return v != SrcT(0);
  } else if constexpr (std::is_same_v<DstT, __nv_bfloat16>) {
    return __float2bfloat16(ToFloat(v));
  } else if constexpr (std::is_same_v<DstT, __half>) {
    return __float2half(ToFloat(v));
  } else if constexpr (std::is_same_v<DstT, float>) {
    return ToFloat(v);
  } else if constexpr (std::is_same_v<DstT, double>) {
    return ToDouble(v);
  } else if constexpr (std::is_same_v<SrcT, __nv_bfloat16> || std::is_same_v<SrcT, __half>) {
    return static_cast<DstT>(ToFloat(v));
  } else {
    return static_cast<DstT>(v);
  }
}

template <typename SrcT, typename DstT>
__global__ void FlatCastKernel(const SrcT* __restrict__ src, DstT* __restrict__ dst, int64_t n) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    dst[i] = CastElem<DstT, SrcT>(src[i]);
  }
}

template <typename SrcT, typename DstT>
__global__ void StridedCopyKernel(
    const SrcT* __restrict__ src, DstT* __restrict__ dst, int64_t n, StridedCopyDesc desc) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    int64_t rem = i;
    int64_t src_off = 0;
    int64_t dst_off = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.sizes[d];
      const int64_t coord = rem % sz;
      rem /= sz;
      src_off += coord * desc.src_strides[d];
      dst_off += coord * desc.dst_strides[d];
    }
    dst[dst_off] = CastElem<DstT, SrcT>(src[src_off]);
  }
}

template <typename SrcT, typename DstT>
__global__ void StridedCopyFast32Kernel(
    const SrcT* __restrict__ src, DstT* __restrict__ dst, uint32_t n, FastNDDesc desc) {
  const uint32_t step = blockDim.x * gridDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
    uint32_t rem = i;
    int64_t src_off = 0;
    int64_t dst_off = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      uint32_t coord;
      rem = desc.div[d].DivMod(rem, coord);
      src_off += static_cast<int64_t>(coord) * desc.src_strides[d];
      dst_off += static_cast<int64_t>(coord) * desc.dst_strides[d];
    }
    dst[dst_off] = CastElem<DstT, SrcT>(src[src_off]);
  }
}

// Generalized batched 32x32 shared-memory tiled transpose for any pair of dims (ds, dd)
// where src_strides[ds] == 1 and dst_strides[dd] == 1 (supports arbitrary outer dims,
// broadcast src outer dims, and same-dtype or mixed-dtype cast).
template <typename SrcT, typename DstT>
__global__ void TiledTransposeNDKernel(
    const SrcT* __restrict__ src,
    DstT* __restrict__ dst,
    int64_t M,
    int64_t N,
    int64_t src_n_stride,
    int64_t dst_m_stride,
    int64_t outer_total,
    FastNDDesc outer_desc) {
  constexpr int kTile = 32;
  constexpr int kBlockRows = 8;
  __shared__ SrcT smem[kTile][kTile + 1];

  const int64_t m_tile = static_cast<int64_t>(blockIdx.x) * kTile;
  const int64_t n_tile = static_cast<int64_t>(blockIdx.y) * kTile;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;

  for (int64_t o = static_cast<int64_t>(blockIdx.z); o < outer_total; o += gridDim.z) {
    int64_t base_src = 0;
    int64_t base_dst = 0;
    if (outer_desc.ndim > 0) {
      uint32_t rem = static_cast<uint32_t>(o);
      for (int d = outer_desc.ndim - 1; d >= 0; --d) {
        uint32_t coord;
        rem = outer_desc.div[d].DivMod(rem, coord);
        base_src += static_cast<int64_t>(coord) * outer_desc.src_strides[d];
        base_dst += static_cast<int64_t>(coord) * outer_desc.dst_strides[d];
      }
    }

    // Coalesced load along M (src_stride == 1)
    const int64_t m_in = m_tile + tx;
    if (m_in < M) {
      const SrcT* __restrict__ src_base_ptr = src + base_src + m_in;
      #pragma unroll
      for (int k = 0; k < kTile; k += kBlockRows) {
        const int64_t n_in = n_tile + ty + k;
        if (n_in < N) {
          smem[ty + k][tx] = src_base_ptr[n_in * src_n_stride];
        }
      }
    }
    __syncthreads();

    // Coalesced store along N (dst_stride == 1)
    const int64_t n_out = n_tile + tx;
    if (n_out < N) {
      DstT* __restrict__ dst_base_ptr = dst + base_dst + n_out;
      #pragma unroll
      for (int k = 0; k < kTile; k += kBlockRows) {
        const int64_t m_out = m_tile + ty + k;
        if (m_out < M) {
          dst_base_ptr[m_out * dst_m_stride] = CastElem<DstT, SrcT>(smem[tx][ty + k]);
        }
      }
    }
    if (o + gridDim.z < outer_total) {
      __syncthreads();
    }
  }
}

__global__ void FlatCastBF16ToF32Vec4Kernel(
    const uint2* __restrict__ src, float4* __restrict__ dst, int64_t n_vec) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec; i += step) {
    const uint2 v = src[i];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    dst[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
  }
}

__global__ void FlatCastF32ToBF16Vec4Kernel(
    const float4* __restrict__ src, uint2* __restrict__ dst, int64_t n_vec) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec; i += step) {
    const float4 f = src[i];
    const __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(f.x, f.y));
    const __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(f.z, f.w));
    uint2 r;
    r.x = *reinterpret_cast<const unsigned int*>(&p0);
    r.y = *reinterpret_cast<const unsigned int*>(&p1);
    dst[i] = r;
  }
}

template <typename VecT>
__global__ void Copy2DRowVecFastKernel(
    const VecT* __restrict__ src, VecT* __restrict__ dst,
    uint32_t total, FastDivmod32 cols_div, int64_t src_row_stride_vec, int64_t dst_row_stride_vec) {
  const uint32_t step = blockDim.x * gridDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += step) {
    uint32_t c;
    const uint32_t r = cols_div.DivMod(i, c);
    dst[static_cast<int64_t>(r) * dst_row_stride_vec + c] =
        src[static_cast<int64_t>(r) * src_row_stride_vec + c];
  }
}

template <typename VecT>
__global__ void Copy2DRowVecKernel(
    const VecT* __restrict__ src, VecT* __restrict__ dst,
    int64_t rows, int64_t cols_vec, int64_t src_row_stride_vec, int64_t dst_row_stride_vec) {
  const int64_t total = rows * cols_vec;
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step) {
    const int64_t r = i / cols_vec;
    const int64_t c = i - r * cols_vec;
    dst[r * dst_row_stride_vec + c] = src[r * src_row_stride_vec + c];
  }
}

// Fast ND row-vectorized copy with pre-divided strides and FastDivmod32 (zero 64-bit div!)
template <typename VecT>
__global__ void CopyNDRowVecFast32Kernel(
    const VecT* __restrict__ src, VecT* __restrict__ dst,
    uint32_t total_vecs, FastDivmod32 cols_div, FastNDDesc outer_desc) {
  const uint32_t step = blockDim.x * gridDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total_vecs; i += step) {
    uint32_t c;
    uint32_t rem = cols_div.DivMod(i, c);
    int64_t src_off = 0;
    int64_t dst_off = 0;
    for (int d = outer_desc.ndim - 1; d >= 0; --d) {
      uint32_t coord;
      rem = outer_desc.div[d].DivMod(rem, coord);
      src_off += static_cast<int64_t>(coord) * outer_desc.src_strides[d];
      dst_off += static_cast<int64_t>(coord) * outer_desc.dst_strides[d];
    }
    dst[dst_off + c] = src[src_off + c];
  }
}

// Row-per-block ND copy when cols_vec is large: computes outer coords ONCE per block!
template <typename VecT>
__global__ void CopyNDRowBlockFast32Kernel(
    const VecT* __restrict__ src, VecT* __restrict__ dst,
    uint32_t total_rows, uint32_t cols_vec, FastNDDesc outer_desc) {
  for (uint32_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
    uint32_t rem = row;
    int64_t src_off = 0;
    int64_t dst_off = 0;
    for (int d = outer_desc.ndim - 1; d >= 0; --d) {
      uint32_t coord;
      rem = outer_desc.div[d].DivMod(rem, coord);
      src_off += static_cast<int64_t>(coord) * outer_desc.src_strides[d];
      dst_off += static_cast<int64_t>(coord) * outer_desc.dst_strides[d];
    }
    const VecT* __restrict__ srow = src + src_off;
    VecT* __restrict__ drow = dst + dst_off;
    for (uint32_t c = threadIdx.x; c < cols_vec; c += blockDim.x) {
      drow[c] = srow[c];
    }
  }
}

template <typename VecT>
__global__ void CopyNDRowVecKernel(
    const VecT* __restrict__ src, VecT* __restrict__ dst,
    int64_t total_vecs, int64_t cols_vec, int64_t vec_elems, StridedCopyDesc desc) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total_vecs; i += step) {
    int64_t rem = i / cols_vec;
    const int64_t c = i - rem * cols_vec;
    int64_t src_off = 0;
    int64_t dst_off = 0;
    for (int d = desc.ndim - 2; d >= 0; --d) {
      const int64_t sz = desc.sizes[d];
      const int64_t coord = rem % sz;
      rem /= sz;
      src_off += coord * desc.src_strides[d];
      dst_off += coord * desc.dst_strides[d];
    }
    dst[(dst_off / vec_elems) + c] = src[(src_off / vec_elems) + c];
  }
}

// Vectorized non-contiguous row-contiguous BF16 <-> FP32 cast kernels
__global__ void CopyNDRowCastBF16ToF32Vec4Kernel(
    const uint2* __restrict__ src, float4* __restrict__ dst,
    uint32_t total_vecs, FastDivmod32 cols_div, FastNDDesc outer_desc) {
  const uint32_t step = blockDim.x * gridDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total_vecs; i += step) {
    uint32_t c;
    uint32_t rem = cols_div.DivMod(i, c);
    int64_t src_off = 0;
    int64_t dst_off = 0;
    for (int d = outer_desc.ndim - 1; d >= 0; --d) {
      uint32_t coord;
      rem = outer_desc.div[d].DivMod(rem, coord);
      src_off += static_cast<int64_t>(coord) * outer_desc.src_strides[d];
      dst_off += static_cast<int64_t>(coord) * outer_desc.dst_strides[d];
    }
    const uint2 v = src[src_off + c];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    dst[dst_off + c] = make_float4(f0.x, f0.y, f1.x, f1.y);
  }
}

__global__ void CopyNDRowCastF32ToBF16Vec4Kernel(
    const float4* __restrict__ src, uint2* __restrict__ dst,
    uint32_t total_vecs, FastDivmod32 cols_div, FastNDDesc outer_desc) {
  const uint32_t step = blockDim.x * gridDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total_vecs; i += step) {
    uint32_t c;
    uint32_t rem = cols_div.DivMod(i, c);
    int64_t src_off = 0;
    int64_t dst_off = 0;
    for (int d = outer_desc.ndim - 1; d >= 0; --d) {
      uint32_t coord;
      rem = outer_desc.div[d].DivMod(rem, coord);
      src_off += static_cast<int64_t>(coord) * outer_desc.src_strides[d];
      dst_off += static_cast<int64_t>(coord) * outer_desc.dst_strides[d];
    }
    const float4 f = src[src_off + c];
    const __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(f.x, f.y));
    const __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(f.z, f.w));
    uint2 r;
    r.x = *reinterpret_cast<const unsigned int*>(&p0);
    r.y = *reinterpret_cast<const unsigned int*>(&p1);
    dst[dst_off + c] = r;
  }
}

__global__ void Cat2RowVec16Kernel(
    const uint4* __restrict__ s0,
    const uint4* __restrict__ s1,
    uint4* __restrict__ dst,
    int64_t rows, int64_t w0_vec, int64_t w1_vec) {
  const int64_t w_vec = w0_vec + w1_vec;
  const int64_t total = rows * w_vec;
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step) {
    const int64_t r = i / w_vec;
    const int64_t c = i - r * w_vec;
    dst[i] = (c < w0_vec) ? s0[r * w0_vec + c] : s1[r * w1_vec + (c - w0_vec)];
  }
}

template <typename VecT>
bool TryLaunchRowVecCopy(
    const void* src_ptr, void* dst_ptr, int64_t n, int64_t elem_bytes,
    const StridedCopyDesc& desc, cudaStream_t stream) {
  constexpr int64_t vec_bytes = static_cast<int64_t>(sizeof(VecT));
  if (vec_bytes % elem_bytes != 0) return false;
  const int64_t vec_elems = vec_bytes / elem_bytes;
  const int last = desc.ndim - 1;
  const int64_t cols = desc.sizes[last];
  if ((cols % vec_elems) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(src_ptr) & (vec_bytes - 1)) != 0 ||
      (reinterpret_cast<uintptr_t>(dst_ptr) & (vec_bytes - 1)) != 0) {
    return false;
  }
  for (int d = 0; d < last; ++d) {
    if ((desc.src_strides[d] % vec_elems) != 0 || (desc.dst_strides[d] % vec_elems) != 0) {
      return false;
    }
  }
  constexpr int threads = 256;
  const int64_t cols_vec = cols / vec_elems;
  const int64_t total_vecs = n / vec_elems;
  const int64_t total_rows = n / cols;
  if (desc.ndim == 2) {
    const int blocks = static_cast<int>(std::min<int64_t>((total_vecs + threads - 1) / threads, 65535));
    if (total_vecs <= INT32_MAX && cols_vec <= INT32_MAX) {
      Copy2DRowVecFastKernel<VecT><<<blocks, threads, 0, stream>>>(
          static_cast<const VecT*>(src_ptr), static_cast<VecT*>(dst_ptr),
          static_cast<uint32_t>(total_vecs),
          FastDivmod32::Make(static_cast<uint32_t>(cols_vec)),
          desc.src_strides[0] / vec_elems, desc.dst_strides[0] / vec_elems);
    } else {
      Copy2DRowVecKernel<VecT><<<blocks, threads, 0, stream>>>(
          static_cast<const VecT*>(src_ptr), static_cast<VecT*>(dst_ptr),
          desc.sizes[0], cols_vec,
          desc.src_strides[0] / vec_elems, desc.dst_strides[0] / vec_elems);
    }
    return true;
  }

  // Build pre-divided outer FastNDDesc if fits in 32-bit
  bool fits32 = (total_vecs <= INT32_MAX && cols_vec <= INT32_MAX && total_rows <= INT32_MAX);
  for (int d = 0; d < last && fits32; ++d) {
    if (desc.sizes[d] > INT32_MAX) fits32 = false;
  }
  if (fits32) {
    FastNDDesc outer{};
    outer.ndim = last;
    for (int d = 0; d < last; ++d) {
      outer.div[d] = FastDivmod32::Make(static_cast<uint32_t>(desc.sizes[d]));
      outer.src_strides[d] = desc.src_strides[d] / vec_elems;
      outer.dst_strides[d] = desc.dst_strides[d] / vec_elems;
    }
    if (cols_vec >= 64 && total_rows >= 128) {
      const int blocks = static_cast<int>(std::min<int64_t>(total_rows, 65535));
      CopyNDRowBlockFast32Kernel<VecT><<<blocks, threads, 0, stream>>>(
          static_cast<const VecT*>(src_ptr), static_cast<VecT*>(dst_ptr),
          static_cast<uint32_t>(total_rows), static_cast<uint32_t>(cols_vec), outer);
    } else {
      const int blocks = static_cast<int>(std::min<int64_t>((total_vecs + threads - 1) / threads, 65535));
      CopyNDRowVecFast32Kernel<VecT><<<blocks, threads, 0, stream>>>(
          static_cast<const VecT*>(src_ptr), static_cast<VecT*>(dst_ptr),
          static_cast<uint32_t>(total_vecs),
          FastDivmod32::Make(static_cast<uint32_t>(cols_vec)), outer);
    }
    return true;
  }
  const int blocks = static_cast<int>(std::min<int64_t>((total_vecs + threads - 1) / threads, 65535));
  CopyNDRowVecKernel<VecT><<<blocks, threads, 0, stream>>>(
      static_cast<const VecT*>(src_ptr), static_cast<VecT*>(dst_ptr),
      total_vecs, cols_vec, vec_elems, desc);
  return true;
}

template <typename SrcT, typename DstT>
bool TryLaunchTiledTranspose(
    const void* src_ptr, void* dst_ptr, const StridedCopyDesc& desc, cudaStream_t stream) {
  if (desc.ndim < 2) return false;
  // Find dim dd with dst_stride == 1 (prefer innermost) and dim ds != dd with src_stride == 1
  int dd = -1;
  for (int d = desc.ndim - 1; d >= 0; --d) {
    if (desc.dst_strides[d] == 1) {
      dd = d;
      break;
    }
  }
  if (dd < 0) return false;
  int ds = -1;
  int64_t best_m = 0;
  for (int d = desc.ndim - 1; d >= 0; --d) {
    if (d != dd && desc.src_strides[d] == 1 && desc.dst_strides[d] > 0 && desc.sizes[d] > best_m) {
      ds = d;
      best_m = desc.sizes[d];
    }
  }
  if (ds < 0) return false;

  const int64_t M = desc.sizes[ds];
  const int64_t N = desc.sizes[dd];
  if (M < 8 || N < 8 || M * N < 256) return false;
  constexpr int kTile = 32;
  const int64_t gx = (M + kTile - 1) / kTile;
  const int64_t gy = (N + kTile - 1) / kTile;
  if (gx > 65535 || gy > 65535) return false;

  FastNDDesc outer{};
  outer.ndim = 0;
  int64_t outer_total = 1;
  for (int d = 0; d < desc.ndim; ++d) {
    if (d == ds || d == dd) continue;
    if (desc.sizes[d] > INT32_MAX) return false;
    if (outer_total > INT32_MAX / desc.sizes[d]) return false;
    outer.div[outer.ndim] = FastDivmod32::Make(static_cast<uint32_t>(desc.sizes[d]));
    outer.src_strides[outer.ndim] = desc.src_strides[d];
    outer.dst_strides[outer.ndim] = desc.dst_strides[d];
    outer_total *= desc.sizes[d];
    ++outer.ndim;
  }

  const unsigned int gz = static_cast<unsigned int>(std::min<int64_t>(outer_total, 65535));
  dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy), gz);
  dim3 block(32, 8);
  TiledTransposeNDKernel<SrcT, DstT><<<grid, block, 0, stream>>>(
      static_cast<const SrcT*>(src_ptr), static_cast<DstT*>(dst_ptr),
      M, N, desc.src_strides[dd], desc.dst_strides[ds], outer_total, outer);
  return true;
}

template <typename SrcT, typename DstT>
void LaunchTypedCopy(
    const void* src_ptr, void* dst_ptr, int64_t n, bool flat,
    const StridedCopyDesc& desc, cudaStream_t stream) {
  constexpr int threads = 256;
  if (flat) {
    if constexpr (std::is_same_v<SrcT, __nv_bfloat16> && std::is_same_v<DstT, float>) {
      if ((n & 3) == 0 &&
          (reinterpret_cast<uintptr_t>(src_ptr) & 7u) == 0 &&
          (reinterpret_cast<uintptr_t>(dst_ptr) & 15u) == 0) {
        const int64_t nv = n >> 2;
        const int blocks = static_cast<int>(std::min<int64_t>((nv + threads - 1) / threads, 65535));
        FlatCastBF16ToF32Vec4Kernel<<<blocks, threads, 0, stream>>>(
            static_cast<const uint2*>(src_ptr), static_cast<float4*>(dst_ptr), nv);
        return;
      }
    } else if constexpr (std::is_same_v<SrcT, float> && std::is_same_v<DstT, __nv_bfloat16>) {
      if ((n & 3) == 0 &&
          (reinterpret_cast<uintptr_t>(src_ptr) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(dst_ptr) & 7u) == 0) {
        const int64_t nv = n >> 2;
        const int blocks = static_cast<int>(std::min<int64_t>((nv + threads - 1) / threads, 65535));
        FlatCastF32ToBF16Vec4Kernel<<<blocks, threads, 0, stream>>>(
            static_cast<const float4*>(src_ptr), static_cast<uint2*>(dst_ptr), nv);
        return;
      }
    }
    const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
    FlatCastKernel<SrcT, DstT><<<blocks, threads, 0, stream>>>(
        static_cast<const SrcT*>(src_ptr), static_cast<DstT*>(dst_ptr), n);
  } else {
    const int last = desc.ndim - 1;
    // 1. Row-contiguous fast path (same-dtype: 16B/8B/4B/scalar; mixed-dtype: BF16 <-> FP32 Vec4)
    if (last >= 1 && desc.src_strides[last] == 1 && desc.dst_strides[last] == 1) {
      if constexpr (std::is_same_v<SrcT, DstT>) {
        constexpr int64_t elem_bytes = static_cast<int64_t>(sizeof(SrcT));
        if (TryLaunchRowVecCopy<uint4>(src_ptr, dst_ptr, n, elem_bytes, desc, stream)) return;
        if (TryLaunchRowVecCopy<uint2>(src_ptr, dst_ptr, n, elem_bytes, desc, stream)) return;
        if (elem_bytes < 4 && TryLaunchRowVecCopy<uint32_t>(src_ptr, dst_ptr, n, elem_bytes, desc, stream)) return;
        if (TryLaunchRowVecCopy<SrcT>(src_ptr, dst_ptr, n, elem_bytes, desc, stream)) return;
      } else if constexpr (
          (std::is_same_v<SrcT, __nv_bfloat16> && std::is_same_v<DstT, float>) ||
          (std::is_same_v<SrcT, float> && std::is_same_v<DstT, __nv_bfloat16>)) {
        const int64_t cols = desc.sizes[last];
        constexpr uintptr_t src_align = std::is_same_v<SrcT, float> ? 15u : 7u;
        constexpr uintptr_t dst_align = std::is_same_v<DstT, float> ? 15u : 7u;
        const int64_t total_vecs = n >> 2;
        bool ok = ((cols & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(src_ptr) & src_align) == 0) &&
            ((reinterpret_cast<uintptr_t>(dst_ptr) & dst_align) == 0) &&
            (total_vecs <= INT32_MAX) && ((cols >> 2) <= INT32_MAX);
        for (int d = 0; d < last && ok; ++d) {
          if ((desc.src_strides[d] & 3) != 0 || (desc.dst_strides[d] & 3) != 0 || desc.sizes[d] > INT32_MAX) {
            ok = false;
          }
        }
        if (ok) {
          FastNDDesc outer{};
          outer.ndim = last;
          for (int d = 0; d < last; ++d) {
            outer.div[d] = FastDivmod32::Make(static_cast<uint32_t>(desc.sizes[d]));
            outer.src_strides[d] = desc.src_strides[d] >> 2;
            outer.dst_strides[d] = desc.dst_strides[d] >> 2;
          }
          const int blocks = static_cast<int>(std::min<int64_t>((total_vecs + threads - 1) / threads, 65535));
          if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
            CopyNDRowCastBF16ToF32Vec4Kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const uint2*>(src_ptr), static_cast<float4*>(dst_ptr),
                static_cast<uint32_t>(total_vecs),
                FastDivmod32::Make(static_cast<uint32_t>(cols >> 2)), outer);
          } else {
            CopyNDRowCastF32ToBF16Vec4Kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const float4*>(src_ptr), static_cast<uint2*>(dst_ptr),
                static_cast<uint32_t>(total_vecs),
                FastDivmod32::Make(static_cast<uint32_t>(cols >> 2)), outer);
          }
          return;
        }
      }
    }

    // 2. Generalized 32x32 shared-memory tiled transpose (same-dtype or mixed-dtype cast)
    if (TryLaunchTiledTranspose<SrcT, DstT>(src_ptr, dst_ptr, desc, stream)) {
      return;
    }

    // 3. Fast 32-bit divmod strided fallback
    bool fits32 = (n <= INT32_MAX);
    for (int d = 0; d < desc.ndim && fits32; ++d) {
      if (desc.sizes[d] > INT32_MAX) fits32 = false;
    }
    const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
    if (fits32) {
      FastNDDesc fdesc{};
      fdesc.ndim = desc.ndim;
      for (int d = 0; d < desc.ndim; ++d) {
        fdesc.div[d] = FastDivmod32::Make(static_cast<uint32_t>(desc.sizes[d]));
        fdesc.src_strides[d] = desc.src_strides[d];
        fdesc.dst_strides[d] = desc.dst_strides[d];
      }
      StridedCopyFast32Kernel<SrcT, DstT><<<blocks, threads, 0, stream>>>(
          static_cast<const SrcT*>(src_ptr), static_cast<DstT*>(dst_ptr),
          static_cast<uint32_t>(n), fdesc);
      return;
    }
    StridedCopyKernel<SrcT, DstT><<<blocks, threads, 0, stream>>>(
        static_cast<const SrcT*>(src_ptr), static_cast<DstT*>(dst_ptr), n, desc);
  }
}

template <typename SrcT>
bool DispatchDstType(
    at::ScalarType dst_dt, const void* src_ptr, void* dst_ptr, int64_t n,
    bool flat, const StridedCopyDesc& desc, cudaStream_t stream) {
  switch (dst_dt) {
    case at::kFloat:    LaunchTypedCopy<SrcT, float>(src_ptr, dst_ptr, n, flat, desc, stream); return true;
    case at::kBFloat16: LaunchTypedCopy<SrcT, __nv_bfloat16>(src_ptr, dst_ptr, n, flat, desc, stream); return true;
    case at::kHalf:     LaunchTypedCopy<SrcT, __half>(src_ptr, dst_ptr, n, flat, desc, stream); return true;
    case at::kDouble:   LaunchTypedCopy<SrcT, double>(src_ptr, dst_ptr, n, flat, desc, stream); return true;
    case at::kLong:     LaunchTypedCopy<SrcT, int64_t>(src_ptr, dst_ptr, n, flat, desc, stream); return true;
    case at::kInt:      LaunchTypedCopy<SrcT, int32_t>(src_ptr, dst_ptr, n, flat, desc, stream); return true;
    case at::kShort:    LaunchTypedCopy<SrcT, int16_t>(src_ptr, dst_ptr, n, flat, desc, stream); return true;
    case at::kChar:     LaunchTypedCopy<SrcT, int8_t>(src_ptr, dst_ptr, n, flat, desc, stream); return true;
    case at::kByte:     LaunchTypedCopy<SrcT, uint8_t>(src_ptr, dst_ptr, n, flat, desc, stream); return true;
    case at::kBool:     LaunchTypedCopy<SrcT, bool>(src_ptr, dst_ptr, n, flat, desc, stream); return true;
    default: return false;
  }
}

bool DispatchCopyTypes(
    at::ScalarType src_dt, at::ScalarType dst_dt, const void* src_ptr, void* dst_ptr,
    int64_t n, bool flat, const StridedCopyDesc& desc, cudaStream_t stream) {
  switch (src_dt) {
    case at::kFloat:    return DispatchDstType<float>(dst_dt, src_ptr, dst_ptr, n, flat, desc, stream);
    case at::kBFloat16: return DispatchDstType<__nv_bfloat16>(dst_dt, src_ptr, dst_ptr, n, flat, desc, stream);
    case at::kHalf:     return DispatchDstType<__half>(dst_dt, src_ptr, dst_ptr, n, flat, desc, stream);
    case at::kDouble:   return DispatchDstType<double>(dst_dt, src_ptr, dst_ptr, n, flat, desc, stream);
    case at::kLong:     return DispatchDstType<int64_t>(dst_dt, src_ptr, dst_ptr, n, flat, desc, stream);
    case at::kInt:      return DispatchDstType<int32_t>(dst_dt, src_ptr, dst_ptr, n, flat, desc, stream);
    case at::kShort:    return DispatchDstType<int16_t>(dst_dt, src_ptr, dst_ptr, n, flat, desc, stream);
    case at::kChar:     return DispatchDstType<int8_t>(dst_dt, src_ptr, dst_ptr, n, flat, desc, stream);
    case at::kByte:     return DispatchDstType<uint8_t>(dst_dt, src_ptr, dst_ptr, n, flat, desc, stream);
    case at::kBool:     return DispatchDstType<bool>(dst_dt, src_ptr, dst_ptr, n, flat, desc, stream);
    default: return false;
  }
}

bool SupportedDtype(at::ScalarType dt) {
  switch (dt) {
    case at::kFloat: case at::kBFloat16: case at::kHalf: case at::kDouble:
    case at::kLong: case at::kInt: case at::kShort: case at::kChar:
    case at::kByte: case at::kBool:
      return true;
    default:
      return false;
  }
}

}  // namespace

bool TryDeviceCopy(const at::Tensor& src_in, const at::Tensor& dst) {
  if (!src_in.defined() || !dst.defined()) return false;
  if (!src_in.device().is_privateuseone() || src_in.device() != dst.device()) return false;
  if (src_in.layout() != at::kStrided || dst.layout() != at::kStrided) return false;
  if (src_in.is_conj() || src_in.is_neg() || dst.is_conj() || dst.is_neg()) return false;
  if (!SupportedDtype(src_in.scalar_type()) || !SupportedDtype(dst.scalar_type())) return false;
  if (src_in.is_same(dst)) return true;

  const int64_t n = dst.numel();
  if (n == 0) return true;

  at::Tensor src = src_in;
  if (!src.sizes().equals(dst.sizes())) {
    if (!at::is_expandable_to(src.sizes(), dst.sizes())) return false;
    src = src.expand(dst.sizes());
  }

  // Handle aliased storage safely: if identical dense layout, no-op; otherwise stage through a fresh buffer
  // so we never fall back to FlagGems Triton _copy_kernel_kernel_rank_3.
  if (src.storage().data() == dst.storage().data()) {
    const bool identical_dense =
        src.scalar_type() == dst.scalar_type() &&
        src.storage_offset() == dst.storage_offset() &&
        src.strides().equals(dst.strides()) &&
        src.is_non_overlapping_and_dense();
    if (identical_dense) return true;
    auto staged = at::empty(dst.sizes(), dst.options());
    if (!TryDeviceCopy(src, staged)) return false;
    return TryDeviceCopy(staged, dst);
  }

  const c10::OptionalDeviceGuard guard(dst.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(dst.device().index()));

  const bool same_dense =
      ((src.is_contiguous() && dst.is_contiguous()) ||
       (src.is_non_overlapping_and_dense() && dst.is_non_overlapping_and_dense() &&
        src.strides().equals(dst.strides())));

  if (same_dense && src.scalar_type() == dst.scalar_type()) {
    const size_t nbytes = static_cast<size_t>(n) * dst.element_size();
    auto err = cudaMemcpyAsync(
        dst.mutable_data_ptr(), src.const_data_ptr(), nbytes, cudaMemcpyDeviceToDevice, stream);
    TORCH_CHECK(err == cudaSuccess, "NVIDIA TryDeviceCopy cudaMemcpyAsync failed: ", cudaGetErrorString(err));
    return true;
  }

  StridedCopyDesc desc{};
  if (!same_dense) {
    if (dst.dim() > kCopyMaxDims) return false;
    // Sort non-unit dimensions by descending (dst_stride, src_stride) so that the
    // fastest-varying dst dimension (stride == 1) is always innermost (desc.ndim - 1),
    // maximizing coalescing and exposing adjacent dims for coalescing (e.g. preserved-stride clone).
    struct DimTriple {
      int64_t sz;
      int64_t ss;
      int64_t ds;
    };
    DimTriple raw[kCopyMaxDims];
    int raw_n = 0;
    for (int i = 0; i < dst.dim(); ++i) {
      const int64_t sz = dst.size(i);
      if (sz == 1) continue;
      raw[raw_n++] = {sz, src.stride(i), dst.stride(i)};
    }
    // Insertion sort descending by dst_stride, tie-breaking by src_stride descending
    // (so stride==1 ends up at the very end, and if both ds==1, ss==1 ends up last).
    for (int i = 1; i < raw_n; ++i) {
      DimTriple key = raw[i];
      int j = i - 1;
      while (j >= 0 && (raw[j].ds < key.ds || (raw[j].ds == key.ds && raw[j].ss < key.ss))) {
        raw[j + 1] = raw[j];
        --j;
      }
      raw[j + 1] = key;
    }
    // Coalesce adjacent contiguous dimensions.
    int nd = 0;
    for (int i = 0; i < raw_n; ++i) {
      const int64_t sz = raw[i].sz;
      const int64_t ss = raw[i].ss;
      const int64_t ds = raw[i].ds;
      if (nd > 0 &&
          desc.src_strides[nd - 1] == sz * ss &&
          desc.dst_strides[nd - 1] == sz * ds) {
        desc.sizes[nd - 1] *= sz;
        desc.src_strides[nd - 1] = ss;
        desc.dst_strides[nd - 1] = ds;
      } else {
        desc.sizes[nd] = sz;
        desc.src_strides[nd] = ss;
        desc.dst_strides[nd] = ds;
        ++nd;
      }
    }
    if (nd == 0) {
      desc.ndim = 1;
      desc.sizes[0] = 1;
      desc.src_strides[0] = 0;
      desc.dst_strides[0] = 0;
    } else {
      desc.ndim = nd;
    }
  }

  if (!DispatchCopyTypes(src.scalar_type(), dst.scalar_type(),
                         src.const_data_ptr(), dst.mutable_data_ptr(),
                         n, same_dense, desc, stream)) {
    return false;
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryDeviceCopy kernel failed: ", cudaGetErrorString(err));
  return true;
}

at::Tensor TryCat(const at::ITensorListRef& tensors_ref, int64_t dim) {
  auto materialized = tensors_ref.materialize();
  if (materialized.empty()) return {};

  const at::Tensor* ref = nullptr;
  const at::Tensor& first = materialized[0].get();
  at::ScalarType out_dtype = first.scalar_type();
  c10::Device device = first.device();
  if (!device.is_privateuseone()) return {};

  for (const auto& item : materialized) {
    const at::Tensor& t = item.get();
    if (!t.defined() || t.device() != device || t.layout() != at::kStrided ||
        t.is_conj() || t.is_neg() || t.has_names() || !SupportedDtype(t.scalar_type())) {
      return {};
    }
    out_dtype = c10::promoteTypes(out_dtype, t.scalar_type());
    if (!(t.dim() == 1 && t.numel() == 0)) {
      if (!ref) ref = &t;
    }
  }
  if (!SupportedDtype(out_dtype)) return {};
  if (!ref) {
    return at::empty({0}, first.options().dtype(out_dtype));
  }

  const int64_t ndim = ref->dim();
  if (ndim == 0) return {};
  const int64_t wrapped_dim = at::maybe_wrap_dim(dim, ndim);
  std::vector<int64_t> out_sizes(ref->sizes().begin(), ref->sizes().end());
  int64_t cat_size = 0;
  for (const auto& item : materialized) {
    const at::Tensor& t = item.get();
    if (t.dim() == 1 && t.numel() == 0) continue;
    if (t.dim() != ndim) return {};
    for (int64_t d = 0; d < ndim; ++d) {
      if (d != wrapped_dim && t.size(d) != out_sizes[d]) return {};
    }
    cat_size += t.size(wrapped_dim);
  }
  out_sizes[wrapped_dim] = cat_size;
  auto out = at::empty(out_sizes, ref->options().dtype(out_dtype));
  if (out.numel() == 0) return out;

  // Fast fused 1-launch 16-byte vectorized path for 2 contiguous same-dtype tensors on wrapped_dim > 0
  if (wrapped_dim > 0) {
    const at::Tensor* non_empty[2] = {nullptr, nullptr};
    int ne_count = 0;
    for (const auto& item : materialized) {
      const at::Tensor& t = item.get();
      if ((t.dim() == 1 && t.numel() == 0) || t.size(wrapped_dim) == 0) continue;
      if (ne_count < 2) non_empty[ne_count] = &t;
      ++ne_count;
    }
    if (ne_count == 2 &&
        non_empty[0]->is_contiguous() && non_empty[1]->is_contiguous() &&
        non_empty[0]->scalar_type() == out_dtype && non_empty[1]->scalar_type() == out_dtype) {
      const int64_t elem_bytes = out.element_size();
      int64_t rows = 1;
      for (int64_t d = 0; d < wrapped_dim; ++d) rows *= out_sizes[d];
      int64_t inner = 1;
      for (int64_t d = wrapped_dim + 1; d < ndim; ++d) inner *= out_sizes[d];
      const int64_t w0_bytes = non_empty[0]->size(wrapped_dim) * inner * elem_bytes;
      const int64_t w1_bytes = non_empty[1]->size(wrapped_dim) * inner * elem_bytes;
      if ((w0_bytes & 15) == 0 && (w1_bytes & 15) == 0 &&
          (reinterpret_cast<uintptr_t>(non_empty[0]->const_data_ptr()) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(non_empty[1]->const_data_ptr()) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(out.mutable_data_ptr()) & 15u) == 0) {
        const c10::OptionalDeviceGuard guard(out.device());
        const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(out.device().index()));
        const int64_t w0_vec = w0_bytes >> 4;
        const int64_t w1_vec = w1_bytes >> 4;
        const int64_t total_vec = rows * (w0_vec + w1_vec);
        constexpr int threads = 256;
        const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
        Cat2RowVec16Kernel<<<blocks, threads, 0, stream>>>(
            static_cast<const uint4*>(non_empty[0]->const_data_ptr()),
            static_cast<const uint4*>(non_empty[1]->const_data_ptr()),
            static_cast<uint4*>(out.mutable_data_ptr()),
            rows, w0_vec, w1_vec);
        auto err = cudaGetLastError();
        TORCH_CHECK(err == cudaSuccess, "NVIDIA Cat2RowVec16Kernel failed: ", cudaGetErrorString(err));
        return out;
      }
    }
  }

  int64_t offset = 0;
  for (const auto& item : materialized) {
    const at::Tensor& t = item.get();
    if (t.dim() == 1 && t.numel() == 0) continue;
    const int64_t len = t.size(wrapped_dim);
    if (len == 0) continue;
    auto slice = out.narrow(wrapped_dim, offset, len);
    if (!TryDeviceCopy(t, slice)) return {};
    offset += len;
  }
  return out;
}


namespace {

template <typename T>
__global__ void ChunkCatOneTensorKernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int64_t lead_numel,
    int64_t num_chunks,
    int64_t chunk_elems,
    int64_t valid_elems,
    int64_t total_chunk_elems,
    int64_t out_col_offset) {
  const int64_t total = lead_numel * num_chunks * chunk_elems;
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += step) {
    const int64_t e = idx % chunk_elems;
    const int64_t lc = idx / chunk_elems;
    const int64_t c = lc % num_chunks;
    const int64_t l = lc / num_chunks;
    const int64_t src_in_lead = c * chunk_elems + e;
    const int64_t dst_idx = lc * total_chunk_elems + out_col_offset + e;
    if (src_in_lead < valid_elems) {
      dst[dst_idx] = src[l * valid_elems + src_in_lead];
    } else {
      dst[dst_idx] = T(0);
    }
  }
}

template <typename T>
void LaunchChunkCatOne(
    const void* src, void* dst, int64_t lead_numel, int64_t num_chunks,
    int64_t chunk_elems, int64_t valid_elems, int64_t total_chunk_elems,
    int64_t out_col_offset, cudaStream_t stream) {
  const int64_t total = lead_numel * num_chunks * chunk_elems;
  if (total == 0) return;
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
  ChunkCatOneTensorKernel<T><<<blocks, threads, 0, stream>>>(
      static_cast<const T*>(src), static_cast<T*>(dst),
      lead_numel, num_chunks, chunk_elems, valid_elems,
      total_chunk_elems, out_col_offset);
}

bool DispatchChunkCatOne(
    at::ScalarType dt, const void* src, void* dst,
    int64_t lead_numel, int64_t num_chunks, int64_t chunk_elems,
    int64_t valid_elems, int64_t total_chunk_elems, int64_t out_col_offset,
    cudaStream_t stream) {
  switch (dt) {
    case at::kFloat:    LaunchChunkCatOne<float>(src, dst, lead_numel, num_chunks, chunk_elems, valid_elems, total_chunk_elems, out_col_offset, stream); return true;
    case at::kBFloat16: LaunchChunkCatOne<__nv_bfloat16>(src, dst, lead_numel, num_chunks, chunk_elems, valid_elems, total_chunk_elems, out_col_offset, stream); return true;
    case at::kHalf:     LaunchChunkCatOne<__half>(src, dst, lead_numel, num_chunks, chunk_elems, valid_elems, total_chunk_elems, out_col_offset, stream); return true;
    case at::kDouble:   LaunchChunkCatOne<double>(src, dst, lead_numel, num_chunks, chunk_elems, valid_elems, total_chunk_elems, out_col_offset, stream); return true;
    case at::kLong:     LaunchChunkCatOne<int64_t>(src, dst, lead_numel, num_chunks, chunk_elems, valid_elems, total_chunk_elems, out_col_offset, stream); return true;
    case at::kInt:      LaunchChunkCatOne<int32_t>(src, dst, lead_numel, num_chunks, chunk_elems, valid_elems, total_chunk_elems, out_col_offset, stream); return true;
    case at::kShort:    LaunchChunkCatOne<int16_t>(src, dst, lead_numel, num_chunks, chunk_elems, valid_elems, total_chunk_elems, out_col_offset, stream); return true;
    case at::kChar:     LaunchChunkCatOne<int8_t>(src, dst, lead_numel, num_chunks, chunk_elems, valid_elems, total_chunk_elems, out_col_offset, stream); return true;
    case at::kByte:     LaunchChunkCatOne<uint8_t>(src, dst, lead_numel, num_chunks, chunk_elems, valid_elems, total_chunk_elems, out_col_offset, stream); return true;
    case at::kBool:     LaunchChunkCatOne<bool>(src, dst, lead_numel, num_chunks, chunk_elems, valid_elems, total_chunk_elems, out_col_offset, stream); return true;
    default: return false;
  }
}

struct ChunkCatPlan {
  int64_t dim = 0;
  int64_t lead_numel = 1;
  int64_t total_chunk_elems = 0;
  std::vector<int64_t> out_shape;
  std::vector<int64_t> chunk_elems;
  std::vector<int64_t> valid_elems;
  at::ScalarType dtype = at::kFloat;
  c10::Device device = at::kCPU;
};

bool BuildChunkCatPlan(
    at::TensorList tensors, int64_t dim, int64_t num_chunks, ChunkCatPlan& plan) {
  TORCH_CHECK(num_chunks >= 1, "_chunk_cat expects positive num_chunks");
  TORCH_CHECK(!tensors.empty(), "_chunk_cat expects a non-empty input tensor list");
  plan.dtype = tensors[0].scalar_type();
  plan.device = tensors[0].device();
  if (!plan.device.is_privateuseone() || !SupportedDtype(plan.dtype)) return false;

  bool same_ndim = true;
  for (const auto& t : tensors) {
    TORCH_CHECK(t.numel() > 0, "_chunk_cat expects non-empty tensor");
    TORCH_CHECK(t.scalar_type() == plan.dtype, "_chunk_cat expects same dtype");
    TORCH_CHECK(t.device() == plan.device, "_chunk_cat expects same device");
    if (t.layout() != at::kStrided || t.is_conj() || t.is_neg()) return false;
    same_ndim = same_ndim && (t.dim() == tensors[0].dim());
  }
  if (same_ndim) {
    dim = c10::maybe_wrap_dim(dim, tensors[0].dim());
  } else {
    TORCH_CHECK(dim >= 0, "_chunk_cat expects non-negative dim when ndims differ");
    for (const auto& t : tensors) {
      TORCH_CHECK(dim < t.dim(), "_chunk_cat expects dim < ndim");
    }
  }
  plan.dim = dim;
  plan.lead_numel = 1;
  plan.out_shape.clear();
  for (int64_t i = 0; i < dim; ++i) {
    const int64_t s = tensors[0].size(i);
    plan.out_shape.push_back(s);
    plan.lead_numel *= s;
  }
  for (const auto& t : tensors) {
    for (int64_t i = 0; i < dim; ++i) {
      TORCH_CHECK(t.size(i) == plan.out_shape[i], "_chunk_cat leading dims mismatch");
    }
  }

  plan.total_chunk_elems = 0;
  plan.chunk_elems.reserve(tensors.size());
  plan.valid_elems.reserve(tensors.size());
  for (const auto& t : tensors) {
    const int64_t dim_size = t.size(dim);
    int64_t trailing = 1;
    for (int64_t i = dim + 1; i < t.dim(); ++i) trailing *= t.size(i);
    const int64_t padded_dim = ((dim_size + num_chunks - 1) / num_chunks) * num_chunks;
    const int64_t ce = (padded_dim / num_chunks) * trailing;
    const int64_t ve = dim_size * trailing;
    plan.chunk_elems.push_back(ce);
    plan.valid_elems.push_back(ve);
    plan.total_chunk_elems += ce;
  }
  plan.out_shape.push_back(num_chunks);
  plan.out_shape.push_back(plan.total_chunk_elems);
  return true;
}


constexpr int kChunkCatBatchMax = 64;

struct ChunkCatBatchDesc {
  int count;
  const void* srcs[kChunkCatBatchMax];
  int64_t chunk_elems[kChunkCatBatchMax];
  int64_t valid_elems[kChunkCatBatchMax];
  int64_t col_offsets[kChunkCatBatchMax];
  int block_prefix[kChunkCatBatchMax + 1];
};

template <typename T>
__global__ void ChunkCatLead1BatchedKernel(
    ChunkCatBatchDesc desc,
    T* __restrict__ dst,
    int64_t num_chunks,
    int64_t total_chunk_elems) {
  const int bx = static_cast<int>(blockIdx.x);
  // Binary search block_prefix[0..desc.count] to locate tensor slot ti
  int lo = 0;
  int hi = desc.count - 1;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (bx < desc.block_prefix[mid + 1]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  const int ti = lo;
  const int local_bx = bx - desc.block_prefix[ti];
  const int local_grid = desc.block_prefix[ti + 1] - desc.block_prefix[ti];

  const int64_t c = blockIdx.y;
  const int64_t ce = desc.chunk_elems[ti];
  const int64_t ve = desc.valid_elems[ti];
  const int64_t col_off = desc.col_offsets[ti];
  const T* __restrict__ src = static_cast<const T*>(desc.srcs[ti]);
  T* __restrict__ dst_row = dst + c * total_chunk_elems + col_off;
  const int64_t src_base = c * ce;
  const int64_t valid_in_chunk = (src_base < ve) ? ((ve - src_base < ce) ? (ve - src_base) : ce) : 0;

  constexpr int64_t elem_bytes = static_cast<int64_t>(sizeof(T));
  const int64_t step_t = int64_t(blockDim.x) * local_grid;
  const int64_t tid0 = int64_t(local_bx) * blockDim.x + threadIdx.x;

  if constexpr (16 % elem_bytes == 0) {
    constexpr int64_t vec_elems = 16 / elem_bytes;
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(src + src_base);
    const uintptr_t d_addr = reinterpret_cast<uintptr_t>(dst_row);
    if (((s_addr | d_addr) & 15u) == 0 && valid_in_chunk >= vec_elems) {
      const int64_t valid_vecs = valid_in_chunk / vec_elems;
      const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src + src_base);
      uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(dst_row);
      for (int64_t v = tid0; v < valid_vecs; v += step_t) {
        dst_v[v] = src_v[v];
      }
      const int64_t tail_start = valid_vecs * vec_elems;
      for (int64_t e = tail_start + tid0; e < ce; e += step_t) {
        dst_row[e] = (e < valid_in_chunk) ? src[src_base + e] : T(0);
      }
      return;
    }
    // 8-byte aligned fallback (e.g. col_off aligned to 4 BF16 or 2 FP32)
    if constexpr (8 % elem_bytes == 0) {
      constexpr int64_t vec2_elems = 8 / elem_bytes;
      if (((s_addr | d_addr) & 7u) == 0 && valid_in_chunk >= vec2_elems) {
        const int64_t valid_vecs = valid_in_chunk / vec2_elems;
        const uint2* __restrict__ src_v = reinterpret_cast<const uint2*>(src + src_base);
        uint2* __restrict__ dst_v = reinterpret_cast<uint2*>(dst_row);
        for (int64_t v = tid0; v < valid_vecs; v += step_t) {
          dst_v[v] = src_v[v];
        }
        const int64_t tail_start = valid_vecs * vec2_elems;
        for (int64_t e = tail_start + tid0; e < ce; e += step_t) {
          dst_row[e] = (e < valid_in_chunk) ? src[src_base + e] : T(0);
        }
        return;
      }
    }
  }

  for (int64_t e = tid0; e < ce; e += step_t) {
    dst_row[e] = (e < valid_in_chunk) ? src[src_base + e] : T(0);
  }
}

template <typename T>
void LaunchChunkCatLead1Batched(
    ChunkCatBatchDesc desc, void* dst, int64_t num_chunks,
    int64_t total_chunk_elems, cudaStream_t stream) {
  if (desc.count == 0) return;
  constexpr int threads = 256;
  constexpr int64_t elem_bytes = static_cast<int64_t>(sizeof(T));
  constexpr int64_t vec_elems = (16 % elem_bytes == 0) ? (16 / elem_bytes) : 1;
  desc.block_prefix[0] = 0;
  for (int i = 0; i < desc.count; ++i) {
    const int64_t ce_vec = (desc.chunk_elems[i] + vec_elems - 1) / vec_elems;
    const int b = static_cast<int>(std::min<int64_t>(
        std::max<int64_t>(1, (ce_vec + threads * 2 - 1) / (threads * 2)), 256));
    desc.block_prefix[i + 1] = desc.block_prefix[i] + b;
  }
  const int total_bx = desc.block_prefix[desc.count];
  if (total_bx <= 0) return;
  const dim3 grid(static_cast<unsigned int>(total_bx), static_cast<unsigned int>(num_chunks));
  ChunkCatLead1BatchedKernel<T><<<grid, threads, 0, stream>>>(
      desc, static_cast<T*>(dst), num_chunks, total_chunk_elems);
}

bool DispatchChunkCatLead1Batched(
    at::ScalarType dt, const ChunkCatBatchDesc& desc, void* dst,
    int64_t num_chunks, int64_t total_chunk_elems, cudaStream_t stream) {
  switch (dt) {
    case at::kFloat:    LaunchChunkCatLead1Batched<float>(desc, dst, num_chunks, total_chunk_elems, stream); return true;
    case at::kBFloat16: LaunchChunkCatLead1Batched<__nv_bfloat16>(desc, dst, num_chunks, total_chunk_elems, stream); return true;
    case at::kHalf:     LaunchChunkCatLead1Batched<__half>(desc, dst, num_chunks, total_chunk_elems, stream); return true;
    case at::kDouble:   LaunchChunkCatLead1Batched<double>(desc, dst, num_chunks, total_chunk_elems, stream); return true;
    case at::kLong:     LaunchChunkCatLead1Batched<int64_t>(desc, dst, num_chunks, total_chunk_elems, stream); return true;
    case at::kInt:      LaunchChunkCatLead1Batched<int32_t>(desc, dst, num_chunks, total_chunk_elems, stream); return true;
    case at::kShort:    LaunchChunkCatLead1Batched<int16_t>(desc, dst, num_chunks, total_chunk_elems, stream); return true;
    case at::kChar:     LaunchChunkCatLead1Batched<int8_t>(desc, dst, num_chunks, total_chunk_elems, stream); return true;
    case at::kByte:     LaunchChunkCatLead1Batched<uint8_t>(desc, dst, num_chunks, total_chunk_elems, stream); return true;
    case at::kBool:     LaunchChunkCatLead1Batched<bool>(desc, dst, num_chunks, total_chunk_elems, stream); return true;
    default: return false;
  }
}

void ExecuteChunkCatInto(
    at::TensorList tensors, int64_t num_chunks, const ChunkCatPlan& plan, at::Tensor& dst) {
  const c10::OptionalDeviceGuard guard(plan.device);
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(plan.device.index()));
  if (plan.lead_numel == 1 && num_chunks <= 65535) {
    std::vector<at::Tensor> keep_alive;
    keep_alive.reserve(tensors.size());
    int64_t col_offset = 0;
    size_t idx = 0;
    while (idx < tensors.size()) {
      ChunkCatBatchDesc desc{};
      desc.count = 0;
      while (idx < tensors.size() && desc.count < kChunkCatBatchMax) {
        at::Tensor src = tensors[idx].is_contiguous() ? tensors[idx] : tensors[idx].contiguous();
        keep_alive.push_back(src);
        const int slot = desc.count++;
        desc.srcs[slot] = src.const_data_ptr();
        desc.chunk_elems[slot] = plan.chunk_elems[idx];
        desc.valid_elems[slot] = plan.valid_elems[idx];
        desc.col_offsets[slot] = col_offset;
        col_offset += plan.chunk_elems[idx];
        ++idx;
      }
      const bool ok = DispatchChunkCatLead1Batched(
          plan.dtype, desc, dst.mutable_data_ptr(), num_chunks,
          plan.total_chunk_elems, stream);
      TORCH_CHECK(ok, "ChunkCatLead1Batched unsupported dtype");
    }
  } else {
    int64_t col_offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
      at::Tensor src = tensors[i].is_contiguous() ? tensors[i] : tensors[i].contiguous();
      const bool ok = DispatchChunkCatOne(
          plan.dtype, src.const_data_ptr(), dst.mutable_data_ptr(),
          plan.lead_numel, num_chunks, plan.chunk_elems[i], plan.valid_elems[i],
          plan.total_chunk_elems, col_offset, stream);
      TORCH_CHECK(ok, "ChunkCat unsupported dtype");
      col_offset += plan.chunk_elems[i];
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA ChunkCat kernel failed: ", cudaGetErrorString(err));
}

// Multi-tensor batched _foreach_copy_ for contiguous same-shape tensors (F32->BF16, BF16->F32, same-dtype)
constexpr int kForeachCopyMax = 64;

struct ForeachCopyBatch {
  int count;
  const void* srcs[kForeachCopyMax];
  void* dsts[kForeachCopyMax];
  int64_t numels[kForeachCopyMax];
  int block_prefix[kForeachCopyMax + 1];
};

__device__ __forceinline__ int FindBatchSlot(const int* prefix, int count, int bx) {
  int lo = 0;
  int hi = count - 1;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (bx < prefix[mid + 1]) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

__global__ void ForeachCastF32ToBF16Kernel(ForeachCopyBatch b) {
  const int bx = static_cast<int>(blockIdx.x);
  const int ti = FindBatchSlot(b.block_prefix, b.count, bx);
  const int local_bx = bx - b.block_prefix[ti];
  const int local_grid = b.block_prefix[ti + 1] - b.block_prefix[ti];
  const int64_t n = b.numels[ti];
  const float* __restrict__ src = static_cast<const float*>(b.srcs[ti]);
  __nv_bfloat16* __restrict__ dst = static_cast<__nv_bfloat16*>(b.dsts[ti]);
  const int64_t tid0 = int64_t(local_bx) * blockDim.x + threadIdx.x;
  const int64_t step = int64_t(local_grid) * blockDim.x;
  if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
    const int64_t nv = n >> 2;
    const float4* __restrict__ sv = reinterpret_cast<const float4*>(src);
    uint2* __restrict__ dv = reinterpret_cast<uint2*>(dst);
    for (int64_t i = tid0; i < nv; i += step) {
      const float4 f = sv[i];
      const __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(f.x, f.y));
      const __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(f.z, f.w));
      uint2 r;
      r.x = *reinterpret_cast<const unsigned int*>(&p0);
      r.y = *reinterpret_cast<const unsigned int*>(&p1);
      dv[i] = r;
    }
    const int64_t tail = nv << 2;
    for (int64_t i = tail + tid0; i < n; i += step) {
      dst[i] = __float2bfloat16(src[i]);
    }
  } else {
    for (int64_t i = tid0; i < n; i += step) {
      dst[i] = __float2bfloat16(src[i]);
    }
  }
}

__global__ void ForeachCastBF16ToF32Kernel(ForeachCopyBatch b) {
  const int bx = static_cast<int>(blockIdx.x);
  const int ti = FindBatchSlot(b.block_prefix, b.count, bx);
  const int local_bx = bx - b.block_prefix[ti];
  const int local_grid = b.block_prefix[ti + 1] - b.block_prefix[ti];
  const int64_t n = b.numels[ti];
  const __nv_bfloat16* __restrict__ src = static_cast<const __nv_bfloat16*>(b.srcs[ti]);
  float* __restrict__ dst = static_cast<float*>(b.dsts[ti]);
  const int64_t tid0 = int64_t(local_bx) * blockDim.x + threadIdx.x;
  const int64_t step = int64_t(local_grid) * blockDim.x;
  if ((reinterpret_cast<uintptr_t>(src) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
    const int64_t nv = n >> 2;
    const uint2* __restrict__ sv = reinterpret_cast<const uint2*>(src);
    float4* __restrict__ dv = reinterpret_cast<float4*>(dst);
    for (int64_t i = tid0; i < nv; i += step) {
      const uint2 v = sv[i];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
      dv[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    const int64_t tail = nv << 2;
    for (int64_t i = tail + tid0; i < n; i += step) {
      dst[i] = __bfloat162float(src[i]);
    }
  } else {
    for (int64_t i = tid0; i < n; i += step) {
      dst[i] = __bfloat162float(src[i]);
    }
  }
}

__global__ void ForeachCopyBytesKernel(ForeachCopyBatch b) {
  const int bx = static_cast<int>(blockIdx.x);
  const int ti = FindBatchSlot(b.block_prefix, b.count, bx);
  const int local_bx = bx - b.block_prefix[ti];
  const int local_grid = b.block_prefix[ti + 1] - b.block_prefix[ti];
  const int64_t nbytes = b.numels[ti];
  const uint8_t* __restrict__ src = static_cast<const uint8_t*>(b.srcs[ti]);
  uint8_t* __restrict__ dst = static_cast<uint8_t*>(b.dsts[ti]);
  const int64_t tid0 = int64_t(local_bx) * blockDim.x + threadIdx.x;
  const int64_t step = int64_t(local_grid) * blockDim.x;
  if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0) {
    const int64_t nv = nbytes >> 4;
    const uint4* __restrict__ sv = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ dv = reinterpret_cast<uint4*>(dst);
    for (int64_t i = tid0; i < nv; i += step) {
      dv[i] = sv[i];
    }
    const int64_t tail = nv << 4;
    for (int64_t i = tail + tid0; i < nbytes; i += step) {
      dst[i] = src[i];
    }
  } else {
    for (int64_t i = tid0; i < nbytes; i += step) {
      dst[i] = src[i];
    }
  }
}

void FlushForeachCopyBatch(ForeachCopyBatch& b, int mode, cudaStream_t stream) {
  if (b.count == 0) return;
  constexpr int threads = 256;
  b.block_prefix[0] = 0;
  for (int i = 0; i < b.count; ++i) {
    const int64_t work = (mode == 2) ? ((b.numels[i] + 15) >> 4) : ((b.numels[i] + 3) >> 2);
    const int blks = static_cast<int>(std::min<int64_t>(
        std::max<int64_t>(1, (work + threads * 4 - 1) / (threads * 4)), 512));
    b.block_prefix[i + 1] = b.block_prefix[i] + blks;
  }
  const int total_bx = b.block_prefix[b.count];
  if (mode == 0) {
    ForeachCastF32ToBF16Kernel<<<total_bx, threads, 0, stream>>>(b);
  } else if (mode == 1) {
    ForeachCastBF16ToF32Kernel<<<total_bx, threads, 0, stream>>>(b);
  } else {
    ForeachCopyBytesKernel<<<total_bx, threads, 0, stream>>>(b);
  }
  b.count = 0;
}

}  // namespace

at::Tensor TryChunkCat(at::TensorList tensors, int64_t dim, int64_t num_chunks) {
  ChunkCatPlan plan;
  if (!BuildChunkCatPlan(tensors, dim, num_chunks, plan)) return {};
  auto out = at::empty(plan.out_shape, tensors[0].options());
  ExecuteChunkCatInto(tensors, num_chunks, plan, out);
  return out;
}

bool TryChunkCatOut(at::TensorList tensors, int64_t dim, int64_t num_chunks, at::Tensor& out) {
  ChunkCatPlan plan;
  if (!BuildChunkCatPlan(tensors, dim, num_chunks, plan)) return false;
  if (out.device() != plan.device || out.scalar_type() != plan.dtype) return false;
  if (!out.sizes().equals(plan.out_shape)) {
    out.resize_(plan.out_shape);
  }
  if (out.is_contiguous()) {
    ExecuteChunkCatInto(tensors, num_chunks, plan, out);
  } else {
    auto tmp = at::empty(plan.out_shape, out.options());
    ExecuteChunkCatInto(tensors, num_chunks, plan, tmp);
    if (!TryDeviceCopy(tmp, out)) out.copy_(tmp);
  }
  return true;
}

void TryForeachCopyInplace(at::TensorList self, at::TensorList src, bool non_blocking) {
  TORCH_CHECK(self.size() == src.size(),
              "_foreach_copy_: self and src must have the same length, got ",
              self.size(), " and ", src.size());
  if (self.empty()) return;

  ForeachCopyBatch batch{};
  batch.count = 0;
  int cur_mode = -1;
  c10::Device cur_dev(c10::kCPU);
  cudaStream_t cur_stream = nullptr;

  auto flush = [&]() {
    if (batch.count > 0) {
      const c10::OptionalDeviceGuard guard(cur_dev);
      FlushForeachCopyBatch(batch, cur_mode, cur_stream);
    }
  };

  for (size_t i = 0; i < self.size(); ++i) {
    const at::Tensor& d = self[i];
    const at::Tensor& s = src[i];
    const bool eligible =
        d.defined() && s.defined() &&
        d.device().is_privateuseone() && s.device() == d.device() &&
        d.layout() == at::kStrided && s.layout() == at::kStrided &&
        !d.is_conj() && !d.is_neg() && !s.is_conj() && !s.is_neg() &&
        d.sizes().equals(s.sizes()) &&
        d.storage().data() != s.storage().data() &&
        ((d.is_contiguous() && s.is_contiguous()) ||
         (d.is_non_overlapping_and_dense() && s.is_non_overlapping_and_dense() &&
          d.strides().equals(s.strides())));
    int mode = -1;
    int64_t payload = 0;
    if (eligible && d.numel() > 0) {
      if (s.scalar_type() == at::kFloat && d.scalar_type() == at::kBFloat16) {
        mode = 0;
        payload = d.numel();
      } else if (s.scalar_type() == at::kBFloat16 && d.scalar_type() == at::kFloat) {
        mode = 1;
        payload = d.numel();
      } else if (s.scalar_type() == d.scalar_type() && SupportedDtype(d.scalar_type())) {
        mode = 2;
        payload = d.numel() * d.element_size();
      }
    }
    if (mode >= 0) {
      if (batch.count > 0 && (mode != cur_mode || d.device() != cur_dev || batch.count == kForeachCopyMax)) {
        flush();
      }
      if (batch.count == 0) {
        cur_mode = mode;
        cur_dev = d.device();
        cur_stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(cur_dev.index()));
      }
      const int slot = batch.count++;
      batch.srcs[slot] = s.const_data_ptr();
      batch.dsts[slot] = d.mutable_data_ptr();
      batch.numels[slot] = payload;
    } else {
      flush();
      if (!TryDeviceCopy(s, d)) {
        d.copy_(s, non_blocking);
      }
    }
  }
  flush();
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryForeachCopyInplace kernel failed: ", cudaGetErrorString(err));
}


namespace {
template <typename T>
__global__ void StridedZeroKernel(T* __restrict__ dst, int64_t n, StridedCopyDesc desc) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    int64_t rem = i;
    int64_t off = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.sizes[d];
      const int64_t coord = rem % sz;
      rem /= sz;
      off += coord * desc.dst_strides[d];
    }
    dst[off] = T(0);
  }
}

template <typename T>
void LaunchStridedZero(void* dst, int64_t n, const StridedCopyDesc& desc, cudaStream_t stream) {
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  StridedZeroKernel<T><<<blocks, threads, 0, stream>>>(static_cast<T*>(dst), n, desc);
}
}  // namespace

bool TryZeroInplace(at::Tensor& self) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided) {
    return false;
  }
  const int64_t n = self.numel();
  if (n == 0) return true;
  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  if (self.is_non_overlapping_and_dense()) {
    const size_t nbytes = static_cast<size_t>(n) * self.element_size();
    auto err = cudaMemsetAsync(self.mutable_data_ptr(), 0, nbytes, stream);
    TORCH_CHECK(err == cudaSuccess, "NVIDIA TryZeroInplace cudaMemsetAsync failed: ", cudaGetErrorString(err));
    return true;
  }
  if (self.dim() > kCopyMaxDims || !SupportedDtype(self.scalar_type())) return false;
  StridedCopyDesc desc{};
  int nd = 0;
  for (int i = 0; i < self.dim(); ++i) {
    const int64_t sz = self.size(i);
    if (sz == 1) continue;
    desc.sizes[nd] = sz;
    desc.dst_strides[nd] = self.stride(i);
    ++nd;
  }
  if (nd == 0) { desc.ndim = 1; desc.sizes[0] = 1; desc.dst_strides[0] = 0; }
  else { desc.ndim = nd; }
  void* ptr = self.mutable_data_ptr();
  switch (self.scalar_type()) {
    case at::kFloat:    LaunchStridedZero<float>(ptr, n, desc, stream); break;
    case at::kBFloat16: LaunchStridedZero<__nv_bfloat16>(ptr, n, desc, stream); break;
    case at::kHalf:     LaunchStridedZero<__half>(ptr, n, desc, stream); break;
    case at::kDouble:   LaunchStridedZero<double>(ptr, n, desc, stream); break;
    case at::kLong:     LaunchStridedZero<int64_t>(ptr, n, desc, stream); break;
    case at::kInt:      LaunchStridedZero<int32_t>(ptr, n, desc, stream); break;
    case at::kShort:    LaunchStridedZero<int16_t>(ptr, n, desc, stream); break;
    case at::kChar:     LaunchStridedZero<int8_t>(ptr, n, desc, stream); break;
    case at::kByte:     LaunchStridedZero<uint8_t>(ptr, n, desc, stream); break;
    case at::kBool:     LaunchStridedZero<bool>(ptr, n, desc, stream); break;
    default: return false;
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryZeroInplace strided kernel failed: ", cudaGetErrorString(err));
  return true;
}

namespace {
template <typename T>
__global__ void ContiguousFillKernel(T* __restrict__ dst, int64_t n, T val) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    dst[i] = val;
  }
}

template <typename T>
__global__ void StridedFillKernel(T* __restrict__ dst, int64_t n, StridedCopyDesc desc, T val) {
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    int64_t rem = i;
    int64_t off = 0;
    for (int d = desc.ndim - 1; d >= 0; --d) {
      const int64_t sz = desc.sizes[d];
      const int64_t coord = rem % sz;
      rem /= sz;
      off += coord * desc.dst_strides[d];
    }
    dst[off] = val;
  }
}

template <typename T>
void LaunchFill(void* dst, int64_t n, bool dense, const StridedCopyDesc& desc, T val, cudaStream_t stream) {
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  if (dense) {
    ContiguousFillKernel<T><<<blocks, threads, 0, stream>>>(static_cast<T*>(dst), n, val);
  } else {
    StridedFillKernel<T><<<blocks, threads, 0, stream>>>(static_cast<T*>(dst), n, desc, val);
  }
}
}  // namespace

bool TryFillScalar(at::Tensor& self, const c10::Scalar& value) {
  if (!self.defined() || !self.device().is_privateuseone() || self.layout() != at::kStrided ||
      value.isComplex()) {
    return false;
  }
  const int64_t n = self.numel();
  if (n == 0) return true;
  if (!value.isBoolean() && value.toDouble() == 0.0) {
    return TryZeroInplace(self);
  }
  if (!SupportedDtype(self.scalar_type())) return false;
  const bool dense = self.is_non_overlapping_and_dense();
  StridedCopyDesc desc{};
  if (!dense) {
    if (self.dim() > kCopyMaxDims) return false;
    int nd = 0;
    for (int i = 0; i < self.dim(); ++i) {
      const int64_t sz = self.size(i);
      if (sz == 1) continue;
      desc.sizes[nd] = sz;
      desc.dst_strides[nd] = self.stride(i);
      ++nd;
    }
    if (nd == 0) { desc.ndim = 1; desc.sizes[0] = 1; desc.dst_strides[0] = 0; }
    else { desc.ndim = nd; }
  }
  const c10::OptionalDeviceGuard guard(self.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(self.device().index()));
  void* ptr = self.mutable_data_ptr();
  switch (self.scalar_type()) {
    case at::kFloat:    LaunchFill<float>(ptr, n, dense, desc, value.to<float>(), stream); break;
    case at::kBFloat16: LaunchFill<__nv_bfloat16>(ptr, n, dense, desc, __float2bfloat16(value.to<float>()), stream); break;
    case at::kHalf:     LaunchFill<__half>(ptr, n, dense, desc, __float2half(value.to<float>()), stream); break;
    case at::kDouble:   LaunchFill<double>(ptr, n, dense, desc, value.to<double>(), stream); break;
    case at::kLong:     LaunchFill<int64_t>(ptr, n, dense, desc, value.to<int64_t>(), stream); break;
    case at::kInt:      LaunchFill<int32_t>(ptr, n, dense, desc, value.to<int32_t>(), stream); break;
    case at::kShort:    LaunchFill<int16_t>(ptr, n, dense, desc, value.to<int16_t>(), stream); break;
    case at::kChar:     LaunchFill<int8_t>(ptr, n, dense, desc, value.to<int8_t>(), stream); break;
    case at::kByte:     LaunchFill<uint8_t>(ptr, n, dense, desc, value.to<uint8_t>(), stream); break;
    case at::kBool:     LaunchFill<bool>(ptr, n, dense, desc, value.to<bool>(), stream); break;
    default: return false;
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryFillScalar kernel failed: ", cudaGetErrorString(err));
  return true;
}


namespace {

template <typename OutT>
__global__ void BoolMaskToPaddedBiasKernel(
    const bool* __restrict__ mask,
    OutT* __restrict__ out,
    int64_t b0, int64_t b1,
    int64_t m_sq, int64_t m_sk,
    int64_t sq, int64_t sk,
    int64_t sq_pad, int64_t sk_pad) {
  const int64_t total = b0 * b1 * sq_pad * sk_pad;
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  const float neg_inf = -INFINITY;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += step) {
    const int64_t j = idx % sk_pad;
    int64_t rem = idx / sk_pad;
    const int64_t i = rem % sq_pad;
    rem /= sq_pad;
    const int64_t h = rem % b1;
    const int64_t b = rem / b1;

    float v = neg_inf;
    if (i < sq && j < sk) {
      const int64_t mi = (m_sq == 1) ? 0 : i;
      const int64_t mj = (m_sk == 1) ? 0 : j;
      const bool keep = mask[((b * b1 + h) * m_sq + mi) * m_sk + mj];
      v = keep ? 0.0f : neg_inf;
    } else if (i >= sq && j == 0) {
      v = 0.0f;
    }
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
      out[idx] = __float2bfloat16(v);
    } else if constexpr (std::is_same_v<OutT, __half>) {
      out[idx] = __float2half(v);
    } else {
      out[idx] = static_cast<OutT>(v);
    }
  }
}

template <typename SrcT, typename OutT>
__global__ void FloatMaskToPaddedBiasKernel(
    const SrcT* __restrict__ mask,
    OutT* __restrict__ out,
    int64_t b0, int64_t b1,
    int64_t m_sq, int64_t m_sk,
    int64_t sq, int64_t sk,
    int64_t sq_pad, int64_t sk_pad) {
  const int64_t total = b0 * b1 * sq_pad * sk_pad;
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  const float neg_inf = -INFINITY;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += step) {
    const int64_t j = idx % sk_pad;
    int64_t rem = idx / sk_pad;
    const int64_t i = rem % sq_pad;
    rem /= sq_pad;
    const int64_t h = rem % b1;
    const int64_t b = rem / b1;

    float v = neg_inf;
    if (i < sq && j < sk) {
      const int64_t mi = (m_sq == 1) ? 0 : i;
      const int64_t mj = (m_sk == 1) ? 0 : j;
      v = ToFloat(mask[((b * b1 + h) * m_sq + mi) * m_sk + mj]);
    } else if (i >= sq && j == 0) {
      v = 0.0f;
    }
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
      out[idx] = __float2bfloat16(v);
    } else if constexpr (std::is_same_v<OutT, __half>) {
      out[idx] = __float2half(v);
    } else {
      out[idx] = static_cast<OutT>(v);
    }
  }
}

}  // namespace

at::Tensor TryBuildPaddedBias(
    const at::Tensor& mask_4d,
    at::ScalarType out_dtype,
    int64_t sq, int64_t sk,
    int64_t sq_pad, int64_t sk_pad) {
  if (!mask_4d.defined() || !mask_4d.device().is_privateuseone() || mask_4d.dim() != 4) {
    return {};
  }
  if (out_dtype != at::kBFloat16 && out_dtype != at::kHalf && out_dtype != at::kFloat) {
    return {};
  }
  const int64_t b0 = mask_4d.size(0), b1 = mask_4d.size(1);
  const int64_t m_sq = mask_4d.size(2), m_sk = mask_4d.size(3);
  if ((m_sq != 1 && m_sq != sq) || (m_sk != 1 && m_sk != sk)) return {};

  const c10::OptionalDeviceGuard guard(mask_4d.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(mask_4d.device().index()));
  auto m = mask_4d.is_contiguous() ? mask_4d : mask_4d.contiguous();
  auto out = at::empty({b0, b1, sq_pad, sk_pad}, mask_4d.options().dtype(out_dtype));
  const int64_t total = out.numel();
  if (total == 0) return out;

  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
  if (m.scalar_type() == at::kBool) {
    if (out_dtype == at::kBFloat16) {
      BoolMaskToPaddedBiasKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          static_cast<const bool*>(m.const_data_ptr()),
          static_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
          b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
    } else if (out_dtype == at::kHalf) {
      BoolMaskToPaddedBiasKernel<__half><<<blocks, threads, 0, stream>>>(
          static_cast<const bool*>(m.const_data_ptr()),
          static_cast<__half*>(out.mutable_data_ptr()),
          b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
    } else {
      BoolMaskToPaddedBiasKernel<float><<<blocks, threads, 0, stream>>>(
          static_cast<const bool*>(m.const_data_ptr()),
          static_cast<float*>(out.mutable_data_ptr()),
          b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
    }
  } else if (m.scalar_type() == at::kBFloat16 && out_dtype == at::kBFloat16) {
    FloatMaskToPaddedBiasKernel<__nv_bfloat16, __nv_bfloat16><<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(m.const_data_ptr()),
        static_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
        b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
  } else if (m.scalar_type() == at::kFloat && out_dtype == at::kBFloat16) {
    FloatMaskToPaddedBiasKernel<float, __nv_bfloat16><<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(m.const_data_ptr()),
        static_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
        b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
  } else if (m.scalar_type() == at::kHalf && out_dtype == at::kHalf) {
    FloatMaskToPaddedBiasKernel<__half, __half><<<blocks, threads, 0, stream>>>(
        static_cast<const __half*>(m.const_data_ptr()),
        static_cast<__half*>(out.mutable_data_ptr()),
        b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
  } else if (m.scalar_type() == at::kFloat && out_dtype == at::kHalf) {
    FloatMaskToPaddedBiasKernel<float, __half><<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(m.const_data_ptr()),
        static_cast<__half*>(out.mutable_data_ptr()),
        b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
  } else {
    return {};
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryBuildPaddedBias failed: ", cudaGetErrorString(err));
  return out;
}


template <typename T>
__global__ void PadSeqDim4DKernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int64_t bh,
    int64_t s_src,
    int64_t s_dst,
    int64_t d,
    int64_t s_stride_bh,
    int64_t s_stride_s,
    int64_t s_stride_d) {
  const int64_t total = bh * s_dst * d;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t sd = s_dst * d;
  for (int64_t idx = idx0; idx < total; idx += step) {
    const int64_t bh_i = idx / sd;
    const int64_t rem = idx - bh_i * sd;
    const int64_t s_i = rem / d;
    const int64_t d_i = rem - s_i * d;
    if (s_i < s_src) {
      dst[idx] = src[bh_i * s_stride_bh + s_i * s_stride_s + d_i * s_stride_d];
    } else {
      dst[idx] = T{};
    }
  }
}

__global__ void PadSeqDim4DVec16Kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int64_t bh,
    int64_t s_src,
    int64_t s_dst,
    int64_t d_vec,
    int64_t s_stride_bh_vec,
    int64_t s_stride_s_vec) {
  const int64_t total = bh * s_dst * d_vec;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t sd = s_dst * d_vec;
  const uint4 zero_v{0u, 0u, 0u, 0u};
  for (int64_t idx = idx0; idx < total; idx += step) {
    const int64_t bh_i = idx / sd;
    const int64_t rem = idx - bh_i * sd;
    const int64_t s_i = rem / d_vec;
    const int64_t dv_i = rem - s_i * d_vec;
    if (s_i < s_src) {
      dst[idx] = src[bh_i * s_stride_bh_vec + s_i * s_stride_s_vec + dv_i];
    } else {
      dst[idx] = zero_v;
    }
  }
}

at::Tensor TryPadSeqDim(const at::Tensor& x, int64_t target_s) {
  if (!x.defined() || x.dim() != 4 || !x.device().is_privateuseone() ||
      x.layout() != at::kStrided || x.is_neg() || x.has_names()) {
    return {};
  }
  const int64_t b = x.size(0), h = x.size(1), s_src = x.size(2), d = x.size(3);
  if (s_src == target_s) {
    return x.is_contiguous() ? x : x.contiguous();
  }
  if (target_s < s_src) return {};
  const auto dt = x.scalar_type();
  if (dt != at::kBFloat16 && dt != at::kHalf && dt != at::kFloat) return {};
  const c10::OptionalDeviceGuard guard(x.device());
  auto out = at::empty({b, h, target_s, d}, x.options());
  const int64_t total = out.numel();
  if (total == 0) return out;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  // Ensure [B, H] dimensions are collapsible into BH (contiguous across B and H, or make contiguous if B stride != H*h_stride)
  at::Tensor src = x;
  if (b > 1 && src.stride(0) != h * src.stride(1)) {
    src = x.contiguous();
  }
  const int64_t bh = b * h;
  const int64_t es = src.element_size();
  const int64_t st_bh = (h > 1) ? src.stride(1) : src.stride(0);
  const int64_t st_s = src.stride(2);
  const int64_t st_d = src.stride(3);
  constexpr int threads = 256;
  // Fast 16-byte vectorized path when D is contiguous and 16-byte aligned.
  const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src.const_data_ptr());
  const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  if (st_d == 1 && ((d * es) % 16 == 0) && ((st_s * es) % 16 == 0) &&
      ((st_bh * es) % 16 == 0) && (src_addr % 16 == 0) && (dst_addr % 16 == 0)) {
    const int64_t elems_per_vec = 16 / es;
    const int64_t d_vec = d / elems_per_vec;
    const int64_t total_vec = bh * target_s * d_vec;
    const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
    PadSeqDim4DVec16Kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src.const_data_ptr()),
        reinterpret_cast<uint4*>(out.mutable_data_ptr()),
        bh, s_src, target_s, d_vec, st_bh / elems_per_vec, st_s / elems_per_vec);
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
    if (dt == at::kBFloat16) {
      PadSeqDim4DKernel<uint16_t><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(src.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          bh, s_src, target_s, d, st_bh, st_s, st_d);
    } else if (dt == at::kHalf) {
      PadSeqDim4DKernel<uint16_t><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(src.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          bh, s_src, target_s, d, st_bh, st_s, st_d);
    } else {
      PadSeqDim4DKernel<uint32_t><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint32_t*>(src.const_data_ptr()),
          reinterpret_cast<uint32_t*>(out.mutable_data_ptr()),
          bh, s_src, target_s, d, st_bh, st_s, st_d);
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryPadSeqDim failed: ", cudaGetErrorString(err));
  return out;
}

namespace {

template <typename ElemT>
__global__ void ShiftPadSeq4DKernel(
    const ElemT* __restrict__ src,
    ElemT* __restrict__ dst,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ lens,
    int64_t b_sz, int64_t h_sz, int64_t s_src, int64_t s_dst, int64_t d_sz,
    int64_t st_b, int64_t st_h, int64_t st_s) {
  const int64_t total = b_sz * h_sz * s_dst * d_sz;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t sd = s_dst * d_sz;
  const int64_t hsd = h_sz * sd;
  const ElemT zero_v{};
  for (int64_t idx = idx0; idx < total; idx += step) {
    const int64_t b = idx / hsd;
    int64_t rem = idx - b * hsd;
    const int64_t h = rem / sd;
    rem -= h * sd;
    const int64_t s = rem / d_sz;
    const int64_t d = rem - s * d_sz;
    const int64_t len_b = lens ? static_cast<int64_t>(lens[b]) : s_src;
    const int64_t off_b = offsets ? static_cast<int64_t>(offsets[b]) : 0;
    if (s < len_b && (off_b + s) < s_src) {
      dst[idx] = src[b * st_b + h * st_h + (off_b + s) * st_s + d];
    } else {
      dst[idx] = zero_v;
    }
  }
}

template <typename ElemT, bool TransposeBshd>
__global__ void UnshiftSeq4DKernel(
    const ElemT* __restrict__ src,
    ElemT* __restrict__ dst,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ lens,
    int64_t b_sz, int64_t h_sz, int64_t s_pad, int64_t s_orig, int64_t d_sz) {
  const int64_t total = b_sz * h_sz * s_orig * d_sz;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const ElemT zero_v{};
  for (int64_t idx = idx0; idx < total; idx += step) {
    int64_t b, h, s_orig_i, d;
    if constexpr (TransposeBshd) {
      // dst is [B, S_orig, H, D]
      const int64_t hd = h_sz * d_sz;
      const int64_t shd = s_orig * hd;
      b = idx / shd;
      int64_t rem = idx - b * shd;
      s_orig_i = rem / hd;
      rem -= s_orig_i * hd;
      h = rem / d_sz;
      d = rem - h * d_sz;
    } else {
      // dst is [B, H, S_orig, D]
      const int64_t sd = s_orig * d_sz;
      const int64_t hsd = h_sz * sd;
      b = idx / hsd;
      int64_t rem = idx - b * hsd;
      h = rem / sd;
      rem -= h * sd;
      s_orig_i = rem / d_sz;
      d = rem - s_orig_i * d_sz;
    }
    const int64_t off_b = offsets ? static_cast<int64_t>(offsets[b]) : 0;
    const int64_t len_b = lens ? static_cast<int64_t>(lens[b]) : s_orig;
    const int64_t s_rel = s_orig_i - off_b;
    if (s_rel >= 0 && s_rel < len_b && s_rel < s_pad) {
      dst[idx] = src[((b * h_sz + h) * s_pad + s_rel) * d_sz + d];
    } else {
      dst[idx] = zero_v;
    }
  }
}

template <typename ElemT>
__global__ void PackVarlenSeqKernel(
    const ElemT* __restrict__ src,
    ElemT* __restrict__ dst,
    const int32_t* __restrict__ cu_seqlens,
    int64_t b_real, int64_t b_pad, int64_t h_sz, int64_t s_dst, int64_t d_sz,
    int64_t st_h, int64_t st_s) {
  const int64_t total = b_pad * h_sz * s_dst * d_sz;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t sd = s_dst * d_sz;
  const int64_t hsd = h_sz * sd;
  const ElemT zero_v{};
  for (int64_t idx = idx0; idx < total; idx += step) {
    const int64_t b = idx / hsd;
    if (b >= b_real) {
      dst[idx] = zero_v;
      continue;
    }
    int64_t rem = idx - b * hsd;
    const int64_t h = rem / sd;
    rem -= h * sd;
    const int64_t s = rem / d_sz;
    const int64_t d = rem - s * d_sz;
    const int64_t start = static_cast<int64_t>(cu_seqlens[b]);
    const int64_t len = static_cast<int64_t>(cu_seqlens[b + 1]) - start;
    if (s < len) {
      dst[idx] = src[h * st_h + (start + s) * st_s + d];
    } else {
      dst[idx] = zero_v;
    }
  }
}

template <typename ElemT, bool TransposeBshd>
__global__ void UnpackVarlenSeqKernel(
    const ElemT* __restrict__ src,
    ElemT* __restrict__ dst,
    const int32_t* __restrict__ cu_seqlens,
    int64_t b_sz, int64_t h_sz, int64_t s_pad, int64_t total_s, int64_t d_sz) {
  const int64_t total = b_sz * h_sz * s_pad * d_sz;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t sd = s_pad * d_sz;
  const int64_t hsd = h_sz * sd;
  for (int64_t idx = idx0; idx < total; idx += step) {
    const int64_t b = idx / hsd;
    int64_t rem = idx - b * hsd;
    const int64_t h = rem / sd;
    rem -= h * sd;
    const int64_t s = rem / d_sz;
    const int64_t d = rem - s * d_sz;
    const int64_t start = static_cast<int64_t>(cu_seqlens[b]);
    const int64_t len = static_cast<int64_t>(cu_seqlens[b + 1]) - start;
    if (s < len) {
      if constexpr (TransposeBshd) {
        dst[((start + s) * h_sz + h) * d_sz + d] = src[idx];
      } else {
        dst[(h * total_s + (start + s)) * d_sz + d] = src[idx];
      }
    }
  }
}

}  // namespace

at::Tensor TryShiftPadSeqDim(const at::Tensor& x, const at::Tensor& offsets,
                             const at::Tensor& lens, int64_t target_s) {
  TORCH_CHECK(x.defined() && x.dim() == 4 && x.device().is_privateuseone(),
              "TryShiftPadSeqDim expects 4D FlagOS tensor");
  const auto dt = x.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf, "TryShiftPadSeqDim supports BF16/FP16");
  const int64_t b = x.size(0), h = x.size(1), s_src = x.size(2), d = x.size(3);
  at::Tensor src = (x.stride(3) == 1) ? x : x.contiguous();
  const c10::OptionalDeviceGuard guard(src.device());
  auto out = at::empty({b, h, target_s, d}, src.options());
  if (out.numel() == 0) return out;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(src.device().index()));
  const int32_t* off_ptr = offsets.defined() ? offsets.const_data_ptr<int32_t>() : nullptr;
  const int32_t* len_ptr = lens.defined() ? lens.const_data_ptr<int32_t>() : nullptr;
  const int64_t st_b = src.stride(0), st_h = src.stride(1), st_s = src.stride(2);
  constexpr int threads = 256;
  const uintptr_t sa = reinterpret_cast<uintptr_t>(src.const_data_ptr());
  const uintptr_t da = reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  if ((d % 8 == 0) && (st_b % 8 == 0) && (st_h % 8 == 0) && (st_s % 8 == 0) &&
      (sa % 16 == 0) && (da % 16 == 0)) {
    const int64_t d_vec = d / 8;
    const int64_t total_vec = b * h * target_s * d_vec;
    const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
    ShiftPadSeq4DKernel<uint4><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src.const_data_ptr()),
        reinterpret_cast<uint4*>(out.mutable_data_ptr()),
        off_ptr, len_ptr, b, h, s_src, target_s, d_vec, st_b / 8, st_h / 8, st_s / 8);
  } else {
    const int64_t total = out.numel();
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
    ShiftPadSeq4DKernel<uint16_t><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(src.const_data_ptr()),
        reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
        off_ptr, len_ptr, b, h, s_src, target_s, d, st_b, st_h, st_s);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryShiftPadSeqDim failed: ", cudaGetErrorString(err));
  return out;
}

at::Tensor TryUnshiftSeqDim(const at::Tensor& x_pad, const at::Tensor& offsets,
                            const at::Tensor& lens, int64_t orig_s, bool transpose_bshd) {
  TORCH_CHECK(x_pad.defined() && x_pad.dim() == 4 && x_pad.is_contiguous() && x_pad.device().is_privateuseone(),
              "TryUnshiftSeqDim expects contiguous 4D FlagOS tensor");
  const auto dt = x_pad.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf, "TryUnshiftSeqDim supports BF16/FP16");
  const int64_t b = x_pad.size(0), h = x_pad.size(1), s_pad = x_pad.size(2), d = x_pad.size(3);
  const c10::OptionalDeviceGuard guard(x_pad.device());
  auto out = transpose_bshd
      ? at::empty({b, orig_s, h, d}, x_pad.options())
      : at::empty({b, h, orig_s, d}, x_pad.options());
  if (out.numel() == 0) return out;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x_pad.device().index()));
  const int32_t* off_ptr = offsets.defined() ? offsets.const_data_ptr<int32_t>() : nullptr;
  const int32_t* len_ptr = lens.defined() ? lens.const_data_ptr<int32_t>() : nullptr;
  constexpr int threads = 256;
  const uintptr_t sa = reinterpret_cast<uintptr_t>(x_pad.const_data_ptr());
  const uintptr_t da = reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  if ((d % 8 == 0) && (sa % 16 == 0) && (da % 16 == 0)) {
    const int64_t d_vec = d / 8;
    const int64_t total_vec = b * h * orig_s * d_vec;
    const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
    if (transpose_bshd) {
      UnshiftSeq4DKernel<uint4, true><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint4*>(out.mutable_data_ptr()),
          off_ptr, len_ptr, b, h, s_pad, orig_s, d_vec);
    } else {
      UnshiftSeq4DKernel<uint4, false><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint4*>(out.mutable_data_ptr()),
          off_ptr, len_ptr, b, h, s_pad, orig_s, d_vec);
    }
  } else {
    const int64_t total = out.numel();
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
    if (transpose_bshd) {
      UnshiftSeq4DKernel<uint16_t, true><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          off_ptr, len_ptr, b, h, s_pad, orig_s, d);
    } else {
      UnshiftSeq4DKernel<uint16_t, false><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          off_ptr, len_ptr, b, h, s_pad, orig_s, d);
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryUnshiftSeqDim failed: ", cudaGetErrorString(err));
  return out;
}

at::Tensor TryPackVarlenSeq(const at::Tensor& x, const at::Tensor& cu_seqlens,
                            int64_t b_pad, int64_t target_s) {
  TORCH_CHECK(x.defined() && x.dim() == 4 && x.size(0) == 1 && x.device().is_privateuseone(),
              "TryPackVarlenSeq expects [1, H, total_s, D] FlagOS tensor");
  const auto dt = x.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf, "TryPackVarlenSeq supports BF16/FP16");
  const int64_t b_real = cu_seqlens.numel() - 1;
  TORCH_CHECK(b_pad >= b_real, "TryPackVarlenSeq: b_pad < b_real");
  const int64_t h = x.size(1), d = x.size(3);
  at::Tensor src = (x.stride(3) == 1) ? x : x.contiguous();
  at::Tensor cu = cu_seqlens.is_contiguous() ? cu_seqlens : cu_seqlens.contiguous();
  const c10::OptionalDeviceGuard guard(src.device());
  auto out = at::empty({b_pad, h, target_s, d}, src.options());
  if (out.numel() == 0) return out;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(src.device().index()));
  const int64_t st_h = src.stride(1), st_s = src.stride(2);
  constexpr int threads = 256;
  const uintptr_t sa = reinterpret_cast<uintptr_t>(src.const_data_ptr());
  const uintptr_t da = reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  if ((d % 8 == 0) && (st_h % 8 == 0) && (st_s % 8 == 0) && (sa % 16 == 0) && (da % 16 == 0)) {
    const int64_t d_vec = d / 8;
    const int64_t total_vec = b_pad * h * target_s * d_vec;
    const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
    PackVarlenSeqKernel<uint4><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src.const_data_ptr()),
        reinterpret_cast<uint4*>(out.mutable_data_ptr()),
        cu.const_data_ptr<int32_t>(), b_real, b_pad, h, target_s, d_vec, st_h / 8, st_s / 8);
  } else {
    const int64_t total = out.numel();
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
    PackVarlenSeqKernel<uint16_t><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(src.const_data_ptr()),
        reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
        cu.const_data_ptr<int32_t>(), b_real, b_pad, h, target_s, d, st_h, st_s);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryPackVarlenSeq failed: ", cudaGetErrorString(err));
  return out;
}

at::Tensor TryUnpackVarlenSeq(const at::Tensor& x_pad, const at::Tensor& cu_seqlens,
                              int64_t total_s, bool transpose_bshd) {
  TORCH_CHECK(x_pad.defined() && x_pad.dim() == 4 && x_pad.is_contiguous() && x_pad.device().is_privateuseone(),
              "TryUnpackVarlenSeq expects contiguous 4D FlagOS tensor");
  const auto dt = x_pad.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf, "TryUnpackVarlenSeq supports BF16/FP16");
  const int64_t b = cu_seqlens.numel() - 1;
  TORCH_CHECK(b <= x_pad.size(0), "TryUnpackVarlenSeq: b > x_pad.size(0)");
  const int64_t h = x_pad.size(1), s_pad = x_pad.size(2), d = x_pad.size(3);
  at::Tensor cu = cu_seqlens.is_contiguous() ? cu_seqlens : cu_seqlens.contiguous();
  const c10::OptionalDeviceGuard guard(x_pad.device());
  auto out = transpose_bshd
      ? at::empty({1, total_s, h, d}, x_pad.options())
      : at::empty({1, h, total_s, d}, x_pad.options());
  if (out.numel() == 0) return out;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x_pad.device().index()));
  constexpr int threads = 256;
  const uintptr_t sa = reinterpret_cast<uintptr_t>(x_pad.const_data_ptr());
  const uintptr_t da = reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  if ((d % 8 == 0) && (sa % 16 == 0) && (da % 16 == 0)) {
    const int64_t d_vec = d / 8;
    const int64_t total_vec = b * h * s_pad * d_vec;
    const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
    if (transpose_bshd) {
      UnpackVarlenSeqKernel<uint4, true><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint4*>(out.mutable_data_ptr()),
          cu.const_data_ptr<int32_t>(), b, h, s_pad, total_s, d_vec);
    } else {
      UnpackVarlenSeqKernel<uint4, false><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint4*>(out.mutable_data_ptr()),
          cu.const_data_ptr<int32_t>(), b, h, s_pad, total_s, d_vec);
    }
  } else {
    const int64_t total = b * h * s_pad * d;
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
    if (transpose_bshd) {
      UnpackVarlenSeqKernel<uint16_t, true><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          cu.const_data_ptr<int32_t>(), b, h, s_pad, total_s, d);
    } else {
      UnpackVarlenSeqKernel<uint16_t, false><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          cu.const_data_ptr<int32_t>(), b, h, s_pad, total_s, d);
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryUnpackVarlenSeq failed: ", cudaGetErrorString(err));
  return out;
}

}  // namespace flagos::nvidia
