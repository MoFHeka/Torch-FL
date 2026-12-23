// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda_bf16.h>

#include <cute/arch/mma_sm90_gmma.hpp>
#include <utility>

#ifndef BF16X6_ROUNDS
#define BF16X6_ROUNDS 6
#endif
#ifndef BF16X6_SWIZZLE_BYTES
#define BF16X6_SWIZZLE_BYTES 128
#endif

#include "bf16x6_schedule.inc"

namespace flagos::nvidia::bf16x6::sm90 {
using schedule::D;
using schedule::log2e;
using schedule::Pass;
using schedule::Planes;
using schedule::Schedule;
namespace gmma = cute::SM90::GMMA;
using Pair = __nv_bfloat162;
using Word = uint32_t;
constexpr int ROUNDS = BF16X6_ROUNDS;
constexpr int SWIZZLE_BYTES = BF16X6_SWIZZLE_BYTES;
constexpr int Elements = D * D;
constexpr int Threads = 128;
constexpr int Values = Elements / Threads;

// TMA writes one swizzle-width strip across all three limbs per transaction.
struct alignas(1024) Packet {
  Pair data[128 / SWIZZLE_BYTES][Planes][Elements * SWIZZLE_BYTES / 256];
};

__device__ inline int row(int i) {
  return (threadIdx.x % Threads) / 32 * 16 + threadIdx.x % 32 / 4 + (i % 2) * 8;
}
__device__ inline int col(int i) { return (i / 2) * 8 + (threadIdx.x % 4) * 2; }

struct Fragment {
  float x[Values];

  __device__ void fence() {
#pragma unroll
    for (auto& v : x) cute::warpgroup_fence_operand(v);
  }

  __device__ void add(const Fragment& other) {
#pragma unroll
    for (int i = 0; i < Values; ++i) x[i] += other.x[i];
  }
};

__device__ inline Pair extract_limb(float2& value) {
  const Pair part = __float22bfloat162_rn(value);
  const float2 rounded = __bfloat1622float2(part);
  value.x -= rounded.x;
  value.y -= rounded.y;
  return part;
}

struct Limbs {
  __device__ static Word pack(Pair p) {
    return __bfloat16_as_ushort(p.x) | (Word(__bfloat16_as_ushort(p.y)) << 16);
  }
  Word data[Planes][Values / 2];

  __device__ explicit Limbs(const Fragment& a) {
#pragma unroll
    for (int i = 0; i < Values / 2; ++i) {
      float2 v = make_float2(a.x[i * 2], a.x[i * 2 + 1]);
#pragma unroll
      for (int j = 0; j < Planes; ++j) {
        data[j][i] = pack(extract_limb(v));
      }
    }
  }

  __device__ explicit Limbs(const Packet& p) {
    int row = (threadIdx.x % Threads) / 32 * 16 + (threadIdx.x % 32) / 4;
#pragma unroll
    for (int j = 0; j < Planes; ++j) {
#pragma unroll
      for (int i = 0; i < Values / 2; ++i) {
        int r = row + (i % 2) * 8;
        int col = i / 2 * 4 + threadIdx.x % 4;
        data[j][i] = pack(p.data[0][j][r * 32 + (col ^ ((r % 8) * 4))]);
      }
    }
  }
};

template <bool Transpose>
__device__ inline uint64_t descriptor(const Packet& p, int limb, int step) {
  // WGMMA descriptor addresses and strides use 16-byte units.
  constexpr int steps = SWIZZLE_BYTES / 32;
  constexpr uint64_t mode = 128 / SWIZZLE_BYTES;
  constexpr uint64_t stride = SWIZZLE_BYTES / 2;
  constexpr uint64_t lead = Transpose ? 1 : Planes * D * SWIZZLE_BYTES / 16;
  const auto start = __cvta_generic_to_shared(p.data[Transpose ? step / steps : 0][limb]) >> 4;
  return (mode << 62) | (stride << 32) | (lead << 16) |
         (start + (Transpose ? step % steps * 2 : step * SWIZZLE_BYTES));
}

template <bool Transpose, class A, size_t... I>
__device__ __forceinline__ void issue(const A& a, int l, int k, uint64_t b, Fragment& c, gmma::ScaleOut init,
                                      std::index_sequence<I...>) {
  constexpr auto major = Transpose ? gmma::Major::K : gmma::Major::MN;
  if constexpr (std::is_same_v<A, Packet>) {
    using Op = gmma::MMA_64x64x16_F32BF16BF16_SS<gmma::Major::K, major>;
    Op::fma(descriptor<true>(a, l, k), b, c.x[I]..., init);
  } else {
    using Op = gmma::MMA_64x64x16_F32BF16BF16_RS<gmma::Major::K, major>;
    const auto* r = a.data[l] + 4 * k;
    Op::fma(r[0], r[1], r[2], r[3], b, c.x[I]..., init);
  }
}

template <bool Transpose, class A>
__device__ __forceinline__ void submit(const A& a, const Packet& b, Fragment& c) {
  c.fence();
  cute::warpgroup_arrive();
  // Start each tile at zero and issue the least significant limb pairs first.
  auto term = [&]<int i>() {
    constexpr int lhs = Schedule<ROUNDS>::pairs[i][0], rhs = Schedule<ROUNDS>::pairs[i][1];
#pragma unroll
    for (int k = 0; k < D / 16; ++k) {
      auto init = (i == 0 && k == 0) ? gmma::ScaleOut::Zero : gmma::ScaleOut::One;
      issue<Transpose>(a, lhs, k, descriptor<Transpose>(b, rhs, k), c, init,
                       std::make_index_sequence<Values>{});
    }
  };
  [&]<int... J>(std::integer_sequence<int, J...>) {
    (term.template operator()<J>(), ...);
  }(std::make_integer_sequence<int, ROUNDS>{});
  cute::warpgroup_commit_batch();
}

template <int Pending = 0>
__device__ __forceinline__ void finish(Fragment& c) {
  cute::warpgroup_wait<Pending>();
  c.fence();
}

__device__ __forceinline__ void accumulate_product(const Fragment& x, const Packet& b, Fragment& out) {
  // Keep the running FP32 sum outside WGMMA so small residuals survive.
  Fragment temp{};
  submit<false>(Limbs(x), b, temp);
  finish(temp);
  out.add(temp);
}
}
