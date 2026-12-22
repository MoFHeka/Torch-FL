// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "bf16x6_schedule.inc"

#include <cstdint>
#include <type_traits>
#include <utility>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace flagos::nvidia::bf16x6 {

struct Expansion {
  uint32_t limb[3];

  __device__ static Expansion Split(float2 value) {
    Expansion result;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
      const auto pair = __float22bfloat162_rn(value);
      result.limb[i] = __bfloat16_as_ushort(pair.x) | (uint32_t(__bfloat16_as_ushort(pair.y)) << 16);
      const float2 rounded = __bfloat1622float2(pair);
      value.x -= rounded.x;
      value.y -= rounded.y;
    }
    return result;
  }
};

struct Fragment {
  float x[4];

  __device__ void Add(const Fragment& other) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = __fadd_rn(x[i], other.x[i]);
  }
};

struct Left {
  Expansion pair[4];
};

struct Right {
  uint32_t pair[3][2];
};

template <int A, int B, int Count>
__device__ __forceinline__ Fragment Product(const Left (&a)[Count], const Right (&b)[Count]) {
  Fragment d{};
  #pragma unroll
  for (int k = 0; k < Count; ++k) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x[0]), "+f"(d.x[1]), "+f"(d.x[2]), "+f"(d.x[3])
        : "r"(a[k].pair[0].limb[A]), "r"(a[k].pair[1].limb[A]),
          "r"(a[k].pair[2].limb[A]), "r"(a[k].pair[3].limb[A]),
          "r"(b[k].pair[B][0]), "r"(b[k].pair[B][1]));
  }
  return d;
}

template <int Count, size_t... I>
__device__ __forceinline__ Fragment DotTerms(const Left (&a)[Count], const Right (&b)[Count],
                                            std::index_sequence<I...>) {
  using Terms = schedule::Schedule<6>;
  auto sum = Product<Terms::pairs[0][0], Terms::pairs[0][1]>(a, b);
  (sum.Add(Product<Terms::pairs[I + 1][0], Terms::pairs[I + 1][1]>(a, b)), ...);
  return sum;
}

template <int Count>
__device__ __forceinline__ Fragment Dot(const Left (&a)[Count], const Right (&b)[Count]) {
  constexpr size_t products = std::extent_v<decltype(schedule::Schedule<6>::pairs)>;
  return DotTerms(a, b, std::make_index_sequence<products - 1>{});
}

}  // namespace flagos::nvidia::bf16x6
