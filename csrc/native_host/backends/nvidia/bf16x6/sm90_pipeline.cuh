// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda.h>
#include <cutlass/arch/barrier.h>

#include <cute/arch/copy_sm90_tma.hpp>

#include "bf16_wgmma.cuh"
#include "device_config.h"
#include "sm90.h"

#ifndef BF16X6_STAGES
#define BF16X6_STAGES 2
#endif
#ifndef BF16X6_COMPACT
#define BF16X6_COMPACT 1
#endif

namespace flagos::nvidia::bf16x6::sm90 {
using Barrier = cutlass::arch::ClusterTransactionBarrier;
constexpr int Groups = kGroups;
constexpr int Stages = BF16X6_STAGES;
constexpr int PRODUCER_REGS = BF16X6_COMPACT ? 24 : 40;
constexpr int CONSUMER_REGS = BF16X6_COMPACT ? 240 : 232;
constexpr bool DONATE = true;
constexpr int Workers = Threads * Groups;
constexpr int Block = Workers + (DONATE ? Threads : 32);

__device__ inline void sync_group(int group) {
  asm volatile("barrier.sync %0, 128;" ::"r"(group + 1) : "memory");
}

struct Pipe {
  uint64_t ready[Stages], free[Stages];

  __device__ void init() {
    for (int i = 0; i < Stages; ++i) {
      Barrier::init(&ready[i], 1);
      Barrier::init(&free[i], Groups);
    }
  }

  __device__ uint64_t& acquire(int i, int packets) {
    int slot = i % Stages;
    // A slot can be refilled only after every consumer released its previous phase.
    if (i >= Stages) Barrier::wait(&free[slot], (i / Stages - 1) & 1);
    Barrier::arrive_and_expect_tx(&ready[slot], packets * sizeof(Packet));
    return ready[slot];
  }

  __device__ void wait(int i) { Barrier::wait(&ready[i % Stages], (i / Stages) & 1); }

  __device__ void release(int i, int group) {
    sync_group(group);
    if (threadIdx.x % Threads == 0) Barrier::arrive(&free[i % Stages]);
  }
};

__device__ inline void load(const CUtensorMap& map, Packet& dst, int tile, uint64_t& flag) {
#pragma unroll
  for (int i = 0; i < 128 / SWIZZLE_BYTES; ++i)
    cute::SM90_TMA_LOAD_2D::copy(&map, &flag, 0, &dst.data[i], i * SWIZZLE_BYTES / 2, tile * D * Planes);
}

inline int encode(CUtensorMap& map, void* data, int total, int n) {
  cuuint64_t dims[] = {D, cuuint64_t(total) * n * Planes}, strides[] = {D * 2};
  cuuint32_t box[] = {SWIZZLE_BYTES / 2, D * Planes}, steps[] = {1, 1};
  auto status =
      cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, data, dims, strides, box, steps,
                             CU_TENSOR_MAP_INTERLEAVE_NONE,
                             SWIZZLE_BYTES == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return -static_cast<int>(status);
}

constexpr int kVectorWidth = sizeof(float4) / sizeof(float);
constexpr int kRowVectors = D / kVectorWidth;
constexpr int kTileVectors = Elements / kVectorWidth;

__device__ inline void PackVector(void* packets, int64_t tile, int position, float4 value) {
  float2 lo{value.x, value.y}, hi{value.z, value.w};
  auto* dst = static_cast<uint2*>(packets) + tile * Planes * kTileVectors + position;
#pragma unroll
  for (int j = 0; j < Planes; ++j)
    dst[j * kTileVectors] = make_uint2(Limbs::pack(extract_limb(lo)), Limbs::pack(extract_limb(hi)));
}

}  // namespace flagos::nvidia::bf16x6::sm90
