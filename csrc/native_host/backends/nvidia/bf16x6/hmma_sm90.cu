// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "../sdpa_bf16x6.cuh"

namespace flagos::nvidia::bf16x6 {
namespace {
struct Prefetch {
  alignas(16) float raw[2][kTile][kHead];

  __device__ void Queue(const float* keys, const float* values, int64_t rows) {
    #pragma unroll
    for (int i = threadIdx.x % kGroupThreads; i < kTile * kVectors; i += kGroupThreads) {
      const int row = i / kVectors;
      const int col = (i % kVectors) * 4;
      // A zero source size makes cp.async fill invalid tail rows with zeros.
      const int bytes = row < rows ? sizeof(float4) : 0;
      #pragma unroll
      for (int t = 0; t < 2; ++t) {
        const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(&raw[t][row][col]));
        const auto src = (t == 0 ? keys : values) + (row < rows ? i * 4 : 0);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(bytes) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
};

struct HopperPipeline {
  using Index = int;
  static constexpr int kBlockThreads = 2 * kGroupThreads;
  static constexpr int kStages = 2;
  static constexpr int kRegistersPerSm = 65536;
  Stage stages[kStages];
  Prefetch next;

  __device__ static void Wait(int barrier) {
    asm volatile("barrier.sync %0, %1;" :: "r"(barrier), "n"(kBlockThreads) : "memory");
  }

  __device__ static void Arrive(int barrier) {
    asm volatile("barrier.arrive %0, %1;" :: "r"(barrier), "n"(kBlockThreads) : "memory");
  }

  // Each slot has a producer-to-consumer ready barrier and a reverse reuse barrier.
  __device__ static int Ready(int slot) { return 1 + slot; }
  __device__ static int Free(int slot) { return 1 + kStages + slot; }

  __device__ bool Start(const float* keys, const float* values, int64_t cols) {
    constexpr int producer = 32;
    constexpr int consumer = kRegistersPerSm / (kResidentBlocks * kGroupThreads) - producer;
    if (threadIdx.x < kGroupThreads) {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(consumer) : "memory");
      return true;
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(producer) : "memory");
    next.Queue(keys, values, cols);
    for (int64_t j = 0; j < cols; j += kTile) {
      const int slot = (j / kTile) % kStages;
      // Each producer lane expands its own copy before queuing the next tile.
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      if (j >= kStages * kTile) Wait(Free(slot));
      stages[slot].keys.Stage(&next.raw[0][0][0], kTile);
      stages[slot].values.Stage(&next.raw[1][0][0], kTile);
      const auto ahead = j + kTile;
      if (ahead < cols) next.Queue(keys + ahead * kHead, values + ahead * kHead, cols - ahead);
      Arrive(Ready(slot));
    }
    return false;
  }

  __device__ const Stage& Acquire(const float*, const float*, int64_t j, int64_t) {
    const int slot = (j / kTile) % kStages;
    Wait(Ready(slot));
    return stages[slot];
  }

  __device__ void Release(int64_t j, int64_t cols) {
    // The producer waits for a free slot only when another tile will reuse it.
    if (j + kStages * kTile < cols) Arrive(Free((j / kTile) % kStages));
  }
};

}  // namespace

void LaunchHopperForward(dim3 grid, cudaStream_t stream, const float* q, const float* k, const float* v,
                         float* out, float* lse, int64_t sq, int64_t sk, float scale) {
  Attention<Pass::Forward, HopperPipeline><<<grid, HopperPipeline::kBlockThreads, 0, stream>>>(
      q, k, v, nullptr, out, nullptr, lse, nullptr, sq, sk, scale);
}

}  // namespace flagos::nvidia::bf16x6
