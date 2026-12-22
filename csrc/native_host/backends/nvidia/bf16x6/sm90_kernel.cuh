// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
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
#ifndef BF16X6_DEFER_DP
#define BF16X6_DEFER_DP 1
#endif
#ifndef BF16X6_REGISTER_A
#define BF16X6_REGISTER_A 0
#endif
#ifndef BF16X6_OVERLAP
#define BF16X6_OVERLAP 1
#endif
#ifndef BF16X6_CONDITIONAL
#define BF16X6_CONDITIONAL 0
#endif
#ifndef BF16X6_FTZ
#define BF16X6_FTZ 0
#endif
#ifndef BF16X6_PERSISTENT
#define BF16X6_PERSISTENT 0
#endif

namespace flagos::nvidia::bf16x6::sm90 {
using Barrier = cutlass::arch::ClusterTransactionBarrier;
constexpr int Groups = kGroups;
constexpr int Stages = BF16X6_STAGES;
constexpr int PRODUCER_REGS = BF16X6_COMPACT ? 24 : 40;
constexpr int CONSUMER_REGS = BF16X6_COMPACT ? 240 : 232;
constexpr bool DEFER_DP = BF16X6_DEFER_DP != 0;
constexpr bool DONATE = true;
constexpr bool REGISTER_A = BF16X6_REGISTER_A != 0;
constexpr bool OVERLAP = BF16X6_OVERLAP != 0;
constexpr bool CONDITIONAL = BF16X6_CONDITIONAL != 0;
constexpr bool FTZ = BF16X6_FTZ != 0;
constexpr bool PERSISTENT = BF16X6_PERSISTENT != 0;
constexpr int Workers = Threads * Groups;
constexpr int Block = Workers + (DONATE ? Threads : 32);

struct Args {
  CUtensorMap q, k, v, dout;
  float *out, *dv, *maximum, *inverse, *delta;
  float* partial;
  int device, n, first, heads;
  float scale;
};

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

struct alignas(1024) Ring {
  // Fix Q and optionally dO for row passes, or K and V for key-owned passes.
  Packet stationary[Groups], stationary_aux[Groups], left[Stages], right[Stages];
  uint64_t stationary_ready;
  Pipe left_pipe, right_pipe;
};

__device__ inline void load(const CUtensorMap& map, Packet& dst, int tile, uint64_t& flag) {
#pragma unroll
  for (int i = 0; i < 128 / SWIZZLE_BYTES; ++i)
    cute::SM90_TMA_LOAD_2D::copy(&map, &flag, 0, &dst.data[i], i * SWIZZLE_BYTES / 2, tile * D * Planes);
}

template <Pass P>
__device__ void produce(Ring& ring, const Args& args, int base, int count, int block) {
  constexpr bool kv = P >= Pass::KEY_VALUE;
  constexpr bool fwd = P == Pass::FORWARD;
  Barrier::arrive_and_expect_tx(&ring.stationary_ready, sizeof(Packet) * Groups * (fwd ? 1 : 2));
#pragma unroll
  for (int i = 0; i < Groups; ++i) {
    int t = base + block * Groups + i;
    load(kv ? args.k : args.q, ring.stationary[i], t, ring.stationary_ready);
    if constexpr (!fwd) load(kv ? args.v : args.dout, ring.stationary_aux[i], t, ring.stationary_ready);
  }
  for (int i = 0; i < count; ++i) {
    int slot = i % Stages;
    constexpr bool separate = fwd && OVERLAP;
    auto& ready = ring.left_pipe.acquire(i, separate ? 1 : 2);
    load(kv ? args.q : args.k, ring.left[slot], base + i, ready);
    load(kv ? args.dout : args.v, ring.right[slot], base + i,
         separate ? ring.right_pipe.acquire(i, 1) : ready);
  }
}

__device__ inline int row(int i) {
  return (threadIdx.x % Threads) / 32 * 16 + threadIdx.x % 32 / 4 + (i % 2) * 8;
}
__device__ inline int col(int i) { return (i / 2) * 8 + (threadIdx.x % 4) * 2; }
__device__ inline void store(float* ptr, const Fragment& src, float factor) {
#pragma unroll
  for (int i = 0; i < Values / 2; ++i) {
    auto dst = reinterpret_cast<float2*>(ptr + row(i) * D + col(i));
    *dst = make_float2(src.x[2 * i] * factor, src.x[2 * i + 1] * factor);
  }
}

__device__ inline float forward_exp(float x) {
  if constexpr (!FTZ) return exp2f(x);
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

struct OnlineSoftmax {
  float maximum[2] = {-INFINITY, -INFINITY};
  float sum[2] = {};

  float factor[2];

  __device__ void update(Fragment& scores, Fragment& acc) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float m = maximum[r];
#pragma unroll
      for (int j = 2 * r; j < Values; j += 4) m = fmaxf(m, fmaxf(scores.x[j], scores.x[j + 1]));
      m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
      m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
      // Retaining the reference is safe while unnormalized weights stay at most two.
      if constexpr (CONDITIONAL)
        if ((maximum[r] - m) * log2e >= -1.f) m = maximum[r];
      float alpha = forward_exp((maximum[r] - m) * log2e);
      factor[r] = alpha;
      maximum[r] = m;
      float subtotal = 0;
#pragma unroll
      for (int j = 2 * r; j < Values; j += 4) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          auto& s = scores.x[j + k];
          s = forward_exp((s - m) * log2e);
          if constexpr (!OVERLAP) acc.x[j + k] *= alpha;
          subtotal += s;
        }
      }
      subtotal += __shfl_xor_sync(0xffffffff, subtotal, 1);
      subtotal += __shfl_xor_sync(0xffffffff, subtotal, 2);
      sum[r] = fmaf(sum[r], alpha, subtotal);
    }
  }

  __device__ void normalize(Fragment& acc, const Args& args, int offset) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float inv = 1.f / sum[r];
      if (threadIdx.x % 4 == 0) {
        const int idx = offset + row(r);
        // A single saved plane is the public natural-log LSE contract.
        if (args.inverse) {
          args.maximum[idx] = maximum[r];
          args.inverse[idx] = inv;
        } else {
          args.maximum[idx] = maximum[r] + logf(sum[r]);
        }
      }
#pragma unroll
      for (int j = 2 * r; j < Values; j += 4) {
        acc.x[j] *= inv;
        acc.x[j + 1] *= inv;
      }
    }
  }
};

template <class A>
__device__ void overlap(Ring& ring, const Args& args, const A& a, int count, int group, OnlineSoftmax& online,
                        Fragment& acc) {
  Fragment scores{};
  ring.left_pipe.wait(0);
  submit<true>(a, ring.left[0], scores);
  finish(scores);
  ring.left_pipe.release(0, group);
#pragma unroll
  for (auto& v : scores.x) v *= args.scale;
  online.update(scores, acc);
  for (int i = 0; i < count - 1; ++i) {
    Limbs probs(scores);
    Fragment next{}, pv{};
    ring.left_pipe.wait(i + 1);
    submit<true>(a, ring.left[(i + 1) % Stages], next);
    ring.right_pipe.wait(i);
    submit<false>(probs, ring.right[i % Stages], pv);
    // QK is complete. Release K while the current PV still owns V.
    finish<1>(next);
    ring.left_pipe.release(i + 1, group);
#pragma unroll
    for (auto& v : next.x) v *= args.scale;
    online.update(next, acc);
    finish(pv);
    ring.right_pipe.release(i, group);
    scores = next;
    // PV still uses the old row reference. Rescale the sum only after adding it.
#pragma unroll
    for (int j = 0; j < Values; ++j) acc.x[j] = (acc.x[j] + pv.x[j]) * online.factor[(j / 2) % 2];
  }
  ring.right_pipe.wait(count - 1);
  accumulate_product(scores, ring.right[(count - 1) % Stages], acc);
}

__device__ inline int transposed_index(int r, int c) { return r * D + (c ^ r); }

template <Pass P>
__device__ __forceinline__ void reduce_dq_tile(Ring& ring, const Args& args, const Fragment& ds, int group,
                                               int block, int head, int tile) {
  // XOR the column with the row to spread transposed dS accesses across banks.
  auto* scratch = reinterpret_cast<float*>(&ring + 1);
  float* shared = scratch + group * Elements;
  if constexpr (P == Pass::BULK) {
    if (tile > 0) {
      // Wait for the previous tile's bulk reduce to finish reading this slot.
      if (threadIdx.x % Threads == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      sync_group(group);
    }
  }
#pragma unroll
  for (int j = 0; j < Values; ++j) shared[transposed_index(col(j / 2) + j % 2, row(j / 2))] = ds.x[j];
  sync_group(group);
  Fragment t{}, dq{};
#pragma unroll
  for (int j = 0; j < Values; ++j) t.x[j] = shared[transposed_index(row(j / 2), col(j / 2) + j % 2)];
  submit<false>(Limbs(t), ring.stationary[group], dq);
  finish(dq);
  sync_group(group);
  int stride = args.n * D;
  if constexpr (P == Pass::BULK) {
    store(shared, dq, args.scale);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    sync_group(group);
    if (threadIdx.x % Threads == 0) {
      float* dst = args.partial + (args.first + head) * stride + tile * Elements;
      asm volatile(
          "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
          "cp.async.bulk.commit_group;" ::"l"(dst),
          "r"(unsigned(__cvta_generic_to_shared(shared))), "n"(Elements * sizeof(float))
          : "memory");
    }
  } else {
    if constexpr (Groups == 2) {
      // Group 0 combines both partials in fixed order before the global fold.
      if (group == 1) store(shared, dq, 1.f);
      asm volatile("barrier.sync 3, 256;" ::: "memory");
      if (group == 0) {
#pragma unroll
        for (int j = 0; j < Values / 2; ++j) {
          const float2 other = *reinterpret_cast<const float2*>(scratch + Elements + row(j) * D + col(j));
          dq.x[2 * j] += other.x;
          dq.x[2 * j + 1] += other.y;
        }
      }
      asm volatile("barrier.sync 3, 256;" ::: "memory");
    }
    if (group == 0)
      store(args.partial + (block * args.heads + head) * stride + tile * Elements, dq, args.scale);
  }
}

// Key-owned tiles hold transposed scores, so query statistics follow columns.
template <bool KeyOwned>
__device__ __forceinline__ int query_row(int base, int tile, int offset, int j) {
  return KeyOwned ? (base + tile) * D + col(j / 2) + j % 2 : offset + row(j / 2);
}

template <Pass P>
__device__ __forceinline__ void consume(Ring& ring, const Args& args, int base, int count, int block,
                                        int head) {
  constexpr bool kv = P >= Pass::KEY_VALUE;
  constexpr bool fwd = P == Pass::FORWARD;
  int group = threadIdx.x / Threads;
  int offset = (base + block * Groups + group) * D;
  Barrier::wait(&ring.stationary_ready, 0);
  using Stationary = std::conditional_t<REGISTER_A, Limbs, const Packet&>;
  Stationary a(ring.stationary[group]);
  Fragment acc{}, dv{};
  OnlineSoftmax online;
  if constexpr (fwd && OVERLAP)
    overlap(ring, args, a, count, group, online, acc);
  else
    for (int i = 0; i < count; ++i) {
      int slot = i % Stages;
      ring.left_pipe.wait(i);
      auto& x = ring.left[slot];
      auto& y = ring.right[slot];
      Fragment s{}, dp{};
      submit<true>(a, x, s);
      if constexpr (!fwd && !(kv && DEFER_DP)) {
        submit<true>(ring.stationary_aux[group], y, dp);
        finish<1>(s);
      } else
        finish(s);
#pragma unroll
      for (auto& v : s.x) v *= args.scale;
      if constexpr (fwd) {
        online.update(s, acc);
        accumulate_product(s, y, acc);
      } else {
#pragma unroll
        for (int j = 0; j < Values; ++j) {
          int idx = query_row<kv>(base, i, offset, j);
          const float probability = exp2f((s.x[j] - args.maximum[idx]) * log2e);
          s.x[j] = args.inverse ? probability * args.inverse[idx] : probability;
        }
        if constexpr (!(kv && DEFER_DP)) finish(dp);
        if constexpr (kv) accumulate_product(s, y, dv);
        // Issuing dP after dV shortens the live range of its accumulator.
        if constexpr (kv && DEFER_DP) {
          submit<true>(ring.stationary_aux[group], y, dp);
          finish(dp);
        }
#pragma unroll
        for (int j = 0; j < Values; ++j) {
          int idx = query_row<kv>(base, i, offset, j);
          s.x[j] *= dp.x[j] - args.delta[idx];
        }
        accumulate_product(s, x, acc);
      }
      ring.left_pipe.release(i, group);
      if constexpr (P == Pass::ORDERED || P == Pass::BULK)
        reduce_dq_tile<P>(ring, args, s, group, block, head, i);
    }
  if constexpr (P == Pass::BULK) {
    if (threadIdx.x % Threads == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    sync_group(group);
  }
  if constexpr (fwd) online.normalize(acc, args, offset);
  store(args.out + offset * D, acc, fwd ? 1.f : args.scale);
  if constexpr (kv) store(args.dv + offset * D, dv, 1.f);
}

template <Pass P, bool Producer>
__device__ __forceinline__ void jobs(Ring& ring, const Args& args) {
  constexpr bool separate = P == Pass::FORWARD && OVERLAP;
  int count = args.n / D;

  if constexpr (DONATE) {
    if constexpr (Producer)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PRODUCER_REGS));
    else
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CONSUMER_REGS));
  }
  for (int job = blockIdx.x; !PERSISTENT || job < args.heads * (count / Groups); job += gridDim.x) {
    int block = PERSISTENT ? job % (count / Groups) : blockIdx.x;
    int head = PERSISTENT ? job / (count / Groups) : blockIdx.y;
    int base = (args.first + head) * count;
    if (threadIdx.x == Workers) {
      Barrier::init(&ring.stationary_ready, 1);
      ring.left_pipe.init();
      if constexpr (separate) ring.right_pipe.init();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    // Producer and consumer reach this counted barrier at different instructions.
    asm volatile("barrier.sync 4, %0;" ::"n"(Block) : "memory");

    if constexpr (Producer) {
      if (threadIdx.x == Workers) produce<P>(ring, args, base, count, block);
    } else
      consume<P>(ring, args, base, count, block, head);
    if constexpr (!PERSISTENT) break;
    asm volatile("barrier.sync 4, %0;" ::"n"(Block) : "memory");
  }
}

template <Pass P>
__global__ void __launch_bounds__(Block, 1) attention(const __grid_constant__ Args args) {
  extern __shared__ __align__(1024) unsigned char storage[];
  Ring& ring = *reinterpret_cast<Ring*>(storage);

  if (threadIdx.x >= Workers)
    jobs<P, true>(ring, args);
  else
    jobs<P, false>(ring, args);
}

inline int GetMultiProcessorCount(int device, int& sms) {
  static std::array<std::atomic<int>, kDeviceSlots> cached{};
  sms = cached[device].load(std::memory_order_relaxed);
  if (sms > 0) return cudaSuccess;
  if (auto err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) return err;
  cached[device].store(sms, std::memory_order_relaxed);
  return cudaSuccess;
}

template <Pass P>
static int run(Args& args, int heads, cudaStream_t stream) {
  constexpr size_t bytes =
      sizeof(Ring) + ((P == Pass::ORDERED || P == Pass::BULK) ? Groups * Elements * sizeof(float) : 0);
  if (auto err = ConfigureSharedMemory<attention<P>, bytes>(args.device)) return err;
  int blocks = args.n / (Groups * D) * heads;
  if constexpr (PERSISTENT) {
    int sms = 0;
    if (auto err = GetMultiProcessorCount(args.device, sms)) return err;
    blocks = min(blocks, sms);
  }
  dim3 grid = PERSISTENT ? dim3(blocks) : dim3(args.n / (Groups * D), heads);
  attention<P><<<grid, Block, bytes, stream>>>(args);
  return cudaGetLastError();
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
}
