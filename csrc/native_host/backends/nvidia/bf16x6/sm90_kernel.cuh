// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sm90_pipeline.cuh"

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
constexpr bool DEFER_DP = BF16X6_DEFER_DP != 0;
constexpr bool REGISTER_A = BF16X6_REGISTER_A != 0;
constexpr bool OVERLAP = BF16X6_OVERLAP != 0;
constexpr bool CONDITIONAL = BF16X6_CONDITIONAL != 0;
constexpr bool FTZ = BF16X6_FTZ != 0;
constexpr bool PERSISTENT = BF16X6_PERSISTENT != 0;
struct Args {
  CUtensorMap q, k, v, dout;
  float *out, *dv, *maximum, *inverse, *delta;
  float* partial;
  int device, sq, sk, padded_sq, padded_sk, first, heads;
  float scale;
};

struct alignas(1024) Ring {
  // Fix Q and optionally dO for row passes, or K and V for key-owned passes.
  Packet stationary[Groups], stationary_aux[Groups], left[Stages], right[Stages];
  uint64_t stationary_ready;
  Pipe left_pipe, right_pipe;
};

template <Pass P>
__device__ void produce(Ring& ring, const Args& args, int owned_base, int stream_base, int count, int block) {
  constexpr bool kv = P >= Pass::KEY_VALUE;
  constexpr bool fwd = P == Pass::FORWARD;
  Barrier::arrive_and_expect_tx(&ring.stationary_ready, sizeof(Packet) * Groups * (fwd ? 1 : 2));
#pragma unroll
  for (int i = 0; i < Groups; ++i) {
    int t = owned_base + block * Groups + i;
    load(kv ? args.k : args.q, ring.stationary[i], t, ring.stationary_ready);
    if constexpr (!fwd) load(kv ? args.v : args.dout, ring.stationary_aux[i], t, ring.stationary_ready);
  }
  for (int i = 0; i < count; ++i) {
    int slot = i % Stages;
    constexpr bool separate = fwd && OVERLAP;
    auto& ready = ring.left_pipe.acquire(i, separate ? 1 : 2);
    load(kv ? args.q : args.k, ring.left[slot], stream_base + i, ready);
    load(kv ? args.dout : args.v, ring.right[slot], stream_base + i,
         separate ? ring.right_pipe.acquire(i, 1) : ready);
  }
}

template <bool Masked>
__device__ inline void store(float* head_ptr, int row_base, int valid_rows, const Fragment& src,
                             float factor) {
#pragma unroll
  for (int i = 0; i < Values / 2; ++i) {
    const int r = row_base + row(i);
    if constexpr (Masked) {
      if (r >= valid_rows) continue;
    }
    auto dst = reinterpret_cast<float2*>(head_ptr + static_cast<int64_t>(r) * D + col(i));
    *dst = make_float2(src.x[2 * i] * factor, src.x[2 * i + 1] * factor);
  }
}

__device__ inline void store(float* ptr, const Fragment& src, float factor) {
  store<false>(ptr, 0, D, src, factor);
}

template <bool Masked>
__device__ __forceinline__ float2 load_pair(const float* base, int col_idx, int limit) {
  if constexpr (!Masked) {
    return *reinterpret_cast<const float2*>(base + col_idx);
  } else {
    return make_float2(col_idx < limit ? base[col_idx] : 0.f,
                       col_idx + 1 < limit ? base[col_idx + 1] : 0.f);
  }
}

template <bool Masked>
__device__ __forceinline__ void scale_scores(Fragment& scores, float scale, int tile, int valid_cols) {
#pragma unroll
  for (int j = 0; j < Values; ++j) {
    const float v = scores.x[j] * scale;
    if constexpr (Masked) {
      const int c = tile * D + col(j / 2) + (j & 1);
      scores.x[j] = c < valid_cols ? v : -INFINITY;
    } else {
      scores.x[j] = v;
    }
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

  template <bool Masked>
  __device__ void normalize(Fragment& acc, const Args& args, int64_t head_stat_base, int row_base) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float inv = 1.f / sum[r];
      if (threadIdx.x % 4 == 0) {
        const int r_local = row_base + row(r);
        if (!Masked || r_local < args.sq) {
          const int64_t idx = head_stat_base + r_local;
          // A single saved plane is the public natural-log LSE contract.
          if (args.inverse) {
            args.maximum[idx] = maximum[r];
            args.inverse[idx] = inv;
          } else {
            args.maximum[idx] = maximum[r] + logf(sum[r]);
          }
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

template <bool Masked, class A>
__device__ void overlap(Ring& ring, const Args& args, const A& a, int count, int group, OnlineSoftmax& online,
                        Fragment& acc) {
  Fragment scores{};
  ring.left_pipe.wait(0);
  submit<true>(a, ring.left[0], scores);
  finish(scores);
  ring.left_pipe.release(0, group);
  scale_scores<Masked>(scores, args.scale, 0, args.sk);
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
    scale_scores<Masked>(next, args.scale, i + 1, args.sk);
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

// Conflict-free bijection on [0, 64) x [0, 64) for both transposed write and WGMMA read.
__device__ inline int transposed_index(int r, int c) {
  return r * D + (c ^ (r & 1) ^ ((r & 6) << 2));
}

template <Pass P>
__device__ __forceinline__ void reduce_dq_tile(Ring& ring, const Args& args, const Fragment& ds, int group,
                                               int block, int head, int tile) {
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
  const int64_t stride = static_cast<int64_t>(args.sq) * D;
  if constexpr (P == Pass::BULK) {
    store(shared, dq, args.scale);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    sync_group(group);
    if (threadIdx.x % Threads == 0) {
      float* dst = args.partial + static_cast<int64_t>(args.first + head) * stride + tile * Elements;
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
      store(args.partial + static_cast<int64_t>(block * args.heads + head) * stride + tile * Elements, dq,
            args.scale);
  }
}

template <Pass P, bool Masked>
__device__ __forceinline__ void consume(Ring& ring, const Args& args, int count, int block, int head) {
  constexpr bool kv = P >= Pass::KEY_VALUE;
  constexpr bool fwd = P == Pass::FORWARD;
  const int group = threadIdx.x / Threads;
  const int abs_head = args.first + head;
  const int valid_rows = kv ? args.sk : args.sq;
  const int valid_cols = kv ? args.sq : args.sk;
  const int row_base = (block * Groups + group) * D;
  const int64_t query_stat_base = static_cast<int64_t>(abs_head) * args.sq;
  Barrier::wait(&ring.stationary_ready, 0);
  using Stationary = std::conditional_t<REGISTER_A, Limbs, const Packet&>;
  Stationary a(ring.stationary[group]);
  Fragment acc{}, dv{};
  OnlineSoftmax online;

  float q_max[2], q_inv[2], q_delta[2];
  if constexpr (P == Pass::QUERY) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int r_local = row_base + row(r);
      if (!Masked || r_local < args.sq) {
        const int64_t idx = query_stat_base + r_local;
        q_max[r] = args.maximum[idx];
        q_inv[r] = args.inverse ? args.inverse[idx] : 1.f;
        q_delta[r] = args.delta[idx];
      } else {
        q_max[r] = 0.f;
        q_inv[r] = 0.f;
        q_delta[r] = 0.f;
      }
    }
  }

  if constexpr (fwd && OVERLAP)
    overlap<Masked>(ring, args, a, count, group, online, acc);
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
      scale_scores<Masked>(s, args.scale, i, valid_cols);
      if constexpr (fwd) {
        online.update(s, acc);
        accumulate_product(s, y, acc);
      } else {
        if constexpr (!kv) {
#pragma unroll
          for (int j = 0; j < Values; ++j) {
            const int r = (j / 2) & 1;
            const float prob = exp2f((s.x[j] - q_max[r]) * log2e);
            s.x[j] = args.inverse ? prob * q_inv[r] : prob;
          }
        } else {
          const float* max_tile = args.maximum + query_stat_base;
          const float* inv_tile = args.inverse ? args.inverse + query_stat_base : nullptr;
#pragma unroll
          for (int p = 0; p < Values / 4; ++p) {
            const int c = i * D + p * 8 + (threadIdx.x % 4) * 2;
            const float2 m = load_pair<Masked>(max_tile, c, args.sq);
            const float2 inv = inv_tile ? load_pair<Masked>(inv_tile, c, args.sq) : make_float2(1.f, 1.f);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const int j0 = 4 * p + 2 * r;
              const float p0 = exp2f((s.x[j0] - m.x) * log2e);
              const float p1 = exp2f((s.x[j0 + 1] - m.y) * log2e);
              s.x[j0] = inv_tile ? p0 * inv.x : p0;
              s.x[j0 + 1] = inv_tile ? p1 * inv.y : p1;
            }
          }
        }
        if constexpr (!(kv && DEFER_DP)) finish(dp);
        if constexpr (kv) accumulate_product(s, y, dv);
        // Issuing dP after dV shortens the live range of its accumulator.
        if constexpr (kv && DEFER_DP) {
          submit<true>(ring.stationary_aux[group], y, dp);
          finish(dp);
        }
        if constexpr (!kv) {
#pragma unroll
          for (int j = 0; j < Values; ++j) s.x[j] *= dp.x[j] - q_delta[(j / 2) & 1];
        } else {
          const float* delta_tile = args.delta + query_stat_base;
#pragma unroll
          for (int p = 0; p < Values / 4; ++p) {
            const int c = i * D + p * 8 + (threadIdx.x % 4) * 2;
            const float2 d = load_pair<Masked>(delta_tile, c, args.sq);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const int j0 = 4 * p + 2 * r;
              s.x[j0] *= dp.x[j0] - d.x;
              s.x[j0 + 1] *= dp.x[j0 + 1] - d.y;
            }
          }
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
  if constexpr (fwd) online.normalize<Masked>(acc, args, query_stat_base, row_base);
  const int64_t head_out_offset = static_cast<int64_t>(abs_head) * valid_rows * D;
  store<Masked>(args.out + head_out_offset, row_base, valid_rows, acc, fwd ? 1.f : args.scale);
  if constexpr (kv) store<Masked>(args.dv + head_out_offset, row_base, valid_rows, dv, 1.f);
}

template <Pass P, bool Masked, bool Producer>
__device__ __forceinline__ void jobs(Ring& ring, const Args& args) {
  constexpr bool kv = P >= Pass::KEY_VALUE;
  constexpr bool separate = P == Pass::FORWARD && OVERLAP;
  const int owned_tiles = (kv ? args.padded_sk : args.padded_sq) / D;
  const int stream_tiles = (kv ? args.padded_sq : args.padded_sk) / D;
  const int blocks_per_head = owned_tiles / Groups;

  if constexpr (DONATE) {
    if constexpr (Producer)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PRODUCER_REGS));
    else
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CONSUMER_REGS));
  }
  for (int job = blockIdx.x; !PERSISTENT || job < args.heads * blocks_per_head; job += gridDim.x) {
    int block = PERSISTENT ? job % blocks_per_head : blockIdx.x;
    int head = PERSISTENT ? job / blocks_per_head : blockIdx.y;
    int owned_base = (args.first + head) * owned_tiles;
    int stream_base = (args.first + head) * stream_tiles;
    if (threadIdx.x == Workers) {
      Barrier::init(&ring.stationary_ready, 1);
      ring.left_pipe.init();
      if constexpr (separate) ring.right_pipe.init();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    // Producer and consumer reach this counted barrier at different instructions.
    asm volatile("barrier.sync 4, %0;" ::"n"(Block) : "memory");

    if constexpr (Producer) {
      if (threadIdx.x == Workers) produce<P>(ring, args, owned_base, stream_base, stream_tiles, block);
    } else
      consume<P, Masked>(ring, args, stream_tiles, block, head);
    if constexpr (!PERSISTENT) break;
    asm volatile("barrier.sync 4, %0;" ::"n"(Block) : "memory");
  }
}

template <Pass P, bool Masked>
__global__ void __launch_bounds__(Block, 1) attention(const __grid_constant__ Args args) {
  extern __shared__ __align__(1024) unsigned char storage[];
  Ring& ring = *reinterpret_cast<Ring*>(storage);

  if (threadIdx.x >= Workers)
    jobs<P, Masked, true>(ring, args);
  else
    jobs<P, Masked, false>(ring, args);
}

template <Pass P, bool Masked>
static int run(Args& args, int heads, cudaStream_t stream) {
  constexpr size_t bytes =
      sizeof(Ring) + ((P == Pass::ORDERED || P == Pass::BULK) ? Groups * Elements * sizeof(float) : 0);
  if (auto err = ConfigureSharedMemory<attention<P, Masked>, bytes>(args.device)) return err;
  const int owned = (P >= Pass::KEY_VALUE) ? args.padded_sk : args.padded_sq;
  int blocks = owned / (Groups * D) * heads;
  if constexpr (PERSISTENT) {
    int sms = 0;
    if (auto err = GetMultiProcessorCount(args.device, sms)) return err;
    blocks = min(blocks, sms);
  }
  dim3 grid = PERSISTENT ? dim3(blocks) : dim3(owned / (Groups * D), heads);
  attention<P, Masked><<<grid, Block, bytes, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace flagos::nvidia::bf16x6::sm90
