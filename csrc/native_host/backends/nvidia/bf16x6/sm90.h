// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime_api.h>

namespace flagos::nvidia::bf16x6::sm90 {

inline constexpr int kGroups = 2;
inline constexpr int kRowsPerBlock = 64 * kGroups;
inline constexpr int kPacketBytesPerElement = 3 * sizeof(unsigned short);

enum class Reduction { Split, Ordered, Bulk };

struct Problem {
  const float *q, *k, *v;
  float *output, *row_stats;
  void* packets;
  int device, heads, length;
  float scale;
  bool paired_stats;
};

struct Gradients {
  const float* dout;
  float *dq, *dk, *dv, *delta, *partials;
  Reduction reduction;
  int head_batch;
};

int Forward(const Problem& problem, cudaStream_t stream);
int Backward(const Problem& problem, const Gradients& gradients, cudaStream_t stream);

}  // namespace flagos::nvidia::bf16x6::sm90
