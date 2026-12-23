// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime_api.h>

namespace flagos::nvidia::bf16x6::sm90 {

struct LinearProblem {
  const float *input, *weight, *bias;
  float* output;
  void* workspace;
  int m, n, k;
};

int Linear(const LinearProblem& problem, bool dx, int device, cudaStream_t stream);

}  // namespace flagos::nvidia::bf16x6::sm90
