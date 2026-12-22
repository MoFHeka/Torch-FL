// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/Context.h>
#include <ATen/ops/empty.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <optional>

#include "device_config.h"
#include "sm90.h"

namespace flagos::nvidia::bf16x6 {

inline bool IsSm90Device(int device) {
  static std::array<std::once_flag, kDeviceSlots> once;
  static std::array<bool, kDeviceSlots> hopper{};
  TORCH_CHECK(static_cast<size_t>(device) < kDeviceSlots, "Invalid CUDA device index");
  std::call_once(once[device], [device] {
    int major = 0, minor = 0;
    TORCH_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess,
                "Cannot determine the current CUDA device capability");
    hopper[device] = major == 9 && minor == 0;
  });
  return hopper[device];
}

inline bool UseSm90(const at::Tensor& q, int64_t keys) {
#ifdef FLAGOS_HAVE_BF16X6_SM90
  if (q.size(2) != keys || keys % sm90::kRowsPerBlock != 0 || !IsSm90Device(q.device().index()))
    return false;
  TORCH_CHECK(q.numel() <= std::numeric_limits<int>::max() / 3,
              "BF16x6 input exceeds packed indexing limits");
  return true;
#else
  return false;
#endif
}

struct BackwardPlan {
  sm90::Reduction reduction;
  int batch;
  int splits;
  int64_t stride;
};

inline BackwardPlan PlanBackward(const at::Tensor& q, std::optional<bool> deterministic,
                                 std::optional<int64_t> head_batch) {
  using sm90::Reduction;
  const auto reduction = !deterministic.has_value() ? Reduction::Split
                         : *deterministic           ? Reduction::Ordered
                                                    : Reduction::Bulk;
  TORCH_CHECK(reduction != Reduction::Bulk || !at::globalContext().deterministicAlgorithms(),
              "Bulk dQ conflicts with PyTorch deterministic algorithms");
  TORCH_CHECK(!head_batch || (reduction == Reduction::Ordered && *head_batch > 0),
              "head_batch must be positive and requires deterministic=True");
  const auto heads = q.size(0) * q.size(1);
  const int batch = std::min(head_batch.value_or(heads), heads);
  const int splits = q.size(2) / sm90::kRowsPerBlock;
  const int64_t stride = batch * q.size(2) * q.size(3);
  TORCH_CHECK(reduction != Reduction::Ordered || splits * stride <= std::numeric_limits<int>::max(),
              "Ordered dQ workspace exceeds indexing limits, reduce head_batch");
  return {reduction, batch, splits, stride};
}

inline void CheckLaunch(int status) {
  TORCH_CHECK(status >= 0, "BF16x6 tensor map encoding failed with driver status ", -status);
  TORCH_CHECK(status == cudaSuccess,
              "BF16x6 SM90a launch failed: ", cudaGetErrorString(static_cast<cudaError_t>(status)));
}

struct PackedAttention {
  at::Tensor storage;
  sm90::Problem problem;

  PackedAttention(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& output,
                  const at::Tensor& stats, double scale, int operands) {
    storage = at::empty({operands, q.numel(), sm90::kPacketBytesPerElement}, q.options().dtype(at::kByte));
    problem = {q.const_data_ptr<float>(),
               k.const_data_ptr<float>(),
               v.const_data_ptr<float>(),
               output.mutable_data_ptr<float>(),
               stats.mutable_data_ptr<float>(),
               storage.mutable_data_ptr(),
               q.device().index(),
               static_cast<int>(q.size(0) * q.size(1)),
               static_cast<int>(q.size(2)),
               static_cast<float>(scale),
               stats.dim() == 4};
  }
};

inline void ForwardSm90(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                        const at::Tensor& output, const at::Tensor& stats, double scale,
                        cudaStream_t stream) {
  PackedAttention input(q, k, v, output, stats, scale, 3);
  CheckLaunch(sm90::Forward(input.problem, stream));
}

inline void BackwardSm90(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                         const at::Tensor& output, const at::Tensor& stats, const at::Tensor& dout,
                         at::Tensor& dq, at::Tensor& dk, at::Tensor& dv, at::Tensor& delta, double scale,
                         const BackwardPlan& plan, cudaStream_t stream) {
  PackedAttention input(q, k, v, output, stats, scale, 4);
  at::Tensor partials;
  if (plan.reduction == sm90::Reduction::Ordered)
    partials = at::empty({plan.splits, plan.stride}, q.options());
  sm90::Gradients gradients{dout.const_data_ptr<float>(),
                            dq.mutable_data_ptr<float>(),
                            dk.mutable_data_ptr<float>(),
                            dv.mutable_data_ptr<float>(),
                            delta.mutable_data_ptr<float>(),
                            partials.defined() ? partials.mutable_data_ptr<float>() : nullptr,
                            plan.reduction,
                            plan.batch};
  CheckLaunch(sm90::Backward(input.problem, gradients, stream));
}
}  // namespace flagos::nvidia::bf16x6
