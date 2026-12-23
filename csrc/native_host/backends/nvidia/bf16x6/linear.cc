// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "dispatch.h"
#include "linear.h"

#include <c10/core/DeviceGuard.h>
#include <flagos.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>
#include <optional>

namespace flagos::nvidia::bf16x6 {
namespace {

at::Tensor FrozenLinear(const at::Tensor& input, const at::Tensor& weight,
                        const std::optional<at::Tensor>& bias, bool dx) {
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2, "Expected two matrices");
  const auto m = input.size(0), k = input.size(1), n = weight.size(dx ? 1 : 0);
  TORCH_CHECK(m > 0 && n > 0 && k > 0 && weight.size(dx ? 0 : 1) == k &&
                  m % 128 == 0 && n % 64 == 0 && k % 64 == 0,
              "Expected matching full BF16x6 linear tiles");
  constexpr auto limit = std::numeric_limits<int>::max();
  TORCH_CHECK(m <= limit / n && m <= limit / k && n <= limit / k, "Linear exceeds indexing limits");
  auto check = [&](const at::Tensor& t) {
    TORCH_CHECK(t.device() == input.device() && t.scalar_type() == at::kFloat &&
                    t.layout() == at::kStrided && t.is_contiguous() && !t.is_neg() &&
                    reinterpret_cast<uintptr_t>(t.const_data_ptr()) % 16 == 0,
                "Expected aligned contiguous FP32 operands on one device");
  };
  check(input);
  check(weight);
  TORCH_CHECK(!weight.requires_grad(), "Expected frozen weight");
  if (bias) {
    TORCH_CHECK(!dx && bias->dim() == 1 && bias->size(0) == n && !bias->requires_grad(),
                "Expected frozen forward bias matching output channels");
    check(*bias);
  }
  const c10::DeviceGuard guard(input.device());
  const int device = input.device().index();
  TORCH_CHECK(IsSm90Device(device), "CuTe linear requires SM90");
  auto output = at::empty({m, n}, input.options());
  auto buffer = at::empty({(input.numel() + weight.numel()) * sm90::kPacketBytesPerElement},
                          input.options().dtype(at::kByte));
  const sm90::LinearProblem problem{input.const_data_ptr<float>(), weight.const_data_ptr<float>(),
                                    bias ? bias->const_data_ptr<float>() : nullptr,
                                    output.mutable_data_ptr<float>(), buffer.mutable_data_ptr(),
                                    static_cast<int>(m), static_cast<int>(n), static_cast<int>(k)};
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device));
  CheckLaunch(sm90::Linear(problem, dx, device, stream));
  return output;
}

TORCH_LIBRARY_FRAGMENT(flagos, m) {
  m.def("_linear_bf16x6(Tensor input, Tensor weight, Tensor? bias, bool dx) -> Tensor");
}

TORCH_LIBRARY_IMPL(flagos, PrivateUse1, m) {
  m.impl("_linear_bf16x6", &FrozenLinear);
}

}  // namespace
}  // namespace flagos::nvidia::bf16x6
