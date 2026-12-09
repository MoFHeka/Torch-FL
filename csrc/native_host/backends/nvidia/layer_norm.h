// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>
#include <array>
#include <optional>
#include <tuple>

namespace flagos::nvidia {

bool TryLayerNormForward(
    const at::Tensor& input,
    at::IntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    double eps,
    std::tuple<at::Tensor, at::Tensor, at::Tensor>& out);

bool TryLayerNormBackward(
    const at::Tensor& grad_out,
    const at::Tensor& input,
    at::IntArrayRef normalized_shape,
    const at::Tensor& mean,
    const at::Tensor& rstd,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    std::array<bool, 3> output_mask,
    std::tuple<at::Tensor, at::Tensor, at::Tensor>& out);

}  // namespace flagos::nvidia
