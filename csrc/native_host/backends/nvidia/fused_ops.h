// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>
#include <optional>
#include <tuple>

namespace flagos::nvidia {

std::tuple<at::Tensor, at::Tensor> QwenRMSNormFwd(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps);

std::tuple<at::Tensor, at::Tensor> QwenRMSNormBwd(
    const at::Tensor& dy,
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& rstd);

std::tuple<at::Tensor, at::Tensor> QwenGatedRMSNormFwd(
    const at::Tensor& x,
    const at::Tensor& gate,
    const at::Tensor& weight,
    double eps);

std::tuple<at::Tensor, at::Tensor, at::Tensor> QwenGatedRMSNormBwd(
    const at::Tensor& dy,
    const at::Tensor& x,
    const at::Tensor& gate,
    const at::Tensor& weight,
    const at::Tensor& rstd);

at::Tensor FusedSiluMulFwd(
    const at::Tensor& gate,
    const at::Tensor& up);

std::tuple<at::Tensor, at::Tensor> FusedSiluMulBwd(
    const at::Tensor& dout,
    const at::Tensor& gate,
    const at::Tensor& up);

at::Tensor CausalConv1dFwd(
    const at::Tensor& x_bld,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& seq_idx,
    bool silu_activation);

std::tuple<at::Tensor, at::Tensor, at::Tensor> CausalConv1dBwd(
    const at::Tensor& dout_bld,
    const at::Tensor& x_bld,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& seq_idx,
    bool silu_activation);

void FusedAdamWStep(
    at::TensorList params,
    at::TensorList grads,
    at::TensorList exp_avgs,
    at::TensorList exp_avg_sqs,
    int64_t step,
    double lr,
    double beta1,
    double beta2,
    double weight_decay,
    double eps);

}  // namespace flagos::nvidia
