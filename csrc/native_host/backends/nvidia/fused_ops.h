// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>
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

}  // namespace flagos::nvidia
