// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <optional>
#include <tuple>

namespace flagos::nvidia {

std::tuple<at::Tensor, at::Tensor> TrySort(
    const at::Tensor& self,
    int64_t dim,
    bool descending,
    std::optional<bool> stable);

}  // namespace flagos::nvidia
