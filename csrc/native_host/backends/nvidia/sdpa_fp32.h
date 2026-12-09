// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>
#include <optional>

namespace flagos::nvidia {

// Fast tiled online-softmax FP32 FlashAttention-2 forward kernel (no_grad, D==64).
// Accelerates Stage 1 teacher_enc (codec_enc 336x [1,16,2049,64] + DINOv3 168x [2,12,1029,64]).
at::Tensor TryFp32FlashAttentionForward(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const std::optional<at::Tensor>& attn_mask,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa);

}  // namespace flagos::nvidia
