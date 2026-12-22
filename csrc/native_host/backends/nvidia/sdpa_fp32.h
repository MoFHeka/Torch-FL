// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>
#include <optional>
#include <tuple>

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

// True O(N)-memory TF32 FlashAttention-2 forward (with LSE) & backward (D == 64, non-causal, no mask).
// Accelerates Stage 2 Teacher FDM 12-layer AdaLN self-attention and frees ~5-6 GiB HBM.
std::tuple<at::Tensor, at::Tensor> FlashAttnTf32D64Fwd(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    double scale);

std::tuple<at::Tensor, at::Tensor, at::Tensor> FlashAttnTf32D64Bwd(
    const at::Tensor& grad_output,
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& output,
    const at::Tensor& lse,
    double scale);

std::tuple<at::Tensor, at::Tensor> FlashAttnBf16x6D64Fwd(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    double scale,
    bool save_stats);

std::tuple<at::Tensor, at::Tensor, at::Tensor> FlashAttnBf16x6D64Bwd(
    const at::Tensor& grad_output,
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& output,
    const at::Tensor& lse,
    double scale,
    std::optional<bool> deterministic,
    std::optional<int64_t> head_batch);

}  // namespace flagos::nvidia
