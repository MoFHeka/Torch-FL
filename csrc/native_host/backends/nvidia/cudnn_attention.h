// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>

#include <optional>

namespace flagos::nvidia {

at::Tensor TryCuDnnAttention(const at::Tensor& query, const at::Tensor& key,
                             const at::Tensor& value, bool causal,
                             std::optional<double> scale, bool enable_gqa);

at::Tensor TryCuDnnAttentionAutograd(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& attn_mask, bool causal,
    std::optional<double> scale, bool enable_gqa);

at::Tensor TryCuDnnAttentionWithMask(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& attn_mask, bool causal,
    std::optional<double> scale, bool enable_gqa);

// Native cuDNN v9 Hopper FlashAttention-2 with per-sample seq_len + optional left_pad shift (GQA native).
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
CuDnnFlashAttnPaddedFwd(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& seq_len, const std::optional<at::Tensor>& left_pad,
    bool causal, double scale);

std::tuple<at::Tensor, at::Tensor, at::Tensor>
CuDnnFlashAttnPaddedBwd(
    const at::Tensor& grad_out_bshd,
    const at::Tensor& q_p, const at::Tensor& k_p, const at::Tensor& v_p,
    const at::Tensor& out_p, const at::Tensor& stats, const at::Tensor& sl_q,
    const std::optional<at::Tensor>& left_pad,
    int64_t sq_orig, int64_t sk_orig, bool causal, double scale);

// Native cuDNN v9 Hopper FlashAttention-2 varlen (cu_seqlens) for packed Vision / ragged batches.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
CuDnnFlashAttnVarlenFwd(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& cu_seqlens, int64_t max_seqlen, bool causal, double scale);

std::tuple<at::Tensor, at::Tensor, at::Tensor>
CuDnnFlashAttnVarlenBwd(
    const at::Tensor& grad_out_bshd,
    const at::Tensor& q_p, const at::Tensor& k_p, const at::Tensor& v_p,
    const at::Tensor& out_p, const at::Tensor& stats, const at::Tensor& sl_q,
    const at::Tensor& cu_seqlens, int64_t total_s, bool causal, double scale);

}  // namespace flagos::nvidia
