// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <cstdint>

namespace flagos::nvidia {

// Native CUDA strided copy and dtype cast between two tensors on the same FlagOS device.
bool TryDeviceCopy(const at::Tensor& src, const at::Tensor& dst);

// Native CUDA torch.cat implementation backed by TryDeviceCopy.
at::Tensor TryCat(const at::ITensorListRef& tensors, int64_t dim);

at::Tensor TryChunkCat(at::TensorList tensors, int64_t dim, int64_t num_chunks);
bool TryChunkCatOut(at::TensorList tensors, int64_t dim, int64_t num_chunks, at::Tensor& out);
void TryForeachCopyInplace(at::TensorList self, at::TensorList src, bool non_blocking);

bool TryZeroInplace(at::Tensor& self);

bool TryFillScalar(at::Tensor& self, const c10::Scalar& value);

at::Tensor TryBuildPaddedBias(const at::Tensor& mask_4d, at::ScalarType out_dtype, int64_t sq, int64_t sk, int64_t sq_pad, int64_t sk_pad);

at::Tensor TryPadSeqDim(const at::Tensor& x, int64_t target_s);

// Fused left-pad shift + bucket pad: [B, H, S_src, D] -> contiguous [B, H, target_s, D].
// offsets (optional [B] int32) specifies leading pad per batch; lens ([B] int32) specifies valid length.
at::Tensor TryShiftPadSeqDim(const at::Tensor& x, const at::Tensor& offsets,
                             const at::Tensor& lens, int64_t target_s);

// Fused unshift + zero-pad + optional BSHD transpose: [B, H, S_pad, D] -> [B, orig_s, H, D] or [B, H, orig_s, D].
at::Tensor TryUnshiftSeqDim(const at::Tensor& x_pad, const at::Tensor& offsets,
                            const at::Tensor& lens, int64_t orig_s, bool transpose_bshd);

// Pack ragged [1, H, total_s, D] using cu_seqlens [B+1] int32 -> contiguous [b_pad, H, target_s, D].
at::Tensor TryPackVarlenSeq(const at::Tensor& x, const at::Tensor& cu_seqlens,
                            int64_t b_pad, int64_t target_s);

// Unpack [B, H, S_pad, D] using cu_seqlens [B+1] int32 -> [1, total_s, H, D] or [1, H, total_s, D].
at::Tensor TryUnpackVarlenSeq(const at::Tensor& x_pad, const at::Tensor& cu_seqlens,
                              int64_t total_s, bool transpose_bshd);

}  // namespace flagos::nvidia
