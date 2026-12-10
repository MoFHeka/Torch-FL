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

}  // namespace flagos::nvidia
