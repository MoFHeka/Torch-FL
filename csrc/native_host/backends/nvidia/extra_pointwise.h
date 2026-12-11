// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Scalar.h>
#include <cstdint>
#include <optional>
#include <tuple>

namespace flagos::nvidia {

at::Tensor TryMseLossBackward(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    const at::Tensor& target,
    int64_t reduction);

at::Tensor TryAdd(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha);
at::Tensor TrySub(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha);
at::Tensor TrySiluBackward(const at::Tensor& grad_output, const at::Tensor& self);
at::Tensor TryWhere(const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other);
at::Tensor TryMaskedFill(const at::Tensor& self, const at::Tensor& mask, const c10::Scalar& value);

bool TryNllLossForward(
    const at::Tensor& self,
    const at::Tensor& target,
    const std::optional<at::Tensor>& weight,
    int64_t reduction,
    int64_t ignore_index,
    std::tuple<at::Tensor, at::Tensor>& result);

at::Tensor TryNllLossBackward(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    const at::Tensor& target,
    const std::optional<at::Tensor>& weight,
    int64_t reduction,
    int64_t ignore_index,
    const at::Tensor& total_weight);

at::Tensor TryMulScalar(const at::Tensor& self, const c10::Scalar& other);
at::Tensor TryAddScalar(const at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha);
bool TryAddInplace(at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha);


bool TryMulScalarInplace(at::Tensor& self, const c10::Scalar& other);
bool TryAddScalarInplace(at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha);
at::Tensor TrySubScalar(const at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha);
bool TrySubScalarInplace(at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha);
at::Tensor TryDivScalar(const at::Tensor& self, const c10::Scalar& other);
bool TryDivScalarInplace(at::Tensor& self, const c10::Scalar& other);
at::Tensor TryDivTensor(const at::Tensor& self, const at::Tensor& other);
at::Tensor TryNeg(const at::Tensor& self);
at::Tensor TryRelu(const at::Tensor& self);
at::Tensor TrySqrt(const at::Tensor& self);
at::Tensor TryIsFinite(const at::Tensor& self);
bool TryMaskedFillInplace(at::Tensor& self, const at::Tensor& mask, const c10::Scalar& value);
bool TryLerpInplaceScalar(at::Tensor& self, const at::Tensor& end, const c10::Scalar& weight);
bool TryAddcmulInplace(at::Tensor& self, const at::Tensor& t1, const at::Tensor& t2, const c10::Scalar& value);
bool TryAddcdivInplace(at::Tensor& self, const at::Tensor& t1, const at::Tensor& t2, const c10::Scalar& value);


at::Tensor TryRsubScalar(const at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha);
at::Tensor TryAll(const at::Tensor& self);
at::Tensor TryIndexSelect(const at::Tensor& self, int64_t dim, const at::Tensor& index);
at::Tensor TrySumDim(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim, std::optional<at::ScalarType> dtype);


enum class CmpOp : int { Eq = 0, Ne = 1, Lt = 2, Le = 3, Gt = 4, Ge = 5 };
at::Tensor TrySilu(const at::Tensor& self);
at::Tensor TryBitwiseAnd(const at::Tensor& self, const at::Tensor& other);
at::Tensor TryBitwiseOr(const at::Tensor& self, const at::Tensor& other);
at::Tensor TryCompareTensor(const at::Tensor& self, const at::Tensor& other, CmpOp op);
at::Tensor TryCompareScalar(const at::Tensor& self, const c10::Scalar& other, CmpOp op);

at::Tensor TryWrapNegativeIndex(const at::Tensor& index, int64_t extent, bool allow_negative);

at::Tensor TryMeanDim(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim, std::optional<at::ScalarType> dtype);


at::Tensor TryPowScalar(const at::Tensor& self, const c10::Scalar& exponent);
at::Tensor TryRsqrt(const at::Tensor& self);
at::Tensor TryExp(const at::Tensor& self);
at::Tensor TrySigmoid(const at::Tensor& self);
at::Tensor TryFastMul(const at::Tensor& left, const at::Tensor& right);


// Multi-tensor batched _foreach_* native CUDA implementations (AdamW / clip_grad_norm_)
void TryForeachMulScalarInplace(at::TensorList self, const c10::Scalar& scalar);
void TryForeachMulScalarListInplace(at::TensorList self, at::ArrayRef<at::Scalar> scalars);
void TryForeachMulTensorInplace(at::TensorList self, const at::Tensor& other);
void TryForeachAddScalarInplace(at::TensorList self, const c10::Scalar& scalar);
void TryForeachAddScalarListInplace(at::TensorList self, at::ArrayRef<at::Scalar> scalars);
void TryForeachAddListInplace(at::TensorList self, at::TensorList other, const c10::Scalar& alpha);
void TryForeachDivScalarInplace(at::TensorList self, const c10::Scalar& scalar);
void TryForeachDivScalarListInplace(at::TensorList self, at::ArrayRef<at::Scalar> scalars);
void TryForeachLerpScalarInplace(at::TensorList self, at::TensorList tensors1, const c10::Scalar& weight);
void TryForeachLerpScalarListInplace(at::TensorList self, at::TensorList tensors1, at::ArrayRef<at::Scalar> weights);
void TryForeachAddcmulScalarInplace(at::TensorList self, at::TensorList t1, at::TensorList t2, const c10::Scalar& value);
void TryForeachAddcmulScalarListInplace(at::TensorList self, at::TensorList t1, at::TensorList t2, at::ArrayRef<at::Scalar> scalars);
void TryForeachAddcdivScalarInplace(at::TensorList self, at::TensorList t1, at::TensorList t2, const c10::Scalar& value);
void TryForeachAddcdivScalarListInplace(at::TensorList self, at::TensorList t1, at::TensorList t2, at::ArrayRef<at::Scalar> scalars);
std::vector<at::Tensor> TryForeachSqrt(at::TensorList self);

}  // namespace flagos::nvidia
