// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <c10/util/string_view.h>

#include <optional>
#include <tuple>

namespace flagos::nvidia {

// ---- Factories ----
at::Tensor ArangeNvidia(
    const at::Scalar& end,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory);
at::Tensor ArangeStartNvidia(
    const at::Scalar& start,
    const at::Scalar& end,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory);
at::Tensor ArangeStartStepNvidia(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory);
at::Tensor LinspaceNvidia(
    const at::Scalar& start,
    const at::Scalar& end,
    int64_t steps,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory);
at::Tensor FullNvidia(
    at::IntArrayRef size,
    const at::Scalar& fill_value,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory);
at::Tensor FullLikeNvidia(
    const at::Tensor& self,
    const at::Scalar& fill_value,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory,
    ::std::optional<at::MemoryFormat> memory_format);
at::Tensor OnesNvidia(
    at::IntArrayRef size,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory);
at::Tensor OnesLikeNvidia(
    const at::Tensor& self,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory,
    ::std::optional<at::MemoryFormat> memory_format);
at::Tensor NewOnesNvidia(
    const at::Tensor& self,
    at::IntArrayRef size,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory);
at::Tensor ScalarTensorNvidia(
    const at::Scalar& s,
    ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory);
at::Tensor& FillInplaceScalarNvidia(at::Tensor& self, const at::Scalar& value);

// ---- Pointwise, Inplace, Activations & Loss ----
at::Tensor MulTensorGeneralNvidia(const at::Tensor& self, const at::Tensor& other);
at::Tensor& MulOutNvidia(const at::Tensor& self, const at::Tensor& other, at::Tensor& out);
at::Tensor& AddInplaceTensorNvidia(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha);
at::Tensor& SubInplaceTensorNvidia(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha);
at::Tensor& DivInplaceTensorNvidia(at::Tensor& self, const at::Tensor& other);
at::Tensor& MulInplaceTensorNvidia(at::Tensor& self, const at::Tensor& other);
at::Tensor FloorDivideNvidia(const at::Tensor& self, const at::Tensor& other);
at::Tensor FloorDivideScalarNvidia(const at::Tensor& self, const at::Scalar& other);

at::Tensor GeluNvidia(const at::Tensor& self, c10::string_view approximate);
at::Tensor GeluBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& self, c10::string_view approximate);
at::Tensor SigmoidBackwardNvidia(const at::Tensor& grad_output, const at::Tensor& output);
at::Tensor SoftplusNvidia(const at::Tensor& self, const at::Scalar& beta, const at::Scalar& threshold);
at::Tensor SoftplusBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& self,
    const at::Scalar& beta, const at::Scalar& threshold);
::std::tuple<at::Tensor, at::Tensor> LogSigmoidForwardNvidia(const at::Tensor& self);
at::Tensor LogSigmoidBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& self, const at::Tensor& buffer);

at::Tensor ClampNvidia(
    const at::Tensor& self,
    const ::std::optional<at::Scalar>& min,
    const ::std::optional<at::Scalar>& max);
at::Tensor ClampMinNvidia(const at::Tensor& self, const at::Scalar& min);
at::Tensor ClampMaxNvidia(const at::Tensor& self, const at::Scalar& max);
at::Tensor& ClampInplaceNvidia(
    at::Tensor& self,
    const ::std::optional<at::Scalar>& min,
    const ::std::optional<at::Scalar>& max);
at::Tensor ClampTensorNvidia(
    const at::Tensor& self,
    const ::std::optional<at::Tensor>& min,
    const ::std::optional<at::Tensor>& max);
at::Tensor& ClampInplaceTensorNvidia(
    at::Tensor& self,
    const ::std::optional<at::Tensor>& min,
    const ::std::optional<at::Tensor>& max);

at::Tensor CosNvidia(const at::Tensor& self);
at::Tensor SinNvidia(const at::Tensor& self);
at::Tensor ReciprocalNvidia(const at::Tensor& self);
at::Tensor BitwiseNotNvidia(const at::Tensor& self);
at::Tensor MaskedFillScalarNvidia(
    const at::Tensor& self, const at::Tensor& mask, const at::Scalar& value);
at::Tensor MseLossNvidia(const at::Tensor& self, const at::Tensor& target, int64_t reduction);

// ---- Softmax & Reductions ----
at::Tensor SoftmaxNvidia(const at::Tensor& self, int64_t dim, bool half_to_float);
at::Tensor SoftmaxBackwardDataNvidia(
    const at::Tensor& grad_output, const at::Tensor& output,
    int64_t dim, at::ScalarType input_dtype);
at::Tensor LogSoftmaxNvidia(const at::Tensor& self, int64_t dim, bool half_to_float);
at::Tensor LogSoftmaxBackwardDataNvidia(
    const at::Tensor& grad_output, const at::Tensor& output,
    int64_t dim, at::ScalarType input_dtype);

at::Tensor MaxAllNvidia(const at::Tensor& self);
at::Tensor MinAllNvidia(const at::Tensor& self);
at::Tensor AmaxNvidia(const at::Tensor& self, at::IntArrayRef dim, bool keepdim);
at::Tensor AminNvidia(const at::Tensor& self, at::IntArrayRef dim, bool keepdim);
at::Tensor AnyAllNvidia(const at::Tensor& self);
at::Tensor AnyDimNvidia(const at::Tensor& self, int64_t dim, bool keepdim);
at::Tensor IsAllTrueNvidia(const at::Tensor& self);
at::Tensor LinalgVectorNormNvidia(
    const at::Tensor& self, const at::Scalar& ord,
    at::OptionalIntArrayRef dim, bool keepdim,
    ::std::optional<at::ScalarType> dtype);

// ---- Indexing, Scan, Padding & Scatter ----
at::Tensor CumsumNvidia(
    const at::Tensor& self, int64_t dim, ::std::optional<at::ScalarType> dtype);
at::Tensor NonzeroNvidia(const at::Tensor& self);
at::Tensor EmbeddingNvidia(
    const at::Tensor& weight, const at::Tensor& indices,
    int64_t padding_idx, bool scale_grad_by_freq, bool sparse);
at::Tensor EmbeddingDenseBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& indices,
    int64_t num_weights, int64_t padding_idx, bool scale_grad_by_freq);
at::Tensor RepeatInterleaveTensorNvidia(
    const at::Tensor& repeats, ::std::optional<int64_t> output_size);
at::Tensor ConstantPadNdNvidia(
    const at::Tensor& self, at::IntArrayRef pad, const at::Scalar& value);
at::Tensor MaskedSelectNvidia(const at::Tensor& self, const at::Tensor& mask);
at::Tensor MaskedScatterNvidia(
    const at::Tensor& self, const at::Tensor& mask, const at::Tensor& source);
at::Tensor& MaskedScatterInplaceNvidia(
    at::Tensor& self, const at::Tensor& mask, const at::Tensor& source);
at::Tensor& ScatterAddInplaceNvidia(
    at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src);

// ---- Extra FP32 / --disable-fla / Common Pointwise & Matrix Ops ----
at::Tensor IsNaNNvidia(const at::Tensor& self);
at::Tensor IsInfNvidia(const at::Tensor& self);
at::Tensor IsPosInfNvidia(const at::Tensor& self);
at::Tensor IsNegInfNvidia(const at::Tensor& self);
at::Tensor AbsNvidia(const at::Tensor& self);
at::Tensor LogNvidia(const at::Tensor& self);
at::Tensor TanhNvidia(const at::Tensor& self);
at::Tensor TanhBackwardNvidia(const at::Tensor& grad_output, const at::Tensor& output);
at::Tensor ThresholdBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& self, const at::Scalar& threshold);
at::Tensor LogicalNotNvidia(const at::Tensor& self);
at::Tensor LogicalAndNvidia(const at::Tensor& self, const at::Tensor& other);
at::Tensor LogicalOrNvidia(const at::Tensor& self, const at::Tensor& other);
at::Tensor TrilNvidia(const at::Tensor& self, int64_t diagonal);
at::Tensor TriuNvidia(const at::Tensor& self, int64_t diagonal);
at::Tensor PowTensorTensorNvidia(const at::Tensor& self, const at::Tensor& exponent);
at::Tensor DivTensorModeNvidia(
    const at::Tensor& self, const at::Tensor& other,
    ::std::optional<c10::string_view> rounding_mode);
at::Tensor& ClampMinInplaceNvidia(at::Tensor& self, const at::Scalar& min);
at::Tensor& ClampMaxInplaceNvidia(at::Tensor& self, const at::Scalar& max);
at::Tensor& ExpInplaceNvidia(at::Tensor& self);
at::Tensor& SqrtInplaceNvidia(at::Tensor& self);
at::Tensor& RsqrtInplaceNvidia(at::Tensor& self);
at::Tensor AllDimNvidia(const at::Tensor& self, int64_t dim, bool keepdim);
at::Tensor& WhereSelfOutNvidia(
    const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other, at::Tensor& out);
at::Tensor EyeNvidia(
    int64_t n, ::std::optional<at::ScalarType> dtype, ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device, ::std::optional<bool> pin_memory);
at::Tensor EyeMNvidia(
    int64_t n, int64_t m, ::std::optional<at::ScalarType> dtype, ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device, ::std::optional<bool> pin_memory);
at::Tensor FlipNvidia(const at::Tensor& self, at::IntArrayRef dims);
at::Tensor ScatterReduceTwoNvidia(
    const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src,
    c10::string_view reduce, bool include_self);


// ---- Mix14 RGBD / MoGe / Body Model Bank Native CUDA Ops ----
at::Tensor ReplicationPad2dNvidia(const at::Tensor& self, at::IntArrayRef padding);
at::Tensor& ReplicationPad2dOutNvidia(const at::Tensor& self, at::IntArrayRef padding, at::Tensor& out);
at::Tensor UpsampleNearest2dNvidia(
    const at::Tensor& self, at::IntArrayRef output_size,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w);
at::Tensor& UpsampleNearest2dOutNvidia(
    const at::Tensor& self, at::IntArrayRef output_size,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w, at::Tensor& out);
at::Tensor UpsampleBilinear2dNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w);
at::Tensor& UpsampleBilinear2dOutNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w, at::Tensor& out);
at::Tensor UpsampleBicubic2dNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w);
at::Tensor& UpsampleBicubic2dOutNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w, at::Tensor& out);
at::Tensor UpsampleBilinear2dAaNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w);
at::Tensor& UpsampleBilinear2dAaOutNvidia(
    const at::Tensor& self, at::IntArrayRef output_size, bool align_corners,
    ::std::optional<double> scales_h, ::std::optional<double> scales_w, at::Tensor& out);
at::Tensor SmoothL1LossNvidia(
    const at::Tensor& self, const at::Tensor& target, int64_t reduction, double beta);
at::Tensor& SmoothL1LossOutNvidia(
    const at::Tensor& self, const at::Tensor& target, int64_t reduction, double beta, at::Tensor& out);
at::Tensor SmoothL1LossBackwardNvidia(
    const at::Tensor& grad_output, const at::Tensor& self, const at::Tensor& target,
    int64_t reduction, double beta);
at::Tensor& SmoothL1LossBackwardGradInputNvidia(
    const at::Tensor& grad_output, const at::Tensor& self, const at::Tensor& target,
    int64_t reduction, double beta, at::Tensor& grad_input);
at::Tensor SgnNvidia(const at::Tensor& self);
at::Tensor& SgnOutNvidia(const at::Tensor& self, at::Tensor& out);
at::Tensor& IndexAddInplaceNvidia(
    at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source,
    const at::Scalar& alpha);
at::Tensor IndexAddNvidia(
    const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source,
    const at::Scalar& alpha);
at::Tensor& IndexAddOutNvidia(
    const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source,
    const at::Scalar& alpha, at::Tensor& out);
::std::tuple<at::Tensor, at::Tensor> LinalgInvExNvidia(const at::Tensor& A, bool check_errors);
::std::tuple<at::Tensor&, at::Tensor&> LinalgInvExInverseNvidia(
    const at::Tensor& A, bool check_errors, at::Tensor& inverse, at::Tensor& info);

}  // namespace flagos::nvidia
