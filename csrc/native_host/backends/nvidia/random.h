// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/core/Generator.h>
#include <optional>

namespace at::native::flagos {

at::Tensor& UniformInplaceNvidia(
    at::Tensor& self, double from, double to,
    ::std::optional<at::Generator> generator);
at::Tensor& NormalInplaceNvidia(
    at::Tensor& self, double mean, double std,
    ::std::optional<at::Generator> generator);
at::Tensor RandNvidia(
    at::IntArrayRef size, ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout, ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory);
at::Tensor RandGeneratorNvidia(
    at::IntArrayRef size, ::std::optional<at::Generator> generator,
    ::std::optional<at::ScalarType> dtype, ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device, ::std::optional<bool> pin_memory);
at::Tensor RandnNvidia(
    at::IntArrayRef size, ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout, ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory);
at::Tensor RandnGeneratorNvidia(
    at::IntArrayRef size, ::std::optional<at::Generator> generator,
    ::std::optional<at::ScalarType> dtype, ::std::optional<at::Layout> layout,
    ::std::optional<at::Device> device, ::std::optional<bool> pin_memory);
at::Tensor RandLikeNvidia(
    const at::Tensor& self, ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout, ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory, ::std::optional<at::MemoryFormat> memory_format);
at::Tensor RandnLikeNvidia(
    const at::Tensor& self, ::std::optional<at::ScalarType> dtype,
    ::std::optional<at::Layout> layout, ::std::optional<at::Device> device,
    ::std::optional<bool> pin_memory, ::std::optional<at::MemoryFormat> memory_format);

}  // namespace at::native::flagos
