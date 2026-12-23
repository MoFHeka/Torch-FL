// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>

namespace flagos::nvidia {

// The host passes a nonnegative c10::DeviceIndex.
constexpr size_t kDeviceSlots = size_t(std::numeric_limits<int8_t>::max()) + 1;

template <auto Kernel, size_t Bytes>
cudaError_t ConfigureSharedMemory(int device) {
  static std::array<std::atomic<bool>, kDeviceSlots> configured{};
  static std::mutex mutex;
  if (static_cast<size_t>(device) >= kDeviceSlots) return cudaErrorInvalidDevice;
  if (configured[device].load(std::memory_order_acquire)) return cudaSuccess;
  std::lock_guard<std::mutex> lock(mutex);
  if (configured[device].load(std::memory_order_relaxed)) return cudaSuccess;
  const auto status = cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes);
  if (status == cudaSuccess) configured[device].store(true, std::memory_order_release);
  return status;
}

inline cudaError_t GetMultiProcessorCount(int device, int& sms) {
  static std::array<std::atomic<int>, kDeviceSlots> cached{};
  if (static_cast<size_t>(device) >= kDeviceSlots) return cudaErrorInvalidDevice;
  sms = cached[device].load(std::memory_order_relaxed);
  if (sms > 0) return cudaSuccess;
  const auto status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (status == cudaSuccess) cached[device].store(sms, std::memory_order_relaxed);
  return status;
}

}  // namespace flagos::nvidia
