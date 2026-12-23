# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set(_schedule_script "${PROJECT_SOURCE_DIR}/torch_fl/accelerator/nvidia/bf16x6/bf16_schedule.py")
set(_schedule "${CMAKE_CURRENT_BINARY_DIR}/bf16x6_schedule.inc")
add_custom_command(OUTPUT "${_schedule}"
  COMMAND "${PYTHON_EXECUTABLE}" "${_schedule_script}" "${_schedule}"
  DEPENDS "${_schedule_script}" VERBATIM)
add_custom_target(flagos_bf16x6_schedule DEPENDS "${_schedule}")
add_dependencies(${LIBRARY_NAME} flagos_bf16x6_schedule)
target_include_directories(${LIBRARY_NAME} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.0)
  add_library(flagos_bf16x6_hmma_sm90 OBJECT hmma_sm90.cu)
  add_dependencies(flagos_bf16x6_hmma_sm90 flagos_bf16x6_schedule)
  set_target_properties(flagos_bf16x6_hmma_sm90 PROPERTIES
    CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
  target_compile_options(flagos_bf16x6_hmma_sm90 PRIVATE -arch=sm_90a)
  target_include_directories(flagos_bf16x6_hmma_sm90 PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_sources(${LIBRARY_NAME} PRIVATE $<TARGET_OBJECTS:flagos_bf16x6_hmma_sm90>)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_HAVE_BF16X6_HMMA_SM90=1)
endif()

set(_sm90_available OFF)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.0
   AND EXISTS "${FLAGOS_NVIDIA_CUTLASS_INCLUDE_DIR}/cute/arch/mma_sm90_gmma.hpp"
   AND EXISTS "${FLAGOS_NVIDIA_CUTLASS_INCLUDE_DIR}/cute/arch/copy_sm90_tma.hpp"
   AND EXISTS "${FLAGOS_NVIDIA_CUTLASS_INCLUDE_DIR}/cutlass/arch/barrier.h")
  set(_sm90_available ON)
endif()
option(FLAGOS_NVIDIA_BF16X6_SM90 "Build SM90a CuTe attention and linear" ${_sm90_available})
if(NOT FLAGOS_NVIDIA_BF16X6_SM90)
  return()
endif()
if(NOT _sm90_available)
  message(FATAL_ERROR "SM90a BF16x6 requires NVIDIA CUDA 12+ and CUTLASS_INCLUDE_DIR with CuTe SM90 headers")
endif()

# CMake 3.22 lacks a CUDA20 dialect entry for nvcc. Keep this override local.
unset(CMAKE_CUDA_STANDARD)
unset(CMAKE_CUDA_STANDARD_REQUIRED)
add_library(flagos_bf16x6_sm90 OBJECT sm90.cu linear.cu)
target_sources(${LIBRARY_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/linear.cc")
target_include_directories(${LIBRARY_NAME} PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
add_dependencies(flagos_bf16x6_sm90 flagos_bf16x6_schedule)
option(FLAGOS_NVIDIA_BF16X6_FTZ "Flush subnormal forward exponentials" OFF)
option(FLAGOS_NVIDIA_BF16X6_CONDITIONAL "Use conditional forward softmax rescaling" OFF)
option(FLAGOS_NVIDIA_BF16X6_PERSISTENT "Reuse CTAs across attention tiles" OFF)
option(FLAGOS_NVIDIA_BF16X6_COMPACT "Use the 24/240 producer/consumer register budgets" ON)
option(FLAGOS_NVIDIA_BF16X6_OVERLAP "Overlap next QK with current PV" ON)
option(FLAGOS_NVIDIA_BF16X6_DEFER_DP "Issue dP after dV" ON)
option(FLAGOS_NVIDIA_BF16X6_REGISTER_A "Keep the stationary WGMMA operand in registers" OFF)
set(FLAGOS_NVIDIA_BF16X6_STAGES 2 CACHE STRING "TMA pipeline stages")
set(FLAGOS_NVIDIA_BF16X6_SWIZZLE_BYTES 128 CACHE STRING "TMA swizzle width in bytes")
if(NOT FLAGOS_NVIDIA_BF16X6_STAGES MATCHES "^[12]$" OR
   NOT FLAGOS_NVIDIA_BF16X6_SWIZZLE_BYTES MATCHES "^(64|128)$" OR
   (FLAGOS_NVIDIA_BF16X6_REGISTER_A AND NOT FLAGOS_NVIDIA_BF16X6_SWIZZLE_BYTES STREQUAL "128"))
  message(FATAL_ERROR "BF16x6 requires 1 or 2 stages and 64 or 128 byte swizzling. RS requires 128 bytes.")
endif()
target_compile_definitions(flagos_bf16x6_sm90 PRIVATE
  BF16X6_STAGES=${FLAGOS_NVIDIA_BF16X6_STAGES}
  BF16X6_SWIZZLE_BYTES=${FLAGOS_NVIDIA_BF16X6_SWIZZLE_BYTES})
foreach(policy IN ITEMS FTZ CONDITIONAL PERSISTENT COMPACT OVERLAP DEFER_DP REGISTER_A)
  target_compile_definitions(flagos_bf16x6_sm90 PRIVATE
    "BF16X6_${policy}=$<BOOL:${FLAGOS_NVIDIA_BF16X6_${policy}}>")
endforeach()
set_target_properties(flagos_bf16x6_sm90 PROPERTIES
  CUDA_ARCHITECTURES OFF POSITION_INDEPENDENT_CODE ON)
target_include_directories(flagos_bf16x6_sm90 PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}" "${FLAGOS_NVIDIA_CUTLASS_INCLUDE_DIR}")
target_compile_options(flagos_bf16x6_sm90 PRIVATE
  -std=c++20 -arch=sm_90a $<$<CONFIG:Release>:-O3> --expt-relaxed-constexpr)
target_sources(${LIBRARY_NAME} PRIVATE $<TARGET_OBJECTS:flagos_bf16x6_sm90>)
target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_HAVE_BF16X6_SM90=1)
