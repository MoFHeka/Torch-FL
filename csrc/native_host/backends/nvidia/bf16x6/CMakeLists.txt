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
