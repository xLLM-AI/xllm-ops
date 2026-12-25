# Copyright 2026 The xLLM Authors. All Rights Reserved.

cmake_minimum_required(VERSION 3.16)
project(dual_affine_layer_norm_direct LANGUAGES C CXX)
set(SOC_VERSION "Ascend910_9382" CACHE STRING "Target SoC")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann-9.1.0" CACHE PATH "CANN root")
include(${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
ascendc_library(dual_affine_ln_direct_kernel SHARED dual_affine_layer_norm_direct.cpp)
ascendc_include_directories(dual_affine_ln_direct_kernel PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel)
ascendc_compile_options(dual_affine_ln_direct_kernel PRIVATE --cce-auto-sync=on)
