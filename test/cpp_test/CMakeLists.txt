cmake_minimum_required(VERSION 3.14)


if(DEFINED ENV{VCPKG_ROOT})
  set(VCPKG_ROOT $ENV{VCPKG_ROOT})
else()
  message(FATAL_ERROR "VCPKG_ROOT is not set")
endif()
set(CMAKE_PREFIX_PATH "${VCPKG_ROOT}/installed/x64-linux")
message(STATUS "CMAKE_PREFIX_PATH: ${CMAKE_PREFIX_PATH}")

project(ACLNN_EXAMPLE LANGUAGES CXX)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  set(CMAKE_C_COMPILER_LAUNCHER   "${CCACHE_PROGRAM}")
  set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

# Build acceleration options
option(ENABLE_UNITY "Enable Unity (Jumbo) builds" ON)
if(ENABLE_UNITY)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.16")
    set(CMAKE_UNITY_BUILD ON)
    set(CMAKE_UNITY_BUILD_BATCH_SIZE 16)
  else()
    message(STATUS "Unity build requested but requires CMake >= 3.16; skipping")
  endif()
endif()

option(ENABLE_PCH "Enable precompiled headers" ON)

find_program(LLD_PROGRAM ld.lld)
if(LLD_PROGRAM)
  add_link_options(-fuse-ld=lld)
endif()

# C++ standard and general settings
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

#  Output executables to bin directory under source directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")
file(MAKE_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")

# Build type compile options
add_compile_options(-Wall -fPIC)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_compile_options(-O0 -g)
else()
  add_compile_options(-O2 -DNDEBUG)
endif()

# Runtime dependencies (as needed)
set(ENV{LD_LIBRARY_PATH} "/usr/local/lib64/python3.11/site-packages/torch/lib:$ENV{LD_LIBRARY_PATH}")

# Enable testing support
enable_testing()

# Debug information
message(STATUS "CMAKE_TOOLCHAIN_FILE: ${CMAKE_TOOLCHAIN_FILE}")
message(STATUS "VCPKG_TARGET_TRIPLET: ${VCPKG_TARGET_TRIPLET}")
message(STATUS "GTest_DIR: ${GTest_DIR}")
message(STATUS "CMAKE_PREFIX_PATH: ${CMAKE_PREFIX_PATH}")

# Find GTest
find_package(GTest CONFIG REQUIRED)

# Output debug info to confirm GTest was found
if(TARGET GTest::gtest)
    message(STATUS "GTest::gtest target is available")
endif()
if(TARGET GTest::gtest_main)
    message(STATUS "GTest::gtest_main target is available")
endif()

# Ascend paths
if(NOT "$ENV{ASCEND_CUSTOM_PATH}" STREQUAL "")
  set(ASCEND_PATH $ENV{ASCEND_CUSTOM_PATH})
else()
  set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
set(OP_API_PATH "${ASCEND_PATH}/opp/vendors/custom_xllm_math/op_api")

# Platform detection: A5(Ascend950) CANN provides the dedicated NZ-weight
# grouped matmul interface header, while A3(Ascend910_93) does not.
# Use its presence to pick the correct native reference (golden) interface.
if(EXISTS "${INCLUDE_BASE_DIR}/aclnnop/aclnn_grouped_matmul_weight_nz.h")
  add_compile_definitions(USE_GROUPED_MATMUL_WEIGHT_NZ)
  message(STATUS "Detected aclnnGroupedMatmulWeightNz header: golden path uses WeightNz interface (A5)")
else()
  message(STATUS "aclnnGroupedMatmulWeightNz header not found: golden path uses GroupedMatmulV4 interface (A3)")
endif()
set(PYTHON_DIR "python$ENV{PYTHON_VERSION}")
set(PYTHON_LIB_DIR "/usr/local/${PYTHON_DIR}/lib/python3.11/site-packages")
set(ASCEND_CANN_INCLUDE_NAME $ENV{VCPKG_TARGET_TRIPLET})
if("$ENV{VCPKG_TARGET_TRIPLET}" MATCHES "x64-linux")
  set(ASCEND_CANN_INCLUDE_NAME "x86_64-linux")
endif()

# CANN-only configuration is shared by the torch-enabled common target and
# the host-only contract tests, which must not link torch.
set(CANN_INCLUDE_DIRS
    "${INCLUDE_BASE_DIR}"
    "${INCLUDE_BASE_DIR}/aclnn"
    "${INCLUDE_BASE_DIR}/aclnn/op_dev"
    "${INCLUDE_BASE_DIR}/platform"
    "${ASCEND_PATH}/${ASCEND_CANN_INCLUDE_NAME}/include/exe_graph/runtime"
)
set(CANN_LIBS
    "${ASCEND_PATH}/lib64/libascendcl.so"
    "${ASCEND_PATH}/lib64/libnnopbase.so"
)

# Common include directories/compile options/link options/libraries
set(COMMON_INCLUDE_DIRS
    ${CANN_INCLUDE_DIRS}
    "${PYTHON_LIB_DIR}/torch/include/torch/csrc/api/include"
    "${PYTHON_LIB_DIR}/torch_npu/include"
    "${PYTHON_LIB_DIR}/torch/include"
    "${PYTHON_LIB_DIR}/torch/include/torch/csrc/api/include"
    "/usr/local/libtorch_npu/include"
    "${OP_API_PATH}/include/aclnnop"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)


set(COMMON_COMPILE_OPTS
  -O2
  -std=c++17
  -D_GLIBCXX_USE_CXX11_ABI=1  # Compatible with Torch
  -Wall
)

set(COMMON_LINK_OPTS
  "-Wl,-rpath,${OP_API_PATH}/lib"
)

set(COMMON_LIBS
    ${CANN_LIBS}
    "${ASCEND_PATH}/lib64/libacl_op_compiler.so"
    "${ASCEND_PATH}/lib64/libascendalog.so"
    "${ASCEND_PATH}/lib64/libtiling_api.a"
    "${ASCEND_PATH}/lib64/libplatform.so"
    "${OP_API_PATH}/lib/libcust_opapi.so"
    "${ASCEND_PATH}/lib64/libopapi.so"
    "${PYTHON_LIB_DIR}/torch/lib/libc10.so"
    "${PYTHON_LIB_DIR}/torch/lib/libtorch.so"
    "${PYTHON_LIB_DIR}/torch/lib/libtorch_cpu.so"
    "/usr/local/libtorch_npu/lib/libtorch_npu.so"

    stdc++
)

# =============================================================================
# Common library configuration
# =============================================================================
# Package common configuration as INTERFACE library for reuse by executable targets
add_library(aclnn_common INTERFACE)
target_include_directories(aclnn_common INTERFACE ${COMMON_INCLUDE_DIRS})
target_compile_options(aclnn_common INTERFACE ${COMMON_COMPILE_OPTS})
target_link_options(aclnn_common INTERFACE ${COMMON_LINK_OPTS})
target_link_libraries(aclnn_common INTERFACE ${COMMON_LIBS})

# Optional precompiled headers (requires CMake >= 3.16)
if(ENABLE_PCH)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.16")
    target_precompile_headers(aclnn_common INTERFACE
      <vector>
      <string>
      <memory>
      <map>
      <iostream>
    )
  else()
    message(STATUS "PCH requested but requires CMake >= 3.16; skipping")
  endif()
endif()

# GTest version tests
# Group GEMM GTest version
add_executable(group_gemm_gtest
  group_gemm_test.cpp
)
target_link_libraries(group_gemm_gtest PRIVATE 
  aclnn_common
  GTest::gtest 
  GTest::gtest_main
)

# Beam Search GTest version
add_executable(beam_search_test
  beam_search_test.cpp
)
target_link_libraries(beam_search_test PRIVATE 
  aclnn_common
  GTest::gtest 
  GTest::gtest_main
)

# Group MLA GTest version
add_executable(multi_latent_attention_gtest
  multi_latent_attention_test.cpp
)
target_link_libraries(multi_latent_attention_gtest PRIVATE 
  aclnn_common
  GTest::gtest 
  GTest::gtest_main
)

# Convert KV Cache Format GTest version
add_executable(convert_kv_cache_format_test
  convert_kv_cache_format_test.cpp
)
target_link_libraries(convert_kv_cache_format_test PRIVATE 
  aclnn_common
  GTest::gtest 
  GTest::gtest_main
)

# Add tests
# add_test(AllTestsInBeamSearch beam_search_test)
add_test(AllTestsInGroupGemm group_gemm_gtest)
add_test(AllTestsInMultiLatentAttention multi_latent_attention_gtest)
add_test(AllTestsInConvertKvCacheFormat convert_kv_cache_format_test)

# GoogleTest automatic discovery
include(GoogleTest)
# gtest_discover_tests(beam_search_test)
gtest_discover_tests(group_gemm_gtest)
gtest_discover_tests(multi_latent_attention_gtest)
gtest_discover_tests(convert_kv_cache_format_test)

# DSA KV offloading host-only metadata contracts. These use a plain main()
# with assert, so keep assertions enabled in release builds; they only need
# CANN (no torch), and the repository root for the xllm_ops/... include path.
add_library(dsa_contract_common INTERFACE)
target_include_directories(dsa_contract_common INTERFACE
  ${CANN_INCLUDE_DIRS}
  "${CMAKE_CURRENT_SOURCE_DIR}/../.."
)
target_link_libraries(dsa_contract_common INTERFACE ${CANN_LIBS})
foreach(dsa_contract_test
    dsa_kv_offloading_contract_test
    dsa_kv_offloading_stable_contract_test
    dsa_kv_offloading_stable_rope_contract_test)
  add_executable(${dsa_contract_test} ${dsa_contract_test}.cpp)
  target_compile_options(${dsa_contract_test} PRIVATE -UNDEBUG)
  target_link_libraries(${dsa_contract_test} PRIVATE dsa_contract_common)
  add_test(NAME ${dsa_contract_test} COMMAND ${dsa_contract_test})
endforeach()

# Host-only registration coverage uses the installed operator package rather
# than compiling its inference source directly, so a missing build glob fails.
if(EXISTS "${INCLUDE_BASE_DIR}/base/context_builder/op_infer_shape_context_builder.h"
   AND EXISTS "${ASCEND_PATH}/pkg_inc/base/registry/op_impl_space_registry_v2.h")
  add_executable(mega_gdn_mtp_decode_varlen_infershape_test
    mega_gdn_mtp_decode_varlen_infershape_test.cpp
  )
  target_include_directories(mega_gdn_mtp_decode_varlen_infershape_test PRIVATE
    "${INCLUDE_BASE_DIR}"
    "${ASCEND_PATH}/pkg_inc"
  )
  target_compile_definitions(mega_gdn_mtp_decode_varlen_infershape_test PRIVATE
    XLLM_OPS_PROTO_LIBRARY="${ASCEND_PATH}/opp/vendors/custom_xllm_math/op_proto/lib/linux/${CMAKE_SYSTEM_PROCESSOR}/libcust_opsproto_rt2.0.so"
  )
  target_link_libraries(mega_gdn_mtp_decode_varlen_infershape_test PRIVATE
    GTest::gtest_main
    "${ASCEND_PATH}/lib64/libmetadef.so"
    "${ASCEND_PATH}/lib64/libopp_registry.so"
    "${ASCEND_PATH}/lib64/libgraph.so"
    "${ASCEND_PATH}/lib64/libgraph_base.so"
  )
  gtest_discover_tests(mega_gdn_mtp_decode_varlen_infershape_test)

  # Shape and dtype inference of the two attention all-to-all operators, which the aclnn path never
  # calls. Same mechanism as above; a plain main() with assertions, like the DSA contract tests.
  add_executable(alltoall_gate_matmul_infer_test
    alltoall_gate_matmul_infer_test.cpp
  )
  target_include_directories(alltoall_gate_matmul_infer_test PRIVATE
    "${INCLUDE_BASE_DIR}"
    "${ASCEND_PATH}/pkg_inc"
  )
  target_compile_options(alltoall_gate_matmul_infer_test PRIVATE -UNDEBUG)
  target_compile_definitions(alltoall_gate_matmul_infer_test PRIVATE
    XLLM_OPS_PROTO_LIBRARY="${ASCEND_PATH}/opp/vendors/custom_xllm_math/op_proto/lib/linux/${CMAKE_SYSTEM_PROCESSOR}/libcust_opsproto_rt2.0.so"
  )
  target_link_libraries(alltoall_gate_matmul_infer_test PRIVATE
    "${ASCEND_PATH}/lib64/libmetadef.so"
    "${ASCEND_PATH}/lib64/libopp_registry.so"
    "${ASCEND_PATH}/lib64/libgraph.so"
    "${ASCEND_PATH}/lib64/libgraph_base.so"
  )
  add_test(NAME alltoall_gate_matmul_infer_test COMMAND alltoall_gate_matmul_infer_test)
endif()

# Only packages built for Ascend 910C include RowColInt8Quant.
set(ROW_COL_INT8_QUANT_OP_API_PATH "${OP_API_PATH}" CACHE PATH
    "Directory containing the installed RowColInt8Quant op_api headers and library")
if(EXISTS "${ROW_COL_INT8_QUANT_OP_API_PATH}/include/aclnnop/aclnn_row_col_int8_quant.h"
   OR EXISTS "${ROW_COL_INT8_QUANT_OP_API_PATH}/include/aclnn_row_col_int8_quant.h")
  add_executable(row_col_int8_quant_test row_col_int8_quant_test.cpp)
  target_include_directories(row_col_int8_quant_test PRIVATE
    "${ROW_COL_INT8_QUANT_OP_API_PATH}/include/aclnnop"
    "${ROW_COL_INT8_QUANT_OP_API_PATH}/include"
    ${CANN_INCLUDE_DIRS}
  )
  target_link_libraries(row_col_int8_quant_test PRIVATE
    GTest::gtest_main
    "${ROW_COL_INT8_QUANT_OP_API_PATH}/lib/libcust_opapi.so"
    ${CANN_LIBS}
  )
  add_test(NAME row_col_int8_quant_test COMMAND row_col_int8_quant_test)
endif()
