# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.19)
project(xvae_a3 LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
set(cann "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")
find_program(BISHENG bisheng HINTS "${cann}/compiler/ccec_compiler/bin" REQUIRED)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import importlib.util as u; print(';'.join(str(next(iter(u.find_spec(m).submodule_search_locations))) for m in ('torch','torch_npu')))"
    OUTPUT_VARIABLE packages OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
list(GET packages 0 torch)
list(GET packages 1 npu)
set(asc "${cann}/aarch64-linux/asc")
set(kernels masked_norm residual_halo upsample rgb residual_add conv3d)
foreach(name IN LISTS kernels)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/${name}.asc")
    set(obj "${CMAKE_CURRENT_BINARY_DIR}/${name}.o")
    add_custom_command(OUTPUT "${obj}" DEPENDS "${src}"
        COMMAND "${BISHENG}" -c -O3 -fPIC -std=c++17 --npu-arch=dav-2201
                -I${asc} -I${asc}/include -I${asc}/include/adv_api -I${cann}/include
                "${src}" -o "${obj}" VERBATIM)
    list(APPEND objects "${obj}")
endforeach()
# The Ascend linker adds the device binary registration stubs.
set(device_lib "${CMAKE_CURRENT_BINARY_DIR}/libxllm_xvae_kernels.so")
add_custom_command(OUTPUT "${device_lib}" DEPENDS ${objects}
    COMMAND "${BISHENG}" -shared --npu-arch=dav-2201 ${objects}
            -L${cann}/lib64 -lascendcl -lruntime -o "${device_lib}" VERBATIM)
add_custom_target(xvae_kernels DEPENDS "${device_lib}")
Python3_add_library(xllm_xvae_a3 MODULE bindings.cpp tiling.cpp)
add_dependencies(xllm_xvae_a3 xvae_kernels)
set_target_properties(xllm_xvae_a3 PROPERTIES INSTALL_RPATH "$ORIGIN")
target_link_directories(xllm_xvae_a3 PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(xllm_xvae_a3 PRIVATE xllm_xvae_kernels)
set_property(TARGET xllm_xvae_a3 APPEND PROPERTY LINK_DEPENDS "${device_lib}")
install(FILES "${device_lib}" DESTINATION .)
target_compile_features(xllm_xvae_a3 PRIVATE cxx_std_17)
target_include_directories(xllm_xvae_a3 PRIVATE ${torch}/include ${torch}/include/torch/csrc/api/include
    ${npu}/include ${cann}/include ${asc}/include ${cann}/include/experiment ${cann}/include/experiment/runtime)
target_link_directories(xllm_xvae_a3 PRIVATE ${torch}/lib ${npu}/lib ${cann}/lib64)
target_link_libraries(xllm_xvae_a3 PRIVATE torch_python torch_npu torch_cpu c10
    ascendcl runtime tiling_api platform graph register ge_common unified_dlog c_sec)
install(TARGETS xllm_xvae_a3 LIBRARY DESTINATION .)
