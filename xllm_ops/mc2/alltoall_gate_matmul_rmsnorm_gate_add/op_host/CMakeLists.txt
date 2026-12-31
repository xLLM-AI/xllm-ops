# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of the
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with
# the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS
# OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
# PURPOSE. See the CANN Open Software License Agreement Version 2.0 for more details.
# -----------------------------------------------------------------------------------------------------------

add_op_to_compiled_list()

add_ops_compile_options(
    OP_NAME AlltoallGateMatmulRmsnormGateAdd
    OPTIONS
        --cce-auto-sync=off
        -Wno-deprecated-declarations
        # mc2/common/op_kernel/apace/utils/op_state_dump.h of ops-transformer calls a function template
        # with explicit template arguments before its declaration (legal since C++20); with -std=c++17
        # clang reports "-Wc++20-extensions", which -Werror would turn into an error.
        -Wno-c++20-extensions
        -Werror
        -DASCENDC_DUMP=0
)

# Same as upstream (mc2/alltoall_gate_matmul/op_host/CMakeLists.txt): on A3 the kernel is built with
# AI Core exception auto-restart. The arch32 tiling key only uses MIX_AIC_1_2 selectors
# (KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2) in arch32/alltoall_gate_matmul_rmsnorm_gate_add.cpp),
# which CANN 9.0.0's tikcpp accepts under this flag.
string(TOLOWER "${SOC_VERSION}" _A2AMM_SOC_LOWER)
string(TOLOWER "${ASCEND_COMPUTE_UNIT}" _A2AMM_UNIT_LOWER)
if(_A2AMM_SOC_LOWER MATCHES "ascend910_93" OR _A2AMM_UNIT_LOWER MATCHES "ascend910_93")
    add_ops_compile_options(
        OP_NAME AlltoallGateMatmulRmsnormGateAdd
        OPTIONS -DAICORE_EXCEPTION_RESTART
    )
endif()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        alltoall_gate_matmul_rmsnorm_gate_add_def.cpp
    )
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    if(_A2AMM_SOC_LOWER MATCHES "ascend950" OR _A2AMM_UNIT_LOWER MATCHES "ascend950")
        set(_gate_norm_a5 ON)
        add_ops_compile_options(
            OP_NAME AlltoallGateMatmulRmsnormGateAdd
            COMPUTE_UNIT ascend950
            OPTIONS
                -DCATLASS_ARCH=3510
                -I${OPS_XLLM_COMMON_INC}/kernel
                -I${CANN_3RD_LIB_PATH}/catlass/include
                -mllvm -cce-aicore-dcci-before-kernel-end=false
        )
    endif()

    if(_gate_norm_a5 AND NOT (_A2AMM_SOC_LOWER MATCHES "ascend910_93" OR _A2AMM_UNIT_LOWER MATCHES "ascend910_93"))
        # Use a separate source root so the recursive tiling glob cannot pull in arch32.
        add_subdirectory(arch35)
    else()
        add_modules_sources(OPTYPE alltoall_gate_matmul_rmsnorm_gate_add ACLNNTYPE aclnn_inner)
        target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/op_tiling
            ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
        )
        include(${OPS_XLLM_DIR}/mc2/common/mc2_common.cmake)
        add_mc2_common_support(AlltoallGateMatmulRmsnormGateAdd)
        if(_gate_norm_a5)
            # A combined package has one ACLNN entry and one tiling dispatcher.
            target_sources(${OPHOST_NAME}_tiling_obj PRIVATE arch35/gate_norm_tiling.cpp)
            target_compile_definitions(${OPHOST_NAME}_tiling_obj PRIVATE XLLM_GATE_NORM_MIXED_SOC)
        endif()
    endif()
endif()
