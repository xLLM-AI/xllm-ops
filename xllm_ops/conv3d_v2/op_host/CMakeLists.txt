# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        conv3_dv2_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME Conv3DV2
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -Wno-error
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE conv3_dv2 ACLNNTYPE aclnn_exclude)

    # Self-contained common convolution host tiling sources (all under conv3d_v2/common).
    file(GLOB CONV3D_V2_COMMON_TILING_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/op_host/op_tiling/*.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/op_host/op_tiling/arch35/*.cpp
    )
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE ${CONV3D_V2_COMMON_TILING_SRCS})

    # Roots of self-contained conv3d_v2 headers:
    #   conv3d_v2/        -> "common/...", "op_kernel/..."
    #   conv3d_v2/common/ -> "error_util.h", "register/...", "op_common/...", "op_host/..."
    # BEFORE ensures our register/tuning_bank_key_registry.h overrides the xllm stub.
    target_include_directories(${OPHOST_NAME}_tiling_obj BEFORE PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
        ${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/pkg_inc
    )
endif()
