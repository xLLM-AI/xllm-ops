# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# MegaMoe (ported from ops-transformer mc2/mega_moe into
# xllm_ops/megamoe_prefill_a3_glm5.3flash). It uses the mc2
# pipeline of the ops-transformer submodule: host tiling sources and kernel
# headers from mc2/common and mc2/3rd are shared through mc2_common.cmake.

# A2/A3 are provided by this first-party operator. Ascend 950 still builds
# mega_moe from the ops-transformer submodule in build_ops_transformer.sh:
# its arch35 kernels need the blaze headers shipped with ops-tensor, which
# xllm-ops does not vendor yet.
if ("ascend950" IN_LIST ASCEND_COMPUTE_UNIT OR "ascend960dt" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()
if (NOT "ascend910b" IN_LIST ASCEND_COMPUTE_UNIT
    AND NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()

# xllm-ops derives the kernel source dir and the installed dynamic-python
# names from the operator directory name. This directory uses a product-specific
# name, so keep the registered snake names explicit.
get_filename_component(_MEGA_MOE_OP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." REALPATH)
set(mega_moe_dir "${_MEGA_MOE_OP_DIR}" CACHE INTERNAL "MegaMoe kernel source directory" FORCE)
set(mega_moe_apt_dir "${_MEGA_MOE_OP_DIR}" CACHE INTERNAL "MegaMoe apt kernel source directory" FORCE)
set(mega_moe_apt_arch92_dir "${_MEGA_MOE_OP_DIR}" CACHE INTERNAL "MegaMoe arch92 kernel source directory" FORCE)
set(COMPILED_OPS ${COMPILED_OPS} mega_moe mega_moe_apt mega_moe_apt_arch92 CACHE STRING "Compiled Ops" FORCE)

set(_MEGA_MOE_MC2_DIR ${OPS_XLLM_DIR}/../third_party/ops-transformer/mc2)
set(_MEGA_MOE_INC_OPTS
    -I${CANN_3RD_LIB_PATH}/catlass/include
    -I${_MEGA_MOE_MC2_DIR}
    -I${_MEGA_MOE_MC2_DIR}/common/op_kernel
    -I${_MEGA_MOE_MC2_DIR}/common
    -I${_MEGA_MOE_MC2_DIR}/3rd
)

if ("ascend910b" IN_LIST ASCEND_COMPUTE_UNIT)
    add_ops_compile_options(
        OP_NAME MegaMoe
        COMPUTE_UNIT ascend910b1
        OPTIONS
            --cce-auto-sync=on
            -DCATLASS_ARCH=2201
            -Wno-deprecated-declarations
            -Wno-c++20-extensions
            ${_MEGA_MOE_INC_OPTS}
    )
endif()
if ("ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    add_ops_compile_options(
        OP_NAME MegaMoe
        COMPUTE_UNIT ascend910_9391
        OPTIONS
            --cce-auto-sync=on
            -DCATLASS_ARCH=2201
            -Wno-deprecated-declarations
            -Wno-c++20-extensions
            ${_MEGA_MOE_INC_OPTS}
    )
endif()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        mega_moe_def.cpp
    )
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OPTYPE mega_moe ACLNNTYPE aclnn_inner)

    include(${OPS_XLLM_DIR}/mc2/common/mc2_common.cmake)
    add_mc2_common_support(MegaMoe)

    # mega_moe_infershape.cpp includes runtime/rt_external_base.h from the CANN
    # pkg_inc root. The common host targets only add pkg_inc/runtime.
    if (EXISTS ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc)
        target_include_directories(${OPHOST_NAME}_infer_obj PRIVATE
            ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc)
    elseif (EXISTS ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/pkg_inc)
        target_include_directories(${OPHOST_NAME}_infer_obj PRIVATE
            ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/pkg_inc)
    endif()
endif()

# arch35_92 is shared kernel source for Ascend 950 and is not selected by the
# arch* directory filter of the build system, so install it explicitly.
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/arch35_92
        DESTINATION ${IMPL_INSTALL_DIR}/ascendc/mega_moe/op_kernel)

if (BUILD_OPEN_PROJECT OR ENABLE_BUILT_IN)
    set(_MEGA_MOE_LAYOUT_INC_INSTALL_DIR ${ACLNN_INC_INSTALL_DIR})
else()
    set(_MEGA_MOE_LAYOUT_INC_INSTALL_DIR ${ACLNN_INC_INSTALL_DIR}/aclnnop)
endif()
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/arch35_92/common/mega_moe_gm_layout.h
        ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/arch92/common/mega_moe_layout_arch92.h
        DESTINATION ${_MEGA_MOE_LAYOUT_INC_INSTALL_DIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/arch22/mega_moe_tiling_a2a3.h
        DESTINATION ${_MEGA_MOE_LAYOUT_INC_INSTALL_DIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/arch22/moe_permute_prologue/moe_permute_prologue_tiling.h
        DESTINATION ${_MEGA_MOE_LAYOUT_INC_INSTALL_DIR}/moe_permute_prologue)
