# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        cross_attention_def.cpp
    )
endif()

# Register the options per compute unit so a multi-unit build never sends the
# Ascend950 flags to the A2/A3 units (ASCEND_COMPUTE_UNIT is already lowercased
# in cmake/config.cmake). Ascend950 (arch35 / DAV_3510) needs the 3510 catlass
# constants (BYTE_PER_BLK_FP=64, MX_*) plus the CV channel, and registers tilingKey
# 3510 to match its 128B tiling data (the default key 0 keeps the A2 catlass 112B
# layout); the Atlas A2/A3 path keeps 2201. The tiling key takes the per-unit
# option under the gen_options (V2) mechanism, and add_ops_tiling_keys otherwise,
# where the key must land in the tiling-keys ini for ascendc_bin_param_build.
foreach(_CA_UNIT IN LISTS ASCEND_COMPUTE_UNIT)
    # The COMPUTE_UNIT field is resolved downstream through the concrete-product
    # map in cmake/scripts/util/opdesc_parser.py, which has no family short names,
    # so expand the series names before registering (the repo convention, cf.
    # mega_gdn_prefill_op listing explicit products).
    if(_CA_UNIT STREQUAL "ascend910_93")
        set(_CA_REG_UNITS "ascend910_9391;ascend910_9381;ascend910_9372;ascend910_9392;ascend910_9382;ascend910_9362")
    elseif(_CA_UNIT STREQUAL "ascend310p")
        set(_CA_REG_UNITS "ascend310p1;ascend310p3;ascend310p5;ascend310p7")
    else()
        set(_CA_REG_UNITS "${_CA_UNIT}")
    endif()
    if(_CA_UNIT STREQUAL "ascend950")
        set(CA_ARCH_OPTS
            -DCATLASS_ARCH=3510
            -DENABLE_CV_COMM_VIA_SSBUF=true)
    else()
        set(CA_ARCH_OPTS
            -DCATLASS_ARCH=2201)
    endif()

    add_ops_compile_options(
        OP_NAME CrossAttention
        COMPUTE_UNIT ${_CA_REG_UNITS}
        OPTIONS --cce-auto-sync=on
                -Wno-deprecated-declarations
                -Werror
                -Wno-error
                -g
                ${CA_ARCH_OPTS}
                -I${CANN_3RD_LIB_PATH}/catlass/include
                -I${CMAKE_CURRENT_LIST_DIR}/../third_party/catlass/include
                -I${CMAKE_CURRENT_LIST_DIR}/../../../
    )

    if(_CA_UNIT STREQUAL "ascend950")
        if(ADD_OPS_COMPILE_OPTION_V2)
            add_ops_compile_options(
                OP_NAME CrossAttention
                COMPUTE_UNIT ${_CA_REG_UNITS}
                OPTIONS --tiling_key=3510
            )
        else()
            add_ops_tiling_keys(
                OP_NAME CrossAttention
                COMPUTE_UNIT ${_CA_REG_UNITS}
                TILING_KEYS 3510
            )
        endif()
    endif()
endforeach()

if(NOT ASCEND_COMPUTE_UNIT)
    # No unit given: one registration without a unit, applying to all builds.
    add_ops_compile_options(
        OP_NAME CrossAttention
        OPTIONS --cce-auto-sync=on
                -Wno-deprecated-declarations
                -Werror
                -Wno-error
                -g
                -DCATLASS_ARCH=2201
                -I${CANN_3RD_LIB_PATH}/catlass/include
                -I${CMAKE_CURRENT_LIST_DIR}/../third_party/catlass/include
                -I${CMAKE_CURRENT_LIST_DIR}/../../../
    )
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE cross_attention ACLNNTYPE aclnn)
    # Native CV scheme: the Ascend950 (arch35) host tiling source lives in
    # op_host/arch35 and is not covered by the add_modules_sources GLOB.
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/arch35/cross_attention_tiling_arch35.cpp
        ${CMAKE_CURRENT_LIST_DIR}/arch35/cross_attention_tiling.cpp)
endif()
