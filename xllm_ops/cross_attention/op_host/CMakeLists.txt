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

# Registration is static, never forwarded from ASCEND_COMPUTE_UNIT: its
# list-form cache value ends in ';' so a foreach over it produced an empty
# item written out as a poisoned unit-less SOC_ALL row, and units absent from
# opdesc_parser.py's SOC_TO_SHORT_SOC_MAP (e.g. kirinx90) would raise KeyError
# under the legacy parser or be misparsed as compiler options under the V2
# gen_options writer. The empty-COMPUTE_UNIT row is merged into every unit's
# options at compile time (ascendc_impl_build's get_shortsoc_compile_option
# adds the unit row and the SOC_ALL row), so it carries only the
# unit-independent flags and catlass include paths. -DCATLASS_ARCH must stay
# unit-scoped: the arch22 catlass templates are gated on
# `#if defined(CATLASS_ARCH) && CATLASS_ARCH == 2201` (macro presence, not the
# catlass.hpp BYTE_PER_BLK_FP fallback), so a 2201 row is required, and
# Ascend950 (arch35 / DAV_3510) needs 3510 (BYTE_PER_BLK_FP=64, MX_*) plus the
# CV channel. Unit rows enumerate concrete product names because the map keys
# are products -- family short names (ascend910_93, ascend310p) are map values,
# not keys. Ascend950 also registers tilingKey 3510 to match its 128B tiling
# data (the default key 0 keeps the A2 catlass 112B layout), per-unit under the
# V2 mechanism and via add_ops_tiling_keys otherwise, where the key must land
# in the tiling-keys ini for ascendc_bin_param_build.
add_ops_compile_options(
    OP_NAME CrossAttention
    OPTIONS --cce-auto-sync=on
            -Wno-deprecated-declarations
            -Werror
            -Wno-error
            -g
            -I${CANN_3RD_LIB_PATH}/catlass/include
            -I${CMAKE_CURRENT_LIST_DIR}/../third_party/catlass/include
            -I${CMAKE_CURRENT_LIST_DIR}/../../../
)

set(CA_UNITS_A2 "ascend910a;ascend910proa;ascend910b;ascend910prob;ascend910premiuma;ascend910b1;ascend910b2;ascend910b2c;ascend910b3;ascend910b4;ascend910b4-1")
add_ops_compile_options(
    OP_NAME CrossAttention
    COMPUTE_UNIT ${CA_UNITS_A2}
    OPTIONS -DCATLASS_ARCH=2201
)

set(CA_UNITS_A3_93 "ascend910_9391;ascend910_9381;ascend910_9372;ascend910_9392;ascend910_9382;ascend910_9362")
add_ops_compile_options(
    OP_NAME CrossAttention
    COMPUTE_UNIT ${CA_UNITS_A3_93}
    OPTIONS -DCATLASS_ARCH=2201
)

set(CA_UNITS_310P "ascend310p1;ascend310p3;ascend310p5;ascend310p7;ascend310p3vir01;ascend310p3vir02;ascend310p3vir04;ascend310p3vir08")
add_ops_compile_options(
    OP_NAME CrossAttention
    COMPUTE_UNIT ${CA_UNITS_310P}
    OPTIONS -DCATLASS_ARCH=2201
)

if("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    add_ops_compile_options(
        OP_NAME CrossAttention
        COMPUTE_UNIT ascend950
        OPTIONS -DCATLASS_ARCH=3510
                -DENABLE_CV_COMM_VIA_SSBUF=true
    )
    if(ADD_OPS_COMPILE_OPTION_V2)
        add_ops_compile_options(
            OP_NAME CrossAttention
            COMPUTE_UNIT ascend950
            OPTIONS --tiling_key=3510
        )
    else()
        add_ops_tiling_keys(
            OP_NAME CrossAttention
            COMPUTE_UNIT ascend950
            TILING_KEYS 3510
        )
    endif()
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE cross_attention ACLNNTYPE aclnn)
    # Native CV scheme: the Ascend950 (arch35) host tiling source lives in
    # op_host/arch35 and is not covered by the add_modules_sources GLOB.
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/arch35/cross_attention_tiling_arch35.cpp
        ${CMAKE_CURRENT_LIST_DIR}/arch35/cross_attention_tiling.cpp)
endif()
