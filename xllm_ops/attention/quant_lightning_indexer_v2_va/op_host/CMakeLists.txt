# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        quant_lightning_indexer_v2_va_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME QuantLightningIndexerV2Va
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -Werror
            -mllvm -cce-vf-remove-membar=false
            -mllvm -cce-aicore-hoist-movemask=false
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE quant_lightning_indexer_v2_va ACLNNTYPE aclnn_inner)
endif()

if (ENABLE_BUILT_IN)
    set(qli_license_dir share/info/ops_xllm/licenses)
else()
    set(qli_license_dir packages/vendors/${VENDOR_NAME}_xllm_math/licenses)
endif()
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/ops-transformer/LICENSE"
        DESTINATION "${qli_license_dir}" RENAME CANN-Open-Software-License-Agreement-2.0.txt)
