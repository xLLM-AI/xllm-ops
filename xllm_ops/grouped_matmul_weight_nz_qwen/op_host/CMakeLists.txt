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
    target_sources(op_host_aclnnExc PRIVATE
        grouped_matmul_weight_nz_qwen_def.cpp
    )
endif()

# 0 = 基线 kernel（未覆盖形状回落），1 = qwen kernel。两个 key 各编一份 kernel，
# 编译期 TILING_KEY_VAR 是常量，kernel 入口里另一条分支不会进入 binary。
add_ops_tiling_keys(
    OP_NAME GroupedMatmulWeightNzQwen
    TILING_KEYS 0 1
)

add_ops_compile_options(
    OP_NAME GroupedMatmulWeightNzQwen
    OPTIONS --cce-auto-sync=on
            -Wno-deprecated-declarations
            -Wno-error
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE grouped_matmul_weight_nz_qwen ACLNNTYPE aclnn)
endif()
