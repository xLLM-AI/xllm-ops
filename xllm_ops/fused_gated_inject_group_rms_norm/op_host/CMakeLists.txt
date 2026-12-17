# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE fused_gated_inject_group_rms_norm_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME FusedGatedInjectGroupRmsNorm
    OPTIONS
        --cce-auto-sync=off
        -Wno-deprecated-declarations
        -Wno-error
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE fused_gated_inject_group_rms_norm ACLNNTYPE aclnn)
endif()
