# Copyright 2026 The xLLM Authors. All Rights Reserved.
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE fused_gated_inject_group_rms_norm_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME FusedGatedInjectGroupRmsNorm
    OPTIONS --cce-auto-sync=on -Wno-deprecated-declarations -Wno-error
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE fused_gated_inject_group_rms_norm ACLNNTYPE aclnn_exclude)
endif()
