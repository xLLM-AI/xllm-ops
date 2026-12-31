# Copyright 2026 The xLLM Authors. All Rights Reserved.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE xvae_join_history_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME XvaeJoinHistory
    OPTIONS -O3 --cce-auto-sync=on -Wno-deprecated-declarations
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE xvae_join_history ACLNNTYPE aclnn)
endif()
