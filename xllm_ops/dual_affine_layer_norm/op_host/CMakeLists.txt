# Copyright 2026 The xLLM Authors. All Rights Reserved.

add_op_to_compiled_list()
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel)

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        dual_affine_layer_norm_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME DualAffineLayerNorm
    OPTIONS --cce-auto-sync=on
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE dual_affine_layer_norm ACLNNTYPE aclnn)
endif()
