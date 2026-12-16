# Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE qkv_part_rmsnorm_rope_def.cpp)
endif ()

add_ops_compile_options(
    OP_NAME QkvPartRmsnormRope
    OPTIONS
        -DCATLASS_ARCH=2201
        -I${CMAKE_CURRENT_LIST_DIR}/../../qkv_projection_rmsnorm_rope_gate/op_kernel/private_include
        -I${CANN_3RD_LIB_PATH}/catlass/include
        -Wno-deprecated-declarations
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE qkv_part_rmsnorm_rope ACLNNTYPE aclnn)
endif ()
