# Copyright 2026 The xLLM Authors. All Rights Reserved.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE xvae_conv_def.cpp)
endif()

set(XVAE_ASC_INCLUDE "${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/asc/include")
set_property(SOURCE xvae_conv_tiling.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${XVAE_ASC_INCLUDE}")

add_ops_compile_options(
    OP_NAME XvaeConv
    OPTIONS -I${XVAE_ASC_INCLUDE} -I${XVAE_ASC_INCLUDE}/adv_api -O3 --cce-auto-sync=on -Wno-deprecated-declarations
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE xvae_conv ACLNNTYPE aclnn)
endif()
