# Copyright 2026 The xLLM Authors. All Rights Reserved.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE xvae_conv_nd_def.cpp)
endif()

set(XVAE_ASC_INCLUDE "${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/asc/include")

set(CONV3D_DIR "${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/conv3d_v2")

add_ops_compile_options(
    OP_NAME XvaeConvNd
    OPTIONS -I${CONV3D_DIR} -I${XVAE_ASC_INCLUDE} -I${XVAE_ASC_INCLUDE}/adv_api -O3 --cce-auto-sync=on -Wno-deprecated-declarations
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE xvae_conv_nd ACLNNTYPE aclnn)
    target_include_directories(ophost_xllm_tiling_obj PRIVATE "${CONV3D_DIR}")
endif()
