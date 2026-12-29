# Copyright 2026 The xLLM Authors. All Rights Reserved.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE xvae_conv_def.cpp)
endif()

set(XVAE_ASC_INCLUDE "${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/asc/include")

add_ops_compile_options(
    OP_NAME XvaeConv
    OPTIONS -I${XVAE_ASC_INCLUDE} -I${XVAE_ASC_INCLUDE}/adv_api -O3 --cce-auto-sync=on -Wno-deprecated-declarations
)

if (NOT BUILD_OPS_RTY_KERNEL)
    if ("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
        set(CONV3D_DIR "${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/conv3d_v2")
        add_ops_compile_options(OP_NAME XvaeConv COMPUTE_UNIT ascend950 OPTIONS -I${CONV3D_DIR})
        # arch35 uses a larger descriptor than the default packed kernel.
        if (ADD_OPS_COMPILE_OPTION_V2)
            add_ops_compile_options(OP_NAME XvaeConv COMPUTE_UNIT ascend950 OPTIONS --tiling_key=3510)
        else()
            add_ops_tiling_keys(OP_NAME XvaeConv COMPUTE_UNIT ascend950 TILING_KEYS 3510)
        endif()
        add_modules_sources(OPTYPE xvae_conv ACLNNTYPE aclnn
            OP_API_INDEPENDENT ON OP_API_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../op_api")
        target_include_directories(ophost_xllm_tiling_obj PRIVATE "${CONV3D_DIR}")
    else()
        add_modules_sources(OPTYPE xvae_conv ACLNNTYPE aclnn)
    endif()
    target_include_directories(ophost_xllm_tiling_obj PRIVATE "${XVAE_ASC_INCLUDE}")
endif()
