# Copyright 2026 The xLLM Authors. All Rights Reserved.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        fused_gdn_conv_qkv_gate_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME FusedGdnConvQkvGate
    OPTIONS
        --cce-auto-sync=on
        -Wno-deprecated-declarations
        -Wno-error
        "-I${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel"
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE fused_gdn_conv_qkv_gate ACLNNTYPE aclnn)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/pkg_inc
    )
    if (TARGET ${OPHOST_NAME}_opapi_obj)
        target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
        )
    endif()
endif()
