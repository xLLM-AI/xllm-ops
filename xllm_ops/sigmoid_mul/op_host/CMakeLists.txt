# Copyright 2026 The xLLM Authors. All Rights Reserved.
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        sigmoid_mul_def.cpp
    )
endif()

# A5 (Ascend950) uses the arch35 VF kernel and manual pipeline sync; A3/A2 keep
# the original auto-sync options byte-for-byte.
string(TOLOWER "${SOC_VERSION}" _SM_SOC_LOWER)
string(TOLOWER "${ASCEND_COMPUTE_UNIT}" _SM_UNIT_LOWER)
if(_SM_SOC_LOWER MATCHES "ascend950" OR _SM_SOC_LOWER MATCHES "ascend310p5"
   OR _SM_UNIT_LOWER MATCHES "ascend950" OR _SM_UNIT_LOWER MATCHES "ascend310p5")
    add_ops_compile_options(
        OP_NAME SigmoidMul
        OPTIONS
            --cce-auto-sync=off
            -Wno-deprecated-declarations
            -Wno-error
    )
else()
    add_ops_compile_options(
        OP_NAME SigmoidMul
        OPTIONS
            --cce-auto-sync=on
            -Wno-deprecated-declarations
            -Wno-error
    )
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE sigmoid_mul ACLNNTYPE aclnn_exclude)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/pkg_inc
    )
endif()
