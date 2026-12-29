# Copyright 2026 The xLLM Authors. All Rights Reserved.
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE mega_sfa_dcp_def.cpp)
endif()

# Locate PTO-ISA headers whether placed under xllm_ops/mega_sfa_dcp/ or
# xllm_ops/mc2/mega_sfa_dcp/, falling back to CANN 9.1.0 system headers.
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/pto-isa/include")
    set(MEGA_SFA_DCP_PTO_INC
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/pto-isa/include")
elseif (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/pto-isa/include")
    set(MEGA_SFA_DCP_PTO_INC
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/pto-isa/include")
else()
    set(MEGA_SFA_DCP_PTO_INC
        "${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/include")
endif()

# opdesc_parser maps ascend910_9391 -> ascend910_93.
# Explicit sync (--cce-auto-sync=off) is mandatory: the kernel manages all
# intra-core and cross-core FFTS mode=2 synchronization explicitly.
add_ops_compile_options(
    OP_NAME MegaSfaDcp
    COMPUTE_UNIT ascend910_9391
    OPTIONS --cce-auto-sync=off
            -O2
            -Wno-deprecated-declarations
            -Wno-ignored-attributes
            -Wno-error
            -I${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
            -I${MEGA_SFA_DCP_PTO_INC}
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE mega_sfa_dcp ACLNNTYPE aclnn)
endif()
