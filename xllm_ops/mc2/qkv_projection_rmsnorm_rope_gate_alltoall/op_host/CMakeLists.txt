# Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        qkv_projection_rmsnorm_rope_gate_alltoall_def.cpp
    )
endif ()

# The kernel starts from qkv_projection_rmsnorm_rope_gate's. Kernel sources are staged into the build
# directory and compiled there, so the constants header and the private Catlass block header it uses
# are kept as unchanged copies under op_kernel/ (same layout as that operator).
string(TOLOWER "${SOC_VERSION};${ASCEND_COMPUTE_UNIT}" _qkv_target)
if(_qkv_target MATCHES "ascend950|ascend310p5")
    set(_qkv_options -DCATLASS_ARCH=3510
        -mllvm -cce-aicore-dcci-before-kernel-end=false)
else()
    set(_qkv_options -DCATLASS_ARCH=2201)
endif()

add_ops_compile_options(
    OP_NAME QkvProjectionRmsnormRopeGateAlltoall
    OPTIONS
        ${_qkv_options}
        -I${OPS_XLLM_COMMON_INC}/kernel
        -DHCCL_COMM
        -I${CMAKE_CURRENT_LIST_DIR}/../op_kernel/private_include
        -I${CANN_3RD_LIB_PATH}/catlass/include
        -Wno-deprecated-declarations
)

if (NOT BUILD_OPS_RTY_KERNEL)
    # The two-stage aclnn entry is handwritten (it selects the HCCL server type before the launch),
    # so the build only has to generate the inner interface.
    add_modules_sources(OPTYPE qkv_projection_rmsnorm_rope_gate_alltoall ACLNNTYPE aclnn_inner)
endif ()
