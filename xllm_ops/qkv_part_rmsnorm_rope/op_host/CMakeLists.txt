# Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE qkv_part_rmsnorm_rope_def.cpp)
endif ()

# Select CATLASS_ARCH by target SOC (mirrors x_attention / beam_search_group).
# A5 (Ascend950 / ascend310p5) needs CATLASS_ARCH=3510, the repo-vendored
# kernel_utils include (BlockMmadTla / MmadPingpongTlaMulti) and the same AIC
# codegen flag pre_process_fwd_kernel_merged uses; A2/A3 keep CATLASS_ARCH=2201
# and the original options verbatim (byte-identical command line).
string(TOLOWER "${SOC_VERSION}" _QKV_SOC_LOWER)
string(TOLOWER "${ASCEND_COMPUTE_UNIT}" _QKV_UNIT_LOWER)
if(_QKV_SOC_LOWER MATCHES "ascend950" OR _QKV_SOC_LOWER MATCHES "ascend310p5"
   OR _QKV_UNIT_LOWER MATCHES "ascend950" OR _QKV_UNIT_LOWER MATCHES "ascend310p5")
    add_ops_compile_options(
        OP_NAME QkvPartRmsnormRope
        OPTIONS
            -DCATLASS_ARCH=3510
            -I${OPS_XLLM_COMMON_INC}/kernel
            -mllvm -cce-aicore-dcci-before-kernel-end=false
            -I${CMAKE_CURRENT_LIST_DIR}/../../qkv_projection_rmsnorm_rope_gate/op_kernel/private_include
            -I${CANN_3RD_LIB_PATH}/catlass/include
            -Wno-deprecated-declarations
    )
else()
    add_ops_compile_options(
        OP_NAME QkvPartRmsnormRope
        OPTIONS
            -DCATLASS_ARCH=2201
            -I${CMAKE_CURRENT_LIST_DIR}/../../qkv_projection_rmsnorm_rope_gate/op_kernel/private_include
            -I${CANN_3RD_LIB_PATH}/catlass/include
            -Wno-deprecated-declarations
    )
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE qkv_part_rmsnorm_rope ACLNNTYPE aclnn)
endif ()
