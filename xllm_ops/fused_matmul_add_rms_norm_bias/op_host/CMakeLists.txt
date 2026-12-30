# Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE fused_matmul_add_rms_norm_bias_def.cpp)
endif ()

# A5 (Ascend950) only: CATLASS_ARCH=3510, repo-vendored kernel_utils include
# (BlockMmadTla / MmadPingpongTlaMulti) and AIC codegen options.
add_ops_compile_options(
    OP_NAME FusedMatmulAddRmsNormBias
    OPTIONS
        -DCATLASS_ARCH=3510
        -I${OPS_XLLM_COMMON_INC}/kernel
        -mllvm -cce-aicore-dcci-before-kernel-end=false
        -I${CANN_3RD_LIB_PATH}/catlass/include
        -Wno-deprecated-declarations
)

# Tiling key 0: CV 1:2 (prefill, and decode rows > 32); key 1: CV 1:1 decode.
add_ops_tiling_keys(
    OP_NAME FusedMatmulAddRmsNormBias
    TILING_KEYS 0 1
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE fused_matmul_add_rms_norm_bias ACLNNTYPE aclnn)
endif ()
