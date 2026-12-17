# Copyright 2026 The xLLM Authors. All Rights Reserved.
# 将路由投影注册为 ACLNN 算子，仅为该核引入 CATLASS 矩阵模板。

if(NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

set(_MEGA_MOE_EC_ROUTER_INC_OPTS
    -I${CANN_3RD_LIB_PATH}/catlass/include
    -I${CMAKE_CURRENT_LIST_DIR}/../../common
)

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        mega_moe_ec_router_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME MegaMoeEcRouter
    OPTIONS
        -std=c++17
        -DCATLASS_ARCH=2201
        -DL2_CACHE_HINT
        ${_MEGA_MOE_EC_ROUTER_INC_OPTS}
        -Wno-deprecated-declarations
        -Wno-error
        -mllvm -cce-aicore-stack-size=0x8000
        -mllvm -cce-aicore-function-stack-size=0x8000
        -mllvm -cce-aicore-addr-transform
        -mllvm -cce-aicore-dcci-insert-for-scalar=false
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE mega_moe_ec_router ACLNNTYPE aclnn)
endif()
