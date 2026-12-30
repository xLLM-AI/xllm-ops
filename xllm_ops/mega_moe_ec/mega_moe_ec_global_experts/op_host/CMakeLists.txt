# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Select global tokens and run the local expert pipeline.

if(NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../common/communication.cmake")

set(_MEGA_MOE_EC_GLOBAL_EXPERTS_INC_OPTS
    -I${CANN_3RD_LIB_PATH}/catlass/include
    -I${CMAKE_CURRENT_LIST_DIR}/../../common
    -I${CMAKE_CURRENT_LIST_DIR}/../../mega_moe_ec_route/op_kernel
    -I${CMAKE_CURRENT_LIST_DIR}/../../mega_moe_ec_experts/op_kernel
    -I${CATCCOS_PATH}/include
    -I${SHMEM_DIR}/include
    -I${SHMEM_DIR}/src
    -I${SHMEM_DIR}/src/device
)

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        mega_moe_ec_global_experts_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME MegaMoeEcGlobalExperts
    OPTIONS
        -std=c++17
        -DASCENDC_DUMP=0
        -DCATLASS_ARCH=2201
        -DL2_CACHE_HINT
        ${_MEGA_MOE_EC_GLOBAL_EXPERTS_INC_OPTS}
        -Wno-deprecated-declarations
        -Wno-error
        -mllvm -cce-aicore-stack-size=0x8000
        -mllvm -cce-aicore-function-stack-size=0x8000
        -mllvm -cce-aicore-addr-transform
        -mllvm -cce-aicore-dcci-insert-for-scalar=false
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE mega_moe_ec_global_experts ACLNNTYPE aclnn)
    if (BUILD_OPEN_PROJECT)
        install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../common/mega_moe_ec_profile.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/../../common/mega_moe_ec_world.h"
                DESTINATION "${ACLNN_INC_INSTALL_DIR}")
    endif()
endif()
