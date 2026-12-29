# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Run routing, expert computation and owner aggregation in one MIX launch.

if(NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

set(_MEGA_MOE_EC_OVERLAP_INC_OPTS
    -I${CANN_3RD_LIB_PATH}/catlass/include
    -I${CMAKE_CURRENT_LIST_DIR}/../../common
)

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        mega_moe_ec_overlap_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME MegaMoeEcOverlap
    OPTIONS
        -std=c++17
        -DASCENDC_DUMP=0
        -DCATLASS_ARCH=2201
        -DL2_CACHE_HINT
        ${_MEGA_MOE_EC_OVERLAP_INC_OPTS}
        -Wno-deprecated-declarations
        -Wno-error
        -mllvm -cce-aicore-stack-size=0x8000
        -mllvm -cce-aicore-function-stack-size=0x8000
        -mllvm -cce-aicore-addr-transform
        -mllvm -cce-aicore-dcci-insert-for-scalar=false
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE mega_moe_ec_overlap ACLNNTYPE aclnn)
    if (BUILD_OPEN_PROJECT)
        install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../common/mega_moe_ec_profile.h"
                      "${CMAKE_CURRENT_SOURCE_DIR}/../../common/mega_moe_ec_window.h"
                DESTINATION "${ACLNN_INC_INSTALL_DIR}")
    endif()
endif()
