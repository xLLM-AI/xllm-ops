# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Run routing, expert computation and owner aggregation in one MIX launch.

if(ENABLE_EXPERIMENTAL OR (NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT AND
                           NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT))
    # The package scanner includes top-level operators before checking the SoC.
    get_filename_component(ec_dir "${CMAKE_CURRENT_SOURCE_DIR}" DIRECTORY)
    list(REMOVE_ITEM OP_LIST mega_moe_ec)
    list(REMOVE_ITEM OP_DIR_LIST "${ec_dir}")
    set(OP_LIST "${OP_LIST}" PARENT_SCOPE)
    set(OP_DIR_LIST "${OP_DIR_LIST}" PARENT_SCOPE)
    return()
endif()

if(NOT "mega_moe_ec" IN_LIST OP_LIST)
    add_op_to_compiled_list()
endif()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        mega_moe_ec_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME MegaMoeEc
    OPTIONS
        -std=c++17
        -DASCENDC_DUMP=0
        -DL2_CACHE_HINT
        -I${CANN_3RD_LIB_PATH}/catlass/include
        -I${CMAKE_CURRENT_LIST_DIR}/../common
        -Wno-deprecated-declarations
        -Wno-error
        -mllvm -cce-aicore-stack-size=0x8000
        -mllvm -cce-aicore-function-stack-size=0x8000
        -mllvm -cce-aicore-addr-transform
        -mllvm -cce-aicore-dcci-insert-for-scalar=false
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE mega_moe_ec ACLNNTYPE aclnn)
    if (BUILD_OPEN_PROJECT)
        install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../common/mega_moe_ec_dims.h"
                      "${CMAKE_CURRENT_SOURCE_DIR}/../common/mega_moe_ec_profile.h"
                      "${CMAKE_CURRENT_SOURCE_DIR}/../common/mega_moe_ec_window.h"
                DESTINATION "${ACLNN_INC_INSTALL_DIR}")
    endif()
endif()
