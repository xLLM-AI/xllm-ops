# Copyright 2026 The xLLM Authors. All Rights Reserved.
# 注册专家融合算子，配置矩阵与通信模板，并导出框架和 Tiling 共用的窗口布局。

if(NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

set(CATCCOS_PATH "$ENV{CATCCOS_PATH}")
if(NOT CATCCOS_PATH)
    set(CATCCOS_PATH "${CANN_3RD_LIB_PATH}/catccos")
endif()
set(SHMEM_DIR "$ENV{SHMEM_HOME_PATH}/shmem")
if(NOT DEFINED ENV{SHMEM_HOME_PATH} OR "$ENV{SHMEM_HOME_PATH}" STREQUAL "")
    set(SHMEM_DIR "${CATCCOS_PATH}/3rdparty/shmem/install/shmem")
endif()
if(NOT EXISTS "${CATCCOS_PATH}/include/catccos/catccos.hpp" OR
   NOT EXISTS "${SHMEM_DIR}/include/shmem.h" OR NOT IS_DIRECTORY "${SHMEM_DIR}/src/device")
    if(ASCEND_OP_NAME MATCHES "^mega_moe_ec_[a-z]+(;mega_moe_ec_[a-z]+)*$")
        message(FATAL_ERROR "mega_moe_ec_experts requires CATCCOS_PATH and a built SHMEM installation (SHMEM_HOME_PATH)")
    endif()
    message(STATUS "Skipping mega_moe_ec_experts because CATCCOS or SHMEM is unavailable")
    return()
endif()

set(_MEGA_MOE_EC_EXPERTS_INC_OPTS
    -I${CANN_3RD_LIB_PATH}/catlass/include
    -I${CMAKE_CURRENT_LIST_DIR}/../../common
    -I${CATCCOS_PATH}/include
    -I${SHMEM_DIR}/include
    -I${SHMEM_DIR}/src
    -I${SHMEM_DIR}/src/device
)

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        mega_moe_ec_experts_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME MegaMoeEcExperts
    OPTIONS
        -std=c++17
        -DCATLASS_ARCH=2201
        -DL2_CACHE_HINT
        ${_MEGA_MOE_EC_EXPERTS_INC_OPTS}
        -Wno-deprecated-declarations
        -Wno-error
        -mllvm -cce-aicore-stack-size=0x8000
        -mllvm -cce-aicore-function-stack-size=0x8000
        -mllvm -cce-aicore-addr-transform
        -mllvm -cce-aicore-dcci-insert-for-scalar=false
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE mega_moe_ec_experts ACLNNTYPE aclnn)
    if (BUILD_OPEN_PROJECT)
        install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../common/mega_moe_ec_profile.h"
                DESTINATION "${ACLNN_INC_INSTALL_DIR}")
    endif()
endif()
