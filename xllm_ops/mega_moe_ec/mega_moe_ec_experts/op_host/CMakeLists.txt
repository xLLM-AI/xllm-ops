# Copyright 2026 The xLLM Authors. All Rights Reserved.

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
        -I${CANN_3RD_LIB_PATH}/catlass/include
        -I${CMAKE_CURRENT_LIST_DIR}/../../common
        -I${CATCCOS_PATH}/include
        -I${SHMEM_DIR}/include
        -I${SHMEM_DIR}/src
        -I${SHMEM_DIR}/src/device
        -Wno-deprecated-declarations
        -Wno-error
        -mllvm -cce-aicore-stack-size=0x8000
        -mllvm -cce-aicore-function-stack-size=0x8000
        -mllvm -cce-aicore-addr-transform
        -mllvm -cce-aicore-dcci-insert-for-scalar=false
)

if (NOT BUILD_OPS_RTY_KERNEL)
    # The optional session API composes all four generated ACLNN entries.
    # A single-operator package must only reference its own entry.
    if (BUILD_OPEN_PROJECT AND (NOT ASCEND_OP_NAME OR ASCEND_OP_NAME MATCHES "^(all|ALL)$" OR
        ("mega_moe_ec_router" IN_LIST ASCEND_OP_NAME AND "mega_moe_ec_scores" IN_LIST ASCEND_OP_NAME AND
         "mega_moe_ec_slots" IN_LIST ASCEND_OP_NAME)))
        set(ec_api_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../op_api")
        add_modules_sources(OPTYPE mega_moe_ec_experts ACLNNTYPE aclnn
                            OP_API_INDEPENDENT ON OP_API_DIR "${ec_api_dir}")
        set_source_files_properties(
            "${ec_api_dir}/mega_moe_ec_runtime.cpp"
            TARGET_DIRECTORY ${OPHOST_NAME}_opapi_obj
            PROPERTIES INCLUDE_DIRECTORIES "${ASCEND_AUTOGEN_DIR};${CMAKE_CURRENT_SOURCE_DIR}/../../common"
                       COMPILE_OPTIONS "-isystem;${SHMEM_DIR}/include"
        )
        target_link_libraries(cust_opapi PRIVATE ascendcl)
    else()
        add_modules_sources(OPTYPE mega_moe_ec_experts ACLNNTYPE aclnn)
    endif()
endif()
