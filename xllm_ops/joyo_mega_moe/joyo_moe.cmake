# Copyright 2026 The xLLM Authors. All Rights Reserved.

set(JOYO_MOE_ROOT "${CMAKE_CURRENT_LIST_DIR}")

function(joyo_moe_compile_options op_name)
    set(catccos "$ENV{CATCCOS_PATH}")
    set(shmem "$ENV{SHMEM_HOME_PATH}")
    if(NOT shmem)
        set(shmem "${catccos}/3rdparty/shmem/install")
    endif()
    if(NOT EXISTS "${catccos}/include/catccos/catccos.hpp" OR
       NOT EXISTS "${catccos}/3rdparty/catlass/include/catlass/catlass.hpp" OR
       NOT IS_DIRECTORY "${shmem}/shmem/include")
        message(FATAL_ERROR "JoyOV2 MegaMoE requires CATCCOS_PATH with CATLASS and built SHMEM (SHMEM_HOME_PATH)")
    endif()

    add_ops_compile_options(
        OP_NAME ${op_name}
        OPTIONS -std=c++17 -DCATLASS_ARCH=2201 -DL2_CACHE_HINT -DJOYO_WEIGHT_NZ=0
                -I${JOYO_MOE_ROOT}/common
                -I${catccos}/include -I${catccos}/3rdparty/catlass/include -I${catccos}/utils
                -I${shmem}/shmem/include -I${shmem}/shmem/src -I${shmem}/shmem/src/device
                -Wno-deprecated-declarations -Wno-error
                -mllvm -cce-aicore-stack-size=0x8000
                -mllvm -cce-aicore-function-stack-size=0x8000
                -mllvm -cce-aicore-addr-transform
                -mllvm -cce-aicore-dcci-insert-for-scalar=false
    )
endfunction()
