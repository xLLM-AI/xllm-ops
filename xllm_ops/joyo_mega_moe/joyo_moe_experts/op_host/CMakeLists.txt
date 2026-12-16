# Copyright 2026 The xLLM Authors. All Rights Reserved.

include(${CMAKE_CURRENT_LIST_DIR}/../../joyo_moe.cmake)

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE joyo_moe_experts_def.cpp)
endif()

joyo_moe_compile_options(JoyoMoeExperts)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE joyo_moe_experts ACLNNTYPE aclnn)
endif()
