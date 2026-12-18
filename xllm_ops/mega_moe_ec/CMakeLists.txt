# Copyright 2026 The xLLM Authors. All Rights Reserved.
# 常规 OPP 打包和逐目录构建共用此入口，按 ASCEND_OP_NAME 筛选算子。
file(GLOB SUBDIRECTORIES LIST_DIRECTORIES true RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/mega_moe_ec_*)
foreach(SUBDIR ${SUBDIRECTORIES})
    if(ASCEND_OP_NAME AND NOT ASCEND_OP_NAME MATCHES "^(all|ALL)$" AND NOT SUBDIR IN_LIST ASCEND_OP_NAME)
        continue()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUBDIR}/CMakeLists.txt")
        add_subdirectory(${SUBDIR})
    endif()
endforeach()
