# Copyright 2026 The xLLM Authors. All Rights Reserved.
# The package scanner sees this directory as one operator. Only the child
# op_host entries should be exported to the kernel and packaging targets.
get_filename_component(ec_dir "${CMAKE_CURRENT_SOURCE_DIR}" DIRECTORY)
list(REMOVE_ITEM OP_LIST mega_moe_ec)
list(REMOVE_ITEM OP_DIR_LIST "${ec_dir}")
set(OP_LIST "${OP_LIST}" PARENT_SCOPE)
set(OP_DIR_LIST "${OP_DIR_LIST}" PARENT_SCOPE)

if(NOT ENABLE_EXPERIMENTAL AND "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    list(REMOVE_ITEM ASCEND_OP_NAME mega_moe_ec)
    set(ASCEND_OP_NAME "${ASCEND_OP_NAME}" PARENT_SCOPE)
    add_subdirectory("${ec_dir}" operators)
endif()
