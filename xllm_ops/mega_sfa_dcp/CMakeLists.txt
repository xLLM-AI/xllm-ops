# Copyright 2026 The xLLM Authors. All Rights Reserved.
if ("ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    add_subdirectory(op_host)
endif()
add_op_to_compiled_list()
