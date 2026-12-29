# Copyright 2026 The xLLM Authors. All Rights Reserved.
if(NOT ASCEND_OP_NAME OR ASCEND_OP_NAME MATCHES "^(all|ALL)$" OR
   "mega_moe_ec_overlap" IN_LIST ASCEND_OP_NAME)
    add_subdirectory(mega_moe_ec_overlap)
endif()
