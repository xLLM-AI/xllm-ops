# Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

add_modules_sources(OPTYPE alltoall_gate_matmul_rmsnorm_gate_add ACLNNTYPE aclnn_inner)
target_sources(${OPHOST_NAME}_opdef_aclnn_inner_obj INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/../alltoall_gate_matmul_rmsnorm_gate_add_def.cpp)
target_sources(${OPHOST_NAME}_aclnn_exclude_headers INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_api/aclnn_alltoall_gate_matmul_rmsnorm_gate_add.h)
target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE ${ASCEND_AUTOGEN_DIR}/inner)
