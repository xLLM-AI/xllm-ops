# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm-ops/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE row_col_int8_quant_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME RowColInt8Quant
    OPTIONS --cce-auto-sync=on
            -Wno-deprecated-declarations
            -Werror
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE row_col_int8_quant ACLNNTYPE aclnn)
endif()

if (ENABLE_TEST)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../test/python_test/row_col_int8_quant"
        "${CMAKE_CURRENT_BINARY_DIR}/tests"
    )
endif()
