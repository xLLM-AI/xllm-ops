# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

cmake_minimum_required(VERSION 3.19)
project(dense_block_table LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(Torch REQUIRED CONFIG)
find_library(TORCH_PYTHON_LIBRARY torch_python
    PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)

Python_add_library(_native_dense MODULE WITH_SOABI native_dense.cpp)
target_compile_features(_native_dense PRIVATE cxx_std_17)
target_compile_definitions(_native_dense PRIVATE TORCH_EXTENSION_NAME=_native_dense)
target_link_libraries(_native_dense PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}")

set(OP_PACKAGE xllm_ops/triton/dense_block_table)
install(TARGETS _native_dense LIBRARY DESTINATION "${OP_PACKAGE}")
install(FILES ../solution.py DESTINATION "${OP_PACKAGE}")
