#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors. All Rights Reserved.
set -euo pipefail
output_dir=$(realpath -m "${1:-$(dirname "$0")/build}")
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
: "${CATCCOS_PATH:?Set CATCCOS_PATH to the CATCCOS checkout}"
: "${SHMEM_HOME_PATH:=$CATCCOS_PATH/3rdparty/shmem/install}"
c=$CATCCOS_PATH
s=$SHMEM_HOME_PATH/shmem
a=$ASCEND_HOME_PATH
t=$a/compiler/tikcpp/tikcfw
mkdir -p "$output_dir"
build_weight_layout() {
  local format="$1" output="$2"
  bisheng -DJOYO_WEIGHT_NZ="$format" -O2 -shared -fPIC -std=c++17 -xcce --cce-aicore-arch=dav-c220 \
    -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 \
    -mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false \
    -DCATLASS_ARCH=2201 -DL2_CACHE_HINT -I"$c/include" -I"$c/3rdparty/catlass/include" -I"$c/utils" \
    -I"$a/include" -I"$a/include/aclnn" -I"$t" -I"$t/impl" -I"$t/interface" -I"$a/aarch64-linux/include" \
    -I"$a/aarch64-linux/pkg_inc/runtime" -I"$a/include/experiment/runtime" -I"$a/include/experiment/msprof" \
    -I"$s/include" -I"$s/src" -I"$s/src/device" -I"$PWD/common" joyo_moe_runtime.cpp -L"$a/lib64" -L"$s/lib" -Wl,-rpath,"$s/lib" \
    -lruntime -lstdc++ -lm -lascendcl -lshmem -lgraph_base -ltiling_api -lplatform -lregister -lnnopbase \
    -o "$output"
  sha256sum "$output"
}
build_weight_layout 0 "$output_dir/libxllm_joyo_mega_moe.so"
build_weight_layout 1 "$output_dir/libxllm_joyo_mega_moe_nz.so"
