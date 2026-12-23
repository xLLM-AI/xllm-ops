# tests

本目录放 `FusedGdnConvQkvGate` 的最小调用示例与后续测试骨架（不改动仓库已有 `test/` 目录）。

## 文件

- `test_aclnn_fused_gdn_conv_qkv_gate.cpp`：最小 C++ 调用示例，展示两段式 aclnn 调用与
  `convCache` / `convCacheOutOut` 原地别名用法（单序列 `seq_len=1` 的 decode 场景）。

## 编译示例（板端 CANN 环境）

```bash
CANN_HOME=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
VENDOR_API="${CANN_HOME}/opp/vendors/custom_xllm_math/op_api"
OP_API_INC="${VENDOR_API}/include/aclnnop"
OP_API_LIB="${VENDOR_API}/lib"

g++ -std=c++17 -O2 \
    tests/test_aclnn_fused_gdn_conv_qkv_gate.cpp \
    -I"${CANN_HOME}/include" \
    -I"${CANN_HOME}/aarch64-linux/include" \
    -I"${OP_API_INC}" \
    -L"${CANN_HOME}/lib64" -L"${OP_API_LIB}" \
    -lascendcl -lcust_opapi -Wl,-rpath,"${OP_API_LIB}" \
    -o test_fused_gdn_conv_qkv_gate
```

`aclnn_fused_gdn_conv_qkv_gate.h` 与 `libcust_opapi.so` 由 `bash build.sh -n fused_gdn_conv_qkv_gate -c ascend910_93 --no-build-transformer --no-build-flash` 自动生成并安装到 `${ASCEND_HOME_PATH}/opp/vendors/custom_xllm_math/`。

## 运行示例

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
./test_fused_gdn_conv_qkv_gate
```

示例只做最少的参数构造与调用，不做精度比对。精度验证请使用任务包里的 `golden.py`
（`calc_reference_float64`），按任务书 §3.2 的容差判定，并特别检查：

- `conv_cache_out` 中被写槽位与未写槽位 / 列区间外数据（`conv_cache` 与 `conv_cache_out`
  必须传入同一块显存）；
- `compute_gate=false` 时 `g_out` / `beta_out` 全 0；
- `T == 0` / `N == 0` 空输入时 `GetWorkspaceSize` 返回 `workspaceSize == 0` 且第二段为空操作。

后续可基于仓库 `test/python_test/` 的 `EXEC_NPU_CMD` 模式补充 Python 用例。
