# GroupedMatmulWeightNzQwen 测试报告

| 项 | 内容 |
|---|---|
| 算子 | `GroupedMatmulWeightNzQwen`（`xllm_ops/grouped_matmul_weight_nz_qwen/`） |
| 测试文件 | `test/python_test/test_grouped_matmul_weight_nz_qwen.py` |
| 代码提交 | PR #147 分支 `feat/grouped-matmul-weight-nz-qwen`（`983a6f6` 起，含 key 0 补测） |
| 测试日期 | 2026-12-22 |
| 验证环境 | dev-server-100（`11.87.191.100`），容器 `wjh_ri_perf_922` |
| 硬件 / CANN | Ascend910_93（A3），CANN 9.2.2 |
| 软件栈 | Python 3.12.16，torch 2.12.0，torch_npu 2.12.0，pytest 9.2.0 |

## 1. 环境与构建确认

- 容器内仓库 `/root/laser_test/xllm-ops` 的算子源码与待提交版本逐文件 md5 一致；
- 通过 `xllm_ops/build_aclnn.sh` 编译安装算子，vendor `custom_xllm_math` 安装成功；
- `GroupedMatmulWeightNzQwen_*.json` 的 `kernelList` 含两条内核，`nm` 可见两个内核符号：
  `GroupedMatmulWeightNzQwen_*_0`（key 0 基线回落）与 `GroupedMatmulWeightNzQwen_*_1`（key 1 专用 kernel）；
- `test/python_test/custom_ops_lib` 重新编译安装，`custom_ops.grouped_matmul_weight_nz_qwen_npu` 可正常导入。

## 2. 执行命令

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-9.2.2/opp/vendors/custom_xllm_math/bin/set_env.bash
cd /root/laser_test/xllm-ops/test/python_test
export PYTHONPATH=$PWD:$PYTHONPATH
timeout -k 5 60s python3 -m pytest -q test_grouped_matmul_weight_nz_qwen.py -v
```

## 3. 结果汇总

全量 36 条用例（33 条正确性 + 3 条参数校验负例）分两批执行：

```text
# key 0 基线回落（-k "fallback"）
collected 36 items / 21 deselected / 15 selected
test_grouped_matmul_weight_nz_qwen.py ...............                    [100%]
=============== 15 passed, 21 deselected, 15 warnings in 27.86s ================
EXIT_KEY0=0

# key 1 专用 kernel + 参数校验负例（-k "not fallback"）
collected 36 items / 15 deselected / 21 selected
test_grouped_matmul_weight_nz_qwen.py .....................              [100%]
=============== 21 passed, 15 deselected, 15 warnings in 22.68s ================
EXIT_KEY1=0
```

- 总计 36 条用例：**36 passed / 0 failed**，两批退出码均为 0；
- 其中 33 条正确性用例（CPU fp32 golden 对比，容差 `max abs err ≤ 5e-3`），3 条参数校验负例；
- key 0 基线回落 15 条、key 1 专用 kernel 18 条、参数校验负例 3 条。

## 4. 用例覆盖明细

| 分类 | 用例 | 覆盖路径 | 结果 |
|---|---|---|---|
| 基本形状 | K2048_N1024、K512_N2048、N144、count_type | key 1 | 通过 |
| 最小 / 极端形状 | min_K16_N16_M16、single_token_M1、m_tail_129 | key 1 | 通过 |
| M 分发边界 | M640_boundary（M=640 → key 1） | key 1 | 通过 |
| N 对齐与列宽 | N192_tail、N320_tail、N10240_limit | key 1 | 通过 |
| 分块边界 | expert_m_gt_baseM、tile_tail_2d | key 1 | 通过 |
| group_list 形态 | zero_experts、count_type_zeros、group_list_lt_E、nonuniform_counts | key 1 | 通过 |
| 非 2 的幂 K | K48 | key 1 | 通过 |
| 基线回落（形状边界） | fallback_bigM、fallback_M641_boundary、fallback_single_expert_M641、fallback_single_expert_bigM、fallback_large_M（M=2048） | key 0 | 通过 |
| 基线回落（参数形态） | fallback_count_type、fallback_zero_experts、fallback_count_type_zeros、fallback_group_list_lt_E、fallback_nonuniform | key 0 | 通过 |
| 基线回落（K/N 边界） | fallback_K16_min、fallback_K48、fallback_N16_min、fallback_N320_tail、fallback_N10240_limit | key 0 | 通过 |
| 参数校验负例 | reject_N_over_limit、reject_group_list_longer_than_E、reject_weight_k_mismatch | aclnn 拒绝 | 通过 |

> 注：`fallback_single_expert_bigM` 覆盖基线 `MNBlockIdxCompute` 的 `blockDimM > 5` 对角分块路径，本次已在真实 NPU 上验证通过。

## 5. 910B 配置与交叉编译验证

`xllm_ops/build_aclnn.sh` 的 `ascend910b` 与 `ascend910_93` 两个 SOC 分支均已注册
`grouped_matmul_weight_nz_qwen`；`op_host/grouped_matmul_weight_nz_qwen_def.cpp` 中同时声明
`ascend910b` 与 `ascend910_93` 的 AICore 配置。

在 dev-server-100 容器内使用 CANN 9.2.2 工具链对 `ascend910b` 做交叉编译：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/laser_test/xllm-ops
bash build.sh -n grouped_matmul_weight_nz_qwen -c ascend910b \
  --build-dir=/root/laser_test/xllm-ops/build \
  --no-build-flash --no-build-transformer
```

结果：

- `opc` 以 `--soc_version=Ascend910B1 --tiling_key="0,1"` 编译成功；
- 产物 `GroupedMatmulWeightNzQwen_*.o` 的 `nm` 符号包含 `_0`（基线回落）与 `_1`（Qwen kernel）两个内核；
- JSON `kernelList` 含两条内核记录；
- 本环境无 910B 硬件，910B 侧仅完成交叉编译验证，尚未上板做精度与性能测试。
