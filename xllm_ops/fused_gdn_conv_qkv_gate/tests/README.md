# 自验说明

本目录随代码仓提供任务原始接口文件与自验脚本：

- `op.json`：算子原型（11 输入 / 6 输出 / 4 属性）
- `case.json`：66 条精度用例（16 固定 + 38 随机 + 12 组合边界）
- `generate_data.py`：生成 66 条精度输入及 16 条固定性能输入
- `golden.py`：参考实现（float64 参考，按目标 dtype 舍入）

完整自验包（含 `inputs/`、`golden/`、`perf/`、`facts.json` 和完整 `readme.md`，以及 `compute_gate=false` 单测与 7 条评审回归用例）位于私仓 `KCN258/xllm-fused-gdn` 的 `task_submission/selftest/`。本仓库的 `tests/` 用于随代码审阅测试入口和脚本；完整数据不重复提交到代码仓。

## 环境

```bash
source /usr/local/Ascend/cann-9.2.2/set_env.sh
source /usr/local/Ascend/cann-9.2.2/opp/vendors/custom_xllm_math/bin/set_env.bash
export DDK_PATH=/usr/local/Ascend/cann-9.2.2
export NPU_HOST_LIB=/usr/local/Ascend/cann-9.2.2/lib64
```

- AscendOpTest：`https://gitcode.com/HIT1920/AscendOpTest`
- `aclnn-gen`：在 `AscendOpTest/aclnn-gen` 执行 `python3 -m pip install .`
- 环境缺少 `python` 命令时，可建立 `python -> python3` 软链

## 生成输入

```bash
cd tests
python3 generate_data.py --suite all       # 66 条精度输入到 generated_data/v1
python3 generate_data.py --suite perf      # 仅生成 16 条固定性能输入
```

`generate_data.py` 需要 torch/torch_npu 可用；若只需 CPU 生成，可在 source CANN 环境后设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`。脚本会生成 `generated_data/v1/case.generated.json`（绝对路径的 `expect_func`）。

## AscendOpTest 兼容处理（重要）

任务原始 `op.json`/`case.json` 使用 `attr_desc` 和输出名 `conv_cache_out`。当前 AscendOpTest 的 `aclnn-gen`/in-place 检测要求：

1. `op.json` 顶层属性数组键名为 `attr`（不是 `attr_desc`）；
2. 为触发 in-place 输出检测，测试原型与测试用例中的输出名应改为与输入 `conv_cache` 同名，即 `conv_cache`；这只是测试描述符的局部别名，**实际算子接口仍是 `conv_cache_out`**。

完整包内的 `op.ascendtest.json`、`case.ascendtest.json` 已完成这些转换；对应关系：

- `op.json` → `op.ascendtest.json`：`attr_desc` → `attr`，输出 `conv_cache_out` → `conv_cache`
- `case.json` → `case.ascendtest.json`：输出 `conv_cache_out` → `conv_cache`，`data_path` 指向 `inputs/<case>/...`，`expect_func` 指向包内 `golden.py`

原始 `op.json`/`case.json` 仍作为接口规范保留。

## 编译/运行 ACLNN 测试工程

```bash
# 在 AscendOpTest 目录下，先安装 aclnn-gen
python3 -m pip install ./aclnn-gen

# 从任务目录（或包含 op/case 的目录）生成 ACLNN 测试工程
aclnngen op.ascendtest.json case.ascendtest.json \
  -o /workspace/gdn_work/aclnn_test \
  --op-path /usr/local/Ascend/cann-9.2.2/opp/vendors/custom_xllm_math/op_api \
  --op-type custom

# 生成工程的 CMakeLists.txt 需追加 aclnnop 头文件路径：
#   ${CUST_PKG_PATH}/include/aclnnop
# 然后设置 DDK_PATH/NPU_HOST_LIB 并手动执行 build_aclnn.sh
cd /workspace/gdn_work/aclnn_test
bash build_aclnn.sh

# run_test.py 的 -a 参数必须为相对路径（从 /workspace 执行）
cd /workspace
python3 /workspace/AscendOpTest/run_test.py \
  -i /workspace/.../op.ascendtest.json \
  -c /workspace/.../case.ascendtest.json \
  -n dec_b1_d4096 \
  -a gdn_work/aclnn_test \
  --op-path /usr/local/Ascend/cann-9.2.2/opp/vendors/custom_xllm_math/op_api
```

注意：不要同时传入 `--build`，否则 `run_test.py` 会重新生成工程并覆盖手工修改的 CMakeLists.txt；首次生成后按上述方式构建，再运行测试。

## 结果

- 精度：66/66 用例通过（396/396 输出）。
- 额外单测：`compute_gate=false`（g_out/beta_out 全零，q/k/v/cache 与 golden 一致）。
- 评审回归：7/7 用例通过（FN in-place 多序列、FN 跨序列 read/write 槽重叠、Hv=128、ring 尾部 16/17、193-382 非对齐 split BF16/FP16/FP32）。`generate_data.py` 新增测试专用 `slot_mode='cross'`（read 0..N-1、write 1..N），仅用于跨槽回归；66 条任务用例生成不变。任务书 §2.4 要求批内写槽位互异且不与其他序列读槽位冲突，`reg_fn_overlap` 仅作为 out-of-contract 防御性回归。
- 性能：16/16 固定性能用例通过（`msprof op`，warm-up 15，launch-count 30，详见 `3.1/3.2` 报告与私仓 `selftest/perf/`）。
- 内存：UPDATE 与通用路径 `GetWorkspaceSize` 为 0；fast FN 路径为共享 init-state 快照返回 `16MB + blockDim*32 + numCacheSlots*cacheHist*cacheStride*2`；无 qkv 同尺度 HBM 中间缓冲。

完整命令、原始日志与逐例误差见私仓 `task_submission/`。
