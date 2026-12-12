# laser_attention A5 用例修复总结

日期：2026-12-04
环境：a5host10 / 容器 ware / Ascend950DT_9582 ×8 / CANN 9.1.0
结论：**test_laser_attention.py 3/3 + test_laser_attention_ext.py 8/8 全部 PASSED**；A3 编译回归通过；vendor 全量恢复（130 aclnn 符号），cross_attention 145 用例共存全过。

## 0. v2 增补：A3 实际能力完整对齐（2026-12-04 下午）

范围（经用户确认，详见设计文档 §6）：对齐 A3 host 可达的真实能力集，而非其休眠半成品路径。

| 能力 | 状态 | 验证用例 |
|------|------|----------|
| fp16 dense（MHA） | ✅ v1 已有 | test_laser_attention.py 3 组 |
| bf16 dense | ✅ v2 | ext::gqa[q_dtype1] 同源路径 |
| **GQA**（q head n → kv head n/g，A3 寻址） | ✅ v2 | ext::gqa fp16/bf16 两组 |
| **mixed** bf16 QK + fp16 V → bf16 out（A3 key2 形态与约束：B=1、%256、w<256） | ✅ v2 | ext::mixed |
| **pre_tokens 尾区剔除**（复刻 A3 两种公式：fp16/mixed `inv=(w≥128?128:0)+(256-w)%128`；bf16 `inv=w`） | ✅ v2 | ext::window 两组（w=210 → visible 338 / 302，公式差异被用例钉死） |
| k 长度 128 块截断语义（A3 blockCols=floor 截断） | ✅ v2 | ext::k_truncation（Sk=300→256 列） |
| atten_mask/alibi/drop/keep_prob **接受并忽略**（与 A3 一致） | ✅ v2 | ext::optional_inputs_ignored（-100 mask 不影响输出） |
| 长 KV 多 beat | ✅ | ext::long_kv（Sk=1024） |
| qSeqlen 非 128 对齐 | A5 拒绝 | A3 该形态尾行输出未定义（截断丢弃），无对齐基准；A5 选择安全拒绝 |
| causal/sparse 真实语义 | 不做 | A3 host 恒 `isTriangle=false/sparseMode=0`，kernel 侧半成品（sparseFlag 恒 false、AIV 半路径 return），无golden 基准 |

v2 实现要点：
- kernel 模板 `<Tqk, Tv, Tout>`：统一 dense 三型一致；mixed = bf16 QK × fp16 P/V → fp32 累加 → bf16 输出（分块复用 O 区暂存，规避 P 环竞争）；
- tiling 新增 `headGroupSize/kvHeads/visibleCols` POD 字段（key 3510 ABI v2，88B），visibleCols 按 A3 公式预计算，超出可见列连 QK/PV Mmad 都不发（等价 A3 不计算）；
- def ascend950 升级为与 A3 同构的三列签名（fp16 / bf16 / bf16+fp16→bf16）；
- `RegisterOps.cpp` 的 mixed 输出分支（上游已有）通过 `build_and_run.sh` 重建 wheel 生效。

v2 验证记录：
- 首轮 11 用例 10 过 1 挂（mixed）→ 定位为已安装 wheel 旧于源码 → 重建 wheel 后 **11/11 passed**；
- A3（ascend910_93）单算子编译 0 error；A5 全量 build 0 error；
- 共存回归：cross_attention 空闲态 **145 passed**（首轮批量失败为同机他人占满 HBM 所致，与本次改动无关）；
- 唯一 v2 编译问题：arch35 VEC loop 条件要求 uint16_t（`-Wcce-compat`），已修。

## 1. 失败根因

用例报错 `aclnnLaserAttention ... not in libopapi.so`，根因是 laser_attention 从未做过 A5 移植，三层缺失：

1. **构建列表**：`xllm_ops/build_aclnn.sh` 的 ascend950 分支不含 laser_attention → A5 的
   `libcust_opapi.so` 中无 `aclnnLaserAttention*` 符号（直接原因）；
2. **OpDef 注册**：`laser_attention_def.cpp` 只注册 ascend910/910b/ascend910_93，无 ascend950；
3. **Kernel 架构**：整个 kernel 被 910B 架构宏 `__DAV_C220_CUBE__ / __DAV_C220_VEC__` 门控且无
   else 分支；arch32 的 UB 指针式向量指令与裸 cube 搬移指令在 arch35（`__NPU_ARCH__==3510`）
   不存在，且拓扑硬编码（24 AIC、UB 192K）与 A5 实测（32 AIC / 64 AIV、UB 248K、L0C 256K）不符。

## 2. 修复方案（arch35 目录独立 + 宏隔离，A2/A3 零改动）

按仓库 cross_attention 的 A5 适配模板（三层门控：`__NPU_ARCH__==3510` 换 kernel 源、
`GetSocVersion()==ASCEND950` 换 tiling、CMake `COMPUTE_UNIT ascend950` 加编译选项 + tiling key 3510）。

### 修改文件（7 个存量 + 4 个新增 + 设计文档）

| 文件 | 变更 |
|------|------|
| `xllm_ops/build_aclnn.sh` | ascend950 算子列表追加 "laser_attention" |
| `op_host/laser_attention_def.cpp` | 追加 `AddConfig("ascend950")`（继承默认 fp16/bf16 签名，输出 fp32） |
| `op_host/laser_attention_tiling.h` | 新增 `LaserAttentionArch35TilingData` 类 + `REGISTER_TILING_DATA_CLASS(LaserAttention_3510, ...)` |
| `op_host/laser_attention_tiling.cpp` | TilingFunc 头部加运行时 SoC 路由（仅 ASCEND950 分支，原逻辑原样保留） |
| `op_host/arch35/laser_attention_tiling_arch35.cpp` | 新增：A5 tiling（shape/dtype/attr 校验、task 划分、SetTilingKey(3510)、SetBlockDim(min(taskNum,32))） |
| `op_host/CMakeLists.txt` | ascend950 编译选项（`-DENABLE_CV_COMM_VIA_SSBUF`、`--tiling_key=3510` 双机制）+ arch35 host tiling 源收集（无条件收集，保证 A3 链接） |
| `op_kernel/laser_attention.cpp` | `#if __NPU_ARCH__==3510` 入口分支（MIX_AIC_1_2 + InitSocState + AIC/AIV 分发）；原 body 完整保留在 `#else` |
| `op_kernel/arch35/laser_attention_tiling.h` | 新增：host/device 共享 POD（8B 对齐 static_assert） |
| `op_kernel/arch35/laser_attention_common.h` | 新增：arch35 几何/L1/L0/UB 静态布局/flag 常量 |
| `op_kernel/arch35/laser_attention_fusion_kernel.h` | 新增：LaAic/LaAiv 两类（CV 直连 online FA2） |
| `op_kernel/arch35/laser_attention_fusion_helper.h` | 新增：CallLaserAttentionArch35Aic/Aiv 入口 |
| `docs/design_a5_arch35.md` | 新增：设计文档 |

### A5 kernel 要点

- **任务**：task = (batch, head, 128 行 q tile)，dense 非因果、uniform MHA（A5 v1 约束，tiling 校验兜底）；
  每 block = 1 AIC + 2 AIV（各 64 行），blockDim = min(taskNum, 32 AIC)。
- **数据流（CV 直连，无 GM 中转）**：
  - QK：`Mmad(Q, K^T)` fp16×fp16→fp32 L0C → `Fixpipe(subBlockId)` 直落两 sub 的 UB S ring；
  - softmax：AIV RegBase（`Mapi::` ReduceMax/Exp/Div + `DIST_BRC_B32` 行广播）online 折 gm/l/dm；
  - P：AIV `MTE3 + DataCopyParams` 经 CV 通道（SSBUF）直写 L1 A1 环槽；
  - PV：`Mmad(P, V)` → L0C → Fixpipe → UB PV ring；O_run 在 UB 折叠，任务末 O/l **fp32** 写回 GM；
  - `softmax_log_max_sum` 不回写（与 A2/A3 行为一致，用例亦不断言）。
- **流水**：K/V 单槽一拍预取、S/P/PV 深度 2 握手环、L0C 单槽 M_FIX/FIX_M 自配对、任务末 credit drain
  保证跨任务守恒 —— 正确性优先，接口预留深度调优空间。
- **内存预算**（arch35 实测 sys_constants）：L1 用 160K/512K，L0A 64K/64K，L0B 64K/64K，L0C 128K/256K，UB 242K/248K。

## 3. 验证记录

| 项 | 结果 |
|----|------|
| 复现 | 修复前 3 用例全部 RuntimeError（符号缺失） |
| A5 单算子构建 | `bash build.sh -n laser_attention` SUCCESS（首轮 tiling 声明位置、SatMode/RoundMode/TPosition 命名空间共 3 轮修复） |
| A5 用例 | **3 passed**（1×8×128 / 2×8×256 / 1×16×512，fp16 BNSD，atol/rtol=6e-2，精度对齐 golden） |
| A3 编译回归 | `build_aclnn.sh ascend910_93 laser_attention` 全量编译 0 error（A2/A3 kernel 走 `#else` 原路径） |
| 全量重建 | `bash build.sh`（ascend950 全算子列表）SUCCESS，0 error |
| 环境恢复 | vendor `libcust_opapi.so` 130 个 aclnn 符号（laser=2、cross=2 等全部在位）；全量构建后复测 laser 仍 **3 passed** |

## 4. 遗留与建议

1. **A5 v1 支持面**：dense uniform-MHA（q/k/v 同头数）fp16/bf16、headDim=128、qSeqlen%128==0、
   无 mask/dropout；其余组合在 tiling 阶段 GRAPH_FAILED，不会误算。GQA/mask/不等长可后续在
   arch35 目录内迭代。
2. **性能**：首版为浅流水（正确性优先）；后续可按 cross_attention 的手法加深环（K 4 槽/V 2 槽、
   QK lead、Fixpipe 宽块合并）做 A5 性能专项。
3. **A3 真机回归**：本次在 A5 机器上只做了 ascend910_93 编译验证（0 error）；建议在 A3 机器跑一次
   laser 用例做最终确认（代码路径 `#else` 原样，风险极低）。
