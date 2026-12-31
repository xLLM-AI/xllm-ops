# laser_attention A5（Ascend950 / arch35）设计与实现

本文档描述当前 A5 实现，与代码（commit `9d9eafe` 之后）保持一致。A3/A2 路径保持原样，所有 A5 逻辑都通过编译期 `__NPU_ARCH__ == 3510` 与运行期 `SocVersion::ASCEND950` 门控，框架侧无需按芯片分支。

## 1. 门控与文件清单

三层门控：

1. `xllm_ops/build_aclnn.sh`：`ascend950` 的 `CUSTOM_OPS_ARRAY` 包含 `"laser_attention"`。
2. `op_host/laser_attention_def.cpp`：`AddConfig("ascend950", a5)` 与 A3 的 `a3` 完全同构（四列 dtype 签名、相同可选输入、相同输出 dtype）；`laser_attention_proto.cpp` 与 `test/python_test/RegisterOps.cpp` 两芯片共享。
3. `op_host/laser_attention_tiling.cpp`：`LaserAttentionTilingFunc` 开头按 `SocVersion::ASCEND950` 路由到 `TilingLaserAttentionAscend950`，tiling key **3510**；`op_kernel/laser_attention.cpp` 在 `__NPU_ARCH__ == 3510` 下进入 arch35 入口，`KERNEL_TASK_TYPE(3510, KERNEL_TYPE_MIX_AIC_1_2)`。

| 文件 | 职责 |
|------|------|
| `op_host/arch35/laser_attention_tiling_arch35.cpp` | A5 host tiling：形状/布局校验、`visibleCols` 计算、任务划分、写 POD、`SetBlockDim` / `SetTilingKey(3510)` |
| `op_host/laser_attention_tiling.h` | `LaserAttentionArch35TilingData` 的 `BEGIN_TILING_DATA_DEF` 及 `REGISTER_TILING_DATA_CLASS(LaserAttention_3510, ...)` |
| `op_host/CMakeLists.txt` | `ascend950` 编译选项 `-DENABLE_CV_COMM_VIA_SSBUF=true`、`--tiling_key=3510`（或 `add_ops_tiling_keys`），并将 arch35 tiling 源加入 host tiling 目标 |
| `op_kernel/laser_attention.cpp` | arch35 入口：AIC 调 `CallLaserAttentionArch35Aic<DTYPE_QUERY, DTYPE_VALUE>`，AIV 调 `CallLaserAttentionArch35Aiv<DTYPE_VALUE, DTYPE_ATTENTION_OUT>` |
| `op_kernel/arch35/laser_attention_fusion_helper.h` | 上述两个模板入口 |
| `op_kernel/arch35/laser_attention_fusion_kernel.h` | CV 融合 kernel：`LaAic`（Cube）与 `LaAiv`（Vector） |
| `op_kernel/arch35/laser_attention_common.h` | 几何、环深、mode-4 flag id、L1/L0/UB 静态地址与数值常量 |
| `op_kernel/arch35/laser_attention_tiling.h` | host/device 共享的 112 字节 POD（`LA_TILING_VERSION = 3`） |

## 2. Tiling 契约

POD `LaserAttentionArch35TilingData`（`sizeof == 112`，`offsetof(scaleValue) == 28`，`offsetof(visibleCols) == 52`，`offsetof(userWsBytes) == 104`）：`batch / headNum / kvHeads / headGroupSize / headDim / qSeqlen / kSeqlen / scaleValue / qTileNum / kvTile / kvLoops / taskNum / usedCoreNum / visibleCols / dtype / vDtype / outDtype / tilingVersion / reserved0 / reserved1 / layoutMode / qValidRows / kValidRows / qRowStride / kvRowStride / vTileNum / userWsBytes`。`userWsBytes` 恒为 0（CV 直连，无 GM 中转），workspace 仅申请 `GetLibApiWorkSpaceSize()`。

- 任务粒度：一个任务 = 一个 `(batch, q head, 128 行 q tile)`；`qTileNum = qSeqlen / 128`（floor），`taskNum = batch * headNum * qTileNum`，`usedCoreNum = min(taskNum, aicNum)`，`SetBlockDim(usedCoreNum)`；AIC/AIV 均按 `taskIdx += usedCoreNum` 轮转。
- dtype 与输出组合（与 A3 四列签名一致）：
  - uniform fp16 或 bf16 Q/K/V → FP32 `attention_out`；
  - mixed（bf16 Q/K + fp16 V）→ BF16 `attention_out`；
  - raw BSND（bf16 Q/K/V）→ BF16 `attention_out`，形状与 Q 相同。
- 所有维度与 `taskNum`、`headGroupSize` 受 `FitsIndex` 校验，上界与 A3 一致为 `INT32_MAX`。

### 2.1 三种输入布局

| `layoutMode` | 形状 / dtype | 校验与寻址 |
|---|---|---|
| `LA_LAYOUT_BNSD` | `[B,N,S,128]`，uniform 或 mixed | `q/k/v.dim0` 相等；`k/v` 的 dim1、dim2、dim3 各自相等；`headNum == head_num` 属性；`kvHeads = k.dim1 > 0` 且 `headNum % kvHeads == 0`；`GQA` 映射 `kvh = n / (headNum / kvHeads)`；uniform 要求 `qSeqlen >= 128`（非 128 倍数按 A3 截断尾行），mixed 要求 `qSeqlen % 256 == 0 && kSeqlen % 256 == 0` |
| `LA_LAYOUT_BSND` | Q `[B,Sq,N,128]`、K/V `[B,Skv,Nkv,128]` bf16 | `headNum == head_num`、`headDim == 128`、`kvHeads > 0` 且整除；`qSeqlen = Align256(Sq)`、`kSeqlen = Align256(Skv)`；输出与 Q 同形状；LSE `[B,N,qSeqlen]`（`qSeqlen = Align256(Sq)`，绑定层缩回 `[B,N,Sq]`）；`pre_tokens == INT32_MAX`、`keep_prob == 1`、无可选 mask、`|scale| <= 65504`；`qRowStride = headNum*128`、`kvRowStride = kvHeads*128`，输出 MTE3 跨头步长要求 `(headNum-1)*8 <= UINT16_MAX` |
| `LA_LAYOUT_BNSD_V16` | BNSD bf16 Q/K + 预打包 fp16 V | 复用 BNSD 的 mixed 校验，额外要求 `headNum == 3 && kvHeads == 1`；`vTileNum = kSeqlen / 128`，每 `(b,kvh)` 按 `vTileNum * 16384` 个元素寻址 |

可选输入与 `keep_prob`：`BSND` 与 mixed（`BNSD` mixed、`BNSD_V16`）拒绝可选 mask 且要求 `keep_prob == 1.0`，与 A3 一致；uniform BNSD 接受并忽略 `atten_mask / alibi_mask / drop_mask / keep_prob / next_tokens / is_highPrecision`（A3 同样忽略）。

### 2.2 `pre_tokens` 与 `visibleCols`

非 `BSND` 时若 `pre_tokens != INT32_MAX`，要求 `0 <= pre_tokens < 256`，记 `w = pre_tokens`；否则 `w = 0`。`cols128 = (kSeqlen / 128) * 128` 且必须大于 0。

- `BSND`：`visibleCols = kValidRows`（精确屏蔽对齐补出的无效 KV 行），`kvLoops = ceil(visibleCols / 128)`。
- 其他布局：`inv = (mixed || qType == fp16) ? InvFp16(w) : w`，其中 `InvFp16(w) = (w >= 128 ? 128 : 0) + (256 - w) % 128`；要求 `inv < cols128`，`visibleCols = cols128 - inv`，`kvLoops = ceil(visibleCols / 128)`。两套公式分别复刻 A3 `VectorForward.h` 的 fp16 半块填充与 bf16 `-inf` 尾掩码。

## 3. Kernel 设计（MIX AIC:AIV = 1:2）

A5 CV 直连路径直接读原始 GM 张量，无 GM 中转：

- **L1（512 KB，使用 320 KB）**：Q 32 KB @0；K 3×32 KB @32 KB；P 4×32 KB @128 KB；V 2×32 KB @256 KB。
- **L0A 64 KB**：Q 面板 32 KB + P 面板 32 KB。**L0B 64 KB**：QK/PV 共享的一对 32 KB 奇偶槽（beat b 用 `b & 1`）。**L0C 256 KB**：S 在 0/64 KB、PV 在 128/192 KB 奇偶槽。
- **AIV UB 170 KB < 248 KB**：S 1×32 KB、P 2×16 KB、O 32 KB、PV 2×32 KB、dm 2×2 KB、rowm 2 KB、lsum 2 KB、mask 2×1 KB。

任务流水（每任务一个 AIC + 两个 AIV sub，每 sub 64 行）：

```
AIC: LoadQ(Q 面板 ND2NZ 进 L1) -> SplitAWhole 进 L0A
     beat i: QkBeat(i)  [LoadK/SplitB/Mmad/Fixpipe S -> S_READY]
             PvBeat(i)  [WaitPReady -> SplitAWholeP/SplitBForPv -> Mmad/Fixpipe PV -> PV_READY]
     drain:  S_FREE x min(loops, LA_S_RING), PV_FREE x min(loops, LA_PV_RING)
AIV: beat i: SoftmaxBeat(i) [WaitSReady -> 在线 softmax -> CopyPToL1 -> P_READY]
             OUpdateBeat(i-1) 融合上一拍 PV
     epilogue: OUpdateBeat(last) -> drain P_FREE -> WriteOutput -> WriteLse
```

mode-4 跨核 flag 是**事件寄存器**而非计数信号量：若 AIC 超前发射 QK，会在 AIV 尚未消费当前事件时再次置位 `S_READY / PV_READY`，多次置位合并成一个事件，导致 AIV 读到未就绪的 S/PV UB 槽。因此固定 `LA_QK_LEAD = 0`、`LA_S_RING = 1`，AIC 与 AIV 同拍推进以维持 flag 一一交替。环深：`K(L1)=3`、`V(L1)=2`、`P(L1)=4`、`P(UB)=2`、`PV(UB)=2`、`dm=2`；flag id 按 sub 划分为 `0..15`（sub0）与 `16..31`（sub1），`S_READY=0 / P_READY=1 / PV_READY=2 / PV_FREE=3 / S_FREE=4 / P_FREE=5`。各 event/flag 的 Set 与 Wait 在 helper 中按槽位文本成对，首拍用哨兵跳过 wait，跨任务通过 drain 守恒。

数值路径：
- QK 与 PV 的 Mmad 在 L0C 累加 FP32；S 通过 Fixpipe 写入 UB 后始终为 FP32（因此不需要 A3 的 `2^16` FP16 补偿，三布局统一用 `scaleValue = *pScale`）。
- softmax 用 RegBase 在线更新 `gm / lsum`；尾区与越界列用双掩码 `LA_MINV = -3.4e38f`（S 侧）与 `LA_BIGV = 3.0e38f` + `SoftClamp`（fp16 10 / bf16 60，P 侧）剔除。P 转 `Tv`（fp16/bf16）后写 L1；PV 在 FP32 中累进 `O_run`，写出时除以 `lsum` 并 cast 到 `Tout`。
- `softmax_log_max_sum` 为可选 FP32 输出，值为 `gm + ln(lsum)`（缩放后分数的 logsumexp），按 `[B,N,qSeqlen]` 寻址；`BSND` 的 LSE 形状为 `[B,N,Align256(Sq)]`，只写有效行，按 8 float 对齐补 0 的尾槽仍在分配范围内。

布局细节：
- `BSND`：ND2NZ 的 `srcDValue` 为元素数（`headNum*128` / `kvHeads*128`，arch35 为 `uint64_t`），输出 MTE3 用跨头 `dstStride` 直写；`LoadQ/LoadK/LoadV` 用 `qValidRows / kValidRows` 钳制尾行并复制首行补齐 L1 面板，避免 NHWC 尾块读到无效数据。
- `BNSD_V16`：预打包 V 的分形顺序为 `(n1=S/16, d1=D/16)`，而 ND2NZ 生成顺序为 `(d1, n1)`；每个 16×16 b16 分形（512 B）单独按 `srcStride` 重排进 L1。

### 3.1 修复：PV 拍 MTE1→M 屏障位置（raw BSND 尾块不确定性根因）

现象：仅 raw `BSND` 且 `kValidRows % 128 != 0`（尾拍 `nValue < 128`）时输出随运行次数随机出错；LSE 始终正确，错误只在 O/PV 累加。

根因：`PvBeat` 中的 `SetFlag<HardEvent::MTE1_M>(EV_M_PV)` 原在 `SplitAWholeP` 之后、`SplitBForPv` 之前发出，只保证 P（L0A）就绪，`Mmad` 可能读到尚未搬入 L0B 的 V。短 `nValue` 的 ND2NZ + `FillPanelTail` 放大了该竞争窗口；整块 128 行时窗口消失。

修复：把屏障移到 `SplitBForPv` 之后，两次 Split（P 进 L0A、V 进 L0B）都在同一 flag 之前完成。

## 4. 与 A3 的对齐及有意更严的边界

A5 已覆盖 A3 host 可达的全部合法功能：BNSD dense（fp16/bf16 + GQA）、mixed BNSD、raw BSND、BNSD_V16、pre_tokens 两套尾掩码公式与 k/q 整块截断、batch>1（`#145` 后）、可选 LSE。接口与 A3 完全同构。

对 A3 未显式校验但 kernel 行为未定义的输入，A5 保留显式拒绝：
- `headDim != 128`（A3 kernel 硬编码 128）；
- 非 `BSND` 布局的 `pre_tokens < 0 || >= 256`（A3 fp16 尾掩码 `tailLen = (256-w)%128` 在 `w >= 256` 时为负）；
- 非 mixed dtype 的 `BNSD_V16` 与未知 `input_layout` 字符串（A3 会按未打包 V 静默算错）。

内部实现差异（不影响框架）：A5 分数为 FP32、CV 直连无 GM workspace、`LA_QK_LEAD=0` 同拍流水且每任务独占一个 AIC；A3 的 `coreNumPerGroup` 分核、24 核 `QueryBalance`、`paired_scores` / compact diagonal、packed-V `linearTile` 与 GM 中转未移植，属性能特化差异。

## 5. 验证

验证环境：a5host9 容器 `ware`，Ascend950DT_9582 ×8，CANN 9.2.1，路径 `/data/wangguangcai/code/xllm-ops`。

- 单算子编译：`bash build.sh -n laser_attention --build-dir=build_la_lse --no-build-transformer --no-build-flash`，安装 `custom_xllm_math` vendor，成功。
- `pytest -q test_laser_attention.py test_laser_attention_ext.py`：**40 passed, 1 failed**；唯一失败 `test_laser_attention_ring_lse` 因该单算子环境未编入 `ring_attention_merge`（`aclnnRingAttentionMerge not in libopapi.so`），用例中 LA 侧的 `plain == partial` 与 LSE 断言均通过。
- `(1,16,512,128)` 开关 LSE 各 12 次重复：`TOTAL_BAD 0`，`maxabs = 3e-6`，`lse_err = 9.54e-7`。
- 多形状 × 8 次重复、raw BSND 尾长 1..127 与 `skv = 128..513` 扫描、BNSD_V16 `S=256/512`、batch>1 mixed/BNSD_V16：全部通过（`maxdev <= 6.3e-4`，`lse_err <= 9.54e-7`）。
