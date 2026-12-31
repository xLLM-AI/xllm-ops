# laser_attention A5 (Ascend950 / arch35) 失败分析与移植设计

日期：2026-12-04
环境：a5host10（Ascend950DT_9582 ×8，CANN 9.1.0，容器 ware）
用例：`test/python_test/test_laser_attention.py`（3 组 fp16 BNSD 形状，golden 对齐 atol/rtol=6e-2）

## 1. 失败现象与根因链

### 1.1 现象
3 个用例全部失败于同一错误：

```
RuntimeError: aclnnLaserAttention or aclnnLaserAttentionGetWorkspaceSize
not in libopapi.so, or libopapi.so not found.
```

### 1.2 根因（三层，逐层递进）

| # | 层 | 事实 | 证据 |
|---|----|------|------|
| R1 | 构建列表 | `xllm_ops/build_aclnn.sh` 的 `ascend950` 分支 `CUSTOM_OPS_ARRAY` **不包含 laser_attention**（ascend910b/ascend910_93 分支包含） | A5 构建产物 `opp/vendors/custom_xllm_math/op_api/lib/libcust_opapi.so`：`nm -D` 有 `aclnnCrossAttention*`、无任何 `aclnnLaser*` 符号 |
| R2 | OpDef 注册 | `laser_attention_def.cpp:81-99` 仅 `AddConfig("ascend910"/"ascend910b"/"ascend910_93")`，无 `ascend950` | 即使加入 R1 列表，A5 编译配置也不会生成 |
| R3 | Kernel 架构 | `op_kernel` 全部实现被 `__DAV_C220_CUBE__` / `__DAV_C220_VEC__`（910B arch32 宏）门控，且**无 `#else` 分支**：`CubeForward.h:22-962`、`VectorForward.h:18-2118` 整文件在宏外为空；入口 `laser_attention.cpp:76-203` 在 arch35 下两个分支都不成立 → 编出"空 kernel" | arch35 上 `__NPU_ARCH__==3510`，不存在 `__DAV_C220_*` 宏 |

### 1.3 arch32 专有依赖清单（为何不能简单"加宏打开"）

- **Vector 侧（VectorForward.h）**：UB 指针式指令 `copy_gm_to_ubuf / copy_ubuf_to_gm / vmax / vsub / vadd / vmul / vdiv / vexp / vcgmax / vcgadd / vbrcb / vconv_f162f32 / vconv_f322f16 / set_vector_mask / set_mask_norm` 在 CANN 9.1 的 `dav_3510` 实现中**全部不存在**（arch35 向量改为寄存器模型 RegBase/MicroAPI）。
- **Cube 侧（CubeForward.h）**：`copy_gm_to_cbuf_multi_nd2nz_b16/b32s`、`load_cbuf_to_ca/cb` 签名/形态不同；`mad()` 第 8 参语义由 `kDirectionAlign` 变为 `disableGemv`；`TPosition::A1` 小 C0 直读、`set_nd_para` 不存在。
- **拓扑硬编码**：24 AIC（`tiling.cpp:293 groupNum!=24`、`address_const.h:118 cores=24`、`coreNum_==24` fast path）、AIV=2×AIC、UB 192KB、L0C 128KB。
  A5 实测：**32 AIC / 64 AIV（1:2）**、UB 248KB/sub、L1 512KB、L0A/L0B 64KB、**L0C 256KB**（`sys_constants.h` npu_arch_3510）。

### 1.4 结论
不是单点 bug，而是 **laser_attention 从未做过 A5/arch35 移植**；A5 用例失败的直接原因是构建列表缺失导致 aclnn 符号不存在。解决 = 按仓库 arch35 惯例（`cross_attention` 模板）为 laser_attention 新增独立的 arch35 实现，A2/A3 路径原样保留（编译期宏隔离，不影响 A3 性能）。

## 2. 移植总体方案

参照仓库内已验证上板的 `cross_attention` arch35 模式（三层门控）：

1. `__NPU_ARCH__ == 3510` → kernel 源/头文件二选一；
2. `GetSocVersion() == ASCEND950` → host tiling 路由到 arch35 函数 + 专用 tiling key **3510**；
3. CMake `COMPUTE_UNIT ascend950` 行添加编译选项与 `--tiling_key=3510`。

### 2.1 文件改动清单

| 文件 | 动作 | 说明 |
|------|------|------|
| `xllm_ops/build_aclnn.sh` | 修改 | ascend950 分支加 `"laser_attention"` |
| `op_host/laser_attention_def.cpp` | 修改 | 追加 `AddConfig("ascend950", a5)`；A5 用独立 `OpAICoreConfig` 声明 dtype 组合（fp16/bf16 同型输入，fp32 输出），不影响 910b/910_93 签名 |
| `op_host/laser_attention_tiling.h` | 修改 | 新增 `LaserAttentionArch35TilingData` + `REGISTER_TILING_DATA_CLASS(LaserAttention_3510, ...)` |
| `op_host/laser_attention_tiling.cpp` | 修改 | `TilingFunc` 开头插入 `if (SocVersion==ASCEND950) return TilingLaserAttentionAscend950(...)` 路由，原逻辑零改动 |
| `op_host/arch35/laser_attention_tiling_arch35.cpp` | 新增 | A5 tiling 计算（任务划分/workspace/SetTilingKey(3510)/SetBlockDim） |
| `op_host/CMakeLists.txt` | 修改 | `if("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)`：编译选项 + tiling key 注册 + `target_sources` 收集 arch35 tiling 源 |
| `op_kernel/laser_attention.cpp` | 修改 | 顶部 `#if defined(__NPU_ARCH__) && (__NPU_ARCH__==3510)` include arch35 头并进入 arch35 分支；`#else` 保留原逻辑 |
| `op_kernel/arch35/laser_attention_fwd.h` | 新增 | arch35 kernel 实现（本设计 §3） |

A3/A2 行为不变的保证：所有新逻辑都在 `__NPU_ARCH__==3510` 或 `SocVersion::ASCEND950` 门控内；A2/A3 编译路径的预处理产物与现状逐字节一致。

## 3. arch35 kernel 设计

### 3.1 计算语义（对齐测试与 wan2.2 主路径）

- BNSD [B, N, S, D]，fp16/bf16，D=128，dense 非因果全可见（atten_mask/alibi/drop_mask 在 A5 首版按 dense 处理：无 mask 路径与测试用例一致）。
- `scores = Q@K^T * scale`；`softmax_log_max_sum` 不回写（与现有 kernel 行为一致，用例亦不断言）；`attention_out` 输出 **fp32**。
- 数值路线与 golden 对齐：QK/PV 在 cube fp16×fp16→fp32 累加（L0C fp32）；softmax 在 vector fp32 计算；P 回折 fp16 进 PV。容差 6e-2 足够覆盖。

### 3.2 kernel 结构（MIX AIC:AIV = 1:2）

采用"GM 中转 + flag 同步"的稳健流水（首版正确性优先，不做 CV 直连极限流水）：

```
blockDim = min(totalTasks, AIC 数)；每 block = 1 AIC + 2 AIV（AIV0 干活，AIV1 分担行）
task     = (b, n, qTile)，qTile 为 128 行 Q 块；task 以 blockIdx 步长轮转
每 block 的 GM scratch（来自 workspace，per-core）：
  S  [128x128] fp32   AIC→AIV      32KB*2 双缓冲
  P  [128x128] fp16   AIV→AIC      32KB*2 双缓冲
  O  [128x128] fp32   常驻 UB，无需 GM
per-task 流程：
  AIC:  Q 载入 L1（ND2NZ）；对每个 KV tile j:
        load K_j→L1(B1), Mmad(Q,K_j^T)→L0C → Fixpipe S_j→GM → set flag
        wait P_j ready → load V_j→L1, Mmad(P_j, V_j)→L0C → Fixpipe PV_j→GM → set flag
  AIV0: wait S_j → m_new=max(m, rowmax(S_j*scale)) → l = l*exp(m-m_new)+rowsum(exp(S_j*scale-m_new))
        O *= exp(m-m_new)（经 PV 累加路径合并）→ P_j=fp16(exp(S_j*scale-m_new)) → GM → set flag
        wait PV_j → O += PV_j（fp32）
  收尾: O /= l → 写 attention_out (fp32)
```

- 同步原语：`SetFlag/WaitFlag<HardEvent::...>`（AIC↔AIV 用 mode-4 flag，参考 `cross_attention_fusion_kernel.h` 的 CA_FLAG 布局，每类 ≤8 id）。
- L1 预算：Q 32KB + K/V 双缓冲 2×32KB ×2（QK/PV 复用）< 512KB，充裕。
- UB 预算：S/O/Ping-Pong/中间量 < 200KB < 248KB/sub。
- L0C 256KB（arch35）满足 128×128 fp32 双 tile。
- A3 专属优化路径（compact diagonal、125440/210 特判、dense-fast 976/980）在 A5 不启用；A5 tiling 校验不满足约束（如 headDim≠128）返回 GRAPH_FAILED，保证不误算。

### 3.3 tiling（A5 分支）字段

```
batchSize, headNum, headDim, qSeqLength, kSeqLength, scale,
taskNum(=B*N*ceil(sq/128)), coreNum(=min(taskNum,32)), kvTileNum(=ceil(sk/128)),
sOff, pOff, pvOff（workspace 内 per-core 布局字节偏移）
```

workspace 公式：`userWs = coreNum * (S:2×64KB + P:2×32KB + PV:2×64KB)` + `GetLibApiWorkSpaceSize()`。
（S/PV fp32 128×128×4=64KB；P fp16 32KB。双缓冲避免跨 tile 竞争。）

约束校验：D==128、fp16/bf16、BNSD、keep_prob==1.0、可选输入为空、sq/sk ≤ int32、sk≥1。
SetTilingKey(3510)；SetBlockDim(coreNum)。

## 4. 测试与回滚

1. 远端 `bash build.sh -n laser_attention`（build.sh 自动探测 ascend950）→ 安装 vendor。
2. `pytest test_laser_attention.py` 3 用例全绿 = 通过。
3. A3 回归保证：宏隔离审查（A2/A3 预处理产物不变）；如条件允许在 A3 机器复跑用例（本次交付以宏隔离 + 代码审查保证）。
4. 回滚：git revert 对应 commit 即可（新增文件独立、存量修改均为追加式门控）。

## 6. v2 扩展：A3 实际能力完整对齐（2026-12-04，范围经用户确认）

### 6.1 对齐范围（基于 A3 语义摸底结论）

A3 摸底关键事实（详见语义提取报告，代码行号为准）：
- `isTriangle=false`、`sparseMode=0` 在 A3 tiling 中**硬编码**（tiling.cpp:198-201），causal/滑窗/sparse 是休眠半成品；
- `atten_mask/alibi_mask/drop_mask/keep_prob/next_tokens/isHighPrecision` 在 A3 全部可达形态中**被接受但忽略**（kernel 无实际消费点）；
- A3 真实能力 = fp16 dense（key0）+ bf16 dense（key1）+ **GQA**（headGroupSize 寻址）+ **mixed**（bf16 QK × fp16 V → bf16 out，key2：任意 batch、q/kv 行 %256、w<256；`#145` 已放开 B=1 与 147456 行上限）+ **pre_tokens 尾区剔除**；
- k 维非 128 倍数时 A3 按 `floor(Sk/128)` 截断（超出列不参与计算）；q 维同样按 `floor(Sq/128)` 截断丢弃尾行（输出缓冲区预置零），A5 的 `qTileNum` 与 `LaValidOutRows` 复刻该行为；

**对齐项**：GQA、bf16 用例、mixed 精度签名、pre_tokens 尾区剔除（复刻 A3 公式）、可选输入接受并忽略（与 A3 一致）、k 尾截断语义。
**不做**：causal/sparse 真实语义（A3 无基准）、atten/alibi/dropout 的真实效果（A3 亦无）。

### 6.2 尾区剔除公式（复刻 A3，输入形式化为可见列上界）

记 `cols128 = floor(kSeqlen / 128) * 128`，`w = windowLen = (pre_tokens == INT32_MAX ? 0 : pre_tokens)`，要求 `0 <= w < 256`：

```
fp16/mixed（A3 VectorForward.h:1491-1521，填 half(-60000)）：
    inv = w == 0 ? 0 : (w >= 128 ? 128 : 0) + (256 - w) % 128
        // w=10→118, w=128→128, w=210→174
bf16（A3 VectorForward.h:474-499，填 -inf）：
    inv = w
visibleCols = max(1, cols128 - inv)          // tiling 预计算，写进 POD
```

kernel 侧：softmax 有效列 `nReal = clamp(visibleCols - beat*128, 0, 128)`（沿用现有 mask 机制，-60000/-inf 在 A5 统一用 LA_MINV 剔除，6e-2 容差下等价）；V 面板 GM 行数 `nValue = min(128, kSeqlen - beat*128)` 与 mask 解耦。`kvLoops = ceil(visibleCols / 128)`（超出可见列不做无谓 Mmad，与 A3"不计算"语义一致）。

### 6.3 GQA 寻址（对齐 A3 AddressMappingForwardOnline.h:215-222, 444-451）

`g = queryDim / keyDim`（须整除），`G = headNum / g`（kv head 数）：

```
qBase(b,n)   = ((b*headNum + n)    * qSeqlen) * 128 + qTile*128*128
kBase(b,n)   = ((b*G + n/g)        * kSeqlen) * 128
outBase(b,n) = qBase
```

### 6.4 mixed 路径（对齐 A3 key2 数值路线）

dtype 三元组 `(Tqk=bf16, Tv=fp16, Tout=bf16)`：QK bf16×bf16→L0C fp32（与现路径一致，arch35 Mmad 原生支持）；P 按 **fp16** 折半写回（与 fp16 dense 同模板参数）；PV fp16×fp16→fp32；输出 Cast 到 **bf16**（RINT，fp16→bf16 经 fp32 中转）。kernel 模板改为 `<Tqk, Tv, Tout>`，入口用 `DTYPE_QUERY / DTYPE_VALUE / DTYPE_ATTENTION_OUT` 注入。

A3 的 compact diagonal / dense-fast 属性能实现（语义与通用路径相同），A5 不复刻；mixed 的 tiling 校验对齐 A3 HEAD（`#145` 后）：任意 batch（q/k/v 的 dim0 必须一致）、q/kv 行 `%256==0`、`k.dim1==v.dim1`、`0<=w<256`，不再限制 `batch==1` 或 147456 行。

### 6.5 def 签名（ascend950 换成带参注册）

`AddConfig("ascend950", a5)`，a5 三列 = A3 a5 同构：qk {fp16,bf16,bf16}、v {fp16,bf16,fp16}、out {fp32,fp32,bf16}、可选输入 fp16/bf16/uint8 三列、lse {fp32×3}。proto InferDataType 已按 mixed 推 bf16 输出，无需改。

### 6.6 测试矩阵（新增 test_laser_attention_ext.py）

| # | 场景 | 参数 | golden 关键点 |
|---|------|------|--------------|
| 1 | GQA fp16 | B1 Nq8 Nkv2 S256 D128 | kv head = n/g 映射 |
| 2 | bf16 dense | B1 N8 S256 | bf16 输入 |
| 3 | mixed | B1 Nq3 Nkv1 Sq=Skv256（bf16 qk + fp16 v） | out bf16 |
| 4 | tail-mask fp16 | B1 N4 S256 pre=210 | visible=256-174=82 |
| 5 | tail-mask bf16 | 同上 bf16 | visible=256-210=46（公式不同！） |
| 6 | k 非对齐 | Sk=300 | visible=floor128(300)=256 |
| 7 | 可选输入忽略 | atten_mask 非空 | 与不传结果一致（对齐 A3 忽略行为） |
| 8 | 长 KV | B1 N1 Sq128 Sk1024 | 多 beat |

## 7. v2 改动清单（增量）

| 文件 | 变更 |
|------|------|
| `op_kernel/arch35/laser_attention_tiling.h` | POD +headGroupSize/+kvHeads/+visibleCols（8B 对齐、static_assert 更新） |
| `op_kernel/arch35/laser_attention_fusion_kernel.h` | 模板 `<Tqk,Tv,Tout>`；ParseTask GQA 寻址；nReal 由 visibleCols 驱动；LoadV 用 GM 行数；WriteOutput 按 Tout cast |
| `op_kernel/arch35/laser_attention_common.h` | P/V 面板按 Tv、输出 cast 常量；L1 P 槽字节不变（16bit） |
| `op_kernel/laser_attention.cpp` | 入口传 DTYPE_QUERY/DTYPE_VALUE/DTYPE_ATTENTION_OUT |
| `op_host/arch35/laser_attention_tiling_arch35.cpp` | GQA/mixed/tail-mask 校验与 visibleCols 计算；可选输入改接受 |
| `op_host/laser_attention_def.cpp` | ascend950 三列签名 |
| `test/python_test/test_laser_attention_ext.py` | 新增用例文件 |


## 5. 风险与对策

| 风险 | 对策 |
|------|------|
| arch35 裸原语签名与 cross_attention 用法有出入 | 编译期即暴露；以板上 CANN 9.1 `dav_3510` 头文件为准逐个核对 |
| AIC/AIV flag 死锁 | 首版串行流水（非深度 ping-pong），先跑通再优化 |
| `-n` 单算子构建后 vendor 只剩 laser，其它 A5 用例受影响 | 构建前备份 vendor，测试后恢复/或全量重建 |
| tiling key 3510 未进 ini 导致 kernel 走不到 arch35 分支 | CMake 同时配 `--tiling_key=3510` 与 `add_ops_tiling_keys`（V2 双机制，照抄 cross_attention） |


## 8. v3：输入布局三实现对齐（2026-12-31）

A3 host 可达的三个输入布局实现全部在 A5 落地，接口契约与 A3 一致（调用方无需感知芯片差异）：

| 布局 | 形状 / dtype | A5 实现方式 |
|------|--------------|-------------|
| `BNSD` | `[B,N,S,128]`，fp16/bf16 同型，或 mixed（bf16 QK × fp16 V → bf16 out） | 原路径；LSE FP32 `[B,N,S]` |
| raw `BSND` | Q `[B,Sq,N,128]`、K/V `[B,Skv,Nkv,128]` bf16 → bf16 out | stride-aware ND2NZ（`srcDValue = N*128 / Nkv*128`）直接读原张量，无 GM 预处理；输出 MTE3 跨头写回；LSE `[B,N,Align256(Sq)]` |
| `BNSD_V16` | BNSD Q/K（bf16）+ 预打包 fp16 V（`[S/16,D/16,16,16]` 分形顺序 `(n1,d1)`），`headNum=3, kvHeads=1` | V 按分形块线性重排进 L1（ND2NZ 生成顺序是 `(d1,n1)`，需按 16×16 b16 分形互换） |

共同点：
- A5 的 S 始终 FP32（L0C/UB），无 A3 的 FP16 score 2^16 补偿，三布局都用 `scaleValue = *pScale`。
- `BSND` 的 `qSeqlen/kSeqlen` 与 A3 一样向上对齐到 256，`visibleCols = kValidRows`（等价 A3 `windowLen = Align256(Skv) - Skv` 的尾部剔除）；输出与 LSE 只写有效行（LSE 写回按 8 float 对齐补 0，落在对齐区内的无效行）。
- `BSND` / mixed（`BNSD` mixed 与 `BNSD_V16`）拒绝可选 mask 且要求 `keep_prob == 1.0`；`BSND` 要求 `pre_tokens == INT32_MAX` 且 `|scale| <= 65504`（与 A3 `TileRawBsnd` / mixed 校验一致）。
- A5 对 A3 未显式校验但 kernel 行为未定义的输入保留更严的显式拒绝：`headDim != 128`、非 `BSND` 时 `pre_tokens < 0 || >= 256`（A3 fp16 尾掩码公式在 `w >= 256` 时 `tailLen = (256-w)%128` 为负）、非 mixed 的 `BNSD_V16` 及未知 `input_layout` 字符串；正常模型调用不会命中这些边界。
- tiling POD `LA_TILING_VERSION = 3`，新增 `layoutMode / qValidRows / kValidRows / qRowStride / kvRowStride / vTileNum`（`sizeof == 112`，`offsetof(userWsBytes) == 104`）。

### 8.1 修复：PV 拍 MTE1→M 屏障位置（raw BSND 尾块不确定性的根因）

现象：仅 raw `BSND` 且 `kValidRows % 128 != 0`（尾拍 `nValue < 128`）时输出随运行次数随机出错；LSE 始终正确，错误只在 O/PV 累加。

根因：`PvBeat` 中的 `SetFlag<HardEvent::MTE1_M>(EV_M_PV)` 在 `SplitAWholeP` 之后、**`SplitBForPv` 之前**发出，只保证了 P（L0A）落地就绪，`Mmad` 可能读到尚未搬入 L0B 的 V。短 `nValue` 的 ND2NZ + `FillPanelTail` 让该拍的 V 加载更慢，窗口被放大，因此该形态高频复现；K/V 都按整块 128 行加载时窗口消失（与诊断结论一致）。

修复：把 MTE1→M 屏障移到 `SplitBForPv` 之后，两次 Split（P 进 L0A、V 进 L0B）都在同一个 flag 之前完成，与 `cross_attention` 的做法一致（其 `PvBeat` 在 SplitA/SplitB 之后分别 set/wait 两个 `MTE1_M` flag）。

验证：`test_laser_attention.py` + `test_laser_attention_ext.py` 共 35 passed，1 failed 仅因环境缺少 `ring_attention_merge` 算子（LA 部分断言通过）；raw BSND 尾长 1..127 与 skv 128..513 随机数据 `maxdev <= 0.0021`；`(1,16,512,128)` 60 次重复采样 `TOTAL_BAD=0`；新增 `test_laser_attention_bnsd_v16[256/512]` 通过（`maxdev 2.6e-4`，LSE 误差 0）。
