# laser_attention A5(arch35) 与 A3(arch32) 实现差异

日期：2026-12-04 ｜ 关联：design_a5_arch35.md、summary_a5_fix.md

## 1. 差异总览

| 维度 | A3（ascend910_93 存量） | A5（arch35 新增） |
|------|--------------------------|--------------------|
| 矩阵乘 API | arch32 裸指令 `mad`、`copy_gm_to_cbuf_multi_nd2nz_b16/b32s`、`load_cbuf_to_ca/cb`（CubeForward.h:352/666） | `Mmad + MmadParams` + `LoadData2DParamsV2` + `LoadDataWithTranspose`（arch35 mm 原语） |
| 向量模型 | UB 指针式 ISA：`copy_gm_to_ubuf / vmax / vexp / vcgmax / set_vector_mask`（VectorForward.h 全篇） | RegBase：`Mapi::RegTensor / __VEC_SCOPE__ / DIST_BRC_B32 / DIST_PACK_B32 / ReduceMax / ReduceSum / Cast(CastTrait)` |
| S 数据流 | L0C→GM score workspace（fp16 落位）→ AIV MTE2 读回 | L0C→Fixpipe(subBlockId)→ 两 AIV sub UB，fp32 全程（CV 直连，零 GM） |
| P 数据流 | AIV 写 GM → cube MTE2 读回 L1 | AIV MTE3 经 SSBUF 直写 L1 A1 环槽（`ENABLE_CV_COMM_VIA_SSBUF`），布局与 Nd2Nz 字节一致 |
| O 归一化 | 对角阵 diag(1/l)/diag(exp Δm) 写 GM，cube2 diag_matmul 左乘 | FA2 在线：AIV 折叠 O_run=O_run*dm+PV，无对角阵、无额外 matmul |
| 核拓扑 | 24 AIC 硬编码（cores=24、aicNum==25→24 特判、groupNum!=24 校验）+ Y×F 核组 ky=2 行带 | 32 AIC/64 AIV（实测），`KERNEL_TYPE_MIX_AIC_1_2`，blockDim=min(taskNum,GetCoreNumAic())，task=(b,qhead,128 行) 扁平轮转 |
| 流水深度 | 深：每核 64 块/轮（kx=32）、round%2 GM 双缓冲、ffts 跨核 6 组 | 浅（v1 正确性优先）：K/V 单槽一拍预取；S/P/PV 环深 2；L0C 单槽 M_FIX/FIX_M 自配对；任务末 credit drain 守恒 |
| 同步 | `set_flag/wait_flag(PIPE_*)` + `ffts_cross_core_sync/wait_flag_dev` | `SetFlag/WaitFlag<HardEvent::X_Y>` + `CrossCoreSetFlag<4,PIPE_*>`（mode-4，per-sub 16 偏移，6 个 flag id） |
| tiling key | 0=fp16、1=bf16、2=mixed（dtype+变体语义入 key） | 单 key 3510；dtype 由编译变体宏 DTYPE_QUERY/DTYPE_VALUE/DTYPE_ATTENTION_OUT 决定 |
| user workspace | 大：score/P/rowmax_diag/rowsum_diag 区（host 公式预留） | 0：仅 GetLibApiWorkSpaceSize()（CV 直连消除 GM 中转） |
| 内存预算 | L1 512K−256 满分区、UB 192K、L0C 128K | L1 用 160K/512K、UB 242K/248K、L0A 64K、L0B 64K、L0C 128K/256K |

## 2. 数值路径差异（同语义、不同精度形态）

| 项 | A3 | A5 | 影响 |
|----|----|----|------|
| scale 乘法域 | fp16/bf16 S 落位后在 16bit 域 `vmuls`（VectorForward.h:1481） | Fixpipe 出 fp32，在 fp32 域 `Mapi::Muls` | A5 少一次 16bit 舍入，更接近 golden |
| 无效列值 | fp16 路径 `-60000`、bf16 路径 `-inf`、折半 pad `-65504` | 统一 `LA_MINV(-3.4e38f)` fp32 + clamp mask 双层（BIGV/SoftClamp，同 cross_attention） | exp 后均→0，语义等价；A5 的 SoftClamp（fp16=10/bf16=60）与 A3 dtype 窗口一致 |
| 归约顺序 | 折半树形 vmax（16/32/48/64 块）；bf16 live 列 64 列分组顺序加 | 128 列=2×64 向量 `Add` 后 `ReduceMax/ReduceSum` | 16 行对齐下与 A3 分组归约结果差异 <1ulp fp32，6e-2 容差内 |
| P cast | `vconv_f322f16 / vconv_f322bf16r`（RNE） | `Mapi::Cast(RoundMode::CAST_RINT)`，bf16 SAT/fp16 NO_SAT（同 cross_attention 惯例） | 舍入模式一致 |
| 尾区剔除机制 | vector 端对最后 section 尾列填负值（计算照做） | host 预计算 visibleCols，AIV 列 mask + **超出可见列的 beat 不发 Mmad** | 结果列集一致（用例 ext::window 两组公式分别钉死）；A5 少做无效计算 |
| mixed 输出 | cube `copy_matrix_cc_to_gm` fixpipe `F322BF16` 直写 | AIV fp32 O ÷ l 后 16 行分块 `Cast→bf16` 写回 | 同为 RNE 转换；A5 输出行覆盖等价 |
| softmax_log_max_sum | 不写回（log_sum_max_gm 赋值后无消费） | 不写回 | 一致（用例不断言） |

## 3. 接口/控制面差异

| 项 | A3 | A5 |
|----|----|----|
| def 签名 | ascend910/910b + ascend910_93(a3 三列) | ascend950（a5 三列，与 a3 同构：fp16 / bf16 / bf16+fp16→bf16 out） |
| 编译选项 | `--cce-auto-sync=off`、`-DCATLASS_ARCH=2201` 类遗留（laser 未用 catlass 实体） | ascend950 行：`-DENABLE_CV_COMM_VIA_SSBUF=true` + `--tiling_key=3510`/`add_ops_tiling_keys`（V2 双机制） |
| tiling 校验 | mixed：groupNum==24、B==1、%256、≤147456、w<256、keep_prob==1；非 mixed 无 seq 对齐校验（截断丢弃） | dense：%128 必须对齐（拒绝而非截断）；mixed：同 A3（B=1/%256/≤147456/w<256/keep_prob==1）；GQA：queryDim%keyDim==0；k 可见列 floor128 截断对齐 A3 |
| 休眠能力 | isTriangle/sparseMode 恒 false/0（kernel 半成品：sparseFlag 恒 false、AIV 三角半路径 return）；atten/alibi/drop/keep_prob/next_tokens 无消费 | 不实现（无对齐基准）；可选输入接受并忽略 = A3 生产行为 |
| host 分核 | col_size 8K/16K/32K → coreNumPerGroup{1,2,4,8}、Y×F 网格 | 无核组概念：task 数 × 32 AIC 扁平分配（等价 A3 的"行带独占单核"真实语义） |
| 构建 | ascend910b/910_93 列表含 laser | build_aclnn.sh ascend950 列表新增 laser_attention |

## 4. 等价性声明与剩余风险

1. **语义等价**：11/11 A5 用例（含 GQA/mixed/两种尾区公式/截断/长KV/可选输入忽略）与 golden 对齐通过；A3 生产形态的可达输入空间在 A5 上全部可执行且拒绝策略更严格。
2. **非逐位等价**：S 的 16bit 落位、归约顺序等实现差异使 A5 与 A3 真机输出存在 ≪6e-2 的小偏差；如需 bitwise 对齐需复刻 A3 的 fp16-S 落位与折半归约顺序（当前不建议，代价高收益低）。
3. **性能**：A5 浅流水未对标 A3 深调优；优化路径按 cross_attention 手法（K 4 槽/V 2 槽、QK lead、bigM、SyncAll merge）迭代，接口已预留（环深常量集中在 laser_attention_common.h）。
4. **A3 真机回归**：ascend910_93 编译 0 error（代码路径 #else 原样）；建议在 A3 机器跑一轮 laser 用例终验。
