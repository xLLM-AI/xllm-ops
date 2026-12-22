# FusedGdnConvQkvGate 设计文档

## 1. 功能语义（与 golden.py 逐行对齐）

输入：`qkv[T, C]`、`conv_weight[K, C]`、`conv_cache[S, H, W]`（与 `conv_cache_out` 原地别名）、`cu_seqlens[N+1]`(int32)、`conv_read_indices[N]`(int32)、`conv_write_indices[N]`(int32)、`initial_state[N]`(bool)、`a/b[T, HV]`、`a_log/dt_bias[HV]`(fp32)。
属性：`key_dim`、`value_dim`、`compute_gate`(默认 true)、`cache_col_offset`(默认 0)。`C = 2*key_dim + value_dim`，`hist = K - 1`。

对每条序列 `s ∈ [0,N)`：`L = cu[s+1]-cu[s]`，`L<=0` 跳过。

1. `prefix[r, c] = cache_in[ri[s], r, off+c]`（`r<hist`，仅当 `initial_state[s] && ri[s]>=0`），否则 0。
2. `full = [prefix; qkv[s0:s1]]`（`hist==0` 时 `full = qkv[s0:s1]`）。
3. `acc[t,c] = Σ_{k=0..K-1} full[t+k, c] * weight[k, c]`（FP32 累加）；`conv_out = acc * sigmoid(acc)`（FP32 SiLU）。
4. `q_out/k_out/v_out` = `conv_out` 按 `[key_dim, key_dim, value_dim]` 列切分后舍入到 qkv dtype。
5. 写缓存（`wi[s]>=0`）：`hist>0` 时 `cache_out[wi, 0:hist, off:off+C] = full[L:L+hist]`（即 `full[-hist:]`）；`H>hist` 时 `cache_out[wi, hist:H, off:off+C] = 0`；`wi<0` 跳过。
6. 门控（`compute_gate=true`）：`x = fp32(a)+dt_bias`，`softplus(x) = max(x,0) + log1p(exp(-|x|))`，其中 `log1p(u)` 采用补偿计算 `ln(1+u) + r/(1+u)`、`r = u - (fl(1+u)-1)`，在 `u` 极小时仍保留负半轴尾部；`g_out = -exp(a_log)*softplus(x)`，`beta_out = sigmoid(fp32(b))`，舍入到 qkv dtype；`false` 时跳过。
7. 空输入（`num_tokens==0` 或 `num_seqs==0`）安全返回。

输入约束（任务书 §2.1）：批内不同序列的有效写槽位须互异，且不得与其他序列的读槽位冲突；仅允许同一序列 `read == write`。kernel 按序列顺序先读 prefix 再写回，依赖该契约保证后续序列读取的仍是调用前的原始历史；跨序列共享读槽位并同时被其他序列写入属于调用方违约输入。

## 2. 接口设计

11 个输入、6 个输出、4 个属性，顺序与 op.json / 任务书 §2.3 一致：
- ACLNN：`aclnnFusedGdnConvQkvGateGetWorkspaceSize(...)` 与 `aclnnFusedGdnConvQkvGate(workspace, workspaceSize, executor, stream)`（由 OpDef 经 opbuild 自动生成，签名与任务书一致）。
- dtype 组合（3 个组合，与 op.json 对齐）：
  - 组合0：qkv/conv_weight/conv_cache/a/b/6 输出为 BF16；cu_seqlens/read/write 为 INT32；initial_state 为 BOOL；a_log/dt_bias 为 FP32。
  - 组合1：同上，主 dtype 为 FP16。
  - 组合2：同上，主 dtype 为 FP32。
- Format 均为 ND，`AutoContiguous()`；`conv_cache` 与 `conv_cache_out` 为同地址原地别名。
- InferShape：`q_out=[T,key_dim]`、`k_out=[T,key_dim]`、`v_out=[T,value_dim]`、`g_out/beta_out=[T,HV]`（`HV = a.shape[1]`）、`conv_cache_out = conv_cache` 同 shape。
- InferDataType：6 个输出 dtype 均等于 `qkv` dtype。

## 3. Tiling 与多核切分

关键观察：卷积沿 `conv_dim` 逐列独立，列间无依赖；门控按 `(token, value_head)` 独立。

- **列切分（卷积主路径）**：将 `C` 按 32B 对齐块（BF16/FP16 16 元素、FP32 8 元素）均匀分给 `blockDim` 个 AIV 核，每核负责连续列区间 `[c0, c1)`（按输出边界 `key_dim/2*key_dim` 切段），核间零通信、零规约；每核列宽向上对齐到 64 的倍数 `pwf`，向量计算按 64 列 chunk 批量处理。
- **核数自适应**：`T <= 64`（Decode/MTP 小批次）时 `blockDim = min(aivCoreNum, 16)`，降低多核启动固定开销（实测 48 核固定开销约 9.7us，16 核约 4.0us）；`T > 64`（Prefill/变长混批）使用全部可用 AIV 核（Atlas 800T A3 为 48 核）保证吞吐。
- **门控切分**：`T` 个 token 均匀分给各核（每核处理 `[t0,t1)` 的全部 `HV` 头），小 `T` 时仅前几个核工作；门控按 `HG = align_up(HV, 16)` 行填充布局向量化，`dt_bias` 与 `-exp(a_log)` 平铺 buffer 用 `Adds` 向量构造，避免标量 UB 读写。
- **Decode/MTP 低延迟**：`T` 很小（1~64），每核列宽约 80~256 元素（16 核），单次 GM→UB 搬运 `L+hist` 行，整行驻留 UB，一次读入、一次写出，UB 内完成 FP32 累加与 SiLU；单 tile 序列的 cache 写回直接复用 tile 的 UB 原生行，避免二次 GM 读取。
- **Prefill/混批高吞吐**：按序列遍历，每序列按 token tile（`TT` 自适应，由 UB 预算决定，保证 UB 用量 < 192KB）分块；权重 `conv_weight` 在进入序列循环前一次性载入 UB 并转 FP32 复用；每个 tile 批量搬运 `TT+hist` 行 qkv，Cast 到 FP32 后按 K 次 `Mul`/`MulAddDst`（repeat 跨 token 行、src1RepStride=0 复用权重）计算，Silu 后 Cast 回目标 dtype 并写回；使用事件标志实现 MTE2/V/MTE3 流水同步。
- **原地读写安全**：每序列先读 prefix 再计算，最后写回；单 tile 序列直接从 UB tile 行写回（零前缀时同步清零 native 行），多 tile 序列先把最后 `hist` 行源数据搬入独立 UB 暂存区再写到 `cache_out`，避免 `read==write` 时行移位覆盖；只写 `wi` 槽位的 `[off, off+C)` 列区间与 `[0,hist)`（及 `H>hist` 的 `[hist,H)` 清零行），不触碰其他槽位/列/行；多核各自只写自己列区间，无竞争。
- **dtype**：输入升 FP32 计算，输出 `Cast` 舍入（BF16/FP16 输出用 `RoundMode::CAST_RINT`）；`conv_cache_out` 直接搬运原始 dtype 数据与写零，不经过数值运算，保证与参考逐位一致；`beta_out` 的 sigmoid 使用 `Div` 保证 FP32 精度。

## 4. 工程结构（xllm_ops/fused_gdn_conv_qkv_gate）

| 文件 | 职责 |
| --- | --- |
| `CMakeLists.txt` | 遍历子目录 |
| `op_host/CMakeLists.txt` | 注册 op、编译选项（`--cce-auto-sync=on`）、`add_modules_sources(OPTYPE fused_gdn_conv_qkv_gate ACLNNTYPE aclnn)` |
| `op_host/fused_gdn_conv_qkv_gate_def.cpp` | OpDef：11 输入/6 输出/4 属性、dtype 组合、ND、AutoContiguous、`ascend910_93` 配置 |
| `op_host/fused_gdn_conv_qkv_gate_infershape.cpp` | InferShape / InferDataType |
| `op_host/fused_gdn_conv_qkv_gate_tiling.h` | TilingData 结构（字段见下） |
| `op_host/fused_gdn_conv_qkv_gate_tiling.cpp` | 参数校验（rank/dtype/维度关系/K 范围/cache_hist/col_offset+conv_dim<=stride）、切分与 UB 规划、设置 BlockDim 与 TilingData |
| `op_kernel/fused_gdn_conv_qkv_gate.cpp` | Ascend C kernel：卷积主路径 + 门控 + 缓存写回，模板化 dtype |
| `op_kernel/fused_gdn_conv_qkv_gate_tiling_data.h` | kernel 侧 TilingData 结构定义 |
| `docs/design.md` | 本设计文档 |
| `tests/` | 调用测试脚本与用例配置 |
| `example/` | 最小 ACLNN 调用示例 |
| `README.md` | 编译、安装、调用、自验命令 |

TilingData 字段：`num_tokens, num_seqs, conv_dim, key_dim, value_dim, num_v_heads, kernel_size, cache_hist, cache_stride, cache_col_offset, num_cache_slots, dtype_key, token_tile, gate_tile_tokens, gate_tile_elems, compute_gate, block_dim, pwf_max`。

## 5. 验证方案

- 66 条精度用例（`generate_data.py --suite all`）输入与 golden 输出随仓库 `tests/inputs/`、`tests/golden/` 以 Git LFS 归档（校验和见 `tests/inputs_checksums.sha256`、`tests/golden_checksums.sha256`）；严格判定用 `golden.py:calc_reference_float64` 按任务书 §3.2 阈值逐输出检查（含 `conv_cache_out` 全量元素，未写槽位与区间外列逐位比对）；期望函数 `golden.py:calc_expect_func` 兼容 AscendOpTest。
- 额外单测：`compute_gate=false`（仅比对 4 输出与 cache）、空输入（`num_tokens=0`/`num_seqs=0`）、哨兵值保护（未写槽位/区间外列/额外行一比特不变）。
- 16 条性能用例：`torch_npu.profiler`（`ExportType.Text`，解析 `kernel_details.csv` 的 Device task Duration(us) 求和），预热 20 次、测量 100 次，单卡独占；基线采用任务书 §3.3 所列 Ascend Atlas 800T A3 基线数值（环境未部署 vllm-ascend，口径差异已在报告中声明）。
- 内存自验：记录 `GetWorkspaceSize`（实测 0）、输入/输出字节数，代码审计确认无与 qkv 同尺度 HBM 中间缓冲。
