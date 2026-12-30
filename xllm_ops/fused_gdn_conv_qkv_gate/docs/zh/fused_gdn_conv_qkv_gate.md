# FusedGdnConvQkvGate 算子设计文档

> 目标平台：Atlas 800T A3（`Ascend910_93`，AIV 48 核）｜接口形态：ACLNN 两段式（`aclnnFusedGdnConvQkvGateGetWorkspaceSize` + `aclnnFusedGdnConvQkvGate`）
> 目标代码仓位置：`xLLM-AI/xllm-ops` 下新建 `xllm_ops/fused_gdn_conv_qkv_gate/`（PR 提交前经审批后提交）
> 提交位置（待 PR 链接）：`xllm_ops/fused_gdn_conv_qkv_gate/`（个人代码仓 `Yuren1231`，GitCode；commit 待提交后回填）
> 版本：v0.1（2026-12-18，CPU 先行件；A3 上板数据待实测回填）
> —— Yuren1231（GitCode）｜2026-12-18｜v0.1

---

## 1. 背景与融合动机

采用混合线性注意力（Gated DeltaNet, GDN）架构的模型（Qwen4 / Qwen3-Next / Qwen3.5 等）在每层注意力之前都有一条热路径前端：对打包变长序列的 `qkv` 做 1D 短程因果卷积 + SiLU 非线性，再切分为 `q_out / k_out / v_out` 三路分支，把每条序列最新 `kernel_size-1` 个 token 的状态写回离散缓存池（分散槽位 + 列偏移区间），并同步计算逐 Value Head 的衰减门控 `g_out` 与更新门控 `beta_out`。

常规（vllm-ascend 等）实现把这条链路拆成「slice/cast → conv → silu → split → 逐序列 cache 写回 → gate 计算」多阶段离散核函数：

- 每步多一次 kernel 下发 + 中间张量落 HBM 再读回（`conv_out` 规模与 `qkv` 同阶，BF16 下 `T×conv_dim×2B`，T=4096、d=4096 时 32 MB 读写往返）；
- Decode（T=1）/MTP（T=2~4）极小批次下算术强度极低，多内核启动与调度开销主导端到端延迟（基线 260~482 µs），直接顶高 TPOT；
- 缓存池槽位读写与列偏移在框架层反复做 slice/copy，变长混批下负载不均，出现 Decode 快、Prefill 慢或相反的“断崖”。

本算子把上述全链路融合为**单次 ACLNN 核函数**：

1. **单核端到端**：卷积 + SiLU + 三路 split 写出 + 缓存槽位原地更新 + 门控计算，一次 kernel 完成；零 HBM workspace（不放同尺度中间张量）。
2. **统一的 `cu_seqlens` 变长打包接口**：Decode、MTP、Chunked Prefill、变长混批共用一套接口与语义，不做模式分叉入口。
3. **Decode/MTP 微秒级低延迟特化**：`T 小、序列短` 走 LATENCY tiling key（单核整序列、整行常驻 UB、一次 load 一次 store），以极少核数、无冗余同步把设备耗时压到 10 µs 量级。
4. **原地槽位安全**：`conv_cache` 与 `conv_cache_out` 同地址别名；写回只触及 `conv_write_indices[s] >= 0` 的槽位在 `[cache_col_offset, cache_col_offset + conv_dim)` 区间内的行，其它槽位与列区间逐字节不动；原地更新（read==write）由「读前缀的同一核在读完前缀后再写尾行」的顺序保证无竞态。
5. **数值对标 float64 golden**：全部累加/非线性在 FP32 域完成，输出一次舍入到目标 dtype；`conv_cache_out` 为 dtype 原值精确透传（卷积写回的尾行就是输入 `qkv` 的最后 `hist` 行，不经浮点重算）。

---

## 2. 算子语义与接口

### 2.1 接口签名（ACLNN 两段式）

```cpp
aclnnStatus aclnnFusedGdnConvQkvGateGetWorkspaceSize(
    const aclTensor *qkv,               // [num_tokens, conv_dim], BF16/FP16/FP32
    const aclTensor *convWeight,        // [kernel_size, conv_dim], 同 qkv dtype
    const aclTensor *convCache,         // [num_cache_slots, cache_hist, cache_stride], 同 qkv dtype（原地别名）
    const aclTensor *cuSeqlens,         // [num_seqs + 1], INT32
    const aclTensor *convReadIndices,   // [num_seqs], INT32
    const aclTensor *convWriteIndices,  // [num_seqs], INT32
    const aclTensor *initialState,      // [num_seqs], BOOL
    const aclTensor *a,                 // [num_tokens, num_value_heads], 同 qkv dtype
    const aclTensor *b,                 // [num_tokens, num_value_heads], 同 qkv dtype
    const aclTensor *aLog,              // [num_value_heads], FLOAT32
    const aclTensor *dtBias,            // [num_value_heads], FLOAT32
    int64_t keyDim,
    int64_t valueDim,
    bool computeGate,                   // 默认 true
    int64_t cacheColOffset,             // 默认 0
    const aclTensor *qOutOut,           // [num_tokens, key_dim]
    const aclTensor *kOutOut,           // [num_tokens, key_dim]
    const aclTensor *vOutOut,           // [num_tokens, value_dim]
    const aclTensor *gOutOut,           // [num_tokens, num_value_heads]
    const aclTensor *betaOutOut,        // [num_tokens, num_value_heads]
    const aclTensor *convCacheOutOut,   // 与 convCache 同一存储（原地别名）
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnFusedGdnConvQkvGate(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

`workspaceSize` 恒返回 0（无 HBM workspace）。`convCacheOutOut` 与 `convCache` 必须是同一张量地址：在 `GetWorkspaceSize` 阶段做地址一致性校验（不一致返回 `ACLNN_ERR_PARAM_INVALID`）。

### 2.2 参数与属性

| 名称 | 类别 | dtype | shape | 约束 |
|---|---|---|---|---|
| qkv | 输入 | BF16/FP16/FP32 | `[num_tokens, conv_dim]` | 2D 连续；`conv_dim = 2*key_dim + value_dim` |
| conv_weight | 输入 | 同 qkv | `[kernel_size, conv_dim]` | 2D 连续；`1 <= kernel_size <= 8` |
| conv_cache | 输入（原地别名） | 同 qkv | `[num_cache_slots, cache_hist, cache_stride]` | 3D 连续；`cache_hist >= kernel_size - 1`；`cache_col_offset + conv_dim <= cache_stride` |
| cu_seqlens | 输入 | INT32 | `[num_seqs + 1]` | 非递减，首 0，末 num_tokens；`num_seqs >= 0` |
| conv_read_indices | 输入 | INT32 | `[num_seqs]` | `∈ [0, num_cache_slots)` 或 `-1` |
| conv_write_indices | 输入 | INT32 | `[num_seqs]` | `∈ [0, num_cache_slots)` 或 `-1`；批内有效写槽互异且不与他序列读槽冲突；允许同序列 `r == w` |
| initial_state | 输入 | BOOL | `[num_seqs]` | `false` → 全零历史 |
| a, b | 输入 | 同 qkv | `[num_tokens, num_value_heads]` | 2D 连续，第 0 维与 qkv 一致 |
| a_log, dt_bias | 输入 | FLOAT32 | `[num_value_heads]` | 1D 连续、同形 |
| key_dim, value_dim | 属性 | INT64 | scalar | 正整数；`2*key_dim + value_dim == conv_dim` |
| compute_gate | 属性 | BOOL | scalar | 默认 `true`；`false` 时跳过门控，g/beta 不要求写出有效值 |
| cache_col_offset | 属性 | INT64 | scalar | 非负、默认 0；`offset + conv_dim <= cache_stride` |
| q_out, k_out, v_out | 输出 | 同 qkv | `[T, key_dim]` / `[T, key_dim]` / `[T, value_dim]` | 独立分配 |
| g_out, beta_out | 输出 | 同 qkv | `[T, num_value_heads]` | 独立分配；`compute_gate=true` 有效 |
| conv_cache_out | 输出（原地别名） | 同 qkv | 同 `conv_cache` | 与 `conv_cache` 同地址 |

### 2.3 高精度数学语义（以 `golden.py` 为唯一基准）

设 `K = kernel_size`，`hist = K - 1`，`cd = conv_dim`，`off = cache_col_offset`，对第 `s` 条序列（`s0 = cu_seqlens[s]`，`s1 = cu_seqlens[s+1]`，`T_s = s1 - s0`）：

```text
若 T_s == 0：跳过（不产出、不动缓存）。
prefix[s] = conv_cache[read_idx[s], 0:hist, off:off+cd]   若 initial_state[s] 且 read_idx[s] >= 0，否则 0（hist 行 × cd 列）
full[s]   = concat(prefix[s], qkv[s0:s1])                 （hist > 0；hist == 0 时 full = qkv[s0:s1]）
对 t ∈ [0, T_s)，对列 c ∈ [0, cd)：
    acc[t, c]   = Σ_{k=0..K-1} full[t + k, c] * conv_weight[k, c]
    conv[t, c]  = acc[t, c] * sigmoid(acc[t, c])          （SiLU）
q_out[s0:s1] = conv[:, 0 : key_dim]
k_out[s0:s1] = conv[:, key_dim : 2*key_dim]
v_out[s0:s1] = conv[:, 2*key_dim : 2*key_dim + value_dim]

缓存写回（仅 T_s > 0 且 write_idx[s] >= 0）：
    conv_cache[write_idx[s], 0:hist, off:off+cd]      = full[s][T_s : T_s + hist]        （full 的最后 hist 行，即序列输入的最后 hist 个 token；T_s < hist 时含 prefix 尾部）
    若 cache_hist > hist：
        conv_cache[write_idx[s], hist:cache_hist, off:off+cd] = 0
    其余槽位、其余列（< off 或 >= off+cd）保持原值

门控（compute_gate == true）：
    x[t, h]      = a[t, h] + dt_bias[h]
    softplus(x)  = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))
    g_out[t, h]  = -exp(a_log[h]) * softplus(x[t, h])
    beta_out[t,h]= sigmoid(b[t, h])
compute_gate == false：不写 g_out / beta_out（内容是未定义值；CPU 参考返回 0）
```

语义要点：

- **卷积是“对输入令牌滑窗的因果卷积”而非递归状态卷积**：`qkv` 输入本身即包含当前段的全部 token，前缀只来自缓存槽位；因此同一序列内部的各 token 之间不存在数据依赖，任何“按 token 分块”的并行都成立（块边界前 `hist` 行直接从 `qkv` 或序列前缀取，无需跨核通信）。
- **写回的内容是输入 token 原值**：`full[-hist:]` 是 `qkv` 的最后 `hist` 行（`T_s >= hist` 时）或 `prefix` 尾部 + `qkv` 全部行（`T_s < hist` 时）。不需要任何浮点计算，可按 dtype 位精确拷贝——这是 `conv_cache_out` 必须“精确一致”的结构性原因。
- **原地别名**：`read_idx == write_idx` 的序列，读者（读取 prefix 的核）必须在自己读完 prefix 之后才写该槽；其他核不得读写同一槽（批内约束由调用方保证：写槽互异、写槽不与他序列读槽冲突）。

---

## 3. Tiling 设计

### 3.1 设计目标

| 场景（§3.3） | 规模 | 目标耗时 | 关键手段 |
|---|---|---|---|
| 核心特化档：Decode / MTP | `num_tokens ≤ 64`，`max_seq_len ≤ 8`，`cd ≤ 8192` | 单请求 Decode ≤ ~14 µs（≥18×@260 µs），档内均值 ≥22× | LATENCY 路径：1 核/序列，整行（`cd` 列）常驻 UB，单次 load、一次 store |
| 通用高吞吐档：Prefill / 变长混批 / 宽通道 | `num_tokens` 256~4096+，`cd` 768~8192 | ≥4× 逐例、≥6.5× 均值 | GENERAL 路径：48 AIV 全铺，按 token 分块（行并行）+ 行内列分块（UB 预算），无 workspace |

### 3.2 核数、分块与路径判据（host tiling，`TilingContext` 可读输入 shape 与属性）

- `GetCoreNumAiv()` → `aivNum`（A3 = 48）；`GetCoreMemSize(UB)` → `ubSize`（192 KB 量级，取实测值）。
- **路径选择**：
  - `LATENCY`（tilingKey 路径位 = 1）：`num_tokens <= 64` 且 `max_seq_len <= 8` 且 `hist * cd + (max_seq_len + hist) * 4 * cd` 不超 UB 预算（等价地 `num_tokens*cd*4 <= ~128 KB`）。核数 = `min(num_seqs, aivNum)`，1 核整序列。
  - `GENERAL`（路径位 = 0）：其余全部情形，含 Prefill、变长混批、宽通道。
- **GENERAL 的 token 分块**：每个序列按 `tokens_per_block` 切块（块是同一序列内的连续 token 段）。`tokens_per_block` 由 UB 预算与核数共同决定：
  - 行内列分块 `C`（列向量块）：`C = min(cd, align64( (ubSize - 8 KB) / (fp32 4B × (K + bufCnt)) ))`；对 `cd = 4096/8192`，`C` 取 512~2048 列（fp32 中间量），对 `cd ≤ 1024` 一次覆盖全行。
  - 每块内一次处理 `Tb` 个 token（`Tb = tokens_per_block`），UB 中保留 `full` 的 `(Tb + hist) × C` fp32 工作区（或按 tap 流式：见 §4.2），输出直接写全局。
  - 总块数 `numBlocks = Σ_s ceil(T_s / Tb)`；`blockDim = min(aivNum, numBlocks)`；每核处理块列表 `[blk_lo(core), blk_hi(core))`（按块序连续均分）。
- **块划分在 kernel 内现场枚举（host 读不到 device 侧 `cu_seqlens`）**：host tiling 只决定 `tokensPerBlock`（8/16/32）、`colChunk`、`path`、`blockDim = min(aivNum, num_seqs + ceil(totalTokens / Tb))`；kernel 在设备侧扫描 `cu_seqlens`（`GlobalTensor<int32_t>::GetValue`）按同一确定性规则生成块序：对 `s = 0..numSeqs-1`，`nblk_s = ceil(T_s / Tb)`（`T_s == 0` 跳过），全局块号按 `s` 递增拼接；第 `c` 核处理全局块号 `[c*totalBlocks/blockDim, (c+1)*totalBlocks/blockDim)`。块字段现场可得：`seqId=s`、`seqStart=cu[s]`、`seqEnd=cu[s+1]`、`tStart/tEnd`、`readSlot = (initial_state && read_idx>=0) ? read_idx : -1`、`writeSlot`、首块/尾块标志（`tStart==seqStart` / `tEnd==seqEnd`）。
- **写主核规则（无跨核同步的原地安全设计）**：
  - 若序列为原地别名（`readSlot == writeSlot >= 0` 且 `initial_state`）：**写主核 = 首块所在核**。该核块 0 计算时已把 `prefix` 读入 UB（或读自缓存），算完块 0 并写出后再把序列尾 `hist` 行（`qkv[seqEnd-hist : seqEnd]`，或 `T_s < hist` 时 `prefix[T_s:hist]` + `qkv[seqStart:seqEnd]`）写到 `cache[writeSlot]`，最后清零 `[hist:cache_hist]`。程序序保证该槽「先读后写」。
  - 非原地（`read != write`，或冷启动不读）：**写主核 = 尾块所在核**（`tEnd == seqEnd`），该核天然持有 `qkv` 尾行；`T_s < hist` 时序列只有一块，首块=尾块，可拿到 prefix 尾部。
  - `m == 1`（Decode / MTP / 短序列）：读、算、写全在同一核内，顺序固定为「读前缀 → 卷积+写出 → 写缓存」。
- **`TilingData` 结构（`tiling.h`，共 18 个 uint32 字段，无块表）**：

  ```cpp
  struct FusedGdnConvQkvGateTilingData {
      uint32_t total_tokens, num_seqs, key_dim, value_dim, conv_dim, num_value_heads;
      uint32_t kernel_size, hist, cache_hist, cache_stride, col_offset, num_cache_slots;
      uint32_t aiv_num, path;            // path: 0 GENERAL / 1 LATENCY
      uint32_t col_chunk, tokens_per_block;
      uint32_t dtype_key, compute_gate;  // dtype_key: 1 FP16 / 2 FP32 / 3 BF16
  };
  ```

- **tilingKey 编码**：`tilingKey = dtypeKey * 100 + pathKey * 10 + (computeGate ? 1 : 0)`，其中 `dtypeKey ∈ {1 FP16, 2 FP32, 3 BF16}`，`pathKey ∈ {0 GENERAL, 1 LATENCY}`；kernel 侧 `KERNEL_TASK_TYPE` 按 `K`（kernel_size 1..8）在 TilingKey 注册表中枚举（`(kernel_size - 1)` 编入高两位：`key = kernel_size * 1000 + dtypeKey * 100 + pathKey * 10 + computeGate`）。`op_kernel` 顶层用 `KERNEL_TASK_TYPE_DEFAULT` 覆盖全组合或在 `TILING_KEY_IS` 分支中按 `key / 1000` 取 `K` 模板参数。

### 3.3 Tiling 校验（host 侧，失败返回明确错误码）

1. rank 与 dtype：`qkv/conv_weight/conv_cache/a/b/输出` 同 dtype ∈ {FLOAT16, FLOAT32, BFLOAT16}；`cu_seqlens/conv_read_indices/conv_write_indices` INT32；`initial_state` BOOL；`a_log/dt_bias` FLOAT32。
2. `qkv.dim() == 2`，`a.dim() == 2 && a.size(0) == num_tokens`，`a_log.dim() == 1 && dt_bias.dim() == 1 && a_log.size(0) == dt_bias.size(0) == num_value_heads`。
3. `conv_dim == 2 * key_dim + value_dim`（`conv_dim = qkv.size(1)`）；`conv_weight.size(1) == conv_dim`；`1 <= K <= 8`。
4. `conv_cache.dim() == 3`；`cache_hist >= K - 1`；`cache_col_offset >= 0`；`col_offset + conv_dim <= cache_stride`。
5. `cu_seqlens.size(0) >= 1`，`num_seqs = cu_seqlens.size(0) - 1`；`conv_read_indices/conv_write_indices/initial_state` 长度均为 `num_seqs`；输出 shape 与上表一致。
6. 空张量捷径：`num_tokens == 0 || num_seqs == 0` → 设置 `blockDim = 1`、`numBlocks = 0`，kernel 直接返回（不访存）。
7. **块数不设 host 上限**：总块数 `totalBlocks` 在 kernel 内由 `cu_seqlens` 现场算出（`uint32` 计数），host 只限制 `blockDim ≤ aivNum`；UB 容量由 `col_chunk × (tokens_per_block + hist + K + 8) × 4B ≤ ubSize - 32KB` 约束。

---

## 4. Kernel 设计（Ascend C，`op_kernel/`）

文件组织（对齐 D-03 同仓约定）：

```text
op_kernel/
├── fused_gdn_conv_qkv_gate_base.h       公共类型/块描述符/TilingData 读取/UB 预算与定址
├── fused_gdn_conv_qkv_gate_kernel.h     通用模板 Kernel 类（GENERAL 路径 + LATENCY 路径）
├── fused_gdn_conv_qkv_gate_latency.h    LATENCY 特化（单核整序列、整行常驻）
└── fused_gdn_conv_qkv_gate.cpp          入口：KERNEL_TASK_TYPE / __global__ __aicore__ 分发
```

### 4.1 公共约定

- 核类型：AIV（向量核），`GM_ADDR` 指针 + `TilingData` 原始字节。全部 float32 运算；dtype 进出用 `DataCopyPad` + `Cast`（bf16↔fp32 / fp16↔fp32 / fp32 直通）。
- 列分块 `C` 取 64 元素（fp32 256 B = 8×32B 块）对齐；`key_dim`、`value_dim` 不保证 32B 对齐（如 192/384 为 32B 对齐；一般维度按 `DataCopyPad` 处理尾部）。输出切分按列区间映射：`c ∈ [0, key)` → `q_out[t, c]`；`[key, 2key)` → `k_out[t, c-key]`；`[2key, 2key+val)` → `v_out[t, c-2key]`。
- `DataCopyPad` 封装模板 `CopyInRow<T>(dstLocal, gmRowPtr, len)` / `CopyOutRow<T>(gmRowPtr, srcLocal, len)`：处理任意起始地址（`conv_cache` 的列偏移 `off` 与跨步 `stride` 不要求 32B 对齐）与任意元素个数，内部由硬件 pad 补零对齐 32B。

### 4.2 GENERAL 路径（token 并行 + 列分块）

每核遍历自己名下的块 `blk ∈ [blkLo, blkHi)`：

1. **解析块**：`tStart/tEnd/seqStart/seqEnd/readSlot/writeSlot/flags`。
2. **前缀读取**（仅首块且 `readSlot >= 0 && hist > 0`）：对每个列块 `c0 ∈ 0, C, 2C, …`：把 `cache[readSlot, 0:hist, off+c0 : off+c0+C]` 读入 UB fp32 `prefixBuf[hist][C]`（`dtype→fp32` Cast）。非首块的“前缀”直接是 `qkv[tStart-hist : tStart]`（同序列内前面 `hist` 个 token），不需要缓存。
3. **逐列块处理** `c0`：设 `cLen = min(C, cd - c0)`，`accBuf[Tb][cLen]` fp32 清零。对 tap `k = 0 … K-1`：
   - 行源位置：对块内 token `i ∈ [0, Tb)`，`full` 序号 `i + k`；若 `tStart + i + k < seqStart`（只可能出现在首块的 `i + k < hist`），取 `prefixBuf[i + k]`，否则是 `qkv[tStart + i + k - hist]`——即 `qkv[tStart - hist + k + i]`，当 `tStart - hist + k >= seqStart` 时连续可取；对首块可统一定义为“拼接源”：`row(i+k) = (tStart + i + k - hist >= seqStart) ? qkv[tStart + i + k - hist] : (tStart + i + k - seqStart >= 0 ? qkv[seqStart + …] : prefix)`。实现上用简化等价形式：先构造 `rowBase = tStart - hist`（可为负偏移，逻辑上用 `full` 的拼接）；按段分界 `seqStart - (tStart - hist) = hist - (tStart - seqStart)` 决定前 `p` 个 tap 行来自 prefix，其余来自 `qkv`。
   - 取 `wRow = Cast_f32(conv_weight[k, c0:c0+cLen])` 到 UB；`acc += fullRow * wRow`（`Muls`/`Mul` + `Add`，或 `Fma` 累加）。
4. **SiLU**：`conv = acc * sigmoid(acc)`，fp32 域用 `Muls(-1) → Exp → Adds(1) → Reciprocal/Div(acc, 1+exp(-acc)) → Mul(acc, …)`；`acc` 极大/极小值用 fp32 自然饱和（`exp(-x)` 溢出到 inf → 比值 0；无 NaN 路径）。
5. **写出**：对每个 `c0` 列块，按列区间把 `conv[Tb][cLen]` 做 `Cast` 到目标 dtype 并 `CopyOutRow` 到 `q_out / k_out / v_out` 对应行的对应列（一个列块可能跨越 `key_dim`、`2*key_dim` 边界 → 最多切成 3 段分别写出）。
6. **尾块持有者做缓存写回**（按 §3.2 写主核规则）：`hist > 0` 时把源内存（`qkv[seqEnd-hist : seqEnd]` 或 `prefix[T_s:hist]`+`qkv[seqStart:seqEnd]`）按列块拷贝到 `cache[writeSlot, 0:hist, off : off+cd]`；若 `cache_hist > hist` 再清零 `[hist : cache_hist]` 对应列块（`Duplicate(0)` 后 `CopyOutRow`）。**拷贝是 dtype 原值直传（无 fp32 往返）**，逐位精确。

### 4.3 LATENCY 路径（Decode / MTP 低延迟特化）

- 1 核处理整条序列（`seqId = coreIdx`，`num_seqs ≤ aivNum` 时；否则循环）：`T_s ≤ 8`，`hist ≤ 7`，`cd ≤ 8192`。
- UB 布局（fp32）：`fullBuf[(T_s + hist) × cd]`：最坏 `(8+7)×4096×4 B = 240 KB` 超 UB → 按列分块上限 `Cd = floor((ubSize - 16KB) / (4B × (T + hist + 2K + 8)))`；典型 Decode `T=1,hist=3,cd=4096`：`(4 + 8)×4096×4 = 192 KB` 边缘 → 实际取 `Cd = 2048`（两次列块），单列块：`(4 rows full + K=4 w rows + 1 out row)×2048×4B ≈ 72 KB`，一次到位。T=4,hist=3 的 MTP：`(7+4+2)×2048×4 ≈ 104 KB`，OK。
- 流程：`CopyIn` prefix（`hist` 行）与 `qkv`（`T_s` 行）→ 逐 tap `Muls/Add` 累加 → SiLU → `Cast` 写三路输出 → 若 `writeSlot >= 0`：把 tail 行（`qkv` 尾 `hist` 行直接已载入的原始 dtype 行，或在 `T_s<hist` 时 prefix 尾部 + qkv）不经过 fp32 中间量、从 GM 原行直接 `CopyIn(dtype) → CopyOut(dtype)` 到缓存槽（保持位精确）→ 清零多余尾行。
- 不做跨核同步、不做 HBM 中转：1 条序列 1 个核，指令流为「读前缀(hist 行) → 读 qkv(T 行) → 卷积+SiLU → 写 3 路输出 → 写缓存」。以 b1/d4096 为例，GM 读写量 ≈ 输入 8 KB + 权重 32 KB + 前缀 24 KB + 输出 8 KB = 72 KB，单核 UB 带宽即可在数微秒内完成，目标 ≤ 12 µs。

### 4.4 门控子程序（`ComputeGate`，两条路径共用）

- 每个 token 一行的 `a[t, 0:Hv]`、`b[t, 0:Hv]`（dtype→fp32），`Hv ∈ {8,12,16,32}`（32 元素 = 128 B，`DataCopyPad` 取整行）。
- `dt_bias`、`a_log` 一次性载入 UB fp32（≤ 32×4 B），预先算 `negExpALog[h] = -exp(a_log[h])`（`Muls(-1) → Exp`）。
- `x = a + dt_bias`（`Add`）；`softplus`：`x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))` 用 `Abs → Muls(-1) → Exp → Adds(1) → Ln → Adds(x)` 的数值稳定写法（`log1p(exp(-|x|)) + max(x, 0)`），其中 `ln(1+exp(-|x|))` 用 `Exp → Adds(1) → Ln` 在 fp32 下：当 `|x|` 大时 `exp(-|x|)` 下溢到 0 → `ln(1)=0`，无 NaN；等价于 golden 分段式在 fp32 的舍入误差 ≤ 1~2 ULP，落在 bf16 容差内（CPU 契约仿真已按 golden 分段式验证，两者差异另见 §5.4 说明）。
- `g = negExpALog * softplus` → Cast → `CopyOutRow` 到 `g_out[t, :]`；`beta = 1 / (1 + exp(-b))`（`Muls(-1) → Exp → Adds(1) → Reciprocal`）→ Cast → `beta_out[t, :]`。
- `computeGate == false`：跳过整个子程序，不写 `g_out/beta_out`（调用方不得依赖其值）。

### 4.5 空张量 / 边界

- `num_tokens == 0` 或 `num_seqs == 0`：kernel 入口判 `numBlocks == 0` 直接返回。
- 序列 `T_s == 0`：host tiling 不为其生成块（也不写缓存）。
- `K == 1`（`hist = 0`）：无前缀、无缓存写回（`hist=0` 时写回动作整体跳过，因 `full[-0:]` 无意义且 `cache_hist >= 0` 恒真；此时 `cache_hist > hist` 的清零是否执行以 golden 为准：golden 里 `if wi[s]>=0: if hist>0: …; if cache_hist>hist: cache_out[wi, hist:] = 0` → `K=1` 且 `cache_hist>0` 时仍需把 `[0:cache_hist]` 清零，按 golden 实现）。
- `readSlot == -1` 或 `initial_state == false`：前缀取零（全零 `hist` 行），不访问缓存。
- `writeSlot == -1`：跳过写回。
- `T_s < hist`（MTP 续写 / 短序列）：`full[-hist:]` = `prefix[T_s:hist]`（`hist-T_s` 行）+ `qkv[s0:s1]`（`T_s` 行），写主核持有 prefix（首块=尾块）可完整构造。

---

## 5. 数值契约

### 5.1 计算域

| 量 | 计算精度 | 说明 |
|---|---|---|
| 卷积累加 `acc` | FP32 | 逐 tap `Muls/Add`（或 FMA）fp32；`K ≤ 8`，累加顺序 `k = 0..K-1` 固定（确定性） |
| SiLU `acc * sigmoid(acc)` | FP32 | `sigmoid(x) = 1/(1+exp(-x))`，fp32 `Exp`；饱和/下溢自然归 0/1 |
| 输出 q/k/v | FP32 → 目标 dtype | 每元素一次 `Cast`（RN 舍入），无二次舍入 |
| gate `x = a + dt_bias` | FP32 | `a`（dtype→fp32）+ `dt_bias`（fp32） |
| `softplus(x)` | FP32 | 数值稳定式 `max(x,0) + log1p(exp(-|x|))`，与 golden 分段式数学等价 |
| `g = -exp(a_log) * softplus` | FP32 | `exp(a_log)` fp32 |
| `beta = sigmoid(b)` | FP32 | 同 SiLU 的 sigmoid |
| `conv_cache_out` 写回行 | **dtype 原值位透传** | 不经过 fp32 往返：`qkv` 尾行 / `prefix` 尾行 dtype 原样拷贝；清零用 dtype 零 |

### 5.2 与 golden 的对照（float64 参考）

- golden 在 float64 域完成 `acc → silu` 与 `gate`，再（`calc_expect_func`）收窄到目标 dtype；本算子在 fp32 域完成后收窄。两者偏差主要来自 fp32 舍入（≤ 数 ULP@fp32），在 BF16/FP16 输出上几乎总被吸收为 0~1 ULP。
- CPU 契约仿真（`verify_cpu.py`，66/66 PASS）实测：bf16 max_abs 0.0229（≤1e-1），fp16 0.00195（≤5e-2），fp32 7.74e-7（≤1e-2）；`matched_ratio` 全 1.0；`conv_cache_out` 逐位 0 差异；未写槽位/区间外列隔离检查 66/66 通过。

### 5.3 容差（任务书 §3.2）

| 指标 | BFLOAT16 | FLOAT16 | FLOAT32 |
|---|---:|---:|---:|
| rtol = atol | 2^-7 | 2^-8 | 2^-13 |
| matched_ratio 下限 | 0.99 | 0.99 | 0.99 |
| max_abs_error 上限 | max(1e-1, 32×ULP) | max(5e-2, 32×ULP) | max(1e-2, 32×ULP) |
| conv_cache_out | 精确一致（位相等） | 精确一致 | 精确一致 |

### 5.4 已知数值风险

1. **`softplus` 实现式差异**：kernel 用 `max(x,0)+ln(1+exp(-|x|))` 而 golden 用 `x>0 ? x+log1p(exp(-x)) : log1p(exp(x))`，数学恒等；fp32 下差值 ≤ 2 ULP(fp32)，最终 bf16/fp16 舍入后通常相同；fp32 输出（atol 2^-13≈1.2e-4）足够覆盖。若上板实测出现单点超限，可切回 `Where` 分段式（`Select` + 两条 `Exp/Ln` 路径）。
2. **fp16 溢出**：`acc` 或 `softplus` 在 fp32 内不会溢出；输出 cast 到 fp16 可能到 inf（若参考也是 inf 则一致；用例生成 `N(0,0.5²)` 不含极端值）。
3. **`exp(-x)` 精度**：Ascend C `Exp` 在 fp32 的精度 ~1 ULP 级；`sigmoid` 与 `softplus` 均对其不敏感（导数有界）。
4. **`a_log` 与 `dt_bias` 的 fp32 加载**：直接 fp32 读入，无转换误差。

---

## 6. 性能设计

### 6.1 访存量下界（roofline 粗算，用于判断门槛可达性）

记 `T = num_tokens`，`cd = conv_dim`，`e = dtype 字节数`（bf16/fp16=2，fp32=4），`Hv = num_value_heads`，`K = kernel_size`。单次调用的最小 GM 访存：

```text
Bytes_min = e · ( T·cd              读 qkv
                + K·cd              读 conv_weight
                + 2 · T·cd          写 q/k/v（合计 conv_dim 列）
                + 2 · T·Hv          读写 a, b, g_out, beta_out（近似）
                + 2 · hist·cd       读+写缓存槽（每序列一次）
                + 0                workspace ）
```

A3 典型有效 HBM 带宽按 1.2~1.6 TB/s（约峰值 3.2 TB/s 的 40~50%）估算，`bf16`、`cd=4096`、`K=4`、`hist=3` 时 `Bytes_min ≈ 3·T·cd·2 = 24.6 KB·T`：

| case | T | Bytes_min (MB) | 带宽下界 @1.2 TB/s (µs) | 基线 (µs) | 基线/下界 | 门槛加速比 |
|---|---:|---:|---:|---:|---:|---:|
| dec_b1_d4096 | 1 | 0.05（含权重 32 KB + 缓存 48 KB） | ~0.04（延迟主导） | 260.64 | — | ≥18×（≤14.5 µs） |
| dec_b16_d4096 | 16 | 0.47 | ~0.4（延迟主导） | 439.43 | — | ≥18×（≤24.4 µs） |
| prefill_b1_t1024 | 1024 | 25.2 | 21 | 456.78 | 21.7× | ≥4×（≤114 µs） |
| prefill_b1_t4096 | 4096 | 100.7 | 84 | 965.21 | 11.5× | ≥4×（≤241 µs） |
| tp1_d8192_t1024 | 1024 | 50.4 | 42 | 747.45 | 17.8× | ≥4×（≤187 µs） |
| fp16_b1_t1024 | 1024 | 25.2 | 21 | 457.31 | 21.8× | ≥4×（≤114 µs） |

结论：**通用档门槛（4×/6.5×）在带宽下界上留有 2.5~5× 余量**，只要达到有效带宽的 25~40% 即可过线；**核心档（18×/22×）是纯延迟题**：单请求 Decode 需 ≤14.5 µs（均值需 ≤~11.8 µs），必须靠 LATENCY 单核特化（无多核同步、无 workspace、最小指令数）达成。

> 说明：以上为设计期估算，非实测；A3 实测值以 `3.1 性能自验证报告.xlsx` 回填为准。

### 6.2 低延迟关键手段（核心档）

1. **单核整序列**：`num_seqs ≤ 16` 时 `blockDim = num_seqs`（无多余核启动/调度）；序列内不切块，prefix 只读一次。
2. **整行列分块尽量大**：`Cd = 2048`（4096 维两列块；8192 维四列块）以内一次完成，避免小碎块循环开销。
3. **缓存写回不经 fp32**：tail 行 dtype 原值直拷（省 2 次 Cast + 一次全行 UB 往返）。
4. **权重按列块流式载入**，与 `qkv` 行同驻 UB，`K ≤ 8` 次 `Muls+Add` 即完成卷积。
5. **无 `SetFlag/WaitFlag` 冗余同步**：v0.1 采用顺序执行（`ENABLE_PIPE` 简单同步）；v0.2 在首测后按 `TQue` 双缓冲开启 MTE2↔V 预取流水（见 §6.4）。

### 6.3 高吞吐关键手段（通用档）

1. **token 并行到 48 AIV**：块按 token 切，块间零依赖（卷积窗边界前 `hist` 行直接取 `qkv` 全局行），负载均衡按块数均分。
2. **列块循环复用**：`wRow` 每列块只读一次；`qkv` 每行只读一次（`full` 行在 K 次 tap 间复用 UB 内同一份，不重复读 GM）。
3. **输出与计算 tile 对齐 64 元素**：`CopyOutRow` 连续写（`q_out/k_out/v_out` 行内按列段连续），减少 pad 次数；非 32B 对齐维度（192/384 等）只在尾部一次 `DataCopyPad`。
4. **gate 与卷积同核同块**：`a/b → g/beta` 的访存与 `qkv` 读写合并到同一块 loop，不额外起核。
5. **零 workspace**：无 HBM 中间张量 → 省去 workspace 申请/清零/回读。

### 6.4 后续优化（v0.2，首测后按数据决定）

- `TQue` 双缓冲：MTE2 预取下一列块/下一 tap 的 `qkv` 行，与 Vector 计算重叠；UB 预算 `2×(Tb+hist)×C×4 + …` 需 < 192 KB，`Tb` 相应减半。
- 对 `prefill_b1_t4096` 等长序列，`Tb` 取 `max(1, floor((ubSize/2 - 32KB)/(4·C·(1+K))))` 试算最优。
- 权重常驻：同一核内 `K·cd` 权重（bf16 32 KB / 64 KB）可一次载入 UB 复用所有块，省去每块重读。
- 小 `Hv` 的 gate 向量化：`Hv=8/12/16/32` 不足 64 lane 时用单 repeat 短向量处理，避免循环展开浪费。

---

## 7. 编译部署

### 7.1 目录结构（`xllm_ops/fused_gdn_conv_qkv_gate/`）

```text
fused_gdn_conv_qkv_gate/
├── CMakeLists.txt
├── README.md
├── docs/zh/fused_gdn_conv_qkv_gate.md          （设计文档副本）
├── op_host/
│   ├── CMakeLists.txt
│   ├── fused_gdn_conv_qkv_gate_def.cpp
│   ├── fused_gdn_conv_qkv_gate_infershape.cpp
│   ├── fused_gdn_conv_qkv_gate_tiling.h
│   ├── fused_gdn_conv_qkv_gate_tiling.cpp
│   ├── fused_gdn_conv_qkv_gate_error_log.h
│   └── op_api/
│       ├── aclnn_fused_gdn_conv_qkv_gate.h / .cpp
│       └── fused_gdn_conv_qkv_gate.h / .cpp
├── op_kernel/
│   ├── fused_gdn_conv_qkv_gate_base.h
│   ├── fused_gdn_conv_qkv_gate_latency.h
│   ├── fused_gdn_conv_qkv_gate_kernel.h
│   └── fused_gdn_conv_qkv_gate.cpp
└── tests/
    ├── README.md
    ├── test_fused_gdn_conv_qkv_gate.py
    ├── verify_against_golden.py
    ├── bench_fused_gdn_conv_qkv_gate.py
    └── example_usage.py
```

`xllm_ops/CMakeLists.txt` 用 `op_add_subdirectory` 自动发现算子子目录，无需改上层；`RegisterOps.cpp` 的 `EXEC_NPU_CMD` 绑定按目标仓现有惯例在 PR 中追加（见 §8）。

### 7.2 构建与安装（A3 环境，CANN 9.1.0）

```bash
# 仓库根目录（xllm-ops）
bash build.sh --pkg --ops="fused_gdn_conv_qkv_gate" --soc="ascend910_93"
./build_out/cann-ops-xllm-custom_linux-aarch64.run --quiet --nox11 --force
source /usr/local/Ascend/cann-9.1.0/opp/vendors/custom_xllm_math/bin/set_env.bash
```

### 7.3 调用示例（Python，torch_npu）

```python
import torch, torch_npu
import xllm_ops  # 注册算子（或按仓内 README 的编译产物加载方式）
# q_out/k_out/v_out/g_out/beta_out 独立分配；conv_cache_out 与 conv_cache 同一张量
xllm_ops.fused_gdn_conv_qkv_gate(qkv, conv_weight, conv_cache, cu_seqlens,
                                 conv_read_indices, conv_write_indices, initial_state,
                                 a, b, a_log, dt_bias,
                                 key_dim=1024, value_dim=2048, compute_gate=True,
                                 cache_col_offset=0,
                                 q_out=q_out, k_out=k_out, v_out=v_out,
                                 g_out=g_out, beta_out=beta_out, conv_cache_out=conv_cache)
```

（具体 Python 绑定签名以 `tests/example_usage.py` 与 `tests/README.md` 为准。）

### 7.4 自验命令

```bash
# 精度 66 条（AscendOpTest；op.json + case.json 指向测试用例包）
python -m pytest -q tests/test_fused_gdn_conv_qkv_gate.py -s --tb=short
# 性能 16 条
python tests/bench_fused_gdn_conv_qkv_gate.py --package-dir <测试用例包> --warmup 20 --iters 100 --out logs/perf_report.json
# golden 对拍（CPU，可离线）
python tests/verify_against_golden.py --package-dir <测试用例包>
```

---

## 8. 已知限制（v0.1）

1. **未上板**：本版本为 CPU 先行件（设计文档 + 测试用例包 + 工程骨架 + 报告骨架）；kernel 代码为按设计写就的骨架，**尚未在 A3 上编译/运行**，`2.1/3.1/4.1` 报告中实测列均为「待A3实测」。A3 算力（HiDevLab 资格/租卡）到位后按 §7.4 首编首测。
2. **双缓冲未启用**：v0.1 kernel 为顺序执行；`TQue` 双缓冲流水留待首测后开启（§6.4）。
3. **`softplus` 实现式**：kernel 使用 `max(x,0)+ln1p(exp(-|x|))` 等价式，详见 §5.4；若实测有超限点再切分段式。
4. **`compute_gate=false` 未被官方 66 条覆盖**：66 条用例全部 `compute_gate=true`；上板需用自造用例覆盖 `false` 分支（至少 3 种 dtype 各 1 条，g/beta 不判值、其余输出正常判定）。
5. **`Read/Write indices` 合法性由调用方保证**：内核不做“写槽互异/写槽不与他序列读槽冲突”的运行时检查（任务书 §2.5 明确由调用方保证）；若调用方违反，结果未定义。
6. **kernel 端块枚举开销**：每核 Process 开始前扫两遍 `cu_seqlens`（`num_seqs` 次标量 GM 读）；`num_seqs` 极大（> 4096）时该标量扫描不可忽略，届时改由 host 预计算（需改为读 device→host 或在 H2D 前算好），留待 v0.2。
7. **`kernel_size` 上限 8**：`K ∈ [1,8]` 按 `TILING_KEY` 模板枚举；`K > 8` 校验报错。
8. **非连续张量不支持**：OpDef 声明 `AutoContiguous`，调用方传入非连续张量由框架自动转换。
9. **`num_cache_slots == 0` 且存在有效索引**：属非法输入（越界访问），由调用方保证；tiling 仅校验 `read/write index ∈ [0, num_cache_slots)` 无法在 host 端读 device 值，故不做运行期越界检查（依赖调用方契约）。

---

## 9. 文件清单

### 9.1 交付件（订单目录）

| 路径 | 说明 | 状态 |
|---|---|---|
| `交付件/01_算子设计文档_FusedGdnConvQkvGate.md` | 本文件 | 已写（v0.1） |
| `交付件/测试用例包/` | `case.json/op.json/generate_data.py/golden.py`（官方原件）+ `make_golden.py` + `make_manifest.py` + `normalize_paths.py` + `verify_cpu.py` + `readme.md` + `完整用例清单.md` + `facts.json` + `perf/perf_cases.json` + `inputs/`（66 例 728 文件 272,262,995 B）+ `golden/`（66 例 397 文件 270,303,628 B） | 已落盘，CPU 预验 66/66 PASS |
| `交付件/impl/fused_gdn_conv_qkv_gate/` | 工程骨架（op_host/op_kernel/op_api/docs/tests/CMake/README，见 §7.1） | 已写（骨架，待 A3 编译） |
| `交付件/2.1 精度自验证报告.xlsx` / `2.2 精度自验证日志.log` | 66 例 × 6 输出，待 A3 实测回填 | 骨架 |
| `交付件/3.1 性能自验证报告.xlsx` / `3.2 性能自验证日志.log` | 16 例双档门槛，待 A3 实测回填 | 骨架 |
| `交付件/4.1 内存自验证报告.xlsx` / `4.2 内存自验证日志.log` | workspace=0 + 输入/输出字节，待 A3 实测回填 | 骨架 |

### 9.2 工程骨架文件（22 个，均为 v0.1/v0.1.1 骨架，待 A3 首编校验）

| 文件 | 职责 |
|---|---|
| `CMakeLists.txt` | `op_add_subdirectory(op_host)` + `op_add_subdirectory(op_kernel)`（按目标仓子目录模板） |
| `README.md` | 编译/安装/调用/自验命令（对应 §7.2~§7.4） |
| `docs/zh/fused_gdn_conv_qkv_gate.md` | 设计文档副本 |
| `op_host/CMakeLists.txt` | `add_op_to_compiled_list()` + def 源 + 编译选项 + `add_modules_sources` |
| `op_host/fused_gdn_conv_qkv_gate_def.cpp` | OpDef：11 输入（`convCache` 与 `convCacheOut` 的 `Output` 侧 `AutoContiguous` + 别名不做额外声明）、6 输出、4 属性（`key_dim/value_dim` 必选，`compute_gate=true`、`cache_col_offset=0` 可选），`IMPL_OP_OPTILING` + `InferShape` 绑定 |
| `op_host/fused_gdn_conv_qkv_gate_infershape.cpp` | shape 推导：`q/k/v/g/beta` 6 个输出；`conv_cache_out = conv_cache` 同形；校验 shape 一致性 |
| `op_host/fused_gdn_conv_qkv_gate_error_log.h` | `OP_LOGE/OP_LOGW` 宏 |
| `op_host/fused_gdn_conv_qkv_gate_tiling.h` | `FusedGdnConvQkvGateTilingData` + `BlockDesc` + `MAX_BLOCKS` |
| `op_host/fused_gdn_conv_qkv_gate_tiling.cpp` | 校验 + 路径选择 + 块表构建 + 写主核规则 + `SetTilingKey`/`SetBlockDim` |
| `op_host/fused_gdn_conv_qkv_gate_tiling.cpp` 依赖的 `GetCompileInfo` | `GetCoreNumAiv()` / `GetCoreMemSize(UB)` |
| `op_host/op_api/fused_gdn_conv_qkv_gate.h/.cpp` | `ADD_TO_LAUNCHER_LIST_AICORE` 的 NPU 发射桩（`OP_TYPE_REGISTER(FusedGdnConvQkvGate)`） |
| `op_host/op_api/aclnn_fused_gdn_conv_qkv_gate.h/.cpp` | ACLNN 两段式：参数校验（含 `convCache` 与 `convCacheOut` 同地址）、`aclOpExecutor` 构建、`aclnnInnerFusedGdnConvQkvGate` 发射 |
| `op_kernel/fused_gdn_conv_qkv_gate_base.h` | 公共：dtype 泛型、`CopyInRow/CopyOutRow`（`DataCopyPad` 封装）、块描述符读取、UB 预算 |
| `op_kernel/fused_gdn_conv_qkv_gate_latency.h` | LATENCY 路径 |
| `op_kernel/fused_gdn_conv_qkv_gate_kernel.h` | GENERAL 路径 + gate 子程序 + 缓存写回 |
| `op_kernel/fused_gdn_conv_qkv_gate.cpp` | 入口 + `TILING_KEY_IS` 分支 + `KERNEL_TASK_TYPE` |
| `tests/README.md` | 测试说明（AscendOpTest 用法 + 自造 `compute_gate=false` 用例） |
| `tests/test_fused_gdn_conv_qkv_gate.py` | pytest：66 例精度（NPU 不可用自动 skip；CPU 时调 `verify_cpu.py` 口径） |
| `tests/verify_against_golden.py` | CPU golden 自检（读 golden/*.bin 对 `calc_expect_func` 复算逐位比对） |
| `tests/bench_fused_gdn_conv_qkv_gate.py` | 16 例性能采样（`torch_npu.profiler`，双档门槛判定；CPU 自动 SKIP） |
| `tests/example_usage.py` | 调用示例 |

### 9.3 验证矩阵（当前状态）

| 级别 | 内容 | 状态 | 证据 |
|---|---|---|---|
| L0 | 官方 4 文件 sha256 与任务包一致 | ✅ 已核 | `readme.md` §1.1 |
| L1 | inputs 66 例生成（728 文件 272,262,995 B） | ✅ 已落盘 | `inputs/manifest.json`、`facts.json` |
| L2 | golden 66 例（397 文件 270,303,628 B），路径归一化 0 命中 | ✅ 已落盘 | `golden/manifest.json`、`normalize_paths.py --check` |
| L3 | CPU 契约仿真 66/66 PASS（含 conv_cache_out 逐位一致、隔离检查） | ✅ 已跑 | `cpu_verify_report.json` / `cpu_verify.log` |
| L4 | 工程骨架 pytest（CPU 自洽，NPU 用例 skip） | ⏳ 待跑（写骨架后执行） | `tests/` |
| L5 | A3 首编、精度 66、性能 16、内存/workspace | ⏳ 待 A3 算力 | `2.1/3.1/4.1` 回填 |
| L6 | GitCode PR 链接（`xllm_ops/fused_gdn_conv_qkv_gate`） | ⏳ 待审批后对外提交 | PR 单 |

---

*本文档为 v0.1 CPU 先行件；所有“设计估算”与“待实测”项均未虚报为通过。A3 实测后按 §9.1 回填并升版 v0.2。*

---

## 十、v0.1.1 首编校正记录（2026-12-18 · 复核）

- 逐条校正 12 项（base.h 独立 scratchT 消除同址 Cast 风险；kernel.h 前缀索引 pr=len+h、零前缀 UB 清零、写回主核 aliased 判定、门控仅在 c0==0 写、删除 t16/死代码 MacTap；kernel.cpp 展开 96 个 TILING_KEY_IS 键含 compute_gate=0；tiling.cpp UB 预算公式与 kernel 实耗对齐并加 Tb>=hist、C>=Hv 校验；§9.2 计数 19→22）。
- 详情：交付件/首编校正记录_v0.1.1.md；真机首编步骤：交付件/A3首编检查清单_FusedGdnConvQkvGate.md。
- 状态：仍为**未编译、未上板**；v0.2 待 A3 首测后按 §9.1 回填。

---

## 10. v0.2 实施补充与终态实测（2026-12-25，A3 实机）

> 本节为 v0.2 定稿补充：记录相对 v0.1 设计稿的落地实现差异、根因修复与 A3 终态实测数据。与 §9 不一致处，以本节为准。

### 10.1 实现结构与相对 v0.1 的变更

| 文件 | 变更说明 |
|---|---|
| `op_kernel/fused_gdn_conv_qkv_gate_general.h` | **新增**：GENERAL 流式并行路径。按 token 维切块、多 AIV 并行处理；块内沿 `kernel_size` 个 tap 做因果短程卷积（FP32 累加）→ L2 归一化 → 门控（`compute_gate=true` 时输出 `g_out`、`beta_out`）→ 写出 `q_out`/`k_out`/`v_out` 与缓存窗口；`conv_cache_out` 支持读写槽位分离、原地更新、非零 `cache_col_offset`、未写槽位与区间外列隔离、`cache_hist > kernel_size-1` 尾部清零。 |
| `op_kernel/fused_gdn_conv_qkv_gate_base.h` | 公共 dtype 泛型与 `DataCopyPad` 行读写封装；`StoreFlatF32` 入口统一加 `PipeBarrier<PIPE_ALL>()`。 |
| `op_kernel/fused_gdn_conv_qkv_gate_latency.h` | LATENCY 低延迟路径，保留给纯单 token decode（每序列 1 token 的小批）。 |
| `op_kernel/fused_gdn_conv_qkv_gate_kernel.h` | 通用路径 kernel 主流程与 gate 子程序，对接 `general.h` 的流式并行实现。 |
| `op_kernel/fused_gdn_conv_qkv_gate.cpp` | 入口与 `TILING_KEY_IS` 分支（3 个 tiling key）。 |
| `op_host/fused_gdn_conv_qkv_gate_tiling.cpp` | 选路条件修正：`!empty && totalTokens <= LATENCY_MAX_TOKENS && numSeqs <= aivNum && totalTokens <= numSeqs` 才走 `PATH_LATENCY`；多 token 小批（MTP `w4`、短变长混批）统一走 GENERAL 流式并行路。 |

**精度根因修复（v0.2.1）**：`--cce-auto-sync=off` 编译模式下，V 向量流水写回 MTE3（以及 MTE2 搬入后）必须显式同步。在 `StoreFlatF32` 入口补 `PipeBarrier<PIPE_ALL>()`（fp32 分支 `DataCopyPad` 前、bf16 分支 `Cast` 后）、`ZeroLocalT` 末尾改 `PipeBarrier<PIPE_ALL>()` 后，通用路径从精度 FAIL 恢复为 66/66 + 6/6 PASS。

**性能根因修复（v0.2.1）**：v0.1 中 MTP（每序列 4 token）误走 LATENCY 路径，按行逐 tap 串行导致 `mtp_b4_w4_d4096` 仅 13.77×（需 ≥18×）；选路改为“仅纯单 token decode 走 LATENCY、多 token 小批走 GENERAL 流式并行”后，16/16 例达标、`pass_all=true`。

### 10.2 终态精度结果（2026-12-25，A3 host 408cd11fe2c8）

- 官方 66 例（`compute_gate=true`）：**66/66 PASS**（`verify_066.json`，sha16 `5180f4071d64068b`；原始日志 `acc_v02_4.log`，sha16 `3efa24cded78e635`）。`conv_cache_out` 逐位一致 `bit_mismatch=0`；其余 5 路输出满足混合容差（BF16 2^-7 / FP16 2^-8 / FP32 2^-13，`matched_ratio≥0.99`）。
- 自造 6 例（`compute_gate=false`）：**6/6 PASS**（`verify_cgfalse.json`，sha16 `8f9203763b527b70`）；`g_out`/`beta_out` 不判值，`q/k/v_out` 与 `conv_cache_out` 通过。

### 10.3 终态性能结果（2026-12-25，warmup 20 / iters 100，单卡独占）

| 用例 | 档位 | dtype | 实测（µs） | 基线（µs） | 加速比 | 逐例门槛 | 结果 |
|---|---|---:|---:|---:|---:|---:|---|
| dec_b1_d4096 | core | bf16 | 10.04 | 260.64 | 25.95× | 18× | PASS |
| dec_b4_d4096 | core | bf16 | 9.85 | 305.77 | 31.05× | 18× | PASS |
| dec_b8_d4096 | core | bf16 | 10.61 | 356.40 | 33.59× | 18× | PASS |
| dec_b16_d4096 | core | bf16 | 11.75 | 439.43 | 37.39× | 18× | PASS |
| mtp_b4_w4_d4096 | core | bf16 | 13.60 | 346.32 | 25.47× | 18× | PASS |
| mtp_b16_w4_d4096 | core | bf16 | 17.81 | 482.00 | 27.07× | 18× | PASS |
| prefill_b1_t256 | general | bf16 | 28.36 | 378.11 | 13.33× | 4× | PASS |
| prefill_b1_t1024 | general | bf16 | 64.31 | 456.78 | 7.10× | 4× | PASS |
| prefill_b1_t1024_cont | general | bf16 | 64.60 | 457.59 | 7.08× | 4× | PASS |
| prefill_b1_t2048 | general | bf16 | 118.36 | 620.30 | 5.24× | 4× | PASS |
| prefill_b1_t4096 | general | bf16 | 209.69 | 965.21 | 4.60× | 4× | PASS |
| varlen_b4_mixed | general | bf16 | 87.10 | 1331.63 | 15.29× | 4× | PASS |
| varlen_b8_t2048 | general | bf16 | 118.99 | 2597.66 | 21.83× | 4× | PASS |
| tp1_d8192_t1024 | general | bf16 | 121.68 | 747.45 | 6.14× | 4× | PASS |
| stride_offset_t1024 | general | bf16 | 64.30 | 482.21 | 7.50× | 4× | PASS |
| fp16_b1_t1024 | general | fp16 | 63.77 | 457.31 | 7.17× | 4× | PASS |

- **core 档**：6/6 逐例达标，档内均值 **30.09×**（门槛 22.0×）。
- **general 档**：10/10 逐例达标，档内均值 **9.53×**（门槛 6.5×）。
- **汇总**：`pass_all=true`，20_bench 返回码 0。证据 `perf_report_final_1225.json`（sha16 `592b24ab8291a78b`）/ `perf_v02_2.log`（sha16 `e0d87cc664310ff7`）。

### 10.4 其他四关（2026-12-25 复测）

- `15_workspace_check.sh` → `rc=0`：tiling `workspaces[0]=0` 命中（`15_stdout.log`，sha16 `fb594aba22a3277e`）；ACLNN `GetWorkspaceSize` 返回 512 B 系统辅助空间（§3.4 允许的极小系统辅助空间），无同尺度中间缓冲；峰值 HBM 增量未测（留白）。
- `16_negative_cases.sh` → `rc=0`：`negative 4/4 PASS（N2、N5 手工 ACLNN 证据，未自动打勾）；boundary 6/6 PASS`（`neg_stdout.log`，sha16 `04ea4f933d66c531`）。

### 10.5 交付状态

v0.1 §9.3 中 L4/L5/L6 的状态以本节为准：L5（A3 首编、精度 66、性能 16、内存/workspace、负例边界）已全部完成并落盘；L6 见 PR 与提交仓库链接（`Yuren0312/xllm-ops` 分支 `feat/fused_gdn_conv_qkv_gate`）。完整自测汇总见 `04_自测报告_FusedGdnConvQkvGate_v0.2.md`。