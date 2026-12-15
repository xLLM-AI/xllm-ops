# FusedGdnConvQkvGate 算子设计文档

## 1. 功能说明

`FusedGdnConvQkvGate` 是面向混合线性注意力（Gated DeltaNet）大语言模型推理的线性注意力前端融合算子，
在单次 ACLNN 核函数调用内完成以下计算：

1. 变长打包输入 `qkv [num_tokens, conv_dim]` 的短程因果深度卷积与 SiLU 激活；
2. 将结果按列拆分为 `q_out [num_tokens, key_dim]`、`k_out [num_tokens, key_dim]`、
   `v_out [num_tokens, value_dim]`；
3. 按 `cu_seqlens` 将各序列独立处理：根据 `initial_state` 与 `conv_read_indices` 读取
   `conv_cache` 对应槽位、`[cache_col_offset, cache_col_offset + conv_dim)` 列区间的历史行；
   按 `conv_write_indices` 将序列最后 `kernel_size - 1` 行历史原地写回 `conv_cache_out`
   （与 `conv_cache` 为原地别名），并将多余历史行（`[kernel_size-1, cache_hist)`）清零；
4. 当 `compute_gate = true` 时，对每个 token 与 value head 输出
   `beta_out = sigmoid(b)` 与 `g_out = -exp(a_log) * softplus(a + dt_bias)`；
   当 `compute_gate = false` 时跳过门控计算并写出确定性零值。

精确数学语义（含 `L == 0` 序列、`read/write` 槽位为 `-1`、同槽原地更新、大跨步与列偏移、
尾部历史清零等边界）以后台 `golden.py` 的 float64 参考实现为唯一基准。

支持的 dtype 组合为 `BFLOAT16 / FLOAT16 / FLOAT32`（`a_log`、`dt_bias` 固定 `FLOAT32`），
`1 <= kernel_size <= 8`，`cache_hist >= kernel_size - 1`，`cache_col_offset + conv_dim <= cache_stride`。

## 2. 接口设计

ACLNN 公开接口（由 `op_host/fused_gdn_conv_qkv_gate_def.cpp` 自动生成）：

```cpp
aclnnStatus aclnnFusedGdnConvQkvGateGetWorkspaceSize(
    const aclTensor *qkv, const aclTensor *convWeight, const aclTensor *convCache,
    const aclTensor *cuSeqlens, const aclTensor *convReadIndices,
    const aclTensor *convWriteIndices, const aclTensor *initialState,
    const aclTensor *a, const aclTensor *b, const aclTensor *aLog,
    const aclTensor *dtBias,
    int64_t keyDim, int64_t valueDim, bool computeGate, int64_t cacheColOffset,
    const aclTensor *qOutOut, const aclTensor *kOutOut, const aclTensor *vOutOut,
    const aclTensor *gOutOut, const aclTensor *betaOutOut,
    const aclTensor *convCacheOutOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnFusedGdnConvQkvGate(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

- `convCache` 与 `convCacheOutOut` 必须传入同一块显存（原地别名），算子只访问目标写槽位的目标列区间；
- `q_out/k_out/v_out/g_out/beta_out` 为独立输出张量；
- `op_host/*_proto.cpp` 完成 shape 推导，`op_host/*_tiling.cpp` 完成参数校验、tiling 选择与 UB 布局规划；
- `workspaceSize` 返回 0，核函数仅使用片上 UB，不分配与 `qkv` 同尺度的 HBM 中间缓冲。

## 3. Tiling 与并行调度

主机侧 tiling 依据 `num_tokens`、`num_seqs`、`conv_dim`、`key_dim`、`value_dim`、
`num_value_heads`、`kernel_size` 及 dtype 字节数，在通道分块宽度
`channelTile ∈ {64,128,192,256,384,512,768,1024,1536,2048}` 与 token 分块
`tokenChunk ∈ {max(1,K-1),4,8,16,32,64}` 的候选空间内搜索：

- 约束：`tokenChunk >= kernel_size - 1`，UB pool（conv 与 gate 分阶段复用）不超过可用 UB 减去保留区；
- 目标：最小化估算的核心最大工作量（含波次取整、搬运 halo 行开销与逐项固定开销）。

核函数内的任务划分与执行：

- 通道维度按 Q/K/V 分支分别切块，块内不跨分支边界，输出直接写入对应独立张量；
- 全局工作项 = `(序列, token 分块, 通道块)`；核函数从 `cu_seqlens` 现场推导总 chunk 数，
  每个 block 以 `blockIdx + k * blockDim` 轮询领取工作项，对变长混批（Decode + MTP + Prefill）
  具有良好负载均衡；序列内每个 chunk 独立携带 `kernel_size - 1` 行 halo，可并行计算；
- 门控分支按 token 均分给各 block，以多头平坦向量化方式独立计算。

## 4. 原地缓存更新的读写安全

- 写回缓存的工作统一由每条序列的**首个 token 分块**（`localChunk == 0`）负责；
- 该分块先通过 MTE2 读取旧历史前缀到 UB，完成计算后再将序列尾部历史写回同一槽位；
  由于强制 `tokenChunk >= kernel_size - 1`，后续 token 分块的起点 `t0 >= kernel_size - 1`，
  不再需要读取旧缓存前缀，因此同槽原地更新（`read_idx == write_idx`）不存在跨核读写竞争；
- 同一序列各通道块写入互不相交的列区间，不同序列的有效写槽位由调用方保证互异；
- 未写槽位与写槽位目标列区间之外的数据完全不被写入；`cache_hist > kernel_size - 1` 的尾部行在
  同列区间内被清零。

## 5. 核心优化思路

1. **Decode / MTP 微秒级低延迟**：小 token 场景选择较小的 `tokenChunk` 与合适的通道块宽度，
   单个序列只产生一个 token 分块，避免额外交互与搬运；核函数单次启动即完成卷积、拆分、
   缓存读写与门控，无多阶段 kernel 调度开销。
2. **Level-0 向量重复广播**：卷积累加按 64 元素通道块使用 `Mul / MulAddDst` 的 Level-0
   `BinaryRepeatParams`，通过 `repeatTimes = chunkLen`、源权重 `src1RepStride = 0` 在单条向量指令中
   完成全部 token 的通道块乘加，避免逐 token 调用向量 API 的标量发射开销。
3. **整块平坦化 SiLU**：将 `acc / (1 + exp(-acc))` 作用在 `chunkLen * Cvec` 的连续平坦数组上，
   复用已用完的输入 float 缓冲作为临时区，仅 5 条向量指令完成整个 token 分块的非线性激活；
   通过 `Mins` 将指数输入限制在 80 以内防止溢出，`Div` 保证 FP32 精度（FP32 误差约 1e-7）。
4. **门控分支向量化**：按 `gateChunkRows * num_value_heads` 平坦向量化计算
   `softplus(x) = max(x,0) + ln(1 + exp(-|x|))` 与 `sigmoid(b)`，对 `Reciprocal` 做牛顿迭代细化，
   达到 FP32 精度要求。
5. **UB 统一池化复用**：conv 与 gate 阶段分时复用同一块 `TBuf` pool，所有缓冲按 256B 对齐规划，
   在保证不超 UB 的前提下尽可能放大分块宽度与 token 分块。

## 6. 精度设计

- 所有卷积乘加、SiLU、softplus、sigmoid 均在 FP32 域完成，写回前通过 `Cast(
  RoundMode::CAST_RINT)` 舍入到 `BFLOAT16/FLOAT16` 或保持 `FLOAT32`；
- 缓存写回仅做原始数据搬运或无损 FP32 往返转换，保证 `conv_cache_out` 与参考值逐元素一致；
- 精度验收按任务书生态混合容差标准：BF16 `rtol=atol=2^-7`、FP16 `2^-8`、FP32 `2^-13`，
  `matched_ratio >= 0.99`，`max_abs_error <= max(const, 32*ULP)`。

## 7. 验证结果

- 功能/精度：题面随附 66 条用例（16 固定 + 38 随机 + 12 组合边界）全部通过；
  另覆盖未对齐维度、`kernel_size=1/8`、`compute_gate=false`、混合 `L=0` 序列、负槽位、
  非零列偏移等专项边界用例；
- 性能：16 条固定性能用例在 Atlas 800T A3（Ascend910_9382，CANN 9.2.2）上
  `torch_npu.profiler` 测得核心特化档（6 条）平均加速比约 29.3x（最低 27.1x），
  通用高吞吐档（10 条）平均加速比约 13.0x（最低 6.95x），满足任务书分档门槛；
- 内存：`workspaceSize = 0`，无额外 HBM 中间张量；输入/输出占用与题面张量一致。

## 8. 内存与执行说明

- `aclnnFusedGdnConvQkvGate` 随传入 `aclrtStream` 异步执行；
- `num_tokens == 0` 或 `num_seqs == 0` 时安全返回，不越界访存、不修改缓存池；
- 空 token 序列（`cu_seqlens[s+1] == cu_seqlens[s]`）被跳过，不产生输出、不写缓存。
