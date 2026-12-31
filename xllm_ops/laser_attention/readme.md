## 说明

LaserAttention 支持 BNSD 输入。A3 上还可以显式选择 BSND 输入，直接接收未经预处理的 BF16 张量。

## 算子来源

https://gitcode.com/Ascend/MindIE-SD/tree/master/csrc/ops/laser_attention/op_host

## A5（Ascend950）支持

A5 上 A3 host 可达的三个输入布局全部实现，接口契约与 A3 一致，调用方无需按芯片切换参数：

| `input_layout` | 输入形状 / dtype | 输出 |
|----------------|------------------|------|
| `BNSD`（默认） | Q/K/V `[B, N, S, 128]`，fp16/bf16 同型，或 mixed（bf16 Q/K + fp16 V） | fp32（uniform），或 mixed 时 bf16 |
| `BSND` | Q `[B, Sq, N, 128]`、K/V `[B, Skv, Nkv, 128]`，全部 bf16 | bf16，与 Q 同形状 |
| `BNSD_V16` | BNSD 的 bf16 Q/K + 预打包 fp16 V，`headNum=3, kvHeads=1` | bf16，BNSD |

- A5 的分数矩阵始终为 FP32，不需要 A3 的 FP16 补偿因子（`C`）与 `scale_value` 缩放拆分；三布局都直接使用常规 `scale_value`。
- `BNSD` 的 mixed 与 `BNSD_V16` 支持任意 batch（Q/K/V 的 batch 维需一致），q/kv 行数需为 256 的倍数，`pre_tokens` 范围与 A3 相同（`[0, 256)`）。
- `BSND` 直接按行跨度读原始张量，无需前处理；Q、KV 行数像 A3 一样向上对齐到 256，`pre_tokens` 需为默认值、`keep_prob` 为 1、不传掩码、`|scale_value| <= 65504`。
- `BNSD_V16` 的 V 需按 16×16 分形预打包为 `[S/16, D/16, 16, 16]` 顺序（等价于 `reshape(B, Nkv, S/16, 16, D/16, 16).permute(0,1,2,4,3,5)` 后按 `[B, Nkv, S, 128]` 传入）。

## A3 原始 BSND 输入

连续 BF16 的 Q、K、V 可以直接传给 `input_layout="BSND"`，调用端只传常规的注意力缩放系数。不要提前缩放、转置、补齐或打包 V。

```python
# q [B, Sq, Hq, 128], k/v [B, Skv, Hkv, 128]
lse, out = custom_ops.laser_attention_npu(
    q, k, v, 128 ** -0.5, q.size(2), input_layout="BSND", return_lse=True
)
```

- 支持多 batch、不同的 Sq 和 Skv、Hq 为 Hkv 整数倍的稠密注意力。使用默认窗口参数，keep_prob 为 1，不传掩码。输出为与 Q 同形状的连续 BF16。
- Q 从连续 BSND 按头跨行读取，搬入 L1 时完成 ND 转 NZ，尾块在 L1 补零。K 在 Vector 核上除以补偿因子 `C` 并吸收缩放系数的符号。Softmax 先减去行最大值，再乘以 `abs(scale_value) * C`，跨块更新使用同一缩放。计算 LSE 时，行最大值转为 FP32 后再恢复缩放。V 仍除以 256、转成 FP16 并打包为 V16，输出补偿缩放后直写有效 BSND 行。
- `scale_value` 必须有限且绝对值不超过 65504。默认 `C = 65536`。若补偿后的系数超出 FP16 有限范围，则将 `C` 逐次减半直到满足范围要求。例如 `scale_value = 1` 时使用 `C = 32768`。
- Q、KV 独立向上对齐到 256 行，记为 Qp、Kp。前处理只为 K/V 申请 `4 * B * Kp * Hkv * 128` 字节。若 BSND 行跨度超出 ND 转 NZ 指令的 16 位步长字段，则 Q 除以 256、K 乘以 `256 / C`，额外申请 `2 * B * Qp * 128 * Hq` 字节。两条路径均屏蔽无效 KV 行。
- 直接调用 ACLNN 时，可选 LSE 缓冲区为 FP32 的 `[B, Hq, Qp]`。Python 绑定只返回有效行的视图。
- 不要求输入行数对齐，也没有固定的序列长度分档。对齐后的 `B * Hq * Qp` 和 `B * Hkv * Kp` 需能用有符号 32 位索引表示。

### 从预打包直写迁移

`BSND` 表示输入和输出都按 BSND 排列。旧版预打包直写调用需要移除外部转置、缩放、补齐和 V16 打包，传入原始 BF16 张量和常规缩放系数。输出缓冲区只包含有效 Q 行，额外的通信占位行由调用端初始化。原来的 `BNSD` 和 `BNSD_V16` 路径仍输出 BNSD。

### BNSD 输入的数值范围

A3 上 `BNSD` 和 `BNSD_V16` 的混合精度路径接收已准备好的 BF16 Q/K 和 FP16 V。调用方需保证传入的 Q/K 点积在写回 FP16 时可表示。例如 Q、K 各除以 256 时，原始注意力缩放系数需乘以 65536。A3 在减去行最大值之后分解过大的有限缩放系数，避免直接转为 FP16 时溢出；该处理无法恢复写回前已经溢出的点积。A5 的分数矩阵始终为 FP32，无此限制。

## LSE 可选输出

普通 Attention 默认跳过逐行 log-sum-exp 的计算和写回。需要合并多个 K/V 分块时，每一块都要显式请求 LSE。

```python
_, out = custom_ops.laser_attention_npu(q, k, v, scale, heads)
lse, partial = custom_ops.laser_attention_npu(q, k_part, v_part, scale, heads, return_lse=True)
```

- Python 返回值顺序为 `(lse, out)`。默认 `lse` 为 `None`，开启后为 FP32 的 `[B, Nq, Sq]`，每个值是该行缩放后分数的 log-sum-exp。
- ACLNN 参数顺序保持不变。无需 LSE 时将 `softmaxLogMaxSumOutOptional` 传为 `nullptr`，提供输出张量则启用 LSE。先更新算子包再使用传空指针的调用端。
- 用 `RingAttentionMerge` 合并时，可以把各块的 LSE 作为 `row_max`，把 `row_sum` 设为全 1。合并权重与 `exp(lse)` 成正比。
