## 说明

LaserAttention 支持 BNSD 输入。A3 上还可以显式选择 BSND 输入，直接接收未经预处理的 BF16 张量。

## 算子来源

https://gitcode.com/Ascend/MindIE-SD/tree/master/csrc/ops/laser_attention/op_host

## A3 原始 BSND 输入

连续 BF16 的 Q、K、V 可以直接传给 `input_layout="BSND"`，调用端只传常规的注意力缩放系数。不要提前缩放、转置、补齐或打包 V。

```python
# q [B, Sq, Hq, 128], k/v [B, Skv, Hkv, 128]
lse, out = custom_ops.laser_attention_npu(
    q, k, v, 128 ** -0.5, q.size(2), input_layout="BSND", return_lse=True
)
```

- 支持多 batch、不同的 Sq 和 Skv、Hq 为 Hkv 整数倍的稠密注意力。使用默认窗口参数，keep_prob 为 1，不传掩码。输出为与 Q 同形状的连续 BF16。
- Q 从连续 BSND 按头跨行读取，搬入 L1 时完成 ND 转 NZ，尾块在 L1 补零。K 在 Vector 核上除以 65536，等价于将原来 Q 和 K 各除以 256 的缩放合到 K 上。QK 在写回 FP16 分数前已缩放，Softmax 使用补偿过的系数。V 仍除以 256、转成 FP16 并打包为 V16，输出补偿缩放后直写有效 BSND 行。
- Q、KV 独立向上对齐到 256 行，记为 Qp、Kp。前处理只为 K/V 申请 `4 * B * Kp * Hkv * 128` 字节。若 BSND 行跨度超出 ND 转 NZ 指令的 16 位步长字段，则回退到 Q/K 各除以 256 的原路径，额外申请 `2 * B * Qp * Hq * 128` 字节。两条路径均屏蔽无效 KV 行。
- 直接调用 ACLNN 时，可选 LSE 缓冲区为 FP32 的 `[B, Hq, Qp]`。Python 绑定只返回有效行的视图。
- 不要求输入行数对齐，也没有固定的序列长度分档。对齐后的 `B * Hq * Qp` 和 `B * Hkv * Kp` 需能用有符号 32 位索引表示。

### 已预处理的输入

原 BNSD 和已打包 V16 入口保持各自的输入、缩放和输出约定。对于已补齐的 3 个 Q 头、1 个 KV 头、头维 128 的混合精度输入，ACLNN 支持以下两种 BSND 输出方式。

- `BNSD_TO_BSND` 接受普通 BNSD 的 FP16 V，`BNSD_V16_TO_BSND` 接受预打包的 V16。两种方式都要求调用端先对 Q、K、V 各除以 256，并将注意力缩放系数乘以 65536。写回时算子将结果乘以 256。
- Q 和 KV 可独立补齐到 256 行的倍数。`pre_tokens` 指定 KV 尾部无效行数，KV 无补齐时使用默认值。`next_tokens` 指定发送缓冲区末尾的零行数（0 到 15），没有额外零行时显式传 0。每个 batch 的有效 Q 行数由输出描述符中的行数减去零行数得到。

## LSE 可选输出

普通 Attention 默认跳过逐行 log-sum-exp 的计算和写回。需要合并多个 K/V 分块时，每一块都要显式请求 LSE。

```python
_, out = custom_ops.laser_attention_npu(q, k, v, scale, heads)
lse, partial = custom_ops.laser_attention_npu(q, k_part, v_part, scale, heads, return_lse=True)
```

- Python 返回值顺序为 `(lse, out)`。默认 `lse` 为 `None`，开启后为 FP32 的 `[B, Nq, Sq]`，每个值是该行缩放后分数的 log-sum-exp。
- ACLNN 参数顺序保持不变。无需 LSE 时将 `softmaxLogMaxSumOutOptional` 传为 `nullptr`，提供输出张量则启用 LSE。先更新算子包再使用传空指针的调用端。
- 用 `RingAttentionMerge` 合并时，可以把各块的 LSE 作为 `row_max`，把 `row_sum` 设为全 1。合并权重与 `exp(lse)` 成正比。
