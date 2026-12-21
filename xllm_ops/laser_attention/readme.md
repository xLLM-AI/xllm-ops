## 说明

该算子主要用于wan2.2模型。


## 算子来源

https://gitcode.com/Ascend/MindIE-SD/tree/master/csrc/ops/laser_attention/op_host

## LSE 可选输出

普通 Attention 默认跳过逐行 log-sum-exp 的计算和写回。需要合并多个 K/V 分块时，每一块都要显式请求 LSE。

```python
_, out = custom_ops.laser_attention_npu(q, k, v, scale, heads)
lse, partial = custom_ops.laser_attention_npu(q, k_part, v_part, scale, heads, return_lse=True)
```

- Python 返回值顺序为 `(lse, out)`。默认 `lse` 为 `None`，开启后为 FP32 的 `[B, Nq, Sq]`，每个值是该行缩放后分数的 log-sum-exp。
- ACLNN 参数顺序保持不变。无需 LSE 时将 `softmaxLogMaxSumOutOptional` 传为 `nullptr`，提供输出张量则启用 LSE。先更新算子包再使用传空指针的调用端。
- 用 `RingAttentionMerge` 合并时，可以把各块的 LSE 作为 `row_max`，把 `row_sum` 设为全 1。合并权重与 `exp(lse)` 成正比。
