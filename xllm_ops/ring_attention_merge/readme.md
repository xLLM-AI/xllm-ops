## 说明

`RingAttentionMerge` 把 Ring Attention 的多个 K/V 块各自算出的部分注意力输出一次性合并成最终输出（one-shot softmax merge）。

每个块的部分结果包含：按该块自己的 exp-sum 归一化的输出 `partial_out`（bf16），以及该块的 softmax 统计量 `row_max`、`row_sum`（fp32）。算子对每一行计算

```
m      = max_k row_max_k                      (下限 -3e38)
w_k    = row_sum_k * exp(row_max_k - m)
out    = sum_k partial_out_k * w_k / max(sum_k w_k, 1e-30)     (bf16)
```

某一行所有块都为空（`row_max = -inf`、`row_sum = 0`）时输出为 0，与逐块累加的 eager 实现一致。

## 接口

| 输入 / 输出 | 形状 | 类型 |
|---|---|---|
| `partial_out` | `[blocks, heads, padded_rows, cols]` | bf16 |
| `row_max` | `[blocks, heads, padded_rows]` | fp32 |
| `row_sum` | `[blocks, heads, padded_rows]` | fp32 |
| `out` | `[heads, padded_rows, cols]` | bf16 |

约束：`1 <= blocks <= 16`；`cols` 为 64 的倍数且不超过 512；`heads * padded_rows` 不超过 2^31 - 1。输入需要连续；`padded_rows` 中补齐的行由调用方把统计量置为 `-inf / 0`，算子照常处理，结果为零。

调用方（xllm 的 `kernels_npu/ring_attention.py`）把一层的各块部分结果直接写进一个 `[blocks, heads, padded_rows, cols]` 的连续缓冲，所以不需要拷贝或按头拆分调用。

## 实现

单个 AIV 核函数（`op_kernel/ring_attention_merge_oneshot.h`）：每个核按行分组（每组最多 64 行）网格步进，一组的各块权重向量先在 UB 里算好，然后各块的 bf16 分块经 MTE2 预取进 3 个缓冲组成的环形队列，向量流水把当前分块转成 fp32 并累加到 fp32 累加器上，最后一个块完成后转回 bf16 写出。核内不做跨行的向量访存，按行的缩放用一次 `Brcb` 加 `MulAddDst` 实现。

`cols = 128` 时一个分块为 64 行 × 128 列，UB 占用 171264 字节。

## 适用芯片

ascend910b、ascend910_93（dav-2201，AIV）。

## 测试

`test/python_test/test_ring_attention_merge.py`：与 fp32 参考实现逐元素比较，覆盖不同块数、列数、补齐行以及整行为空的情形。
