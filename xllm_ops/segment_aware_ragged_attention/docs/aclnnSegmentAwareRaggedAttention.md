# aclnnSegmentAwareRaggedAttention

## 功能说明

对 ragged/TND 打包的 live query 执行段感知注意力。历史 KV 从分页 cache 读取，live KV 从连续张量读取；
kernel 直接消费段规则，不在设备上构建 token 级 mask。

对于所属段为 `s` 的逻辑 query 位置 `i`，规则定义如下：

| rule | 可见 key |
|---:|---|
| 0 | `[0, i]` |
| 1 | `[0, segment_offsets[b, s+1])` |
| 2 | `[0, segment_offsets[b, s])` 以及 `i` |

## 接口原型

构建时由 `op_host` 定义生成 `aclnn_segment_aware_ragged_attention.h`。

```cpp
aclnnStatus aclnnSegmentAwareRaggedAttentionGetWorkspaceSize(
    const aclTensor* query,
    const aclTensor* key,
    const aclTensor* value,
    const aclTensor* qSeqStarts,
    const aclTensor* segmentOffsets,
    const aclTensor* segmentRules,
    const aclTensor* prefixLens,
    const aclTensor* keyCache,
    const aclTensor* valueCache,
    const aclTensor* blockTable,
    const aclTensor* smScale,
    const aclTensor* output,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnSegmentAwareRaggedAttention(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## 参数与约束

全部张量采用 ND 格式和连续布局。

| 参数 | 类型 | shape |
|---|---|---|
| query、output | BF16 | `[total_q, 8, head_dim]` |
| key、value | BF16 | `[total_q, num_kv_heads, head_dim]` |
| qSeqStarts | INT32 | `[batch+1]`，首项为 0，末项为 total_q |
| segmentOffsets | INT32 | `[batch, max_segs+1]`，逻辑段边界 |
| segmentRules | INT32 | `[max_segs]`，各请求共用规则序列 |
| prefixLens | INT32 | `[batch]`，命中的历史长度，必须为 128 的整数倍 |
| keyCache、valueCache | BF16 | `[num_blocks, 128, num_kv_heads, head_dim]` |
| blockTable | INT32 | `[batch, max_blocks]`，逻辑页到物理页的映射 |
| smScale | FLOAT32 | 标量，支持 rank-0 或 `[1]` |

`head_dim` 支持 32、64、128；`8 / num_kv_heads` 支持 1、2、4、8。
query 只覆盖 live token；逻辑 KV 由命中 prefix 和 live token 组成。调用方须提供有效、单调的段边界及有效页号。
此实现用于 prefill，不支持 decode 或 MLA。验证步骤和适用硬件见 [算子说明](../README.md)。

## 调用流程

1. 创建 ACL 张量并上传输入。
2. 调用 GetWorkspaceSize，按返回大小分配 workspace。
3. 调用执行接口并同步 stream，再读取 output。
4. 释放张量、workspace 和 ACL 资源。

可编译示例见 [examples/test_aclnn_segment_aware_ragged_attention.cpp](../examples/test_aclnn_segment_aware_ragged_attention.cpp)。
kernel 时间比较使用同一设备的 FlashAttentionScore；KV 拼接和基线 mask 构造在计时范围之外。
