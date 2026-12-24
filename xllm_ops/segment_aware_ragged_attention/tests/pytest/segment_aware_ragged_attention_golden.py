# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate the fixed accuracy inputs and evaluate attention in CPU float64."""

import math

import torch

HEADS = 8
PAGE_SIZE = 128


def make_inputs(case, seed):
    generator = torch.Generator().manual_seed(seed)
    head_dim = case["head_dim"]
    kv_heads = HEADS // case["kv_group"]
    requests = case["requests"]
    cached = [request[-1] for request in requests]
    page_counts = [length // PAGE_SIZE for length in cached]
    pages = max(1, sum(page_counts))
    page_order = torch.randperm(pages, generator=generator)
    key_cache = torch.zeros(pages, PAGE_SIZE, kv_heads, head_dim, dtype=torch.bfloat16)
    value_cache = torch.zeros_like(key_cache)
    table = torch.full((len(requests), max(1, max(page_counts))), -1, dtype=torch.int32)

    queries, keys, values, offsets = [], [], [], []
    starts = [0]
    next_page = 0
    for batch, (prefix, interaction, count, length, suffix, hit) in enumerate(requests):
        lengths = torch.tensor([prefix, interaction] + [length] * count + [suffix])
        ends = lengths.cumsum(0)
        offsets.append([0, *ends.tolist()])
        total = int(ends[-1])
        live = total - hit
        queries.append(
            torch.randn(live, HEADS, head_dim, generator=generator).bfloat16()
        )
        key = torch.randn(total, kv_heads, head_dim, generator=generator).bfloat16()
        value = (
            torch.randn(total, kv_heads, head_dim, generator=generator)
            .clamp_(-2.0, 2.0)
            .bfloat16()
        )
        keys.append(key[hit:])
        values.append(value[hit:])
        starts.append(starts[-1] + live)
        for logical_page in range(page_counts[batch]):
            physical_page = int(page_order[next_page])
            next_page += 1
            table[batch, logical_page] = physical_page
            lo = logical_page * PAGE_SIZE
            key_cache[physical_page] = key[lo : lo + PAGE_SIZE]
            value_cache[physical_page] = value[lo : lo + PAGE_SIZE]

    return (
        torch.cat(queries),
        torch.cat(keys),
        torch.cat(values),
        torch.tensor(starts, dtype=torch.int32),
        torch.tensor(offsets, dtype=torch.int32),
        torch.tensor([0, 1] + [2] * (len(offsets[0]) - 3), dtype=torch.int32),
        torch.tensor(cached, dtype=torch.int32),
        key_cache,
        value_cache,
        table,
        torch.tensor([1.0 / math.sqrt(head_dim)], dtype=torch.float32),
    )


def attention(inputs):
    (
        query,
        key,
        value,
        starts,
        offsets,
        rules,
        cached,
        key_cache,
        value_cache,
        table,
        scale,
    ) = inputs
    heads, head_dim = query.shape[1:]
    kv_heads = key.shape[1]
    group = heads // kv_heads
    output = torch.empty_like(query, dtype=torch.float64)
    rule2 = torch.empty(query.shape[0], dtype=torch.bool)
    scale = float(scale[0])
    for batch, hit in enumerate(cached.tolist()):
        first, last = int(starts[batch]), int(starts[batch + 1])
        boundaries = offsets[batch].long()
        pages = table[batch, : hit // PAGE_SIZE].long()
        prefix_key = key_cache[pages].reshape(hit, kv_heads, head_dim)
        prefix_value = value_cache[pages].reshape(hit, kv_heads, head_dim)
        logical_key = torch.cat((prefix_key, key[first:last])).double()
        logical_value = torch.cat((prefix_value, value[first:last])).double()
        k = logical_key.repeat_interleave(group, 1).transpose(0, 1)
        v = logical_value.repeat_interleave(group, 1).transpose(0, 1)
        columns = torch.arange(int(boundaries[-1]))
        for start in range(first, last, PAGE_SIZE):
            stop = min(start + PAGE_SIZE, last)
            rows = torch.arange(hit + start - first, hit + stop - first)
            segments = torch.searchsorted(boundaries[1:], rows, right=True)
            row_rules = rules[segments]
            rule2[start:stop] = row_rules == 2
            upper = torch.where(
                row_rules == 0,
                rows + 1,
                torch.where(
                    row_rules == 1, boundaries[segments + 1], boundaries[segments]
                ),
            )
            visible = (columns[None, :] < upper[:, None]) | (
                (row_rules[:, None] == 2) & (columns[None, :] == rows[:, None])
            )
            q = query[start:stop].double().transpose(0, 1)
            score = torch.matmul(q, k.transpose(1, 2)) * scale
            score.masked_fill_(~visible[None, :, :], float("-inf"))
            output[start:stop] = torch.matmul(torch.softmax(score, -1), v).transpose(
                0, 1
            )
    return output, rule2


def compare(actual, reference, rule2):
    finite = bool(torch.isfinite(actual).all())
    if not finite:
        return {"finite": False, "passed": False}

    error = (actual.double() - reference).abs()
    max_diff = float(error.max())
    rule2_max_diff = float(error[rule2].max())
    matched_ratio = float((error <= (2**-7) * (1 + reference.abs())).double().mean())
    index = int(error.argmax())
    magnitude = abs(float(reference.reshape(-1)[index].bfloat16()))
    ulp = (
        max(2**-133, 2 ** (math.floor(math.log2(magnitude)) - 7))
        if magnitude
        else 2**-133
    )
    mixed_pass = matched_ratio >= 0.99 and max_diff <= max(0.1, 32 * ulp)

    actual_top = actual.float().flatten(1).topk(10, dim=-1).indices
    reference_top = reference.flatten(1).topk(10, dim=-1).indices
    top10 = float(
        (actual_top[:, :, None] == reference_top[:, None, :]).any(-1).float().mean()
    )
    return {
        "finite": finite,
        "max_diff": max_diff,
        "rule2_max_diff": rule2_max_diff,
        "mixed_tolerance_matched_ratio": matched_ratio,
        "mixed_tolerance_pass": mixed_pass,
        "top10_consistency": top10,
        "passed": max_diff < 1e-2 and rule2_max_diff < 5e-3 and mixed_pass,
    }
