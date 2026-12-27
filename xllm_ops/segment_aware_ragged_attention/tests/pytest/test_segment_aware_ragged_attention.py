# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compare the ACLNN output with the CPU float64 reference on Ascend 950."""

import pytest
import torch
import torch_npu

from custom_ops import segment_aware_ragged_attention
from segment_aware_ragged_attention_golden import attention, compare, make_inputs

INPUT_SEED = 7


@pytest.fixture(scope="session", autouse=True)
def configure_npu():
    torch.set_num_threads(8)
    torch_npu.npu.set_device(0)


def run_on_device(inputs):
    tensors = [tensor.npu() for tensor in inputs]
    return segment_aware_ragged_attention(*tensors).cpu()


@pytest.mark.parametrize(
    "head_dim,kv_group,requests",
    [
        pytest.param(128, 1, [[1600, 8, 1, 200, 1200, 0]], id="base_b1"),
        pytest.param(128, 1, [
            [2200, 8, 1, 200, 1024, 0],
            [1700, 8, 1, 100, 1100, 0],
            [2440, 8, 1, 200, 2048, 0],
            [1600, 8, 1, 400, 1900, 0],
            [3300, 8, 1, 200, 1300, 0],
            [1700, 8, 1, 300, 2100, 0],
            [1780, 8, 1, 450, 1200, 0],
            [2048, 8, 1, 500, 1800, 0],
        ], id="base_b8"),
        pytest.param(128, 1, [[1600, 8, 4, 5, 1200, 0]], id="nseg_4"),
        pytest.param(128, 1, [[1600, 8, 66, 5, 1200, 0]], id="nseg_66"),
        pytest.param(128, 1, [[1600, 8, 256, 5, 1200, 0]], id="nseg_256"),
        pytest.param(128, 1, [[1600, 8, 1024, 5, 1200, 0]], id="nseg_1024"),
        pytest.param(128, 1, [[1600, 8, 1, 4, 1200, 0]], id="seglen_4"),
        pytest.param(128, 1, [[1600, 8, 1, 128, 1200, 0]], id="seglen_128"),
        pytest.param(128, 1, [[1600, 8, 1, 512, 1200, 0]], id="seglen_512"),
        pytest.param(128, 1, [[1600, 8, 4, 5, 1200, 512]], id="prefix_512"),
        pytest.param(128, 1, [[1600, 8, 4, 5, 1200, 1024]], id="prefix_1024"),
        pytest.param(128, 1, [
            [1600, 8, 8, 5, 1024, 1024],
            [2000, 8, 8, 5, 1200, 1024],
            [2400, 8, 8, 5, 1800, 1024],
            [3200, 8, 8, 5, 2048, 1024],
        ], id="prefix_b4"),
        pytest.param(128, 2, [[1600, 8, 1, 200, 1200, 0]], id="gqa2"),
        pytest.param(128, 8, [[1600, 8, 1, 200, 1200, 0]], id="gqa8"),
        pytest.param(64, 1, [[1600, 8, 66, 5, 1200, 0]], id="d64_nseg66"),
        pytest.param(32, 1, [[1600, 8, 66, 5, 1200, 0]], id="d32_nseg66"),
        pytest.param(128, 1, [[1600, 8, 70, 8, 1024, 0], [3200, 8, 70, 8, 1024, 0]], id="random_00"),
        pytest.param(128, 1, [
            [2000, 8, 51, 15, 2048, 0],
            [2400, 8, 51, 15, 1024, 0],
            [2000, 8, 51, 15, 2048, 0],
            [2400, 8, 51, 15, 1800, 0],
            [2000, 8, 51, 15, 1200, 0],
            [2400, 8, 51, 15, 1024, 0],
            [1600, 8, 51, 15, 2048, 0],
            [1600, 8, 51, 15, 1800, 0],
        ], id="random_01"),
        pytest.param(128, 1, [[3200, 8, 411, 12, 1024, 0]], id="random_02"),
        pytest.param(128, 1, [[1600, 8, 104, 10, 1024, 0], [2000, 8, 104, 10, 1800, 0]], id="random_03"),
        pytest.param(128, 1, [[2400, 8, 207, 10, 1800, 0], [2000, 8, 207, 10, 1800, 0]], id="random_04"),
        pytest.param(128, 1, [[2000, 8, 231, 15, 1200, 0], [3200, 8, 231, 15, 2048, 0]], id="random_05"),
        pytest.param(128, 1, [[1600, 8, 89, 5, 1800, 0], [3200, 8, 89, 5, 1800, 0]], id="random_06"),
        pytest.param(128, 1, [
            [3200, 8, 89, 12, 1200, 0],
            [2400, 8, 89, 12, 1200, 0],
            [2000, 8, 89, 12, 1800, 0],
            [3200, 8, 89, 12, 2048, 0],
            [2400, 8, 89, 12, 1200, 0],
            [2000, 8, 89, 12, 2048, 0],
            [1600, 8, 89, 12, 1024, 0],
            [1600, 8, 89, 12, 1200, 0],
        ], id="random_07"),
        pytest.param(128, 1, [
            [3200, 8, 218, 6, 2048, 0],
            [2400, 8, 218, 6, 1024, 0],
            [1600, 8, 218, 6, 1800, 0],
            [2400, 8, 218, 6, 1024, 0],
            [2400, 8, 218, 6, 2048, 0],
            [2000, 8, 218, 6, 2048, 0],
            [1600, 8, 218, 6, 1800, 0],
            [2000, 8, 218, 6, 1024, 0],
        ], id="random_08"),
        pytest.param(128, 1, [[2000, 8, 178, 14, 1800, 0], [2000, 8, 178, 14, 1024, 0]], id="random_09"),
        pytest.param(128, 1, [
            [2000, 8, 80, 10, 1024, 0],
            [2000, 8, 80, 10, 1024, 0],
            [1600, 8, 80, 10, 2048, 0],
            [1600, 8, 80, 10, 1200, 0],
        ], id="random_10"),
        pytest.param(128, 1, [
            [2000, 8, 9, 9, 1200, 0],
            [2400, 8, 9, 9, 2048, 0],
            [2400, 8, 9, 9, 2048, 0],
            [3200, 8, 9, 9, 1024, 0],
            [2000, 8, 9, 9, 1200, 0],
            [1600, 8, 9, 9, 1800, 0],
            [1600, 8, 9, 9, 1200, 0],
            [2000, 8, 9, 9, 1024, 0],
        ], id="random_11"),
        pytest.param(128, 1, [
            [1600, 8, 3, 5, 1200, 0],
            [2400, 8, 3, 5, 2048, 0],
            [2000, 8, 3, 5, 1200, 0],
            [3200, 8, 3, 5, 1200, 0],
        ], id="random_12"),
        pytest.param(128, 1, [
            [2400, 8, 1024, 6, 2048, 0],
            [3200, 8, 1024, 6, 2048, 0],
            [1600, 8, 1024, 6, 1024, 0],
            [1600, 8, 1024, 6, 2048, 0],
            [2400, 8, 1024, 6, 1024, 0],
            [2000, 8, 1024, 6, 1200, 0],
            [2000, 8, 1024, 6, 2048, 0],
            [2000, 8, 1024, 6, 2048, 0],
        ], id="random_13"),
        pytest.param(128, 1, [
            [1600, 8, 12, 6, 1024, 0],
            [1600, 8, 12, 6, 1024, 0],
            [2000, 8, 12, 6, 1200, 0],
            [3200, 8, 12, 6, 2048, 0],
            [3200, 8, 12, 6, 1200, 0],
            [3200, 8, 12, 6, 1024, 0],
            [2000, 8, 12, 6, 2048, 0],
            [1600, 8, 12, 6, 2048, 0],
        ], id="random_14"),
        pytest.param(128, 1, [
            [2000, 8, 4, 11, 1200, 0],
            [2400, 8, 4, 11, 1200, 0],
            [1600, 8, 4, 11, 1024, 0],
            [2400, 8, 4, 11, 1024, 0],
            [1600, 8, 4, 11, 2048, 0],
            [2000, 8, 4, 11, 1024, 0],
            [1600, 8, 4, 11, 1200, 0],
            [1600, 8, 4, 11, 1024, 0],
        ], id="random_15"),
        pytest.param(128, 1, [[1600, 8, 87, 14, 1024, 0], [3200, 8, 87, 14, 1800, 0]], id="random_16"),
        pytest.param(128, 1, [
            [3200, 8, 186, 8, 1200, 0],
            [2400, 8, 186, 8, 2048, 0],
            [2400, 8, 186, 8, 1024, 0],
            [1600, 8, 186, 8, 2048, 0],
        ], id="random_17"),
        pytest.param(128, 1, [[2400, 8, 97, 13, 1200, 0], [2400, 8, 97, 13, 1024, 0]], id="random_18"),
        pytest.param(128, 1, [
            [1600, 8, 212, 13, 1800, 0],
            [1600, 8, 212, 13, 1200, 0],
            [2400, 8, 212, 13, 1024, 0],
            [1600, 8, 212, 13, 1200, 0],
        ], id="random_19"),
        pytest.param(128, 1, [
            [3200, 8, 13, 8, 1800, 0],
            [1600, 8, 13, 8, 1024, 0],
            [3200, 8, 13, 8, 1800, 0],
            [1600, 8, 13, 8, 1024, 0],
        ], id="random_20"),
        pytest.param(128, 1, [
            [3200, 8, 32, 26, 1024, 0],
            [1600, 8, 32, 26, 1024, 0],
            [2000, 8, 32, 26, 1024, 0],
            [2400, 8, 32, 26, 1200, 0],
            [3200, 8, 32, 26, 1200, 0],
            [1600, 8, 32, 26, 1800, 0],
            [2400, 8, 32, 26, 1024, 0],
            [2400, 8, 32, 26, 1200, 0],
        ], id="random_21"),
        pytest.param(128, 1, [
            [2000, 8, 186, 13, 1200, 0],
            [2000, 8, 186, 13, 1200, 0],
            [3200, 8, 186, 13, 1024, 0],
            [2000, 8, 186, 13, 1800, 0],
            [3200, 8, 186, 13, 1200, 0],
            [2400, 8, 186, 13, 1200, 0],
            [1600, 8, 186, 13, 2048, 0],
            [1600, 8, 186, 13, 2048, 0],
        ], id="random_22"),
        pytest.param(128, 1, [[2000, 8, 1, 9, 1024, 0], [2000, 8, 1, 9, 2048, 0]], id="random_23"),
        pytest.param(128, 1, [
            [3200, 8, 2, 33, 1800, 0],
            [1600, 8, 2, 33, 1024, 0],
            [2400, 8, 2, 33, 1200, 0],
            [2400, 8, 2, 33, 1024, 0],
        ], id="random_24"),
        pytest.param(128, 1, [
            [1600, 8, 9, 10, 2048, 0],
            [2000, 8, 9, 10, 1800, 0],
            [1600, 8, 9, 10, 2048, 0],
            [1600, 8, 9, 10, 1200, 0],
            [2400, 8, 9, 10, 2048, 0],
            [1600, 8, 9, 10, 1800, 0],
            [2400, 8, 9, 10, 1024, 0],
            [2400, 8, 9, 10, 1800, 0],
        ], id="random_25"),
        pytest.param(128, 1, [[2000, 8, 91, 13, 2048, 0], [3200, 8, 91, 13, 1200, 0]], id="random_26"),
        pytest.param(128, 1, [
            [2400, 8, 74, 5, 1200, 0],
            [3200, 8, 74, 5, 1800, 0],
            [3200, 8, 74, 5, 2048, 0],
            [3200, 8, 74, 5, 1200, 0],
        ], id="random_27"),
        pytest.param(128, 1, [[2400, 8, 57, 26, 1800, 0]], id="random_28"),
        pytest.param(128, 1, [[1600, 8, 20, 7, 1200, 0]], id="random_29"),
        pytest.param(128, 1, [[3200, 8, 163, 14, 2048, 0], [3200, 8, 163, 14, 1200, 0]], id="random_30"),
        pytest.param(128, 1, [
            [2000, 8, 3, 6, 1200, 0],
            [3200, 8, 3, 6, 1024, 0],
            [2000, 8, 3, 6, 1024, 0],
            [3200, 8, 3, 6, 1200, 0],
            [3200, 8, 3, 6, 1800, 0],
            [3200, 8, 3, 6, 2048, 0],
            [3200, 8, 3, 6, 1200, 0],
            [3200, 8, 3, 6, 2048, 0],
        ], id="random_31"),
        pytest.param(128, 1, [
            [2000, 8, 23, 13, 1800, 0],
            [3200, 8, 23, 13, 1024, 0],
            [2400, 8, 23, 13, 1200, 0],
            [2400, 8, 23, 13, 1800, 0],
            [2400, 8, 23, 13, 1024, 0],
            [2000, 8, 23, 13, 1200, 0],
            [2000, 8, 23, 13, 2048, 0],
            [2000, 8, 23, 13, 1200, 0],
        ], id="random_32"),
        pytest.param(128, 1, [[2000, 8, 9, 11, 2048, 0]], id="random_33"),
        pytest.param(128, 1, [
            [3200, 8, 16, 2, 1024, 0],
            [2400, 8, 16, 2, 1800, 0],
            [3200, 8, 16, 2, 2048, 0],
            [2000, 8, 16, 2, 2048, 0],
            [2000, 8, 16, 2, 1800, 0],
            [3200, 8, 16, 2, 2048, 0],
            [1600, 8, 16, 2, 2048, 0],
            [2400, 8, 16, 2, 2048, 0],
        ], id="random_34"),
        pytest.param(128, 1, [[3200, 8, 1024, 4, 1024, 0]], id="random_35"),
        pytest.param(128, 1, [[2400, 8, 9, 7, 2048, 0]], id="random_36"),
        pytest.param(128, 1, [
            [3200, 8, 23, 11, 1800, 0],
            [1600, 8, 23, 11, 2048, 0],
            [1600, 8, 23, 11, 1024, 0],
            [2400, 8, 23, 11, 1200, 0],
        ], id="random_37"),
        pytest.param(32, 1, [[1600, 8, 66, 5, 1200, 1024]], id="d32_g1_b1_cache_s7"),
        pytest.param(32, 2, [[1600, 8, 66, 5, 1200, 1024]], id="d32_g2_b1_cache_s7"),
        pytest.param(32, 4, [[1600, 8, 66, 5, 1200, 1024]], id="d32_g4_b1_cache_s7"),
        pytest.param(32, 8, [
            [1600, 8, 4, 2, 257, 0],
            [2000, 8, 4, 5, 511, 512],
            [2400, 8, 4, 127, 1024, 1024],
            [3200, 8, 4, 512, 1200, 1536],
        ], id="d32_g8_b4_heterogeneous_s7"),
        pytest.param(64, 1, [
            [1600, 8, 4, 2, 257, 0],
            [2000, 8, 4, 5, 511, 512],
            [2400, 8, 4, 127, 1024, 1024],
            [3200, 8, 4, 512, 1200, 1536],
        ], id="d64_g1_b4_heterogeneous_s7"),
        pytest.param(64, 2, [[1600, 8, 66, 5, 1200, 1024]], id="d64_g2_b1_cache_s7"),
        pytest.param(64, 4, [
            [1600, 8, 4, 2, 257, 0],
            [2000, 8, 4, 5, 511, 512],
            [2400, 8, 4, 127, 1024, 1024],
            [3200, 8, 4, 512, 1200, 1536],
        ], id="d64_g4_b4_heterogeneous_s7"),
        pytest.param(64, 8, [[1600, 8, 66, 5, 1200, 1024]], id="d64_g8_b1_cache_s7"),
        pytest.param(128, 1, [
            [1600, 8, 4, 2, 257, 0],
            [2000, 8, 4, 5, 511, 512],
            [2400, 8, 4, 127, 1024, 1024],
            [3200, 8, 4, 512, 1200, 1536],
        ], id="d128_g1_b4_heterogeneous_s7"),
        pytest.param(128, 2, [
            [1600, 8, 4, 2, 257, 0],
            [2000, 8, 4, 5, 511, 512],
            [2400, 8, 4, 127, 1024, 1024],
            [3200, 8, 4, 512, 1200, 1536],
        ], id="d128_g2_b4_heterogeneous_s7"),
        pytest.param(128, 4, [[1600, 8, 66, 5, 1200, 1024]], id="d128_g4_b1_cache_s7"),
        pytest.param(128, 8, [[1600, 8, 66, 5, 1200, 1024]], id="d128_g8_b1_cache_s7"),
    ],
)
def test_segment_aware_ragged_attention(head_dim, kv_group, requests, record_property):
    case = {"head_dim": head_dim, "kv_group": kv_group, "requests": requests}
    with torch.inference_mode():
        inputs = make_inputs(case, INPUT_SEED)
        actual = run_on_device(inputs)
        reference, rule2 = attention(inputs)
        result = compare(actual, reference, rule2)

    for name, value in result.items():
        record_property(name, value)
    assert result["passed"], result


@pytest.mark.parametrize(
    "head_dim,kv_group,requests,scale",
    [
        pytest.param(32, 1, [[8, 3, 2, 5, 6, 0]], 0.0, id="stream"),
        pytest.param(128, 4, [[520, 3, 4, 5, 6, 512]], -0.0, id="paged-prefix"),
        pytest.param(
            128, 2, [[9, 5, 2, 7, 11, 0], [8, 4, 2, 3, 6, 0]],
            0.0, id="heterogeneous-batch",
        ),
        pytest.param(128, 8, [[8, 3, 4, 5, 6, 0]], -0.0, id="paired"),
    ],
)
def test_zero_scale_ignores_overflowing_scores(
    head_dim, kv_group, requests, scale
):
    case = {"head_dim": head_dim, "kv_group": kv_group, "requests": requests}
    with torch.inference_mode():
        inputs = make_inputs(case, INPUT_SEED)
        large = 2.0**66
        inputs[0].fill_(large)
        inputs[1].fill_(large)
        inputs[7].fill_(large)
        inputs[-1].fill_(scale)
        assert torch.isinf(torch.dot(inputs[0][0, 0].float(), inputs[1][0, 0].float()))

        reference, rule2 = attention(inputs)
        actual = run_on_device(inputs)
        result = compare(actual, reference, rule2)

    assert result["passed"], result


@pytest.mark.parametrize(
    "head_dim,kv_group,requests,scale",
    [
        pytest.param(32, 1, [[8, 3, 2, 5, 6, 0]], 2.0**64, id="stream"),
        pytest.param(128, 4, [[520, 3, 4, 5, 6, 512]], -(2.0**127), id="paged-prefix"),
        pytest.param(
            128, 2, [[9, 5, 2, 7, 11, 0], [8, 4, 2, 3, 6, 0]],
            2.0**127, id="heterogeneous-batch",
        ),
        pytest.param(128, 8, [[8, 3, 4, 5, 6, 0]], -(2.0**64), id="paired"),
    ],
)
def test_extreme_scale_preserves_tied_scores(
    head_dim, kv_group, requests, scale
):
    case = {"head_dim": head_dim, "kv_group": kv_group, "requests": requests}
    with torch.inference_mode():
        inputs = make_inputs(case, INPUT_SEED)
        large = torch.finfo(torch.bfloat16).max if kv_group == 8 else 2.0**66
        inputs[0].fill_(large)
        inputs[1].fill_(large)
        inputs[7].fill_(large)
        inputs[-1].fill_(scale)
        assert torch.isinf(torch.dot(inputs[0][0, 0].float(), inputs[1][0, 0].float()))

        reference, rule2 = attention(inputs)
        actual = run_on_device(inputs)
        result = compare(actual, reference, rule2)

    assert result["passed"], result


@pytest.mark.parametrize(
    "head_dim,scale",
    [
        pytest.param(32, 2.0**64, id="extreme-scale"),
        pytest.param(128, 128**-0.5, id="default-scale"),
    ],
)
def test_wide_dot_preserves_score_after_cancellation(head_dim, scale):
    case = {"head_dim": head_dim, "kv_group": 4, "requests": [[8, 3, 2, 5, 6, 0]]}
    with torch.inference_mode():
        inputs = make_inputs(case, INPUT_SEED)
        query, key = inputs[:2]
        tiny = scale**-0.5
        query.zero_()
        key.zero_()
        query[..., 1] = tiny
        key[::2, :, 1] = tiny
        key[1::2, :, 1] = -tiny
        inputs[-1].fill_(scale)
        reference, rule2 = attention(inputs)

        # The large products cancel in exact arithmetic, preserving the residual logits.
        large = 2.0**66
        query[..., 0] = large
        query[..., 2] = large
        key[..., 0] = large
        key[..., 2] = -large
        actual = run_on_device(inputs)
        result = compare(actual, reference, rule2)

    assert result["passed"], result


@pytest.mark.parametrize(
    "scale,large_input",
    [
        pytest.param(1.0, "equal", id="equal-large-qk"),
        pytest.param(1.0, "query", id="unit-scale"),
        pytest.param(-0.125, "key", id="negative-scale"),
        pytest.param(1.0, "cache", id="paged-key"),
        pytest.param(2.0**-132, "both", id="subnormal-scale"),
    ],
)
def test_sub_threshold_scale_with_overflowing_dot(scale, large_input):
    cached = large_input == "cache"
    requests = [[516 if cached else 8, 3, 4, 5, 6, 512 if cached else 0]]
    if large_input == "key":
        requests.append([7, 4, 4, 5, 9, 0])
    case = {
        "head_dim": 32 if large_input == "equal" else 128,
        "kv_group": 4,
        "requests": requests,
    }
    with torch.inference_mode():
        inputs = make_inputs(case, INPUT_SEED)
        query, key = inputs[:2]
        if large_input == "equal":
            query.fill_(2.0**66)
            key.fill_(2.0**66)
            fp32_dot = torch.dot(query[0, 0].float(), key[0, 0].float())
        elif large_input == "both":
            query.zero_()
            key.zero_()
            query[..., -1] = 2.0**66
            key[::2, :, -1] = 2.0**66
            key[1::2, :, -1] = -(2.0**66)
            fp32_dot = torch.dot(query[0, 0].float(), key[0, 0].float())
        else:
            query.fill_(2.0**125 if large_input == "query" else 4.0)
            key.fill_(2.0**125 if large_input == "key" else 4.0)
            if large_input == "key":
                key[1::2].neg_()
            if cached:
                page = int(inputs[9][0, -1])
                inputs[7][page, -1, :, :].fill_(2.0**125)
                fp32_dot = torch.dot(query[0, 0].float(), inputs[7][page, -1, 0].float())
            else:
                fp32_dot = torch.dot(query[0, 0].float(), key[0, 0].float())
        assert torch.isinf(fp32_dot)
        inputs[-1].fill_(scale)
        reference, rule2 = attention(inputs)
        actual = run_on_device(inputs)
        result = compare(actual, reference, rule2)

    assert result["passed"], result


@pytest.mark.parametrize("head_dim", [32, 64, 128])
def test_default_scale_overflow_with_empty_prefix_segments(head_dim):
    case = {"head_dim": head_dim, "kv_group": 4, "requests": [[0, 0, 2, 0, 260, 0]]}
    with torch.inference_mode():
        inputs = make_inputs(case, INPUT_SEED)
        inputs[0].fill_(2.0**66)
        inputs[1].fill_(2.0**66)
        reference, rule2 = attention(inputs)
        actual = run_on_device(inputs)
        result = compare(actual, reference, rule2)
    assert result["passed"], result
