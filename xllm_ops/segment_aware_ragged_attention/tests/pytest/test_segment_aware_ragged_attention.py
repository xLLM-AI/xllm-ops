# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compare the ACLNN output with the CPU float64 reference on Ascend 950."""

import json
from pathlib import Path

import pytest
import torch
import torch_npu

from segment_aware_ragged_attention_golden import attention, compare, make_inputs
from segment_aware_ragged_attention_process import build_runner, run_on_device

HERE = Path(__file__).resolve().parent
CATALOG = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def aclnn_runner(tmp_path_factory):
    torch.set_num_threads(8)
    torch_npu.npu.set_device(0)
    build_dir = tmp_path_factory.mktemp("segment_aware_ragged_attention")
    return build_runner(build_dir / "libaccuracy_runner.so")


@pytest.mark.parametrize("case", CATALOG["cases"], ids=lambda case: case["name"])
def test_segment_aware_ragged_attention(case, aclnn_runner, record_property):
    with torch.inference_mode():
        inputs = make_inputs(case, CATALOG["input_seed"])
        actual = run_on_device(aclnn_runner, inputs)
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
    head_dim, kv_group, requests, scale, aclnn_runner
):
    case = {"head_dim": head_dim, "kv_group": kv_group, "requests": requests}
    with torch.inference_mode():
        inputs = make_inputs(case, CATALOG["input_seed"])
        large = 2.0**66
        inputs[0].fill_(large)
        inputs[1].fill_(large)
        inputs[7].fill_(large)
        inputs[-1].fill_(scale)
        assert torch.isinf(torch.dot(inputs[0][0, 0].float(), inputs[1][0, 0].float()))

        reference, rule2 = attention(inputs)
        actual = run_on_device(aclnn_runner, inputs)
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
    head_dim, kv_group, requests, scale, aclnn_runner
):
    case = {"head_dim": head_dim, "kv_group": kv_group, "requests": requests}
    with torch.inference_mode():
        inputs = make_inputs(case, CATALOG["input_seed"])
        large = torch.finfo(torch.bfloat16).max if kv_group == 8 else 2.0**66
        inputs[0].fill_(large)
        inputs[1].fill_(large)
        inputs[7].fill_(large)
        inputs[-1].fill_(scale)
        assert torch.isinf(torch.dot(inputs[0][0, 0].float(), inputs[1][0, 0].float()))

        reference, rule2 = attention(inputs)
        actual = run_on_device(aclnn_runner, inputs)
        result = compare(actual, reference, rule2)

    assert result["passed"], result


@pytest.mark.parametrize(
    "head_dim,scale",
    [
        pytest.param(32, 2.0**64, id="extreme-scale"),
        pytest.param(128, 128**-0.5, id="default-scale"),
    ],
)
def test_wide_dot_preserves_score_after_cancellation(head_dim, scale, aclnn_runner):
    case = {"head_dim": head_dim, "kv_group": 4, "requests": [[8, 3, 2, 5, 6, 0]]}
    with torch.inference_mode():
        inputs = make_inputs(case, CATALOG["input_seed"])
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
        actual = run_on_device(aclnn_runner, inputs)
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
def test_sub_threshold_scale_with_overflowing_dot(scale, large_input, aclnn_runner):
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
        inputs = make_inputs(case, CATALOG["input_seed"])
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
        actual = run_on_device(aclnn_runner, inputs)
        result = compare(actual, reference, rule2)

    assert result["passed"], result


@pytest.mark.parametrize("head_dim", [32, 64, 128])
def test_default_scale_overflow_with_empty_prefix_segments(head_dim, aclnn_runner):
    case = {"head_dim": head_dim, "kv_group": 4, "requests": [[0, 0, 2, 0, 260, 0]]}
    with torch.inference_mode():
        inputs = make_inputs(case, CATALOG["input_seed"])
        inputs[0].fill_(2.0**66)
        inputs[1].fill_(2.0**66)
        reference, rule2 = attention(inputs)
        actual = run_on_device(aclnn_runner, inputs)
        result = compare(actual, reference, rule2)
    assert result["passed"], result
