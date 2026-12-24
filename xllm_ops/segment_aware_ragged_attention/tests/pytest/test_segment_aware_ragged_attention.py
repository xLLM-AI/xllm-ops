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


def test_extreme_scale_preserves_score_after_cancellation(aclnn_runner):
    case = {"head_dim": 32, "kv_group": 4, "requests": [[8, 3, 2, 5, 6, 0]]}
    with torch.inference_mode():
        inputs = make_inputs(case, CATALOG["input_seed"])
        query, key = inputs[:2]
        tiny = 2.0**-32
        query.zero_()
        key.zero_()
        query[..., 1] = tiny
        key[::2, :, 1] = tiny
        key[1::2, :, 1] = -tiny
        inputs[-1].fill_(2.0**64)
        reference, rule2 = attention(inputs)

        # The large products cancel in exact arithmetic, leaving logits ±1.
        large = 2.0**66
        query[..., 0] = large
        query[..., 2] = large
        key[..., 0] = large
        key[..., 2] = -large
        actual = run_on_device(aclnn_runner, inputs)
        result = compare(actual, reference, rule2)

    assert result["passed"], result
