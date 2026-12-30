# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License").
# You may obtain a copy at https://www.apache.org/licenses/LICENSE-2.0
"""Ensure RejectionSample is registered and selected for A2 and A3 builds."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD_SOURCE = ROOT / "xllm_ops/build_aclnn.sh"
OP_DEF_SOURCE = (
    ROOT / "xllm_ops/rejection_sample/op_host/rejection_sample_def.cpp"
)
BRANCH_MARKERS = {
    "ascend910b": 'elif [[ "$SOC_VERSION" =~ ^(ascend)?910b ]]',
    "ascend910_93": 'elif [[ "$SOC_VERSION" =~ ^ascend910_93 ]]',
}


def default_ops(soc: str) -> set[str]:
    source = BUILD_SOURCE.read_text()
    branch = source.split(BRANCH_MARKERS[soc], 1)[1].split("elif [[", 1)[0]
    array = branch.split("CUSTOM_OPS_ARRAY=(", 1)[1].split(")", 1)[0]
    return set(re.findall(r'^\s*"([a-z0-9_]+)"', array, re.MULTILINE))


def test_rejection_sample_is_available_for_a2_and_a3() -> None:
    assert "RejectionSample" in OP_DEF_SOURCE.read_text()
    op_def = OP_DEF_SOURCE.read_text()
    assert 'AddConfig("ascend910b", config)' in op_def
    assert 'AddConfig("ascend910_93", config)' in op_def
    assert "rejection_sample" in default_ops("ascend910b")
    assert "rejection_sample" in default_ops("ascend910_93")
