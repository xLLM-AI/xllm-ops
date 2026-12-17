# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Exercise the generated router ACLNN interface without a SHMEM session."""

import pytest
import torch


@pytest.mark.parametrize(
    "rows", [15620, 7827, 8193], ids=["production", "distilled", "three_samples"]
)
@pytest.mark.parametrize("weight_format", ["ND", "NZ"])
def test_mega_moe_ec_router(rows, weight_format):
    pytest.importorskip("torch_npu")
    import custom_ops

    # Each token selects one channel. Sweep across the K chunks and the
    # partial final row tile so that both the projection and copy are exact.
    experts, hidden = 48, 6144
    channels = (torch.arange(rows) * 257) % hidden
    x = torch.zeros(rows, hidden, dtype=torch.bfloat16)
    x[torch.arange(rows), channels] = 1
    weight = (torch.arange(experts * hidden) % 251 - 125).to(torch.bfloat16)
    weight = weight.view(experts, hidden)
    expected = weight.T.index_select(0, channels)

    # The descriptor stays [N, K] for either storage order.
    nz = weight_format == "NZ"
    if nz:
        weight = (
            weight.unflatten(0, (-1, 16)).transpose(1, 2).contiguous().view_as(weight)
        )
    scores, published = custom_ops.mega_moe_ec_router_npu(
        x.npu(), weight.npu(), int(nz)
    )
    torch.testing.assert_close(scores.cpu(), expected, atol=0, rtol=0)
    assert torch.equal(published.cpu(), x)
