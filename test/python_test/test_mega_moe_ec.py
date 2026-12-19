# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""One independent ACLNN invocation per test. Use torchrun for SHMEM cases."""

import math
import os

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from mega_moe_ec_expert_case import EXPERTS, HIDDEN, check_experts


CASES = [
    pytest.param(((125230, 124678), 0.125, 8192, 10.0), id="production"),
    pytest.param(((125230,), 0.125, 8192, 10.0), id="distilled"),
    pytest.param(((1, 65539, 65543), 0.25, 16384, 7.5), id="three_samples"),
]


@pytest.fixture(scope="module", autouse=True)
def device():
    if "LOCAL_RANK" in os.environ:
        # A requested torchrun job should never pass by skipping every rank.
        import torch_npu

        torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        pytest.importorskip("torch_npu")


@pytest.fixture(scope="module")
def group():
    if "LOCAL_RANK" not in os.environ or int(os.environ["WORLD_SIZE"]) < 2:
        pytest.skip("requires torchrun on two or more A3 devices")
    ep = int(os.environ["WORLD_SIZE"])
    assert ep == int(os.environ["LOCAL_WORLD_SIZE"]) and EXPERTS % ep == 0
    assert os.environ.get("TASK_QUEUE_ENABLE") == "0", "set TASK_QUEUE_ENABLE=0"
    # An explicitly requested distributed test must fail if the extension
    # was built without SHMEM. Only a regular single-card run skips these.
    import mega_moe_ec_test_lib as ops

    dist.init_process_group("gloo")
    try:
        yield ops, dist.get_rank(), ep
    finally:
        dist.destroy_process_group()


@pytest.fixture
def session(group):
    ops, rank, ep = group
    uid = ops.unique_id(rank == 0)
    dist.broadcast(uid, src=0)
    return ops, uid, rank, ep


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("weight_format", ["ND", "NZ"])
def test_mega_moe_ec_router(case, weight_format):
    import custom_ops

    # Each token selects one channel. Sweep across the K chunks and the
    # partial final row tile so that both the projection and copy are exact.
    # Plain pytest reproduces the EP16 token shard on a single NPU.
    ep = int(os.environ.get("WORLD_SIZE", "16"))
    rows = math.ceil(sum(case[0]) / ep)
    experts, hidden = EXPERTS, HIDDEN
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


@pytest.mark.parametrize("case", CASES)
def test_mega_moe_ec_scores(session, case):
    ops, uid, rank, ep = session
    rows = math.ceil(sum(case[0]) / ep)

    def shard(peer):
        # Reproducible non-periodic values expose misplaced rows and tile tails.
        gen = torch.Generator().manual_seed(100 + peer)
        return torch.randint(-128, 128, (rows, EXPERTS), generator=gen).bfloat16()

    out = ops.mega_moe_ec_scores_npu(uid, rank, ep, shard(rank).npu())
    assert out.shape == (ep * rows, EXPERTS)
    for peer, block in enumerate(out.split(rows)):
        torch.testing.assert_close(block.cpu(), shard(peer), atol=0, rtol=0)


@pytest.mark.parametrize("case", CASES)
def test_mega_moe_ec_slots(session, case):
    ops, uid, rank, ep = session
    tokens = sum(case[0])
    rows = math.ceil(tokens / ep)
    local = EXPERTS // ep
    pad = -rows % 8

    # Each expert publishes a rotated one-based address for alternating tokens.
    # Insert zeroes for sequence padding and pad each owner independently.
    expert = rank * local + torch.arange(local)[:, None]
    token = torch.arange(ep * rows)
    address = 1 + (expert % local) * tokens + (token + expert) % tokens
    address[(token >= tokens) | ((token + expert) % 2 == 0)] = 0
    table = F.pad(address.view(local, ep, rows), (0, pad)).flatten(1).float()
    out = ops.mega_moe_ec_slots_npu(uid, rank, ep, table.npu())

    # Compute only this owner's slice in global expert order on the CPU.
    expected = torch.zeros(EXPERTS, rows + pad, dtype=torch.float32)
    owned = rank * rows + torch.arange(rows)
    for e in range(EXPERTS):
        selected = (owned < tokens) & ((owned + e) % 2 == 1)
        pos = (owned[selected] + e) % tokens
        expected[e, :rows][selected] = (1 + (e % local) * tokens + pos).float()
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("weight_format", ["ND", "NZ"])
def test_mega_moe_ec_experts(session, case, weight_format):
    check_experts(*session, *case, nz=weight_format == "NZ")


# Match the ACLNN workspace query failure, not an import or SHMEM setup error.
def test_mega_moe_ec_router_rejects_unknown_layout():
    import custom_ops

    x = torch.zeros(1, HIDDEN, dtype=torch.bfloat16, device="npu")
    weight = torch.zeros(EXPERTS, HIDDEN, dtype=x.dtype, device="npu")
    with pytest.raises(
        RuntimeError, match="call aclnnMegaMoeEcRouterGetWorkspaceSize failed"
    ):
        custom_ops.mega_moe_ec_router_npu(x, weight, 2)


def test_mega_moe_ec_scores_rejects_extra_column(session):
    ops, uid, rank, ep = session
    shard = torch.zeros(8, EXPERTS + 1, dtype=torch.bfloat16, device="npu")
    with pytest.raises(
        RuntimeError, match="call aclnnMegaMoeEcScoresGetWorkspaceSize failed"
    ):
        ops.mega_moe_ec_scores_npu(uid, rank, ep, shard)


def test_mega_moe_ec_slots_rejects_unaligned_owner_slice(session):
    ops, uid, rank, ep = session
    table = torch.zeros(EXPERTS // ep, ep * 9, dtype=torch.float32, device="npu")
    with pytest.raises(
        RuntimeError, match="call aclnnMegaMoeEcSlotsGetWorkspaceSize failed"
    ):
        ops.mega_moe_ec_slots_npu(uid, rank, ep, table)


def test_mega_moe_ec_experts_rejects_unpadded_gate(session):
    with pytest.raises(
        RuntimeError, match="call aclnnMegaMoeEcExpertsGetWorkspaceSize failed"
    ):
        check_experts(*session, (257,), 0.125, 8192, 10.0, nz=False, gate_width=1)
