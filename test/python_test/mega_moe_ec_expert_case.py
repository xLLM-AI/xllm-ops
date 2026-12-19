# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Independent Experts fixture with synthetic dispatch and a CPU combine reference."""

import math

import torch
import torch.nn.functional as F


EXPERTS, HIDDEN, INTERMEDIATE = 48, 6144, 4096
BF16 = torch.bfloat16


def _weight(column, k, nz):
    """Set just the last K column, keeping the ACLNN descriptor in logical ND."""
    n = column.shape[-1]
    weight = torch.empty(*column.shape, k, device="npu", dtype=BF16)
    # Reuse one host matrix even when a rank owns many experts.
    matrix = torch.zeros(n, k, dtype=BF16)
    matrices = weight.view(-1, n, k)
    for index, src in enumerate(column.reshape(-1, n)):
        if nz:
            # Physical layout is [N/16, K/16, 16_k, 16_n].
            matrix.view(n // 16, k // 16, 16, 16)[:, -1, -1, :] = src.view(-1, 16)
        else:
            matrix[:, -1] = src
        matrices[index].copy_(matrix)
    return weight


def _routes(lengths, capacities, local, tokens):
    """Rotate expert selections within each sample, excluding sequence padding."""
    ids = []
    base = 0
    for length, count in zip(lengths, capacities):
        start = torch.arange(EXPERTS) * length // EXPERTS
        ids.append(base + (start[:, None] + torch.arange(count)) % length)
        base += length
    selected = torch.cat(ids, dim=1)

    # Each address is one-based within its expert rank's output bank.
    slots = torch.zeros(len(tokens), EXPERTS, dtype=torch.int32)
    expert, pos = torch.where((selected >= tokens[0]) & (selected <= tokens[-1]))
    row = selected[expert, pos] - tokens[0]
    slots[row, expert] = (1 + expert % len(local) * selected.size(1) + pos).int()
    return selected[local].int(), slots


@torch.inference_mode()
def check_experts(
    custom_ops, uid, rank, ep, lengths, top_p, width, scale, nz, *, gate_width=16
):
    """Invoke Experts once, without Router, Scores, Slots or the xLLM runtime."""
    capacities = [math.ceil(length * top_p) for length in lengths]
    rows = math.ceil(sum(lengths) / ep)
    tokens = rank * rows + torch.arange(rows)
    local = rank * (EXPERTS // ep) + torch.arange(EXPERTS // ep)
    ids, slots = _routes(lengths, capacities, local, tokens)
    scales = (1 + (tokens[:, None] + torch.arange(EXPERTS)) % 4).float() / 1024
    offsets = torch.arange(len(lengths)).repeat_interleave(torch.tensor(lengths))

    # Distinguish the source rank and adjacent rows, including shared-only padding.
    v = ((1 + 8 * rank + tokens % 8).to(BF16).float() / 64)[:, None]
    x = torch.zeros(rows, HIDDEN, dtype=BF16, device="npu")
    x[:, -1] = v[:, 0].to(BF16).npu()

    # Both FC1s yield [v, 2v]. Use opposite even/odd output factors in the
    # two FC2s and a distinct multiplier for each routed expert.
    up = torch.tensor([1, 2]).repeat_interleave(INTERMEDIATE)
    factors = torch.tensor([1, 2]).repeat(HIDDEN // 2)
    w1 = _weight(up.expand(len(local), -1), HIDDEN, nz)
    w2 = _weight((local[:, None] + 1) * factors, INTERMEDIATE, nz)
    sw1 = _weight(torch.tensor([1, 2]).repeat_interleave(width), HIDDEN, nz)
    sw2 = _weight(factors.flip(0), width, nz)
    gate = _weight(torch.ones(gate_width), HIDDEN, nz)

    out = custom_ops.mega_moe_ec_experts_npu(
        uid,
        rank,
        ep,
        x,
        ids.npu(),
        w1,
        w2,
        sw1,
        sw2,
        gate,
        slots.npu(),
        scales.npu(),
        offsets[None].float().npu(),
        capacities[0],
        scale,
        int(nz),
    )

    # Round at each BF16 boundary. The gate reads the last shared channel,
    # whose FC2 factor is one. Two reference columns cover all hidden channels.
    act = (F.silu(v) * (2 * v)).to(BF16).float()
    routed = (act * torch.arange(1, EXPERTS + 1)).to(BF16).float()
    weighted = (routed * scales * (slots != 0)).sum(dim=1, keepdim=True)
    pair = factors[:2]
    combined = (weighted * pair).to(BF16).float()
    shared = (act * pair.flip(0) * act.sigmoid().to(BF16)).to(BF16)
    expected = (combined * scale).to(BF16) + shared
    assert out.shape == x.shape
    for block, ref in zip(out.split(512), expected.split(512)):
        actual = block.cpu().view(len(block), -1, 2)
        torch.testing.assert_close(
            actual, ref[:, None].expand_as(actual), rtol=0.01, atol=0
        )
