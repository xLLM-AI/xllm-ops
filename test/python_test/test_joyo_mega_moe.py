# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Run on one EP16 node with the direct-launch libraries built by build.sh.

XLLM_JOYO_MOE_LIB_DIR=xllm_ops/joyo_mega_moe/build JOYO_WEIGHT_FORMAT=ND \
    TASK_QUEUE_ENABLE=0 torchrun --standalone --nproc_per_node=16 \
    test/python_test/test_joyo_mega_moe.py
Repeat with JOYO_WEIGHT_FORMAT=NZ to exercise packed weights.
"""

import ctypes
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


EP, EXPERTS, HIDDEN, INTERMEDIATE = 16, 48, 6144, 4096
# Change the partition, total capacity, scale and shared width in the same process.
CASES = (
    ((125230, 124678), 0.125, 8192, 10.0),
    ((122007, 127899), 0.1, 16384, 7.5),
)
BF16 = torch.bfloat16


class Request(ctypes.Structure):
    _fields_ = [
        ("epSize", ctypes.c_uint32),
        ("experts", ctypes.c_uint32),
        ("hidden", ctypes.c_uint32),
        ("intermediate", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("validTokens", ctypes.c_uint32),
        ("firstCapacity", ctypes.c_uint32),
        ("capacity", ctypes.c_uint32),
        ("routedScale", ctypes.c_float),
    ]


class Layout(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_uint32),
        ("slotStride", ctypes.c_uint32),
        ("slotAlignment", ctypes.c_uint32),
    ]


def check(function, *args):
    status = function(*args)
    if status:
        raise RuntimeError(f"{function.__name__} returned {status}")


def load_library(weight_format):
    suffix = {"ND": "", "NZ": "_nz"}[weight_format]
    path = (
        Path(os.environ["XLLM_JOYO_MOE_LIB_DIR"]) / f"libxllm_joyo_mega_moe{suffix}.so"
    )
    lib = ctypes.CDLL(str(path.resolve()))
    ptr = ctypes.c_void_p
    lib.joyo_moe_plan.argtypes = [ctypes.POINTER(Request), ctypes.POINTER(Layout)]
    lib.joyo_create_shmem_unique_id.argtypes = [ptr]
    lib.joyo_init_shmem_window.argtypes = [ctypes.c_int, ctypes.POINTER(Request), ptr]
    lib.joyo_moe_publish.argtypes = [ptr] * 4
    lib.joyo_moe_exchange_slots.argtypes = [ptr] * 3
    lib.joyo_moe_forward.argtypes = [ptr] * 12
    if lib.joyo_weight_nz() != int(weight_format == "NZ"):
        raise RuntimeError(f"unexpected weight layout in {path}")
    return lib


def plan(lib, lengths, top_p, width, scale):
    capacities = tuple(math.ceil(n * top_p) for n in lengths)
    request = Request(
        EP,
        EXPERTS,
        HIDDEN,
        INTERMEDIATE,
        width,
        sum(lengths),
        capacities[0],
        sum(capacities),
        scale,
    )
    layout = Layout()
    invalid = Request.from_buffer_copy(request)
    invalid.firstCapacity = invalid.capacity + 1
    if lib.joyo_moe_plan(ctypes.byref(invalid), ctypes.byref(layout)) != 0:
        raise AssertionError("planner accepted an invalid first sample capacity")
    if lib.joyo_moe_plan(ctypes.byref(request), ctypes.byref(layout)) != 1:
        raise AssertionError("planner rejected the EP16 test request")
    if layout.rows != math.ceil(request.validTokens / EP) or not layout.slotAlignment:
        raise AssertionError("invalid token partition or slot alignment")
    max_offset = max(rank * layout.rows % layout.slotAlignment for rank in range(EP))
    if layout.slotStride < layout.rows + max_offset:
        raise AssertionError("slot stride cannot hold every aligned owner slice")
    return request, layout, capacities


def weight(column, k, weight_format):
    # Only the first input channel contributes to each output channel.
    w = torch.zeros(*column.shape, k, dtype=BF16)
    w[..., 0] = column
    if weight_format == "NZ":
        w = w.unflatten(-2, (-1, 16)).transpose(-1, -2).contiguous()
    return w.npu()


def routing(experts, local, lengths, capacities):
    # Rotate a contiguous selection within each sample. Wrapping keeps every
    # slot unique for that expert and never dispatches a padding token.
    ids = []
    e = torch.arange(EXPERTS)
    expected = torch.zeros(len(local), EXPERTS, dtype=torch.int32)
    base = slot = 0
    for length, count in zip(lengths, capacities):
        start = e * length // EXPERTS
        ids.append(base + (start[experts, None] + torch.arange(count)) % length)
        distance = (local[:, None] - base - start) % length
        selected = ((local >= base) & (local < base + length))[:, None] & (
            distance < count
        )
        address = 1 + slot + distance + (e % len(experts)) * sum(capacities)
        expected += (selected * address).int()
        base += length
        slot += count
    return torch.cat(ids, dim=1), expected


def run(lib, rank, weight_format, request, layout, lengths, capacities):
    stream = torch.npu.current_stream().npu_stream
    rows = layout.rows
    tokens = torch.arange(EP * rows)
    local = tokens[rank * rows : (rank + 1) * rows]
    # All inputs and router coefficients are exactly representable in BF16.
    values = (1 + 8 * (tokens // rows) + tokens % 8) / 64
    coefficients = torch.arange(1, EXPERTS + 1)
    x = torch.zeros(rows, HIDDEN, dtype=BF16, device="npu")
    x[:, 0] = values[local].to(BF16).npu()
    router = weight(coefficients, HIDDEN, weight_format)
    scores = x.new_empty((len(tokens), EXPERTS))
    check(
        lib.joyo_moe_publish, stream, x.data_ptr(), router.data_ptr(), scores.data_ptr()
    )

    local_experts = EXPERTS // EP
    experts = torch.arange(local_experts) + rank * local_experts
    ids, expected_slots = routing(experts, local, lengths, capacities)
    locations = torch.arange(1, ids.numel() + 1).view_as(ids)
    table = (
        torch.zeros(local_experts, len(tokens))
        .scatter_(1, ids, locations.float())
        .npu()
    )
    received = table.new_empty((EXPERTS, layout.slotStride))
    check(lib.joyo_moe_exchange_slots, stream, table.data_ptr(), received.data_ptr())
    offset = rank * rows % layout.slotAlignment
    slots = received[:, offset : offset + rows].T.int().contiguous()

    # Both branches compute SiLU(x) * (2*x). Routed FC2 scales by expert
    # number, shared FC2 has unit gain and the gate reads its first channel.
    up = torch.cat((torch.ones(INTERMEDIATE), torch.full((INTERMEDIATE,), 2.0)))
    w1 = weight(up.expand(local_experts, -1), HIDDEN, weight_format)
    w2 = weight((experts[:, None] + 1).expand(-1, HIDDEN), INTERMEDIATE, weight_format)
    sw1 = weight(
        up.repeat_interleave(request.width // INTERMEDIATE), HIDDEN, weight_format
    )
    sw2 = weight(torch.ones(HIDDEN), request.width, weight_format)
    gate = weight(torch.ones(16), HIDDEN, weight_format)
    scales = torch.full((rows, EXPERTS), 1 / 256, device="npu")
    labels = (
        torch.arange(len(lengths))
        .repeat_interleave(torch.tensor(lengths))
        .float()[None]
        .npu()
    )
    args = (x, ids.int().npu(), w1, w2, sw1, sw2, gate, slots, scales, labels)
    out = torch.empty_like(x)
    check(lib.joyo_moe_forward, stream, *(t.data_ptr() for t in args), out.data_ptr())
    torch.npu.synchronize()
    dist.barrier()

    torch.testing.assert_close(
        scores.cpu(), (values[:, None] * coefficients).to(BF16), rtol=0, atol=0
    )
    torch.testing.assert_close(slots.cpu(), expected_slots, rtol=0, atol=0)

    # Round at the same BF16 boundaries as the GEMMs, weighted sum and merge.
    v = values[local, None]
    shared = (torch.nn.functional.silu(v) * (2 * v)).to(BF16).float()
    routed = (shared * coefficients).to(BF16).float()
    routed = (
        ((routed * (expected_slots != 0)).sum(1, keepdim=True) / 256).to(BF16).float()
    )
    gated = (shared * shared.sigmoid().to(BF16)).to(BF16)
    expected = (routed * request.routedScale).to(BF16) + gated
    for actual, ref in zip(out.split(512), expected.split(512)):
        torch.testing.assert_close(
            actual.cpu(), ref.expand_as(actual), rtol=0.01, atol=0
        )


def main():
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("set TASK_QUEUE_ENABLE=0 before starting torchrun")
    if int(os.environ["WORLD_SIZE"]) != EP:
        raise RuntimeError("this test requires 16 ranks")
    weight_format = os.environ.get("JOYO_WEIGHT_FORMAT", "ND")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    try:
        lib = load_library(weight_format)
        for lengths, top_p, width, scale in CASES:
            request, layout, capacities = plan(lib, lengths, top_p, width, scale)
            uid = torch.zeros(lib.joyo_shmem_unique_id_size(), dtype=torch.uint8)
            if rank == 0:
                check(lib.joyo_create_shmem_unique_id, uid.data_ptr())
            dist.broadcast(uid, src=0)
            check(
                lib.joyo_init_shmem_window, rank, ctypes.byref(request), uid.data_ptr()
            )
            try:
                run(lib, rank, weight_format, request, layout, lengths, capacities)
            finally:
                check(lib.joyo_release_shmem_window)
            dist.barrier()
            if rank == 0:
                print(
                    f"EP16 {weight_format} width={width} capacity={request.capacity} passed"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
