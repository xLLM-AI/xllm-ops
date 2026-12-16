# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Run on a single node with the installed custom_xllm_math OPP.

MEGA_MOE_EC_WEIGHT_FORMAT=ND TASK_QUEUE_ENABLE=0 \
    torchrun --standalone --nproc_per_node=16 test/python_test/test_mega_moe_ec.py
Repeat with MEGA_MOE_EC_WEIGHT_FORMAT=NZ to exercise packed weights.
EP16 covers production and distilled sequences. Other EP sizes dividing
the expert count run smaller requests to limit memory use on each rank.
"""

import ctypes
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


EXPERTS, HIDDEN, INTERMEDIATE = 48, 6144, 4096
EP16_CASES = (
    ((125230, 124678), 0.125, 8192, 10.0),
    ((125230,), 0.125, 8192, 10.0),
    # One-token head, 8193 rows per rank and capacity above the old 32768 limit.
    ((1, 65539, 65543), 0.25, 16384, 7.5),
)
BF16 = torch.bfloat16


def cases(ep):
    if ep == 16:
        return EP16_CASES
    return (
        ((129 * ep - ep // 2,), 0.125, 8192, 10.0),
        ((1, 127 * ep + 1, 130 * ep - 2), 0.25, 16384, 7.5),
    )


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
        ("windowBytes", ctypes.c_uint64),
    ]


def check(function, *args):
    status = function(*args)
    if status:
        raise RuntimeError(f"{function.__name__} returned {status}")


def load_library():
    vendor = "custom_xllm_math"
    roots = [
        Path(entry)
        for entry in os.getenv("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
        if entry and Path(entry).name == vendor
    ]
    if home := os.getenv("ASCEND_HOME_PATH"):
        roots.append(Path(home) / "opp" / "vendors" / vendor)
    for root in roots:
        path = root / "op_api" / "lib" / "libcust_opapi.so"
        if path.is_file():
            break
    else:
        raise RuntimeError(
            "Install the custom_xllm_math OPP with all four mega_moe_ec operators"
        )
    lib = ctypes.CDLL(str(path.resolve()))
    for op in ("Router", "Scores", "Slots", "Experts"):
        symbol = f"aclnnMegaMoeEc{op}GetWorkspaceSize"
        if not hasattr(lib, symbol):
            raise RuntimeError(
                f"{path} is missing {symbol}. Rebuild all four mega_moe_ec operators"
            )
    ptr = ctypes.c_void_p
    lib.mega_moe_ec_plan.argtypes = [ctypes.POINTER(Request), ctypes.POINTER(Layout)]
    lib.mega_moe_ec_shmem_unique_id_size.argtypes = []
    lib.mega_moe_ec_release_shmem_window.argtypes = []
    lib.mega_moe_ec_create_shmem_unique_id.argtypes = [ptr]
    lib.mega_moe_ec_init_shmem_window.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(Request),
        ptr,
        ctypes.c_int,
    ]
    lib.mega_moe_ec_publish.argtypes = [ptr] * 4
    lib.mega_moe_ec_exchange_slots.argtypes = [ptr] * 3
    lib.mega_moe_ec_forward.argtypes = [ptr] * 12
    return lib


def plan(lib, ep, lengths, top_p, width, scale):
    capacities = tuple(math.ceil(n * top_p) for n in lengths)
    request = Request(
        ep,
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
    if lib.mega_moe_ec_plan(ctypes.byref(invalid), ctypes.byref(layout)) != 0:
        raise AssertionError("planner accepted an invalid first sample capacity")
    if lib.mega_moe_ec_plan(ctypes.byref(request), ctypes.byref(layout)) != 1:
        raise AssertionError(f"planner rejected EP{ep} lengths={lengths}")
    if layout.rows != math.ceil(request.validTokens / ep) or layout.slotAlignment != 8:
        raise AssertionError("invalid token partition or slot alignment")
    if (
        layout.slotStride
        != math.ceil(layout.rows / layout.slotAlignment) * layout.slotAlignment
    ):
        raise AssertionError("each owner slice must be padded to a full transfer block")
    bank_rows = (EXPERTS // ep) * request.capacity
    if layout.windowBytes < (bank_rows + layout.rows) * HIDDEN * BF16.itemsize:
        raise AssertionError(
            "SHMEM window too small for expert outputs and published tokens"
        )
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
    ep = request.epSize
    rows = layout.rows
    tokens = torch.arange(ep * rows)
    local = tokens[rank * rows : (rank + 1) * rows]
    # All inputs and router coefficients are exactly representable in BF16.
    values = (1 + 8 * (tokens // rows) + tokens % 8).to(BF16).float() / 64
    coefficients = torch.arange(1, EXPERTS + 1)
    x = torch.zeros(rows, HIDDEN, dtype=BF16, device="npu")
    x[:, 0] = values[local].to(BF16).npu()
    router = weight(coefficients, HIDDEN, weight_format)
    scores = x.new_empty((len(tokens), EXPERTS))
    check(
        lib.mega_moe_ec_publish,
        stream,
        x.data_ptr(),
        router.data_ptr(),
        scores.data_ptr(),
    )

    local_experts = EXPERTS // ep
    experts = torch.arange(local_experts) + rank * local_experts
    ids, expected_slots = routing(experts, local, lengths, capacities)
    locations = torch.arange(1, ids.numel() + 1).view_as(ids)
    # Padding belongs to each owner's slot slice, not the token IDs used by FC1.
    padding = layout.slotStride - rows
    columns = ids + (ids // rows) * padding
    table = (
        torch.zeros(local_experts, ep * layout.slotStride)
        .scatter_(1, columns, locations.float())
        .npu()
    )
    received = table.new_empty((EXPERTS, layout.slotStride))
    check(lib.mega_moe_ec_exchange_slots, stream, table.data_ptr(), received.data_ptr())
    slots = received[:, :rows].T.int().contiguous()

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
    check(
        lib.mega_moe_ec_forward, stream, *(t.data_ptr() for t in args), out.data_ptr()
    )
    torch.npu.synchronize()
    dist.barrier()

    torch.testing.assert_close(
        scores.cpu(), (values[:, None] * coefficients).to(BF16), rtol=0, atol=0
    )
    torch.testing.assert_close(
        received.cpu(),
        torch.nn.functional.pad(expected_slots.T.float(), (0, padding)),
        rtol=0,
        atol=0,
    )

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
    ep = int(os.environ["WORLD_SIZE"])
    if ep < 1 or EXPERTS % ep:
        raise RuntimeError("the number of ranks must divide the number of experts")
    weight_format = os.environ.get("MEGA_MOE_EC_WEIGHT_FORMAT", "ND").strip().upper()
    if weight_format not in ("ND", "NZ"):
        raise ValueError("MEGA_MOE_EC_WEIGHT_FORMAT must be ND or NZ")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    try:
        lib = load_library()
        for lengths, top_p, width, scale in cases(ep):
            request, layout, capacities = plan(lib, ep, lengths, top_p, width, scale)
            uid = torch.zeros(lib.mega_moe_ec_shmem_unique_id_size(), dtype=torch.uint8)
            if rank == 0:
                check(lib.mega_moe_ec_create_shmem_unique_id, uid.data_ptr())
            dist.broadcast(uid, src=0)
            check(
                lib.mega_moe_ec_init_shmem_window,
                rank,
                ctypes.byref(request),
                uid.data_ptr(),
                int(weight_format == "NZ"),
            )
            try:
                run(lib, rank, weight_format, request, layout, lengths, capacities)
            finally:
                check(lib.mega_moe_ec_release_shmem_window)
            dist.barrier()
            if rank == 0:
                print(
                    f"EP{ep} {weight_format} lengths={lengths} width={width} "
                    f"rows={layout.rows} capacity={request.capacity} passed"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
