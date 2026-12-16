# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Run on one EP16 node with the direct-launch libraries built by build.sh.

XLLM_JOYO_MOE_LIB_DIR=xllm_ops/joyo_mega_moe/build JOYO_WEIGHT_FORMAT=ND \
    TASK_QUEUE_ENABLE=0 torchrun --standalone --nproc_per_node=16 \
    test/python_test/test_joyo_mega_moe.py
Repeat with JOYO_WEIGHT_FORMAT=NZ to exercise packed weights.
"""

import ctypes
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


EP, ROWS, HIDDEN, EXPERTS = 16, 15620, 6144, 48
TOTAL, VALID, CAPACITY = EP * ROWS, 249908, 31239
BF16 = torch.bfloat16


def check(function, *args):
    status = function(*args)
    if status:
        raise RuntimeError(f"{function.__name__} returned {status}")


def load_library(layout):
    suffix = {"ND": "", "NZ": "_nz"}[layout]
    path = Path(os.environ["XLLM_JOYO_MOE_LIB_DIR"]) / f"libxllm_joyo_mega_moe{suffix}.so"
    lib = ctypes.CDLL(str(path.resolve()))
    ptr, uint = ctypes.c_void_p, ctypes.c_uint32
    lib.joyo_create_shmem_unique_id.argtypes = [ptr]
    lib.joyo_init_shmem_window.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ptr]
    lib.joyo_route_and_publish_ep16_tile.argtypes = [ptr] * 4 + [uint]
    lib.joyo_exchange_ep16_router_metadata.argtypes = [ptr] * 3 + [uint]
    lib.joyo_ep16_tile_forward_published.argtypes = [ptr] * 13 + [uint] * 5
    if lib.joyo_weight_nz() != int(layout == "NZ"):
        raise RuntimeError(f"unexpected weight layout in {path}")
    return lib


def weight(column, k, layout):
    # Only the first input channel contributes to each output channel.
    w = torch.zeros(*column.shape, k, dtype=BF16)
    w[..., 0] = column
    if layout == "NZ":
        w = w.unflatten(-2, (-1, 16)).transpose(-1, -2).contiguous()
    return w.npu()


def run(lib, rank, layout):
    stream = torch.npu.current_stream().npu_stream
    tokens = torch.arange(TOTAL)
    local = tokens[rank * ROWS : (rank + 1) * ROWS]
    # All inputs and router coefficients are exactly representable in BF16.
    values = (1 + 8 * (tokens // ROWS) + tokens % 8) / 64
    coefficients = torch.arange(1, EXPERTS + 1)
    x = torch.zeros(ROWS, HIDDEN, dtype=BF16, device="npu")
    x[:, 0] = values[local].to(BF16).npu()
    router = weight(coefficients, HIDDEN, layout)
    scores = x.new_empty(TOTAL, EXPERTS)
    check(
        lib.joyo_route_and_publish_ep16_tile,
        stream,
        x.data_ptr(),
        router.data_ptr(),
        scores.data_ptr(),
        rank,
    )

    # Expert e takes tokens 8*i + e%8. The three local experts share a
    # one-based address space. Zero means the token has no slot on this expert.
    experts = torch.arange(3 * rank, 3 * rank + 3)
    ids = torch.arange(CAPACITY) * 8 + experts[:, None] % 8
    locations = torch.arange(1, 3 * CAPACITY + 1).view_as(ids)
    table = torch.zeros(3, TOTAL).scatter_(1, ids, locations.float() * (ids < VALID)).npu()
    received = table.new_empty(EXPERTS, ROWS + 4)
    check(lib.joyo_exchange_ep16_router_metadata, stream, table.data_ptr(), received.data_ptr(), 1)
    offset = 4 * (rank % 2)
    slots = received[:, offset : offset + ROWS].T.int().contiguous()

    # Both branches compute SiLU(x) * (2*x). Routed FC2 scales by expert
    # number, shared FC2 has unit gain and the gate reads its first channel.
    up = torch.cat((torch.ones(4096), torch.full((4096,), 2.0)))
    w1 = weight(up.expand(3, -1), HIDDEN, layout)
    w2 = weight((experts[:, None] + 1).expand(-1, HIDDEN), 4096, layout)
    sw1 = weight(up.repeat_interleave(2), HIDDEN, layout)
    sw2 = weight(torch.ones(HIDDEN), 8192, layout)
    gate = weight(torch.ones(16), HIDDEN, layout)
    scales = torch.full((ROWS, EXPERTS), 1 / 256, device="npu")
    labels = (tokens[:VALID] >= 8 * 15654).float().view(1, -1).npu()
    args = (x, ids.int().npu(), w1, w2, sw1, sw2, gate, slots, scales, labels)
    out = torch.empty_like(x)
    check(
        lib.joyo_ep16_tile_forward_published,
        stream,
        *(t.data_ptr() for t in args),
        None,
        out.data_ptr(),
        8192,
        5376,
        5376,
        1536,
        1,
    )
    torch.npu.synchronize()
    dist.barrier()

    torch.testing.assert_close(
        scores.cpu(), (values[:, None] * coefficients).to(BF16), rtol=0, atol=0
    )
    e = torch.arange(EXPERTS)
    selected = (local[:, None] % 8 == e % 8) & (local[:, None] < VALID)
    expected_slots = selected * (1 + local[:, None] // 8 + (e % 3) * CAPACITY)
    torch.testing.assert_close(slots.cpu(), expected_slots.int(), rtol=0, atol=0)

    # Round at the same BF16 boundaries as the GEMMs, weighted sum and merge.
    v = values[local, None]
    shared = (torch.nn.functional.silu(v) * (2 * v)).to(BF16).float()
    routed = (shared * coefficients).to(BF16).float()
    routed = ((routed * selected).sum(1, keepdim=True) / 256).to(BF16).float()
    expected = (routed * 10).to(BF16) + (shared * shared.sigmoid().to(BF16)).to(BF16)
    for actual, ref in zip(out.split(512), expected.split(512)):
        torch.testing.assert_close(actual.cpu(), ref.expand_as(actual), rtol=0.01, atol=0)


def main():
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("set TASK_QUEUE_ENABLE=0 before starting torchrun")
    if int(os.environ["WORLD_SIZE"]) != EP:
        raise RuntimeError("this test requires 16 ranks")
    layout = os.environ.get("JOYO_WEIGHT_FORMAT", "ND")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    try:
        lib = load_library(layout)
        uid = torch.zeros(lib.joyo_shmem_unique_id_size(), dtype=torch.uint8)
        if rank == 0:
            check(lib.joyo_create_shmem_unique_id, uid.data_ptr())
        dist.broadcast(uid, src=0)
        check(lib.joyo_init_shmem_window, rank, EP, None, uid.data_ptr())
        try:
            run(lib, rank, layout)
        finally:
            check(lib.joyo_release_shmem_window)
        dist.barrier()
        if rank == 0:
            print(f"EP16 {layout} router, scores, slots and experts passed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
