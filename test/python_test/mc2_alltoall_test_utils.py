#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared pieces of the mc2 all-to-all + matmul operator tests
(test_alltoall_gate_matmul.py, test_alltoall_gate_matmul_rmsnorm_gate_add.py).

All ranks run the same code in lockstep. The inputs are generated from fixed seeds so that every rank
holds a deterministic slice, and the reference is assembled on each rank from all ranks' x1 with an
all_gather (only for the numerics check; the memory is released before the operator runs).
"""
import os

import torch
import torch.distributed as dist
import torch_npu

HEADS_PER_RANK = 3  # heads this rank holds the K/V of
HEAD_DIM = 128
TABLE_ROWS = 2      # rows of the indexed tables (two CFG samples)
DTYPE = torch.bfloat16


def world_size_for_test():
    """Number of ranks: 2 by default (like the other multi-card operator tests); WORLD_SIZE overrides it.
    The test processes are forked from the pytest process, so nothing here may touch torch_npu:
    initialising the NPU runtime before the fork breaks the children."""
    return int(os.environ.get("WORLD_SIZE", "2"))


class Mc2AlltoallTestBase:
    def __init__(self, rank, world_size, port):
        self.rank = rank
        self.world_size = world_size
        self.port = port
        self.device = f"npu:{rank}"

    def generate_hcom(self):
        torch_npu.npu.set_device(self.rank)
        dist.init_process_group(
            backend="hccl",
            rank=self.rank,
            world_size=self.world_size,
            init_method=f"tcp://127.0.0.1:{self.port}",
        )
        # The operators write straight into the HCCL window of the default group; the window only exists
        # after the communicator has run one collective.
        warm = torch.ones(1, device=self.device)
        dist.all_reduce(warm)
        torch.npu.synchronize()
        group = dist.distributed_c10d._get_default_group()
        self.hcom = group._get_backend(torch.device(self.device)).get_hccl_comm_name(self.rank)

    def make_inputs(self, rows, n, heads_per_rank=HEADS_PER_RANK):
        """Deterministic inputs for the model shape: x1 [rankSize * rows, headsPerRank * headDim] on this rank,
        x2 [rankSize * headsPerRank * headDim, n], gate [rows, rankSize * headsPerRank]."""
        r = self.world_size
        h = heads_per_rank * HEAD_DIM
        torch.manual_seed(1234)
        x1 = (torch.randn(r * rows, h, dtype=torch.float32) * 0.5).roll(self.rank * 37, dims=0).to(DTYPE).npu()
        x2 = (torch.randn(r * h, n, dtype=torch.float32) * 0.05).to(DTYPE).npu()
        x2t = x2.t().contiguous()  # [n, k], for transpose_x2=True
        tt = torch.arange(rows, dtype=torch.float32).view(rows, 1, 1)
        ss = torch.arange(r, dtype=torch.float32).view(1, r, 1)
        hh = torch.arange(heads_per_rank, dtype=torch.float32).view(1, 1, heads_per_rank)
        gate = torch.sigmoid(0.021 * tt + 0.9 * ss - 1.7 * hh + 0.3 * torch.randn(rows, r, heads_per_rank))
        gate = gate.reshape(rows, r * heads_per_rank).to(DTYPE).npu()
        # gate expanded to the K layout of the gathered rows: every coefficient repeats along headDim
        wg = gate.view(rows, r, heads_per_rank, 1).expand(rows, r, heads_per_rank, HEAD_DIM)
        wg = wg.reshape(rows, r * h).contiguous()
        return x1, x2, x2t, gate, wg

    def reference_a(self, x1, rows, wg):
        """A = alltoall(x1) * gate rounded to bf16, which is exactly what the operators feed to the matmul."""
        x1_all = [torch.empty_like(x1) for _ in range(self.world_size)]
        dist.all_gather(x1_all, x1)
        ref_a = torch.cat([x1_all[s][self.rank * rows:(self.rank + 1) * rows] for s in range(self.world_size)], dim=1)
        del x1_all
        return (ref_a.float() * wg.float()).to(DTYPE)

    def empty(self, rows, n):
        return torch.empty((rows, n), dtype=DTYPE, device=self.device)


def run_ranks(worker, world_size, timeout=None):
    """Runs worker(rank, world_size, port, queue) on world_size processes; returns the list of results.
    With timeout (seconds) the rank processes that have not returned a result by then are terminated and
    the run fails, so that an operator that waits forever does not hang the test."""
    import queue
    import random
    import time
    import torch.multiprocessing as mp
    mp.set_start_method("fork", force=True)
    results_queue = mp.Queue()
    procs = []
    port = 29501 + random.randint(0, 10000)
    for rank in range(world_size):
        proc = mp.Process(target=worker, args=(rank, world_size, port, results_queue))
        proc.start()
        procs.append(proc)
    deadline = None if timeout is None else time.monotonic() + timeout
    results = []
    for _ in range(world_size):
        while True:
            try:
                results.append(results_queue.get(timeout=5))
                break
            except queue.Empty:
                # a rank that dies hard (NPU runtime abort) cannot report; do not wait for it forever
                if all(not proc.is_alive() for proc in procs):
                    raise RuntimeError(
                        f"only {len(results)} of {world_size} rank processes returned a result") from None
                if deadline is not None and time.monotonic() > deadline:
                    for proc in procs:
                        if proc.is_alive():
                            proc.terminate()
                    for proc in procs:
                        proc.join(timeout=30)
                    raise AssertionError(
                        f"{world_size - len(results)} of {world_size} rank processes did not return within "
                        f"{timeout} s") from None
    for proc in procs:
        proc.join()
    return results
