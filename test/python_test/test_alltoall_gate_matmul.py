#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pytest test for alltoall_gate_matmul (xllm-ops mc2, Ascend 910_93):
    y = (alltoall(x1) * gate) @ x2
with the gate variant aclnnAlltoallGateMatmulWithGate and the window direct-write communicator
(XLLM_A2AMM_WINCOMM=1).

Checks on every rank:
  1. y against the fp32 matmul of the same bf16 A (the operator rounds alltoall(x1) * gate to bf16 first);
     the operator computes in bf16, so the tolerance is a few bf16 units of the mean magnitude.
  2. Two calls give bit-identical results.
  3. Output buffers poisoned with NaN before the first call are completely overwritten.

Dependencies: custom_ops_lib (built from RegisterOps.cpp), the operator package on the library path
(ASCEND_CUSTOM_OPP_PATH), HCCL with at least 2 NPU cards. WORLD_SIZE overrides the number of ranks.
"""
import os

import pytest
import torch
import torch_npu

from mc2_alltoall_test_utils import HEAD_DIM, HEADS_PER_RANK, Mc2AlltoallTestBase, run_ranks, world_size_for_test

os.environ.setdefault("XLLM_A2AMM_WINCOMM", "1")

ROWS = int(os.environ.get("A2AMM_ROWS", "7827"))   # rows per rank after the all-to-all (single-sample shape)
N = int(os.environ.get("A2AMM_N", "6144"))         # columns of x2 / y


class AlltoallGateMatmulRunner(Mc2AlltoallTestBase):
    def run(self) -> bool:
        x1, x2, x2t, gate, wg = self.make_inputs(ROWS, N)
        a_bf = self.reference_a(x1, ROWS, wg)
        y_ref = a_bf.float() @ x2.float()
        del a_bf

        y = self.empty(ROWS, N)
        y.fill_(float("nan"))  # every element must be written by the first call
        torch_npu.npu.set_device(self.rank)
        import custom_ops_lib
        custom_ops_lib.alltoall_gate_matmul(x1, x2t, gate, self.hcom, True, HEADS_PER_RANK, HEAD_DIM, y)
        torch.npu.synchronize()

        assert not torch.isnan(y).any(), "the operator left elements of y unwritten"
        err = (y.float() - y_ref).abs().max().item()
        scale = y_ref.abs().mean().item()
        assert err <= 0.05 * scale, f"y differs from the fp32 matmul: max_abs={err:.4e} mean|y_ref|={scale:.3f}"

        y2 = self.empty(ROWS, N)
        custom_ops_lib.alltoall_gate_matmul(x1, x2t, gate, self.hcom, True, HEADS_PER_RANK, HEAD_DIM, y2)
        torch.npu.synchronize()
        assert torch.equal(y, y2), "two calls gave different results"
        return True


def worker(rank: int, world_size: int, port: int, queue):
    op = AlltoallGateMatmulRunner(rank, world_size, port)
    try:
        op.generate_hcom()
        queue.put(op.run())
    except Exception as exc:  # report instead of hanging the other ranks
        queue.put(exc)


@torch.inference_mode()
def test_alltoall_gate_matmul_kernel():
    world_size = world_size_for_test()
    assert world_size >= 2, "the operator needs at least 2 ranks"
    results = run_ranks(worker, world_size)
    failures = [r for r in results if r is not True]
    assert not failures, f"{len(failures)} rank(s) failed, first error: {failures[0] if failures else ''}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
