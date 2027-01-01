#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pytest test for alltoall_gate_matmul_rmsnorm_gate_add (xllm-ops mc2, A3 and A5):
    y      = (alltoall(x1) * gate) @ x2
    h      = residual + rmsnorm(y) * gate_table[ids]
    ffn_in = rmsnorm(h) * (1 + scale[ids]) + shift[ids]
A3 uses window communication. On A5, pair XLLM_A2AMM_A5_COMM=ai_cpu with
HCCL_OP_EXPANSION_MODE=AI_CPU, or ccu with CCU_SCHED. Use WORLD_SIZE=8 and
A2AMM_ROWS=15098 or 30324 for the graded pipeline. A5 checks both x2 layouts.

Checks on every rank:
  1. y against the fp32 matmul of the same bf16 A.
  2. h and ffn_in against the same arithmetic emulated in torch with every bf16 rounding of the operator
     (the operator reduces in a different order, so a few elements differ by one bf16 unit).
  3. Two calls give bit-identical results.
  4. Output buffers poisoned with NaN before the first call are completely overwritten (the normalisation
     of the previous task runs while the matmul of the current task is still writing y).
  5. On A3 the default graded task table (XLLM_A2AMM_TASKS unset) and equal split (XLLM_A2AMM_TASKS=0)
     give bit-identical results.

Dependencies: custom_ops_lib (built from RegisterOps.cpp), the operator package on the library path
(ASCEND_CUSTOM_OPP_PATH), HCCL with at least 2 NPU cards. WORLD_SIZE overrides the number of ranks.
"""
import os

import pytest
import torch
import torch_npu

from mc2_alltoall_test_utils import HEAD_DIM, HEADS_PER_RANK, DTYPE, TABLE_ROWS, Mc2AlltoallTestBase, \
    run_ranks, world_size_for_test

ROWS = int(os.environ.get("A2AMM_ROWS", "7827"))   # rows per rank after the all-to-all (single-sample shape)
N = int(os.environ.get("A2AMM_N", "6144"))         # columns of x2 / y / h / ffn_in
EPSILON = 1e-6


class AlltoallGateMatmulRmsnormGateAddRunner(Mc2AlltoallTestBase):
    def run(self) -> bool:
        is_a5 = "950" in torch_npu.npu.get_device_name(self.rank)
        if is_a5:
            assert self.world_size in (2, 4, 8, 16)
        else:
            os.environ.setdefault("XLLM_A2AMM_WINCOMM", "1")
        heads = 48 // self.world_size if is_a5 else HEADS_PER_RANK
        x1, x2, x2t, gate, wg = self.make_inputs(ROWS, N, heads)
        torch.manual_seed(4321)
        residual = (torch.randn(ROWS, N, dtype=torch.float32) * 0.5).to(DTYPE).npu()
        norm_w = (1.0 + 0.1 * torch.randn(N, dtype=torch.float32)).to(DTYPE).npu()
        next_w = (1.0 + 0.1 * torch.randn(N, dtype=torch.float32)).to(DTYPE).npu()
        gate_table = torch.sigmoid(torch.randn(TABLE_ROWS, N, dtype=torch.float32)).to(DTYPE).npu()
        scale = (0.5 * torch.randn(TABLE_ROWS, N, dtype=torch.float32)).to(DTYPE).npu()
        shift = (0.5 * torch.randn(TABLE_ROWS, N, dtype=torch.float32)).to(DTYPE).npu()
        ids = torch.randint(0, TABLE_ROWS, (ROWS,), dtype=torch.int64).npu()
        a_bf = self.reference_a(x1, ROWS, wg)
        y_ref = a_bf.float() @ x2.float()
        del a_bf

        torch_npu.npu.set_device(self.rank)
        import custom_ops_lib

        def run_op(y, h, ffn_in, transpose=True):
            custom_ops_lib.alltoall_gate_matmul_rmsnorm_gate_add(
                x1, x2t if transpose else x2, gate, residual, norm_w, gate_table, next_w, scale, shift, ids,
                self.hcom, transpose, heads, HEAD_DIM, EPSILON, y, h, ffn_in)
            torch.npu.synchronize()

        y = self.empty(ROWS, N)
        h = self.empty(ROWS, N)
        ffn_in = self.empty(ROWS, N)
        for t in (y, h, ffn_in):
            t.fill_(float("nan"))  # every element must be written by the first call
        run_op(y, h, ffn_in)

        for name, t in (("y", y), ("h", h), ("ffn_in", ffn_in)):
            assert not torch.isnan(t).any(), f"the operator left elements of {name} unwritten"

        # 1. y
        err = (y.float() - y_ref).abs().max().item()
        scale_ref = y_ref.abs().mean().item()
        assert err <= 0.05 * scale_ref, f"y differs from the fp32 matmul: max_abs={err:.4e} mean|y_ref|={scale_ref:.3f}"

        # 2. h and ffn_in against the emulation of the same arithmetic on the operator's own y. The
        #    operator reduces the 6144 sums in another order, so intermediates differ by a bf16 unit; the
        #    bound is a few percent of the magnitudes that were added (not of the result, which can be
        #    small through cancellation). An error allowed in h propagates into ffn_in through
        #    rmsnorm(h) * (1 + scale), so ffn_in's bound adds h's bound times that factor.
        h_ref, h_mag, ffn_ref, ffn_mag, ffn_prop = self.emulate_norm(
            y, residual, norm_w, gate_table, next_w, scale, shift, ids)
        h_tol = 0.02 * h_mag + 0.01
        bad = int(((h.float() - h_ref.float()).abs() > h_tol).sum().item())
        assert bad == 0, f"h differs from the emulation in {bad} of {h.numel()} elements"
        ffn_tol = 0.02 * ffn_mag + 0.01 + h_tol * ffn_prop
        bad = int(((ffn_in.float() - ffn_ref.float()).abs() > ffn_tol).sum().item())
        assert bad == 0, f"ffn_in differs from the emulation in {bad} of {ffn_in.numel()} elements"

        # 3. repeatability
        y2, h2, f2 = self.empty(ROWS, N), self.empty(ROWS, N), self.empty(ROWS, N)
        run_op(y2, h2, f2)
        assert torch.equal(y, y2) and torch.equal(h, h2) and torch.equal(ffn_in, f2), \
            "two calls gave different results"

        if is_a5:
            # A non-square output also exercises the weight stride and partial N tiles.
            for t in (y2, h2, f2):
                t.fill_(float("nan"))
            run_op(y2, h2, f2, transpose=False)
            assert torch.equal(y, y2) and torch.equal(h, h2) and torch.equal(ffn_in, f2), \
                "weight layouts gave different results"
            return True
        # 4. default task table against the equal-task split
        os.environ["XLLM_A2AMM_TASKS"] = "0"
        try:
            y3, h3, f3 = self.empty(ROWS, N), self.empty(ROWS, N), self.empty(ROWS, N)
            run_op(y3, h3, f3)
        finally:
            del os.environ["XLLM_A2AMM_TASKS"]
        assert torch.equal(y, y3) and torch.equal(h, h3) and torch.equal(ffn_in, f3), \
            "the default task table and XLLM_A2AMM_TASKS=0 gave different results"
        return True

    @staticmethod
    def emulate_norm(yb, residual, norm_w, gate_table, next_w, scale, shift, ids):
        """The operator's arithmetic with every bf16 rounding, in torch (fp32 sums in torch's order).
        Returns (h, h magnitude, ffn_in, ffn_in magnitude, propagation factor). The magnitudes are the
        sums of the terms that were added to form each value and bound the rounding error of the
        operator; the propagation factor is |rsqrt mean(h^2) * nextWeight * (1 + scale)|, by which an
        error of h is amplified in ffn_in."""
        n = yb.shape[-1]
        yf = yb.float()
        inv = torch.rsqrt((yf * yf).sum(-1, keepdim=True) * (1.0 / n) + EPSILON)
        norm = (yf * inv * norm_w.float()).to(DTYPE).float()
        prod = (norm * gate_table[ids].float()).to(DTYPE).float()
        hf = (residual.float() + prod).to(DTYPE).float()
        inv2 = torch.rsqrt((hf * hf).sum(-1, keepdim=True) * (1.0 / n) + EPSILON)
        nh = (hf * inv2 * next_w.float()).to(DTYPE).float()
        factor = (1.0 + scale[ids].float()).to(DTYPE).float()
        prod2 = (nh * factor).to(DTYPE).float()
        sh = shift[ids].float()
        return (hf.to(DTYPE), residual.float().abs() + prod.abs(),
                (prod2 + sh).to(DTYPE), prod2.abs() + sh.abs(),
                inv2 * next_w.float().abs() * factor.abs())


def worker(rank: int, world_size: int, port: int, queue):
    op = AlltoallGateMatmulRmsnormGateAddRunner(rank, world_size, port)
    try:
        op.generate_hcom()
        queue.put(op.run())
    except Exception as exc:  # report instead of hanging the other ranks
        queue.put(exc)


@torch.inference_mode()
def test_alltoall_gate_matmul_rmsnorm_gate_add_kernel():
    world_size = world_size_for_test()
    assert world_size >= 2, "the operator needs at least 2 ranks"
    results = run_ranks(worker, world_size, timeout=300)
    failures = [r for r in results if r is not True]
    assert not failures, f"{len(failures)} rank(s) failed, first error: {failures[0] if failures else ''}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
