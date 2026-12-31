#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pytest test for qkv_projection_rmsnorm_rope_gate_alltoall (xllm-ops mc2, Ascend 910_93 / 950): the fused
QKV projection + RMSNorm + RoPE + gate of joyo v2 followed by the Ulysses head all-to-all, so that q, k, v
come out already in the resharded layout [rows * rankSize, heads / rankSize, headDim].

Reference on every rank: the unfused aclnnQkvProjectionRmsnormRopeGate followed by the model's reshard
(cat, all_to_all_single over the default group, split). The two must match bit for bit.
A second test checks that a geometry whose query heads are not a whole multiple of the kv heads
(4 query / 8 kv heads) is rejected by the tiling.
A third test starts one rank's next call before its peers, with a call tag whose tokens were the same
as those the previous call left behind with the former token encoding: the early rank must wait for
the peers. With the former encoding the ranks then waited on each other and the call never returned,
so this test limits the time the ranks may take.
A fourth test repeats the numerical check with 2048 rows, which fit into one chunk.

Dependencies: custom_ops_lib (built from RegisterOps.cpp), the operator package on the library path
(ASCEND_CUSTOM_OPP_PATH), HCCL with at least 2 NPU cards. WORLD_SIZE overrides the number of ranks.
"""
import os
import time

import pytest
import torch
import torch.distributed as dist
import torch_npu

from mc2_alltoall_test_utils import Mc2AlltoallTestBase, run_ranks, world_size_for_test

HIDDEN = 6144
HEAD_DIM = 128
Q_HEADS = 48
KV_HEADS = 16
DTYPE = torch.bfloat16
ROWS = int(os.environ.get("QKV_A2A_ROWS", "15555"))   # rows per rank before the all-to-all
K_SHIFT = 1
# With the former token encoding (call tag and chunk mixed into one 32-bit word), the tokens of chunk 1
# of tag 1 had the same values as those of chunk 0 of this tag, data and consumed alike.
COLLIDING_TAG = 1162487390


class QkvProjectionRmsnormRopeGateAlltoallRunner(Mc2AlltoallTestBase):
    def make_inputs(self):
        cols = (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM + Q_HEADS
        x = (torch.randn(1, ROWS, HIDDEN, generator=torch.Generator().manual_seed(1234 + self.rank)) * 0.5)
        x = x.to(DTYPE).npu()
        w = (torch.randn(cols, HIDDEN, generator=torch.Generator().manual_seed(99)) * 0.02).to(DTYPE).npu()
        q_gamma = (1 + 0.1 * torch.randn(HEAD_DIM, generator=torch.Generator().manual_seed(7))).to(DTYPE).npu()
        k_gamma = (1 + 0.1 * torch.randn(HEAD_DIM, generator=torch.Generator().manual_seed(8))).to(DTYPE).npu()
        rope = (torch.rand(ROWS, HEAD_DIM, generator=torch.Generator().manual_seed(5)) * 2 - 1).npu()
        return x, w, q_gamma, k_gamma, rope

    @staticmethod
    def _check_a5_projection(x: torch.Tensor, weight: torch.Tensor, q_gamma: torch.Tensor,
                             k_gamma: torch.Tensor, rope: torch.Tensor, q: torch.Tensor,
                             k: torch.Tensor, v: torch.Tensor, gate: torch.Tensor) -> None:
        """Check against the separate A5 projection before testing the fused exchange."""
        import custom_ops_lib

        projected = torch.nn.functional.linear(x, weight[:-Q_HEADS])
        cos, sin = (part.bfloat16().contiguous().unsqueeze(0) for part in rope.chunk(2, -1))
        expected = custom_ops_lib.split_qkv_norm_rope(
            projected, q_gamma, k_gamma, cos, sin, Q_HEADS, KV_HEADS, 1e-6, False, False, True, 0)
        gate_ref = torch.sigmoid(torch.nn.functional.linear(x, weight[-Q_HEADS:]))
        # Separate matmuls can use a different K reduction order. Allow a BF16
        # rounding step plus a small absolute tolerance near zero.
        for result, ref in zip((q, k, v, gate), (*expected, gate_ref)):
            torch.testing.assert_close(result, ref.view_as(result), rtol=2**-7, atol=1e-5)

    def reference(self, x, w, q_gamma, k_gamma, rope):
        """The unfused projection followed by the model's reshard; the reshard is collective over all ranks."""
        q = torch.empty((ROWS, Q_HEADS, HEAD_DIM), dtype=DTYPE, device=self.device)
        k = torch.empty((ROWS, KV_HEADS, HEAD_DIM), dtype=DTYPE, device=self.device)
        v = torch.empty((ROWS, KV_HEADS, HEAD_DIM), dtype=DTYPE, device=self.device)
        gate_ref = torch.empty((1, ROWS, Q_HEADS), dtype=DTYPE, device=self.device)
        import custom_ops_lib
        custom_ops_lib.qkv_projection_rmsnorm_rope_gate(x, w, q_gamma, k_gamma, rope, K_SHIFT, q, k, v, gate_ref)
        torch.npu.synchronize()
        if ROWS == 2048 and "950" in torch.npu.get_device_name(self.rank):
            self._check_a5_projection(x, w, q_gamma, k_gamma, rope, q, k, v, gate_ref)
            # Omitting the optional gate must preserve every Q/K/V element.
            qkv_only = tuple(torch.full_like(t, float("nan")) for t in (q, k, v))
            custom_ops_lib.qkv_projection_rmsnorm_rope_gate(
                x, w, q_gamma, k_gamma, rope, K_SHIFT, *qkv_only, None
            )
            for actual, expected in zip(qkv_only, (q, k, v)):
                assert torch.equal(actual, expected)
        q_ref, k_ref, v_ref = self.reshard(q, k, v, Q_HEADS // KV_HEADS, KV_HEADS // self.world_size)
        return q_ref, k_ref, v_ref, gate_ref

    def fused(self, x, w, q_gamma, k_gamma, rope, call_tag, fill_nan=False):
        """The fused operator on freshly allocated outputs; they are poisoned with NaN first when fill_nan is set."""
        total_rows = ROWS * self.world_size
        q = torch.empty((total_rows, Q_HEADS // self.world_size, HEAD_DIM), dtype=DTYPE, device=self.device)
        k = torch.empty((total_rows, KV_HEADS // self.world_size, HEAD_DIM), dtype=DTYPE, device=self.device)
        v = torch.empty((total_rows, KV_HEADS // self.world_size, HEAD_DIM), dtype=DTYPE, device=self.device)
        gate = torch.empty((1, ROWS, Q_HEADS), dtype=DTYPE, device=self.device)
        if fill_nan:
            for t in (q, k, v, gate):
                t.fill_(float("nan"))  # every element must be written by the first call
        import custom_ops_lib
        custom_ops_lib.qkv_projection_rmsnorm_rope_gate_alltoall(
            x, w, q_gamma, k_gamma, rope, self.hcom, self.world_size, K_SHIFT, call_tag, q, k, v, gate)
        torch.npu.synchronize()
        return q, k, v, gate

    def _check_a5_nz(self, x: torch.Tensor, weight: torch.Tensor, q_gamma: torch.Tensor,
                     k_gamma: torch.Tensor, rope: torch.Tensor, expected: tuple[torch.Tensor, ...]) -> None:
        """Exercise both NZ readers against the ND projection and explicit exchange."""
        import custom_ops_lib

        nz = torch_npu.npu_format_cast(weight, 29)
        assert torch_npu.get_npu_format(nz) == 29
        fused = self.fused(x, nz, q_gamma, k_gamma, rope, 3, fill_nan=True)
        for actual, ref in zip(fused, expected):
            assert torch.equal(actual, ref)
        del fused
        local = tuple(x.new_full((ROWS, heads, HEAD_DIM), float("nan"))
                      for heads in (Q_HEADS, KV_HEADS, KV_HEADS))
        gate = torch.full_like(expected[3], float("nan"))
        custom_ops_lib.qkv_projection_rmsnorm_rope_gate(
            x, nz, q_gamma, k_gamma, rope, K_SHIFT, *local, gate)
        assert torch.equal(gate, expected[3])
        exchanged = self.reshard(*local, Q_HEADS // KV_HEADS, KV_HEADS // self.world_size)
        for actual, ref in zip(exchanged, expected[:3]):
            assert torch.equal(actual, ref)
        # Excluding gate changes the projection width but not the NZ slab stride.
        qkv = tuple(torch.full_like(t, float("nan")) for t in local)
        custom_ops_lib.qkv_projection_rmsnorm_rope_gate(
            x, nz, q_gamma, k_gamma, rope, K_SHIFT, *qkv, None)
        for actual, ref in zip(qkv, local):
            assert torch.equal(actual, ref)

    def run(self) -> bool:
        torch_npu.npu.set_device(self.rank)
        x, w, q_gamma, k_gamma, rope = self.make_inputs()

        # ---- reference: unfused projection, then the model's reshard ----
        q_ref, k_ref, v_ref, gate_ref = self.reference(x, w, q_gamma, k_gamma, rope)

        # ---- fused operator ----
        q, k, v, gate = self.fused(x, w, q_gamma, k_gamma, rope, 1, fill_nan=True)

        for name, t in (("q", q), ("k", k), ("v", v), ("gate", gate)):
            assert not torch.isnan(t).any(), f"the operator left elements of {name} unwritten"
        assert torch.equal(q, q_ref), "q differs from the unfused projection + reshard"
        assert torch.equal(k, k_ref), "k differs from the unfused projection + reshard"
        assert torch.equal(v, v_ref), "v differs from the unfused projection + reshard"
        assert torch.equal(gate, gate_ref), "gate differs from the unfused projection"

        # a second call (new call tag) repeats bit for bit
        q2, k2, v2, gate2 = self.fused(x, w, q_gamma, k_gamma, rope, 2)
        assert torch.equal(q, q2) and torch.equal(k, k2) and torch.equal(v, v2) and torch.equal(gate, gate2), \
            "two calls gave different results"
        if "950" in torch.npu.get_device_name(self.rank):
            del q, k, v, gate, q2, k2, v2, gate2
            self._check_a5_nz(x, w, q_gamma, k_gamma, rope, (q_ref, k_ref, v_ref, gate_ref))
        return True

    def all_to_all_4d(self, t):
        """xllm's all_to_all_4D(x, 2, 1): [b, s, h, w] -> [b, s * rankSize, h / rankSize, w]."""
        b, s, h, w = t.shape
        sent = t.reshape(b, s, self.world_size, h // self.world_size, w).transpose(0, 2).contiguous()
        recv = torch.empty_like(sent)
        dist.all_to_all_single(recv, sent)
        return recv.reshape(s * self.world_size, b, h // self.world_size, w).transpose(0, 1).contiguous() \
            .reshape(b, s * self.world_size, h // self.world_size, w)

    def reshard(self, q, k, v, rep, kv_heads_local):
        """The model's _reshard_qkv for q, k, v of shape [1, rows, heads, headDim]."""
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        packed = torch.cat((q.reshape(1, ROWS, KV_HEADS, rep * HEAD_DIM), k, v), dim=-1)
        out = self.all_to_all_4d(packed)
        qs, ks, vs = out.split((rep * HEAD_DIM, HEAD_DIM, HEAD_DIM), dim=-1)
        total_rows = ROWS * self.world_size
        return (qs.reshape(total_rows, kv_heads_local * rep, HEAD_DIM).contiguous(),
                ks.reshape(total_rows, kv_heads_local, HEAD_DIM).contiguous(),
                vs.reshape(total_rows, kv_heads_local, HEAD_DIM).contiguous())


def worker(rank: int, world_size: int, port: int, queue):
    op = QkvProjectionRmsnormRopeGateAlltoallRunner(rank, world_size, port)
    try:
        op.generate_hcom()
        queue.put(op.run())
    except Exception as exc:  # report instead of hanging the other ranks
        queue.put(exc)


@torch.inference_mode()
def test_qkv_projection_rmsnorm_rope_gate_alltoall_kernel():
    world_size = world_size_for_test()
    assert world_size >= 2, "the operator needs at least 2 ranks"
    assert Q_HEADS % world_size == 0 and KV_HEADS % world_size == 0, \
        f"{world_size} ranks do not divide {Q_HEADS} query / {KV_HEADS} kv heads"
    results = run_ranks(worker, world_size)
    failures = [r for r in results if r is not True]
    assert not failures, f"{len(failures)} rank(s) failed, first error: {failures[0] if failures else ''}"


@torch.inference_mode()
def test_qkv_projection_rmsnorm_rope_gate_alltoall_kernel_single_chunk():
    """The same check with 2048 rows, which fit into one chunk: every call then leaves behind tokens
    of chunk 0, whose chunk and kind equal those of the next call's first chunk. The rank processes
    are forked, so they take the row count from this module's ROWS."""
    global ROWS
    saved, ROWS = ROWS, 2048
    try:
        world_size = world_size_for_test()
        assert world_size >= 2, "the operator needs at least 2 ranks"
        assert Q_HEADS % world_size == 0 and KV_HEADS % world_size == 0, \
            f"{world_size} ranks do not divide {Q_HEADS} query / {KV_HEADS} kv heads"
        results = run_ranks(worker, world_size)
        failures = [r for r in results if r is not True]
        assert not failures, f"{len(failures)} rank(s) failed, first error: {failures[0] if failures else ''}"
    finally:
        ROWS = saved


def reject_worker(rank: int, world_size: int, port: int, queue):
    """4 query / 8 kv heads: both counts split over the ranks, but the query heads do not form
    whole groups per kv head. The tiling must reject the call on every rank."""
    op = Mc2AlltoallTestBase(rank, world_size, port)
    try:
        op.generate_hcom()
        torch_npu.npu.set_device(rank)
        import custom_ops_lib
        rows, q_heads, kv_heads = 256, 4, 8
        cols = (q_heads + 2 * kv_heads) * HEAD_DIM + q_heads
        x = torch.zeros(1, rows, HIDDEN, dtype=DTYPE).npu()
        w = torch.zeros(cols, HIDDEN, dtype=DTYPE).npu()
        gamma = torch.ones(HEAD_DIM, dtype=DTYPE).npu()
        # Same data types as the numerical test (the operator takes float32 RoPE tables), so that the
        # call is rejected because of the head counts and not because of an input type.
        rope = torch.zeros(rows, HEAD_DIM, dtype=torch.float32).npu()
        total_rows = rows * world_size
        q = torch.empty(total_rows, q_heads // world_size, HEAD_DIM, dtype=DTYPE, device=op.device)
        k = torch.empty(total_rows, kv_heads // world_size, HEAD_DIM, dtype=DTYPE, device=op.device)
        v = torch.empty_like(k)
        gate = torch.empty(1, rows, q_heads, dtype=DTYPE, device=op.device)
        try:
            custom_ops_lib.qkv_projection_rmsnorm_rope_gate_alltoall(
                x, w, gamma, gamma, rope, op.hcom, world_size, K_SHIFT, 1, q, k, v, gate)
            torch.npu.synchronize()
            queue.put("accepted")
        except RuntimeError:
            queue.put("rejected")
    except Exception as exc:  # report instead of hanging the other ranks
        queue.put(exc)


@torch.inference_mode()
def test_rejects_non_integral_query_to_kv_head_ratio():
    world_size = world_size_for_test()
    if 4 % world_size != 0:
        pytest.skip("the 4 query / 8 kv head geometry needs 2 or 4 ranks")
    results = run_ranks(reject_worker, world_size)
    assert results and all(r == "rejected" for r in results), \
        f"the operator must reject 4 query / 8 kv heads; the ranks returned {results}"


def late_peer_worker(rank: int, world_size: int, port: int, queue):
    """Rank 0 starts a call with COLLIDING_TAG while the other ranks start it three seconds late.

    With the former token encoding the tokens of chunk 0 of this tag had the values of chunk 1 of tag 1.
    At the default row count a call has two chunks, so after a call with tag 1 the tokens in rank 0's
    window are those of its last chunk: they passed for the tokens of the first chunk of the new call,
    and rank 0 copied the previous call's data out of the window instead of waiting for the peers. It
    then announced its second chunk, whose tokens replaced those of its first chunk in the peers'
    windows, and the peers waited for a first-chunk token that no longer came: the call never returned.
    The references are computed before the first fused call, so that no collective runs between the
    two calls."""
    op = QkvProjectionRmsnormRopeGateAlltoallRunner(rank, world_size, port)
    try:
        op.generate_hcom()
        torch_npu.npu.set_device(rank)
        x, w, q_gamma, k_gamma, rope = op.make_inputs()
        x_late = (x.float() + 0.25).to(DTYPE)  # the late call uses other activations, so old data shows
        q_ref, k_ref, v_ref, gate_ref = op.reference(x_late, w, q_gamma, k_gamma, rope)
        op.fused(x, w, q_gamma, k_gamma, rope, 1)  # the previous call: tag 1, its last chunk's tokens stay behind
        if rank != 0:
            time.sleep(3.0)
        q, k, v, gate = op.fused(x_late, w, q_gamma, k_gamma, rope, COLLIDING_TAG)
        assert torch.equal(q, q_ref) and torch.equal(k, k_ref) and torch.equal(v, v_ref) \
            and torch.equal(gate, gate_ref), "data of the previous call was taken for this call"
        queue.put(True)
    except Exception as exc:  # report instead of hanging the other ranks
        queue.put(exc)


@torch.inference_mode()
def test_waits_for_a_late_peer_with_a_colliding_call_tag():
    world_size = world_size_for_test()
    assert world_size >= 2, "the operator needs at least 2 ranks"
    assert Q_HEADS % world_size == 0 and KV_HEADS % world_size == 0, \
        f"{world_size} ranks do not divide {Q_HEADS} query / {KV_HEADS} kv heads"
    results = run_ranks(late_peer_worker, world_size, timeout=300)
    failures = [r for r in results if r is not True]
    assert not failures, f"{len(failures)} rank(s) failed, first error: {failures[0] if failures else ''}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
