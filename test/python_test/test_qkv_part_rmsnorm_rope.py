#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import os

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
custom_ops = pytest.importorskip("custom_ops")

HIDDEN = 6144
HEAD_DIM = 128
HALF_DIM = 64
PART_Q, PART_K, PART_V, PART_GATE = 0, 1, 2, 3


def qkv_part_rmsnorm_rope_torch(x, weight, gamma, rope, part, eps=1e-6):
    """PyTorch reference for QkvPartRmsnormRope.

    Args:
        x: [1, rows, 6144] bf16 activation.
        weight: [nCols, 6144] bf16 projection weight for this part.
        gamma: [128] bf16 per-head RMSNorm weight (Q/K only).
        rope: [rows, 128] fp32, NeoX half-split layout
            (rope[:, :64] = cos, rope[:, 64:] = sin).
        part: 0=Q / 1=K (per-head RMSNorm + RoPE), 2=V (pure projection),
            3=gate (sigmoid on projection).
    Returns:
        y [1, rows, nCols] bf16.

    Mirrors the kernel rounding chain: cube writes bf16 projections; Q/K
    normalize in fp32 then round to bf16 before rope; the four rope products
    are each bf16-rounded before the final add/sub.
    """
    rows = x.shape[1]
    n_cols = weight.shape[0]
    proj = x[0].float() @ weight.float().t()          # [rows, nCols] fp32
    proj = proj.to(torch.bfloat16).float()            # workspace is bf16

    if part == PART_GATE:
        return torch.sigmoid(proj).to(torch.bfloat16).view(1, rows, n_cols)
    if part == PART_V:
        return proj.to(torch.bfloat16).view(1, rows, n_cols)

    heads = n_cols // HEAD_DIM
    p = proj.view(rows, heads, HEAD_DIM)
    var = p.pow(2).mean(dim=-1, keepdim=True)
    normed = (p * torch.rsqrt(var + eps)
              * gamma.float()).to(torch.bfloat16).float()

    cos = rope[:, :HALF_DIM].float().unsqueeze(1)     # [rows, 1, 64]
    sin = rope[:, HALF_DIM:].float().unsqueeze(1)
    n1 = normed[..., :HALF_DIM]
    n2 = normed[..., HALF_DIM:]
    y1 = (n1 * cos).to(torch.bfloat16).float() - (n2 * sin).to(torch.bfloat16).float()
    y2 = (n2 * cos).to(torch.bfloat16).float() + (n1 * sin).to(torch.bfloat16).float()
    return torch.cat([y1, y2], dim=-1).to(torch.bfloat16).view(1, rows, n_cols)


def _get_device():
    """Get NPU device, skip test if unavailable."""
    try:
        device_id = int(os.getenv("NPU_DEVICE_ID",
                                  os.getenv("ASCEND_DEVICE_ID", "0")))
        torch_npu.npu.set_device(device_id)
        return True
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"NPU device not available: {e}")
        return False


def _make_inputs(rows, n_cols, part, seed=20261216, hidden=HIDDEN):
    torch.manual_seed(seed)
    x = (torch.randn(1, rows, hidden, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    weight = (torch.randn(n_cols, hidden, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    gamma = (1.0 + 0.1 * torch.randn(HEAD_DIM, dtype=torch.float32)).to(torch.bfloat16)
    pos = torch.arange(rows, dtype=torch.float32).view(rows, 1)
    inv_freq = 1.0 / (10000.0 ** (
        torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    freqs = pos * inv_freq.view(1, -1)                # [rows, 64]
    rope = torch.cat([freqs.cos(), freqs.sin()], dim=-1)  # [rows, 128] fp32
    return x, weight, gamma, rope


# (rows, heads, part) — TileM=256 row-tile edges, ComputeN=64 path (rows<=48),
# part coverage. nCols = heads * 128 for Q/K/V.
CASES = [
    (1, 2, PART_Q),      # single row
    (2, 2, PART_Q),
    (47, 2, PART_Q),     # rows<=48 -> ComputeN=64 cube path
    (48, 2, PART_Q),     # boundary of the ComputeN=64 path
    (49, 2, PART_Q),     # first row of the ComputeN=128 path
    (63, 2, PART_K),
    (64, 2, PART_K),
    (65, 2, PART_K),
    (127, 2, PART_Q),
    (128, 2, PART_Q),
    (129, 2, PART_Q),    # TileM=256 tail-tile rows
    (255, 2, PART_V),
    (256, 2, PART_V),    # exact single TileM
    (257, 2, PART_Q),    # one row into the second tile
    (383, 2, PART_K),
    (384, 2, PART_K),
    (511, 2, PART_Q),
    (512, 2, PART_Q),    # two full tiles
    (33, 1, PART_Q),     # single head, ComputeN=64 path
    (1, 48, PART_Q),     # full production width, single row
    (48, 16, PART_K),    # production K width, ComputeN=64 path
    (257, 1, PART_K),    # single head
    (257, 2, PART_V),
    (512, 5, PART_Q),
    (1000, 3, PART_K),
    (1000, 3, PART_V),
]

# gate widths crossing every align-16 boundary (DataCopy vs DataCopyPad path)
GATE_COLS = [1, 7, 15, 16, 17, 31, 32, 33, 48, 64, 111, 112, 127, 128]
GATE_ROWS = [1, 48, 257]

# hidden generalization: any multiple of TileK(256) up to 6144 works.
# >6144 is rejected by tiling: the legacy private_include pingpong header
# folds K-block reorder into a hardcoded 24-block space (see REJECT_CASES).
# (rows, heads, part, hidden)
HIDDEN_CASES = [
    (257, 2, PART_Q, 4096),
    (129, 1, PART_K, 4608),
    (48, 16, PART_V, 4096),      # ComputeN=64 path with non-6144 hidden
    (257, 48, PART_GATE, 4096),
    (256, 2, PART_Q, 5120),      # 5120 = 20 * 256
    (1, 16, PART_K, 4096),       # single row
]


@pytest.mark.parametrize("rows,heads,part", CASES)
def test_qkv_part_rmsnorm_rope(rows, heads, part):
    if not _get_device():
        return

    n_cols = heads * HEAD_DIM
    x, weight, gamma, rope = _make_inputs(rows, n_cols, part)
    y_ref = qkv_part_rmsnorm_rope_torch(x, weight, gamma, rope, part)
    y_npu = custom_ops.qkv_part_rmsnorm_rope_npu(
        x.npu(), weight.npu(), gamma.npu(), rope.npu(), part)
    torch.npu.synchronize()

    assert tuple(y_npu.shape) == tuple(y_ref.shape)
    assert y_npu.dtype == torch.bfloat16
    torch.testing.assert_close(
        y_npu.cpu().float(), y_ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("rows", GATE_ROWS)
@pytest.mark.parametrize("gate_cols", GATE_COLS)
def test_qkv_part_gate(gate_cols, rows):
    if not _get_device():
        return

    x, weight, gamma, rope = _make_inputs(rows, gate_cols, PART_GATE)
    y_ref = qkv_part_rmsnorm_rope_torch(x, weight, gamma, rope, PART_GATE)
    y_npu = custom_ops.qkv_part_rmsnorm_rope_npu(
        x.npu(), weight.npu(), gamma.npu(), rope.npu(), PART_GATE)
    torch.npu.synchronize()

    assert tuple(y_npu.shape) == (1, rows, gate_cols)
    torch.testing.assert_close(
        y_npu.cpu().float(), y_ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("rows,heads,part,hidden", HIDDEN_CASES)
def test_qkv_part_hidden_generalization(rows, heads, part, hidden):
    """hidden is not fixed at 6144: any multiple of TileK(256) must work."""
    if not _get_device():
        return

    n_cols = heads * HEAD_DIM if part != PART_GATE else 48
    x, weight, gamma, rope = _make_inputs(rows, n_cols, part, hidden=hidden)
    y_ref = qkv_part_rmsnorm_rope_torch(x, weight, gamma, rope, part)
    y_npu = custom_ops.qkv_part_rmsnorm_rope_npu(
        x.npu(), weight.npu(), gamma.npu(), rope.npu(), part)
    torch.npu.synchronize()

    assert tuple(y_npu.shape) == (1, rows, n_cols)
    torch.testing.assert_close(
        y_npu.cpu().float(), y_ref.float(), atol=2e-2, rtol=2e-2)


def test_qkv_part_determinism_bitwise():
    """Regression guard: repeated runs on the ping-pong workspace must be
    bitwise identical (no stale-slot leakage between runs)."""
    if not _get_device():
        return

    rows, n_cols = 1000, 4 * HEAD_DIM
    x, weight, gamma, rope = _make_inputs(rows, n_cols, PART_Q)
    xn, wn, gn, rn = x.npu(), weight.npu(), gamma.npu(), rope.npu()
    y1 = custom_ops.qkv_part_rmsnorm_rope_npu(xn, wn, gn, rn, PART_Q)
    torch.npu.synchronize()
    y2 = custom_ops.qkv_part_rmsnorm_rope_npu(xn, wn, gn, rn, PART_Q)
    torch.npu.synchronize()
    assert torch.equal(y1, y2)


# 生产形状(rows=15620)只做规模/稳定性看护(有限值+逐位确定性)，
# CPU 参考在该规模不可行；逐位 hash 回归由 C++ 套件 test_qkvpart prod 组覆盖。
@pytest.mark.skipif(os.getenv("QKVPART_TEST_PROD") != "1",
                    reason="set QKVPART_TEST_PROD=1 to run production-shape test")
@pytest.mark.parametrize("heads,part", [(48, PART_Q), (16, PART_K),
                                        (16, PART_V), (48, PART_GATE)])
def test_qkv_part_production_shape(heads, part):
    if not _get_device():
        return

    rows = 15620
    n_cols = heads * HEAD_DIM if part != PART_GATE else 48
    x, weight, gamma, rope = _make_inputs(rows, n_cols, part)
    xn, wn, gn, rn = x.npu(), weight.npu(), gamma.npu(), rope.npu()
    y1 = custom_ops.qkv_part_rmsnorm_rope_npu(xn, wn, gn, rn, part)
    torch.npu.synchronize()
    y2 = custom_ops.qkv_part_rmsnorm_rope_npu(xn, wn, gn, rn, part)
    torch.npu.synchronize()
    assert tuple(y1.shape) == (1, rows, n_cols)
    assert not y1.isnan().any()
    assert not y1.isinf().any()
    assert torch.equal(y1, y2)


# 拒绝路径：tiling/框架校验必须返回参数错误，绝不允许进入 kernel
# （防 uint16 gap 回绕、越界写等静默精度损坏 / AIC error）。
# 注1：rows=0 不在此列——当前 CANN 对空张量在 tiling 之前短路为 no-op 成功
# （不抛异常），该行为由 C++ 套件 test_qkvpart 的 reject/rows=0 用例看护
# （校验短路后输出缓冲区未被写脏）。
# 注2：hidden 已泛化为 256 的倍数且 ≤6144（上限来自旧版 pingpong 头文件
# 硬编码的 24 K 块折叠空间），拒绝用例覆盖非 256 倍数（6272）、超上限
# （8192）与 x/weight hidden 不一致。
# (rows, n_cols, part, hidden, w_hidden, gamma_dim, rope_rows, rope_dim,
#  rope_dtype, x_dtype, batch, x_rank, desc)
_BF, _F, _H = torch.bfloat16, torch.float32, torch.float16
REJECT_CASES = [
    (256, 256, 4, 6144, 6144, 128, 256, 128, _F, _BF, 1, 3, "part=4 out of range"),
    (256, 256, -1, 6144, 6144, 128, 256, 128, _F, _BF, 1, 3, "part=-1 out of range"),
    (256, 256, 0, 6144, 6144, 64, 256, 128, _F, _BF, 1, 3, "gamma dim 64 != 128"),
    (256, 256, 0, 6144, 6144, 256, 256, 128, _F, _BF, 1, 3, "gamma dim 256 != 128"),
    (256, 256, 0, 6272, 6272, 128, 256, 128, _F, _BF, 1, 3,
     "hidden 6272 not 256-aligned"),
    (256, 256, 0, 8192, 8192, 128, 256, 128, _F, _BF, 1, 3,
     "hidden 8192 > 6144 cap"),
    (256, 256, 0, 6144, 5120, 128, 256, 128, _F, _BF, 1, 3,
     "weight hidden 5120 != x hidden"),
    (256, 256, 0, 6144, 6144, 128, 255, 128, _F, _BF, 1, 3, "rope rows mismatch"),
    (256, 256, 0, 6144, 6144, 128, 256, 64, _F, _BF, 1, 3, "rope dim1 64 != 128"),
    (256, 256, 0, 6144, 6144, 128, 256, 128, _BF, _BF, 1, 3,
     "rope dtype bf16 (need fp32)"),
    (256, 256, 0, 6144, 6144, 128, 256, 128, _F, _H, 1, 3, "x dtype fp16 (need bf16)"),
    (256, 256, 0, 6144, 6144, 128, 256, 128, _F, _BF, 2, 3, "batch=2 (must be 1)"),
    (256, 256, 0, 6144, 6144, 128, 256, 128, _F, _BF, 1, 2, "x rank 2 (must be 3)"),
    (256, 129, 0, 6144, 6144, 128, 256, 128, _F, _BF, 1, 3,
     "Q nCols=129 not 128-aligned"),
    (256, 64, 1, 6144, 6144, 128, 256, 128, _F, _BF, 1, 3,
     "K nCols=64 not 128-aligned"),
    (256, 129, 3, 6144, 6144, 128, 256, 128, _F, _BF, 1, 3, "gate nCols=129 > 128 cap"),
]


@pytest.mark.parametrize(
    "rows,n_cols,part,hidden,w_hidden,gamma_dim,rope_rows,rope_dim,rope_dtype,"
    "x_dtype,batch,x_rank,desc", REJECT_CASES)
def test_qkv_part_rmsnorm_rope_reject(
        rows, n_cols, part, hidden, w_hidden, gamma_dim, rope_rows, rope_dim,
        rope_dtype, x_dtype, batch, x_rank, desc):
    if not _get_device():
        return

    torch.manual_seed(20261217)
    x_shape = (batch, rows, hidden) if x_rank == 3 else (rows, hidden)
    x = torch.zeros(x_shape, dtype=x_dtype)
    weight = torch.zeros(n_cols, w_hidden, dtype=torch.bfloat16)
    gamma = torch.zeros(gamma_dim, dtype=torch.bfloat16)
    rope = torch.zeros(rope_rows, rope_dim, dtype=rope_dtype)

    with pytest.raises((RuntimeError, AssertionError)):
        custom_ops.qkv_part_rmsnorm_rope_npu(
            x.npu(), weight.npu(), gamma.npu(), rope.npu(), part)
        torch.npu.synchronize()


# kMaxHeads 上限(heads=8193, nCols=1048704, 权重 12.9GB)：
# store_head 的 uint16 gap 回绕守卫。显存开销大，默认跳过。
@pytest.mark.skipif(os.getenv("QKVPART_TEST_HUGE") != "1",
                    reason="set QKVPART_TEST_HUGE=1 (needs ~13GB free HBM)")
def test_qkv_part_reject_heads_cap():
    if not _get_device():
        return

    rows = 4
    n_cols = 8193 * HEAD_DIM  # 1048704 > kMaxHeads * 128
    x = torch.zeros(1, rows, HIDDEN, dtype=torch.bfloat16)
    weight = torch.empty(n_cols, HIDDEN, dtype=torch.bfloat16)
    gamma = torch.zeros(HEAD_DIM, dtype=torch.bfloat16)
    rope = torch.zeros(rows, HEAD_DIM, dtype=torch.float32)

    with pytest.raises((RuntimeError, AssertionError)):
        custom_ops.qkv_part_rmsnorm_rope_npu(
            x.npu(), weight.npu(), gamma.npu(), rope.npu(), PART_Q)
        torch.npu.synchronize()
