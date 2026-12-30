"""CPU golden vs NPU test for grouped_matmul_weight_nz_qwen (bf16, NZ weight).

bf16 grouped matmul over a single FRACTAL_NZ-packed weight tensor, API-compatible
with the split_item=2 / group_type=0 form of aclnnGroupedMatmulWeightNz.

  Inputs
    x            bf16   (M, K)   ND. M = total tokens across groups.
    weight       bf16   (E, K, N) logical view of the NZ pack
                 (E, N/16, K/16, 16, 16), produced by npu_format_cast(w, 29).
    group_list   int64  (G,)     cumsum of per-group token counts when
                 group_list_type=0, per-group counts when 1.
  Output
    y            bf16   (M, N)

Group g owns rows [group_list[g-1], group_list[g]) of x (0-based end offsets) and
is multiplied by weight[g].

Dispatch: shapes with N % 16 == 0 (and total M <= 5 * 128) run the specialized
kernel (tiling key 1); everything else falls back to the profiling baseline
kernel inside the same op (tiling key 0), so no shape is left unsupported.
"""
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
custom_ops = pytest.importorskip("custom_ops")

try:
    torch_npu.npu.config.allow_internal_format = True  # allow FRACTAL_NZ tensors
except Exception:
    pass

E_EXPERTS = 64


def spread_experts(active, e=E_EXPERTS):
    return sorted({i * e // active for i in range(active)})


def spread_counts(active, rows, e=E_EXPERTS):
    idx = spread_experts(active, e)
    base, rem = divmod(rows, len(idx))
    counts = [0] * e
    for i, g in enumerate(idx):
        counts[g] = base + (1 if i < rem else 0)
    return counts


def golden(x, w, gl, group_list_type):
    counts = gl.tolist()
    if group_list_type == 0:
        counts = [counts[0]] + [counts[i] - counts[i - 1] for i in range(1, len(counts))]
    y = torch.zeros((x.shape[0], w.shape[2]), dtype=torch.bfloat16)
    prev = 0
    for g, c in enumerate(counts):
        if c <= 0:
            continue
        cur = prev + c
        y[prev:cur] = torch.matmul(x[prev:cur].float(), w[g].float()).to(torch.bfloat16)
        prev = cur
    return y


def make_tensors(counts, k, n, e=None):
    e = len(counts) if e is None else e
    rows = sum(counts)
    cnt = torch.zeros(e, dtype=torch.int64)
    cnt[:len(counts)] = torch.tensor(counts, dtype=torch.int64)
    w = (torch.randn(e, k, n) * 0.05).to(torch.bfloat16)
    x = (torch.randn(rows, k) * 0.05).to(torch.bfloat16)
    return x, w, cnt[:len(counts)]


# name, per-expert counts (len = G <= E), K, N, group_list_type, E
CASES = [
    # ---- Qwen kernel (tiling key 1): N % 16 == 0 and total M <= 640 ----
    ("K2048_N1024", spread_counts(16, 128), 2048, 1024, 0, E_EXPERTS),
    ("K512_N2048", spread_counts(16, 128), 512, 2048, 0, E_EXPERTS),
    ("N144", spread_counts(16, 128), 2048, 144, 0, E_EXPERTS),
    ("count_type", spread_counts(16, 128), 2048, 1024, 1, E_EXPERTS),
    # edge shapes: minimal K/N, single token M=1, non-16-aligned M tail
    ("min_K16_N16_M16", [16], 16, 16, 0, 4),
    ("single_token_M1", [1], 256, 128, 0, 4),
    ("m_tail_129", [129], 256, 256, 0, 4),
    # total M boundary: 640 stays on key 1
    ("M640_boundary", spread_counts(8, 640, 8), 512, 256, 0, 8),
    # N coverage: blockN selection (128/256), N tails, N limit
    ("N192_tail", spread_counts(4, 128, 8), 512, 192, 0, 8),
    ("N320_tail", spread_counts(4, 128, 8), 512, 320, 0, 8),
    ("N10240_limit", spread_counts(2, 32, 2), 16, 10240, 0, 2),
    # expert rows > baseM -> blockDimM > 1; 2-D (m, n) tiling tails
    ("expert_m_gt_baseM", [256, 256, 0, 0, 0, 0, 0, 0], 512, 256, 0, 8),
    ("tile_tail_2d", [200, 200, 0, 0, 0, 0, 0, 0], 256, 1024, 0, 8),
    # zero-count experts (leading / middle / trailing), G < E, uneven rows
    ("zero_experts", [0, 16, 0, 0, 8, 0], 512, 256, 0, 8),
    ("count_type_zeros", [0, 8, 0, 24, 0], 512, 256, 1, 8),
    ("group_list_lt_E", [8, 0, 16, 8], 512, 256, 0, E_EXPERTS),
    ("nonuniform_counts", [1, 3, 17, 5, 100, 2], 512, 256, 0, 8),
    # K not a power of two (still 16-aligned)
    ("K48", spread_counts(4, 128, 8), 48, 256, 0, 8),

    # ---- baseline fallback (tiling key 0): total M > 640 ----
    ("fallback_bigM", spread_counts(32, 1024), 2048, 1024, 0, E_EXPERTS),
    ("fallback_M641_boundary", spread_counts(8, 641, 8), 512, 256, 0, 8),
    ("fallback_count_type", spread_counts(8, 1024, 8), 512, 256, 1, 8),
    # single expert with 1024 rows: blockDimM = 8 > 5, baseline diagonal tiling
    ("fallback_single_expert_bigM", [1024], 512, 256, 0, 4),
    # single expert exactly one row over the key 1 boundary
    ("fallback_single_expert_M641", [641], 512, 256, 0, 4),
    ("fallback_N320_tail", spread_counts(8, 1024, 8), 512, 320, 0, 8),
    ("fallback_K48", spread_counts(8, 1024, 8), 48, 256, 0, 8),
    ("fallback_K16_min", spread_counts(4, 700, 8), 16, 256, 0, 8),
    ("fallback_N16_min", spread_counts(4, 700, 8), 256, 16, 0, 8),
    ("fallback_N10240_limit", spread_counts(2, 700, 2), 16, 10240, 0, 2),
    ("fallback_zero_experts", [0, 200, 0, 0, 500, 0], 512, 256, 0, 8),
    ("fallback_count_type_zeros", [0, 100, 0, 600, 0], 512, 256, 1, 8),
    ("fallback_group_list_lt_E", [300, 0, 400], 512, 256, 0, E_EXPERTS),
    ("fallback_nonuniform", [1, 3, 700, 5], 512, 256, 0, 8),
    ("fallback_large_M", spread_counts(32, 2048, 32), 512, 1024, 0, 32),
]


@pytest.mark.parametrize(
    "name, counts, k, n, glt, e",
    CASES,
    ids=[c[0] for c in CASES],
)
def test_grouped_matmul_weight_nz_qwen(name, counts, k, n, glt, e):
    x, w, cnt = make_tensors(counts, k, n, e)
    gl = torch.cumsum(cnt, 0) if glt == 0 else cnt

    w_nz = torch_npu.npu_format_cast(w.npu(), 29)
    y = custom_ops.grouped_matmul_weight_nz_qwen_npu(
        x.npu(), w_nz, gl.npu(), glt)

    ref = golden(x, w, gl, glt)
    assert tuple(y.shape) == (x.shape[0], n)
    err = (y.float().cpu() - ref.float()).abs().max().item()
    assert err <= 5e-3, f"{name}: max abs err {err:.4f}"


def test_reject_N_over_limit():
    e, k, n = 2, 16, 10256  # N_LIMIT = 10240
    x, w, cnt = make_tensors([16, 16], k, n, e)
    gl = torch.cumsum(cnt, 0)
    w_nz = torch_npu.npu_format_cast(w.npu(), 29)
    with pytest.raises(Exception):
        custom_ops.grouped_matmul_weight_nz_qwen_npu(
            x.npu(), w_nz, gl.npu(), 0)


def test_reject_group_list_longer_than_E():
    e, k, n = 4, 256, 128
    x, w, _ = make_tensors([8, 8, 8, 8], k, n, e)
    gl = torch.tensor([8, 16, 24, 32, 40], dtype=torch.int64)  # G=5 > E=4
    w_nz = torch_npu.npu_format_cast(w.npu(), 29)
    with pytest.raises(Exception):
        custom_ops.grouped_matmul_weight_nz_qwen_npu(
            x.npu(), w_nz, gl.npu(), 0)


def test_reject_weight_k_mismatch():
    e, k_x, k_w, n = 4, 512, 256, 128
    x = (torch.randn(16, k_x) * 0.05).to(torch.bfloat16)
    w = (torch.randn(e, k_w, n) * 0.05).to(torch.bfloat16)
    gl = torch.tensor([8, 16, 24, 32], dtype=torch.int64)
    w_nz = torch_npu.npu_format_cast(w.npu(), 29)
    with pytest.raises(Exception):
        custom_ops.grouped_matmul_weight_nz_qwen_npu(
            x.npu(), w_nz, gl.npu(), 0)
