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


def build_case(active, rows, k, n):
    idx = spread_experts(active)
    base, rem = divmod(rows, len(idx))
    counts = [base + (1 if i < rem else 0) for i in range(len(idx))]
    pairs = list(zip(idx, counts))
    cnt = torch.tensor([dict(pairs).get(g, 0) for g in range(E_EXPERTS)],
                       dtype=torch.int64)
    w = (torch.randn(E_EXPERTS, k, n) * 0.05).to(torch.bfloat16)
    x = (torch.randn(rows, k) * 0.05).to(torch.bfloat16)
    return x, w, cnt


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


# name, active experts, rows, K, N, group_list_type
CASES = [
    ("K2048_N1024", 16, 128, 2048, 1024, 0),   # covered
    ("K512_N2048", 16, 128, 512, 2048, 0),     # covered
    ("N144", 16, 128, 2048, 144, 0),           # covered, N not a multiple of 128
    ("count_type", 16, 128, 2048, 1024, 1),    # group_list holds counts
    ("fallback_bigM", 32, 1024, 2048, 1024, 0),
]


@pytest.mark.parametrize("name, active, rows, k, n, glt", CASES)
def test_grouped_matmul_weight_nz_qwen(name, active, rows, k, n, glt):
    x, w, cnt = build_case(active, rows, k, n)
    gl = torch.cumsum(cnt, 0) if glt == 0 else cnt

    w_nz = torch_npu.npu_format_cast(w.npu(), 29)
    y = custom_ops.grouped_matmul_weight_nz_qwen_npu(
        x.npu(), w_nz, gl.npu(), glt)

    ref = golden(x, w, gl, glt)
    assert tuple(y.shape) == (rows, n)
    err = (y.float().cpu() - ref.float()).abs().max().item()
    assert err <= 5e-3, f"{name}: max abs err {err:.4f}"
