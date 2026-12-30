"""Unit tests for FusedGatedInjectGroupRmsNorm Ascend C operator (910B / 910_93 / 950)."""
import pytest
import torch
import torch_npu  # noqa: F401
import custom_ops


def golden_fused_gated_inject_group_rms_norm(
    residual: torch.Tensor,
    output: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
    add_gamma_offset: bool = True,
):
    orig_dtype = residual.dtype
    S = gate.shape[-1]
    H = output.shape[-1]
    lead = residual.shape[:-1]
    r = residual.detach().cpu().to(torch.float64).reshape(*lead, S, H)
    o = output.detach().cpu().to(torch.float64).reshape(*lead, 1, H)
    g = gate.detach().cpu().to(torch.float64).reshape(*lead, S, 1)
    w = weight.detach().cpu().to(torch.float64).reshape(S, H)

    r_new = r + g * o
    inv_rms = torch.rsqrt((r_new * r_new).mean(dim=-1, keepdim=True) + float(epsilon))
    gamma = (1.0 + w) if add_gamma_offset else w
    normed = r_new * inv_rms * gamma
    return (
        normed.reshape(residual.shape).to(orig_dtype),
        r_new.reshape(residual.shape).to(orig_dtype),
    )


def _tol(dtype):
    if dtype == torch.bfloat16:
        return 2.0 ** -7, 1e-1
    if dtype == torch.float16:
        return 2.0 ** -8, 5e-2
    return 2.0 ** -13, 1e-2


def _assert_mixed_tol(actual: torch.Tensor, expected: torch.Tensor, dtype, name: str):
    rtol, max_abs_lim = _tol(dtype)
    a = actual.detach().cpu().to(torch.float64)
    e = expected.detach().cpu().to(torch.float64)
    diff = (a - e).abs()
    ok = diff <= (rtol + rtol * e.abs())
    ratio = ok.float().mean().item() if ok.numel() > 0 else 1.0
    max_abs = diff.max().item() if diff.numel() > 0 else 0.0
    assert ratio >= 0.99, f"{name}: matched_ratio={ratio:.6f} < 0.99 (max_abs={max_abs:.6g})"
    assert max_abs <= max_abs_lim, f"{name}: max_abs={max_abs:.6g} > {max_abs_lim}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "lead,S,H,add_gamma_offset",
    [
        ((1,), 4, 2560, True),
        ((16,), 4, 2560, True),
        ((128,), 4, 2560, False),
        ((2, 32), 4, 1536, True),
        ((2, 3, 4), 4, 256, True),  # 4D leading shape
        ((7,), 4, 333, True),
        ((4,), 4, 8192, True),   # Split-D path (zero workspace)
        ((1,), 1, 64, True),
        ((0,), 4, 2560, True),   # Empty batch
    ],
)
def test_fused_gated_inject_group_rms_norm_accuracy(dtype, lead, S, H, add_gamma_offset):
    torch.manual_seed(42)
    residual = (torch.randn(*lead, S * H) * 0.5).to(dtype).npu()
    output = (torch.randn(*lead, H) * 0.5).to(dtype).npu()
    gate = (torch.randn(*lead, S) * 0.5).to(dtype).npu()
    weight = (torch.randn(S * H) * 0.2).to(dtype).npu()

    normed_ref, res_ref = golden_fused_gated_inject_group_rms_norm(
        residual, output, gate, weight, epsilon=1e-6, add_gamma_offset=add_gamma_offset
    )
    normed, res_out = custom_ops.fused_gated_inject_group_rms_norm_npu(
        residual, output, gate, weight, epsilon=1e-6, add_gamma_offset=add_gamma_offset
    )
    torch.npu.synchronize()

    _assert_mixed_tol(normed, normed_ref, dtype, "normed")
    _assert_mixed_tol(res_out, res_ref, dtype, "residual_out")
