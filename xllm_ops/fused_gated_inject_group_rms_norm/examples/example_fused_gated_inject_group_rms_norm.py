#!/usr/bin/env python3
"""Minimal runnable usage example for FusedGatedInjectGroupRmsNorm on Ascend Atlas 800T A3.

Prerequisites:
    source /usr/local/Ascend/cann-9.1.0/bin/setenv.bash
    source /usr/local/Ascend/cann-9.1.0/opp/vendors/custom_xllm_math/bin/set_env.bash
    cd test/python_test && bash build_and_run.sh
"""

import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "test" / "python_test"))
import custom_ops  # noqa: E402


def main() -> None:
    torch.manual_seed(7)
    device = torch.device("npu:0")
    dtype = torch.bfloat16

    # Example: Prefill T=1024, S=4 streams, non-power-of-two group_size G=2560 (width=10240)
    num_tokens, num_streams, group_size = 1024, 4, 2560
    width = num_streams * group_size

    residual = torch.randn(num_tokens, width, dtype=dtype, device=device)
    output = torch.randn(num_tokens, group_size, dtype=dtype, device=device)
    gate = torch.randn(num_tokens, num_streams, dtype=dtype, device=device)
    weight = torch.randn(width, dtype=dtype, device=device) * 0.5

    normed, residual_out = custom_ops.fused_gated_inject_group_rms_norm_npu(
        residual=residual,
        output=output,
        gate=gate,
        weight=weight,
        epsilon=1e-6,
        add_gamma_offset=True,
    )
    torch.npu.synchronize()

    print(
        f"FusedGatedInjectGroupRmsNorm OK | normed={tuple(normed.shape)}, "
        f"residual_out={tuple(residual_out.shape)}, dtype={normed.dtype}"
    )


if __name__ == "__main__":
    main()
