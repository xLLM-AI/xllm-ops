#!/usr/bin/env python3
"""Minimal runnable usage example for FusedGdnConvQkvGate on Ascend Atlas 800T A3.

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

    # Example: Decode batch B=4, seq_len=1, D=4096 (key_dim=1024, value_dim=2048), K=4, Hv=16
    batch_size = 4
    total_tokens = batch_size
    key_dim, value_dim, kernel_size, num_v_heads = 1024, 2048, 4, 16
    conv_dim = 2 * key_dim + value_dim
    num_slots, cache_hist, cache_stride = 32, kernel_size - 1, conv_dim

    qkv = torch.randn(total_tokens, conv_dim, dtype=dtype, device=device) * 0.5
    conv_weight = torch.randn(kernel_size, conv_dim, dtype=dtype, device=device) * 0.5
    conv_cache = torch.randn(num_slots, cache_hist, cache_stride, dtype=dtype, device=device) * 0.5
    cu_seqlens = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device)
    conv_read_indices = torch.tensor([0, 3, 7, 11], dtype=torch.int32, device=device)
    conv_write_indices = torch.tensor([0, 3, 7, 11], dtype=torch.int32, device=device)  # in-place slot update
    initial_state = torch.ones(batch_size, dtype=torch.bool, device=device)
    a = torch.randn(total_tokens, num_v_heads, dtype=dtype, device=device) * 0.5
    b = torch.randn(total_tokens, num_v_heads, dtype=dtype, device=device) * 0.5
    a_log = torch.randn(num_v_heads, dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn(num_v_heads, dtype=torch.float32, device=device) * 0.5

    q_out, k_out, v_out, g_out, beta_out, conv_cache_out = custom_ops.fused_gdn_conv_qkv_gate_npu(
        qkv=qkv,
        conv_weight=conv_weight,
        conv_cache=conv_cache,
        cu_seqlens=cu_seqlens,
        conv_read_indices=conv_read_indices,
        conv_write_indices=conv_write_indices,
        initial_state=initial_state,
        a=a,
        b=b,
        a_log=a_log,
        dt_bias=dt_bias,
        key_dim=key_dim,
        value_dim=value_dim,
        compute_gate=True,
        cache_col_offset=0,
        inplace_cache=True,
    )
    torch.npu.synchronize()

    print(
        f"FusedGdnConvQkvGate OK | q={tuple(q_out.shape)}, k={tuple(k_out.shape)}, "
        f"v={tuple(v_out.shape)}, g={tuple(g_out.shape)}, beta={tuple(beta_out.shape)}, "
        f"cache_alias={conv_cache_out.data_ptr() == conv_cache.data_ptr()}"
    )


if __name__ == "__main__":
    main()
