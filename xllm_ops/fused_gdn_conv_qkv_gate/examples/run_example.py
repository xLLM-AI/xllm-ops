# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Minimal example of calling FusedGdnConvQkvGate via custom_ops."""
import torch
import torch_npu  # noqa: F401
import custom_ops


def main():
    device = "npu:0"
    dtype = torch.bfloat16
    num_tokens, key_dim, value_dim, num_v_heads = 8, 1024, 2048, 16
    conv_dim = 2 * key_dim + value_dim
    kernel_size, cache_hist, num_slots, stride, col_off = 4, 3, 8, conv_dim, 0

    qkv = torch.randn(num_tokens, conv_dim, dtype=dtype, device=device)
    conv_weight = torch.randn(kernel_size, conv_dim, dtype=dtype, device=device)
    conv_cache = torch.randn(num_slots, cache_hist, stride, dtype=dtype, device=device)
    cu_seqlens = torch.tensor([0, 3, 8], dtype=torch.int32, device=device)
    read_idx = torch.tensor([0, 1], dtype=torch.int32, device=device)
    write_idx = torch.tensor([2, 3], dtype=torch.int32, device=device)
    initial_state = torch.tensor([True, True], dtype=torch.bool, device=device)
    a = torch.randn(num_tokens, num_v_heads, dtype=dtype, device=device)
    b = torch.randn(num_tokens, num_v_heads, dtype=dtype, device=device)
    a_log = torch.randn(num_v_heads, dtype=torch.float32, device=device)
    dt_bias = torch.randn(num_v_heads, dtype=torch.float32, device=device)

    q, k, v, g, beta, cache_out = custom_ops.fused_gdn_conv_qkv_gate_npu(
        qkv, conv_weight, conv_cache, cu_seqlens, read_idx, write_idx,
        initial_state, a, b, a_log, dt_bias,
        key_dim=key_dim, value_dim=value_dim, compute_gate=True, cache_col_offset=col_off)
    torch.npu.synchronize()
    print("q", tuple(q.shape), "k", tuple(k.shape), "v", tuple(v.shape))
    print("g", tuple(g.shape), "beta", tuple(beta.shape), "cache_out", tuple(cache_out.shape))


if __name__ == "__main__":
    main()
