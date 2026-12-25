#!/usr/bin/env python3
"""FusedGdnConvQkvGate 调用示例（A3 + torch_npu + 已注册 custom_ops）。

    qkv         : [T, conv_dim]             bf16 / fp16 / fp32   (conv_dim = 2*key_dim + value_dim)
    conv_weight : [K, conv_dim]             同 qkv dtype
    conv_cache  : [slots, cache_hist, stride] 同 qkv dtype（原地别名，随 conv_cache_out 传入同一张量）
    cu_seqlens  : [S+1] int32；conv_read_indices / conv_write_indices : [S] int32（-1 表示不读/不写）
    initialState: [S] bool
    a, b        : [T, Hv] 同 qkv dtype；a_log, dt_bias : [Hv] fp32
    -> q_out[T,key_dim], k_out[T,key_dim], v_out[T,value_dim], g_out[T,Hv], beta_out[T,Hv], conv_cache_out(=conv_cache)
"""
import torch
import torch_npu  # noqa: F401
import custom_ops


def main():
    device = "npu:0"
    dtype = torch.bfloat16
    T, S = 8, 2
    key_dim, value_dim, Hv = 1024, 2048, 16
    conv_dim = 2 * key_dim + value_dim
    K, cache_hist, cache_stride, slots = 4, 3, conv_dim, 32

    qkv = torch.randn(T, conv_dim, dtype=dtype, device=device)
    conv_weight = torch.randn(K, conv_dim, dtype=dtype, device=device) * 0.5
    conv_cache = torch.randn(slots, cache_hist, cache_stride, dtype=dtype, device=device)
    cu_seqlens = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
    read_idx = torch.tensor([3, 7], dtype=torch.int32, device=device)
    write_idx = torch.tensor([3, 9], dtype=torch.int32, device=device)  # 第 1 条原地（r==w）
    initial_state = torch.tensor([True, True], dtype=torch.bool, device=device)
    a = torch.randn(T, Hv, dtype=dtype, device=device)
    b = torch.randn(T, Hv, dtype=dtype, device=device)
    a_log = torch.randn(Hv, dtype=torch.float32, device=device)
    dt_bias = torch.randn(Hv, dtype=torch.float32, device=device)

    outs = custom_ops.fused_gdn_conv_qkv_gate_npu(
        qkv, conv_weight, conv_cache, cu_seqlens, read_idx, write_idx, initial_state,
        a, b, a_log, dt_bias, key_dim, value_dim, True, 0)
    torch.npu.synchronize()
    names = ("q_out", "k_out", "v_out", "g_out", "beta_out", "conv_cache_out")
    for n, o in zip(names, outs):
        print(f"{n:15s}: {tuple(o.shape)} {o.dtype}")


if __name__ == "__main__":
    main()