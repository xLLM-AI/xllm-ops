#!/usr/bin/env python3
"""FusedGatedInjectGroupRmsNorm 调用示例（A3 + torch_npu + 已注册 custom_ops）。

    residual : [..., H*G]   float16 / bfloat16 / float32
    output   : [..., G]
    gate     : [..., H]
    weight   : [H*G]
    -> normed, residual_out : 与 residual 同形状同 dtype（独立分配，不原地）

    residual_out = residual + gate[..., None] * output[..., None, :]
    normed       = residual_out * rsqrt(mean(residual_out^2, -1) + eps) * (weight + 1 if add_gamma_offset else weight)
"""
import torch
import torch_npu  # noqa: F401
import custom_ops


def main():
    device = "npu:0"
    T, H, G = 256, 4, 2560
    dtype = torch.bfloat16
    residual = torch.randn(T, H * G, dtype=dtype, device=device)
    output = torch.randn(T, G, dtype=dtype, device=device)
    gate = torch.randn(T, H, dtype=dtype, device=device)
    weight = torch.randn(H * G, dtype=dtype, device=device) * 0.5

    eps, add_gamma_offset = 1e-6, True
    normed, residual_out = custom_ops.fused_gated_inject_group_rms_norm_npu(
        residual, output, gate, weight, eps, add_gamma_offset)
    torch.npu.synchronize()
    print("normed      :", tuple(normed.shape), normed.dtype)
    print("residual_out:", tuple(residual_out.shape), residual_out.dtype)


if __name__ == "__main__":
    main()