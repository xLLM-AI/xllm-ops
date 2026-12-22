#!/usr/bin/env python3
"""Minimal example: call aclnnFusedGdnConvQkvGate via ctypes on torch_npu tensors."""
import os
import sys

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import gdn_op  # noqa: E402


def main():
    dev = "npu"
    dtype = torch.bfloat16
    T, kd, vd, hv, K, H, W, off = 1, 1024, 2048, 16, 4, 3, 4096, 0
    C = 2 * kd + vd
    qkv = torch.randn(T, C, dtype=dtype, device=dev)
    conv_weight = torch.randn(K, C, dtype=dtype, device=dev)
    conv_cache = torch.randn(4, H, W, dtype=dtype, device=dev)
    cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=dev)
    read_idx = torch.tensor([0], dtype=torch.int32, device=dev)
    write_idx = torch.tensor([1], dtype=torch.int32, device=dev)
    initial_state = torch.tensor([True], dtype=torch.bool, device=dev)
    a = torch.randn(T, hv, dtype=dtype, device=dev)
    b = torch.randn(T, hv, dtype=dtype, device=dev)
    a_log = torch.randn(hv, dtype=torch.float32, device=dev)
    dt_bias = torch.randn(hv, dtype=torch.float32, device=dev)

    out = gdn_op.run_op(qkv, conv_weight, conv_cache, cu_seqlens, read_idx, write_idx,
                        initial_state, a, b, a_log, dt_bias, kd, vd,
                        compute_gate=True, cache_col_offset=off)
    torch.npu.synchronize()
    print("workspace_size =", out["workspace_size"])
    print("q_out", tuple(out["q_out"].shape), out["q_out"].dtype)
    print("conv_cache_out aliases conv_cache:", out["conv_cache_out"] is conv_cache)


if __name__ == "__main__":
    main()
