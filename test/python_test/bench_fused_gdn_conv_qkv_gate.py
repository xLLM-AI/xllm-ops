"""Ascend 910_93 benchmark & msprof driver for FusedGdnConvQkvGate."""
import argparse
import time
import torch
import torch_npu  # noqa: F401
import custom_ops


def build_inputs(batch: int, seq_len: int, key_dim: int, value_dim: int, K: int, Hv: int, dtype):
    T = batch * seq_len
    D = 2 * key_dim + value_dim
    qkv = (torch.randn(T, D) * 0.5).to(dtype).npu()
    w = (torch.randn(K, D) * 0.3).to(dtype).npu()
    cache = (torch.randn(max(batch + 4, 32), K - 1, D) * 0.5).to(dtype).npu()
    cu = torch.arange(0, T + 1, seq_len, dtype=torch.int32).npu()
    idx = torch.arange(batch, dtype=torch.int32).npu()
    init_s = torch.ones(batch, dtype=torch.bool).npu()
    a = (torch.randn(T, Hv) * 0.5).to(dtype).npu()
    b = (torch.randn(T, Hv) * 0.5).to(dtype).npu()
    a_log = (torch.randn(Hv) * 0.3 - 1.0).to(torch.float32).npu()
    dt_bias = (torch.randn(Hv) * 0.2).to(torch.float32).npu()
    return qkv, w, cache, cu, idx, idx, init_s, a, b, a_log, dt_bias


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=1)
    p.add_argument("--key-dim", type=int, default=1024)
    p.add_argument("--value-dim", type=int, default=2048)
    p.add_argument("--kernel-size", type=int, default=4)
    p.add_argument("--hv", type=int, default=16)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--profile-only", action="store_true")
    args = p.parse_args()

    dt_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dt_map[args.dtype]
    inps = build_inputs(args.batch, args.seq_len, args.key_dim, args.value_dim, args.kernel_size, args.hv, dtype)

    for _ in range(args.warmup):
        custom_ops.fused_gdn_conv_qkv_gate_npu(*inps, args.key_dim, args.value_dim, True, 0, True)
    torch.npu.synchronize()

    if args.profile_only:
        for _ in range(args.iters):
            custom_ops.fused_gdn_conv_qkv_gate_npu(*inps, args.key_dim, args.value_dim, True, 0, True)
        torch.npu.synchronize()
        return

    t0 = time.perf_counter()
    for _ in range(args.iters):
        custom_ops.fused_gdn_conv_qkv_gate_npu(*inps, args.key_dim, args.value_dim, True, 0, True)
    torch.npu.synchronize()
    us = (time.perf_counter() - t0) * 1e6 / args.iters
    print(f"FusedGdnConvQkvGate B={args.batch} L={args.seq_len} D={2*args.key_dim+args.value_dim} {args.dtype}: {us:.2f} us/iter (wall)")


if __name__ == "__main__":
    main()
