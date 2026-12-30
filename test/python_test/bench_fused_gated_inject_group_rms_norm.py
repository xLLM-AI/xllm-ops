"""Ascend 910_93 benchmark & msprof driver for FusedGatedInjectGroupRmsNorm."""
import argparse
import time
import torch
import torch_npu  # noqa: F401
import custom_ops


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--streams", type=int, default=4)
    p.add_argument("--group-size", type=int, default=2560)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--profile-only", action="store_true")
    args = p.parse_args()

    dt_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dt_map[args.dtype]
    T, S, H = args.tokens, args.streams, args.group_size

    residual = (torch.randn(T, S * H) * 0.5).to(dtype).npu()
    output = (torch.randn(T, H) * 0.5).to(dtype).npu()
    gate = (torch.randn(T, S) * 0.5).to(dtype).npu()
    weight = (torch.randn(S * H) * 0.2).to(dtype).npu()

    for _ in range(args.warmup):
        custom_ops.fused_gated_inject_group_rms_norm_npu(residual, output, gate, weight, 1e-6, True)
    torch.npu.synchronize()

    if args.profile_only:
        for _ in range(args.iters):
            custom_ops.fused_gated_inject_group_rms_norm_npu(residual, output, gate, weight, 1e-6, True)
        torch.npu.synchronize()
        return

    t0 = time.perf_counter()
    for _ in range(args.iters):
        custom_ops.fused_gated_inject_group_rms_norm_npu(residual, output, gate, weight, 1e-6, True)
    torch.npu.synchronize()
    us = (time.perf_counter() - t0) * 1e6 / args.iters
    print(f"FusedGatedInjectGroupRmsNorm T={T} S={S} H={H} {args.dtype}: {us:.2f} us/iter (wall)")


if __name__ == "__main__":
    main()
