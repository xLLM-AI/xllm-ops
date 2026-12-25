#!/usr/bin/env python3
"""16 条性能验收用例计时（Ascend 800T A3；无 NPU 时打印 SKIP 并退出 0）。

口径（任务书 §3.3）：
  单卡独占空闲：ASCEND_RT_VISIBLE_DEVICES=0；每例预热 15-20 次，测量 30-200 次；
  设备侧耗时取 torch_npu.profiler kernel_details.csv 的 Device Duration(us) 平均；
  基线为 vllm-ascend 在 A3 的线性注意力前端标准执行路径（perf/perf_cases.json 的 baseline_vllm_ascend_us）；
  核心特化档（6 条）：逐例 >= 18.0x 且档内均值 >= 22.0x；
  通用高吞吐档（10 条）：逐例 >= 4.0x 且档内均值 >= 6.5x。

用法：
  python bench_fused_gdn_conv_qkv_gate.py --package-dir <测试用例包> --warmup 20 --iters 100 --out perf_report.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import tempfile
from pathlib import Path

import numpy as np

INS = ("qkv", "conv_weight", "conv_cache", "cu_seqlens", "conv_read_indices", "conv_write_indices",
       "initial_state", "a", "b", "a_log", "dt_bias")


def _load_case(pkg: Path, case: dict):
    import torch
    t = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    base = pkg / "inputs" / case["case_name"]
    desc = {d["name"]: d for d in case["input_desc"]}
    tensors = {}
    for n in INS:
        d = desc[n]
        dt = d["data_type"]
        shape = d["shape"]
        p = base / f"{n}.bin"
        if dt == "bfloat16":
            u = np.fromfile(p, dtype=np.uint16)
            arr = torch.from_numpy(u.astype(np.int16)).view(torch.bfloat16).view(shape)
        elif dt == "int32":
            arr = torch.from_numpy(np.fromfile(p, dtype=np.int32)).view(shape)
        elif dt == "bool":
            arr = torch.from_numpy(np.fromfile(p, dtype=np.bool_)).view(shape)
        elif dt == "float32":
            arr = torch.from_numpy(np.fromfile(p, dtype=np.float32)).view(shape)
        else:
            arr = torch.from_numpy(np.fromfile(p, dtype=np.float16)).view(shape).to(torch.float16)
        if dt in ("bfloat16", "float16", "float32"):
            arr = arr.to(t[dt])
        tensors[n] = arr
    attrs = {a["name"]: a["value"] for a in case["attr_desc"]}
    return tensors, attrs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-dir", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("perf_report.json"))
    args = ap.parse_args()
    pkg = args.package_dir.resolve()
    perf = json.loads((pkg / "perf" / "perf_cases.json").read_text(encoding="utf-8"))["cases"]
    try:
        import torch
        import torch_npu  # noqa: F401
        import custom_ops
    except Exception as e:  # 无 NPU 环境
        print(f"SKIP: torch_npu/custom_ops not available ({e}). Run on Atlas 800T A3.")
        return 0

    gen = {c["case_name"]: c for c in
           json.loads((pkg / "inputs" / "case.generated.json").read_text(encoding="utf-8"))}
    out_rows = []
    for pc in perf:
        name = pc["case_name"]
        case = gen[name]
        tensors, attrs = _load_case(pkg, case)
        kd, vd = int(attrs["key_dim"]), int(attrs["value_dim"])
        gate = bool(attrs["compute_gate"])
        off = int(attrs["cache_col_offset"])
        npu = {k: v.npu() for k, v in tensors.items()}
        T = tensors["qkv"].shape[0]
        Hv = tensors["a"].shape[1]

        def run():
            custom_ops.fused_gdn_conv_qkv_gate_npu(
                npu["qkv"], npu["conv_weight"], npu["conv_cache"], npu["cu_seqlens"], npu["conv_read_indices"],
                npu["conv_write_indices"], npu["initial_state"], npu["a"], npu["b"], npu["a_log"], npu["dt_bias"],
                kd, vd, gate, off)

        for _ in range(args.warmup):
            run()
        torch.npu.synchronize()
        durs = []
        with tempfile.TemporaryDirectory() as td:
            prof = torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU],
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(td))
            with prof:
                for _ in range(args.iters):
                    run()
                torch.npu.synchronize()
            files = glob.glob(os.path.join(td, "**", "kernel_details.csv"), recursive=True)
            if files:
                with open(files[0], newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        if "fusedgdn" in row.get("Name", "").lower():
                            durs.append(float(row["Device Duration(us)"]))
        if not durs:
            print(f"{name}: WARN no kernel_details.csv records")
            continue
        avg = statistics.mean(durs)
        base = pc["baseline_vllm_ascend_us"]
        sp = base / avg
        th = pc["threshold"]
        row = {"case_name": name, "tier": pc["tier"], "dtype": pc["dtype"], "us": avg,
               "baseline_vllm_ascend_us": base, "speedup": sp,
               "per_case_min_speedup": th["per_case_min_speedup"],
               "pass_case": sp >= th["per_case_min_speedup"]}
        out_rows.append(row)
        print(f"{name} [{pc['tier']}]: {avg:.2f} us | baseline {base:.2f} us | x{sp:.2f} "
              f"(per-case >= {th['per_case_min_speedup']}x: {'PASS' if row['pass_case'] else 'FAIL'})")

    if out_rows:
        tiers = {}
        for tier in ("core", "general"):
            rs = [r for r in out_rows if r["tier"] == tier]
            if rs:
                mean_sp = statistics.mean(r["speedup"] for r in rs)
                req = 22.0 if tier == "core" else 6.5
                tiers[tier] = {"count": len(rs), "mean_speedup": mean_sp, "tier_mean_min_speedup": req,
                               "pass_tier_mean": mean_sp >= req, "pass_all_cases": all(r["pass_case"] for r in rs)}
        summary = {"tiers": tiers, "pass_all": all(v["pass_tier_mean"] and v["pass_all_cases"] for v in tiers.values())}
        args.out.write_text(json.dumps({"summary": summary, "cases": out_rows}, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        print("SUMMARY:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())