#!/usr/bin/env python3
"""16 条性能验收用例计时（Ascend 800T A3；无 NPU 时打印 SKIP 并退出 0）。

口径（任务书 §3.3）：
  单卡独占空闲：ASCEND_RT_VISIBLE_DEVICES=0；每例预热 15-20 次，测量 30-200 次；
  设备侧耗时取 torch_npu.profiler kernel_details.csv 的 Device Duration(us) 平均；
  与该例 baseline_torch_npu_us / baseline_vllm_ascend_us 对比：
    vs torch_npu     逐例 >= 4.5x 且 16 例均值 >= 6.0x
    vs vllm-ascend   逐例 >= 1.50x 且均值 >= 1.80x

用法：
  python bench_fused_gated_inject_group_rms_norm.py --package-dir <测试用例包> \
      --warmup 20 --iters 100 --out perf_report.json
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


def _load_case(pkg: Path, case_dir: Path, desc: dict, dt: str):
    import torch
    t = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dt]
    out = {}
    for n in ("residual", "output", "gate", "weight"):
        if dt == "bfloat16":
            u = np.fromfile(case_dir / f"{n}.bin", dtype=np.uint16)
            out[n] = torch.from_numpy(u.astype(np.int16)).view(torch.bfloat16).view(desc[n]["shape"]).to(t)
        else:
            a = np.fromfile(case_dir / f"{n}.bin", dtype=np.float32 if dt == "float32" else np.float16)
            out[n] = torch.from_numpy(np.ascontiguousarray(a)).view(desc[n]["shape"]).to(t)
    return out, desc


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

    # 用例描述从 inputs/case.generated.json 取（perf_cases.json 只带 T/H/G/dtype/基线/eps）
    gen = {c["case_name"]: c for c in
           json.loads((pkg / "inputs" / "case.generated.json").read_text(encoding="utf-8"))}
    out_rows = []
    for pc in perf:
        name = pc["case_name"]
        gc = gen[name]
        desc = {d["name"]: d for d in gc["input_desc"]}
        dt = gc["output_desc"][0]["data_type"]
        tensors = _load_case(pkg, pkg / "inputs" / name, desc, dt)[0]
        eps = float(next(a["value"] for a in gc["attr_desc"] if a["name"] == "epsilon"))
        add = bool(next(a["value"] for a in gc["attr_desc"] if a["name"] == "add_gamma_offset"))
        args_npu = [tensors[n].npu() for n in ("residual", "output", "gate", "weight")]

        def run():
            custom_ops.fused_gated_inject_group_rms_norm_npu(*args_npu, eps, add)

        for _ in range(args.warmup):
            run()
        torch.npu.synchronize()
        with tempfile.TemporaryDirectory() as td:
            prof = torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU],
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(td))
            with prof:
                for _ in range(args.iters):
                    run()
                torch.npu.synchronize()
            files = glob.glob(os.path.join(td, "**", "kernel_details.csv"), recursive=True)
            durs = []
            if files:
                with open(files[0], newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        if "fusedgatedinject" in row.get("Name", "").lower():
                            durs.append(float(row["Device Duration(us)"]))
        if not durs:
            print(f"{name}: WARN no kernel_details.csv records")
            continue
        avg = statistics.mean(durs)
        row = {"case_name": name, "dtype": dt, "us": avg,
               "vs_torch_npu": pc["baseline_torch_npu_us"] / avg,
               "vs_vllm_ascend": pc["baseline_vllm_ascend_us"] / avg,
               "pass_vs_torch": pc["baseline_torch_npu_us"] / avg >= 4.5,
               "pass_vs_vllm": pc["baseline_vllm_ascend_us"] / avg >= 1.50}
        out_rows.append(row)
        print(f"{name}: {avg:.2f} us | vs torch_npu x{row['vs_torch_npu']:.2f} | vs vllm-ascend x{row['vs_vllm_ascend']:.2f}")

    if out_rows:
        summary = {"mean_vs_torch_npu": statistics.mean(r["vs_torch_npu"] for r in out_rows),
                   "mean_vs_vllm_ascend": statistics.mean(r["vs_vllm_ascend"] for r in out_rows),
                   "pass_all_vs_torch": all(r["pass_vs_torch"] for r in out_rows),
                   "pass_all_vs_vllm": all(r["pass_vs_vllm"] for r in out_rows)}
        args.out.write_text(json.dumps({"summary": summary, "cases": out_rows}, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        print("SUMMARY:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())