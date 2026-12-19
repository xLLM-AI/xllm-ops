#!/usr/bin/env python3
"""Performance measurement for FusedGdnConvQkvGate using torch_npu.profiler Text export."""
import argparse
import csv
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch_npu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gdn_op  # noqa: E402
import check_case as cc  # noqa: E402

TASKBOOK = cc.TASKBOOK
DTYPE_MAP = {
    "bfloat16": None, "float16": np.float16, "float32": np.float32,
    "int32": np.int32, "bool": np.bool_,
}
TORCH_DT = {
    "float16": torch.float16, "float32": torch.float32,
    "int32": torch.int32, "bool": torch.bool,
}


def load_inputs(entry):
    tensors = []
    names = ["qkv", "conv_weight", "conv_cache", "cu_seqlens", "conv_read_indices",
             "conv_write_indices", "initial_state", "a", "b", "a_log", "dt_bias"]
    for name in names:
        it = entry["inputs"][name]
        path = cc.resolve_path(it["path"])
        if it["dtype"] == "bfloat16":
            raw = np.fromfile(path, dtype=np.uint16).reshape(it["shape"])
            t = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16)
        else:
            arr = np.fromfile(path, dtype=DTYPE_MAP[it["dtype"]]).reshape(it["shape"])
            t = torch.from_numpy(arr.copy()).to(TORCH_DT[it["dtype"]])
        tensors.append(t.npu())
    return tensors


def parse_kernel_details(prof_dir, kernel_name_filter=None):
    csvs = glob.glob(os.path.join(prof_dir, "**", "kernel_details.csv"), recursive=True)
    rows = []
    for f in csvs:
        with open(f) as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                rows.append(row)
    return rows, csvs


def bench_case(case_name, manifest_path, warmup, iters, prof_root, keep_profile=False):
    manifest = json.load(open(manifest_path))
    entry = next(c for c in manifest["cases"] if c["case_name"] == case_name)
    cfg = entry["config"]
    inputs = load_inputs(entry)
    num_tokens = sum(cfg["seq_lens"])
    hv = cfg["num_value_heads"]
    kd, vd = cfg["key_dim"], cfg["value_dim"]
    dt = inputs[0].dtype
    dev = inputs[0].device
    outs = (
        torch.empty((num_tokens, kd), dtype=dt, device=dev),
        torch.empty((num_tokens, kd), dtype=dt, device=dev),
        torch.empty((num_tokens, vd), dtype=dt, device=dev),
        torch.empty((num_tokens, hv), dtype=dt, device=dev),
        torch.empty((num_tokens, hv), dtype=dt, device=dev),
    )
    args = (cfg["key_dim"], cfg["value_dim"], bool(cfg.get("compute_gate", True)),
            int(cfg.get("cache_col_offset", 0)))

    for _ in range(warmup):
        gdn_op.run_op(*inputs, *args, outputs=outs)
    torch.npu.synchronize()

    prof_dir = os.path.join(prof_root, case_name)
    if os.path.isdir(prof_dir):
        shutil.rmtree(prof_dir)
    os.makedirs(prof_dir, exist_ok=True)

    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
        export_type=torch_npu.profiler.ExportType.Text,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=exp_cfg,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir, analyse_flag=True),
    ) as prof:
        for _ in range(iters):
            gdn_op.run_op(*inputs, *args, outputs=outs)
        torch.npu.synchronize()

    rows, csvs = parse_kernel_details(prof_dir)
    if not rows:
        raise RuntimeError(f"no kernel_details.csv found in {prof_dir}")
    # Sum Duration(us) of device kernel tasks whose name matches our kernel.
    durs = []
    for row in rows:
        name = row.get("Name", "")
        if "FusedGdnConvQkvGate" in name or "fused_gdn_conv_qkv_gate" in name:
            d = row.get("Duration(us)")
            if d not in (None, "", "N/A"):
                durs.append(float(d))
    if not durs:
        sample = rows[:2]
        raise RuntimeError(f"no matching kernel rows; sample={sample}")
    avg = float(np.mean(durs))
    return {
        "case": case_name,
        "kernel_count": len(durs),
        "avg_us": avg,
        "min_us": float(np.min(durs)),
        "max_us": float(np.max(durs)),
        "iters": iters,
        "warmup": warmup,
        "csvs": csvs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--all-perf", action="store_true")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--prof-root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiler"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.manifest is None:
        args.manifest = cc.default_manifest()
    if args.all_perf:
        cases = ["dec_b1_d4096", "dec_b4_d4096", "dec_b8_d4096", "dec_b16_d4096",
                 "mtp_b4_w4_d4096", "mtp_b16_w4_d4096", "prefill_b1_t256", "prefill_b1_t1024",
                 "prefill_b1_t1024_cont", "prefill_b1_t2048", "prefill_b1_t4096", "varlen_b4_mixed",
                 "varlen_b8_t2048", "tp1_d8192_t1024", "stride_offset_t1024", "fp16_b1_t1024"]
    else:
        cases = args.cases
    results = []
    for c in cases:
        r = bench_case(c, args.manifest, args.warmup, args.iters, args.prof_root)
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    if args.out:
        json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
