#!/usr/bin/env python3
"""Performance & memory bench for FusedGdnConvQkvGate (task book §3.3/§3.4).

Calls the installed ACLNN API directly through ctypes on the current torch_npu
stream (no per-iteration process/host overhead), then records device-side kernel
durations with torch_npu.profiler and averages the cumulative Device task time
per call over the measured iterations.

Usage:
  ASCEND_RT_VISIBLE_DEVICES=0 python3 bench_fused_gdn_conv_qkv_gate.py \
      --task-dir /workspace/task_package --out-dir /workspace/results/perf
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import glob
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu

try:
    import ml_dtypes
    _BF16_NP = np.dtype(ml_dtypes.bfloat16)
except ImportError:
    _BF16_NP = None

DEFAULT_TASK_DIR = Path("/workspace/task_package")
VENDOR_DIR = Path("/usr/local/Ascend/cann-9.2.2/opp/vendors/custom_xllm_math")

BASELINES_US = {
    "dec_b1_d4096": 260.64, "dec_b4_d4096": 305.77, "dec_b8_d4096": 356.40,
    "dec_b16_d4096": 439.43, "mtp_b4_w4_d4096": 346.32, "mtp_b16_w4_d4096": 482.00,
    "prefill_b1_t256": 378.11, "prefill_b1_t1024": 456.78,
    "prefill_b1_t1024_cont": 457.59, "prefill_b1_t2048": 620.30,
    "prefill_b1_t4096": 965.21, "varlen_b4_mixed": 1331.63,
    "varlen_b8_t2048": 2597.66, "tp1_d8192_t1024": 747.45,
    "stride_offset_t1024": 482.21, "fp16_b1_t1024": 457.31,
}
TIERS = {
    "core": {"cases": ["dec_b1_d4096", "dec_b4_d4096", "dec_b8_d4096", "dec_b16_d4096",
                       "mtp_b4_w4_d4096", "mtp_b16_w4_d4096"],
             "min_speedup": 18.0, "avg_speedup": 22.0},
    "general": {"cases": ["prefill_b1_t256", "prefill_b1_t1024", "prefill_b1_t1024_cont",
                          "prefill_b1_t2048", "prefill_b1_t4096", "varlen_b4_mixed",
                          "varlen_b8_t2048", "tp1_d8192_t1024", "stride_offset_t1024",
                          "fp16_b1_t1024"],
                "min_speedup": 4.0, "avg_speedup": 6.5},
}

ACL_DTYPE = {
    "bfloat16": (27, torch.bfloat16, 2),
    "float16": (1, torch.float16, 2),
    "float32": (0, torch.float32, 4),
    "int32": (3, torch.int32, 4),
    "bool": (12, torch.bool, 1),
}
ACL_FORMAT_ND = 2
INPUT_ORDER = ["qkv", "convWeight", "convCache", "cuSeqlens", "convReadIndices",
               "convWriteIndices", "initialState", "a", "b", "aLog", "dtBias"]
OUTPUT_ORDER = ["qOut", "kOut", "vOut", "gOut", "betaOut", "convCacheOut"]

OFFICIAL_TO_CANON_IN = {
    "qkv": "qkv", "conv_weight": "convWeight", "conv_cache": "convCache",
    "cu_seqlens": "cuSeqlens", "conv_read_indices": "convReadIndices",
    "conv_write_indices": "convWriteIndices", "initial_state": "initialState",
    "a": "a", "b": "b", "a_log": "aLog", "dt_bias": "dtBias",
}
CANON_TO_OFFICIAL_IN = {v: k for k, v in OFFICIAL_TO_CANON_IN.items()}
OFFICIAL_TO_CANON_OUT = {
    "q_out": "qOut", "k_out": "kOut", "v_out": "vOut",
    "g_out": "gOut", "beta_out": "betaOut", "conv_cache_out": "convCacheOut",
}


def case_category(name: str) -> str:
    if name in TIERS["core"]["cases"]:
        return "core"
    if name in TIERS["general"]["cases"]:
        return "general"
    return "other"


def derive_meta(case: dict) -> dict:
    if "meta" in case:
        meta = dict(case["meta"])
        meta.setdefault("dtype", next(d["data_type"] for d in case["input_desc"] if d["name"] == "qkv"))
        return meta
    attrs = {a["name"]: a["value"] for a in case["attr_desc"]}
    ins = {d["name"]: d for d in case["input_desc"]}
    qkv, weight, cache, a, reads = ins["qkv"], ins["conv_weight"], ins["conv_cache"], ins["a"], ins["conv_read_indices"]
    return {
        "dtype": qkv["data_type"],
        "num_tokens": int(qkv["shape"][0]),
        "num_seqs": int(reads["shape"][0]),
        "kernel_size": int(weight["shape"][0]),
        "key_dim": int(attrs["key_dim"]),
        "value_dim": int(attrs["value_dim"]),
        "num_value_heads": int(a["shape"][1]),
        "cache_hist": int(cache["shape"][1]),
        "cache_stride": int(cache["shape"][2]),
        "num_cache_slots": int(cache["shape"][0]),
        "cache_col_offset": int(attrs["cache_col_offset"]),
        "compute_gate": bool(attrs["compute_gate"]),
    }


def resolve_input_path(task_dir: Path, case: dict, desc: dict) -> Path:
    p = Path(desc["data_path"])
    if p.is_absolute():
        return p
    case_path = Path(case.get("case_path") or ".")
    cand = (task_dir / case_path / p).resolve()
    if cand.exists():
        return cand
    return (task_dir / p).resolve()


def load_npu_tensor(path: Path, dtype_name: str, shape, device="npu"):
    shape = tuple(int(x) for x in shape)
    numel = int(np.prod(shape)) if shape else 1
    if numel == 0:
        return torch.empty(shape, dtype=ACL_DTYPE[dtype_name][1], device=device)
    if dtype_name == "bfloat16":
        raw = np.fromfile(str(path), dtype=np.uint16)
        assert raw.size == numel, f"{path}: {raw.size} != {numel}"
        t = torch.from_numpy(raw.copy()).view(torch.bfloat16).reshape(shape)
    else:
        np_dt = {"float16": np.float16, "float32": np.float32,
                 "int32": np.int32, "bool": np.bool_}[dtype_name]
        raw = np.fromfile(str(path), dtype=np_dt)
        assert raw.size == numel, f"{path}: {raw.size} != {numel}"
        t = torch.from_numpy(raw.copy()).reshape(shape)
    return t.to(device)


class AclnnGate:
    def __init__(self):
        torch.npu.set_device(0)
        self.acl = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)
        self.nnop = ctypes.CDLL("libnnopbase.so", mode=ctypes.RTLD_GLOBAL)
        lib_path = VENDOR_DIR / "op_api/lib/libcust_opapi.so"
        self.op = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)

        self.nnop.aclCreateTensor.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_void_p,
        ]
        self.nnop.aclCreateTensor.restype = ctypes.c_void_p
        self.nnop.aclDestroyTensor.argtypes = [ctypes.c_void_p]
        self.nnop.aclDestroyTensor.restype = ctypes.c_int

        self.get_ws = self.op.aclnnFusedGdnConvQkvGateGetWorkspaceSize
        self.get_ws.restype = ctypes.c_int
        self.run = self.op.aclnnFusedGdnConvQkvGate
        self.run.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
        self.run.restype = ctypes.c_int
        self.stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)

    def create_handle(self, tensor: torch.Tensor, dtype_name: str):
        shape = list(tensor.shape)
        nd = len(shape)
        dims = (ctypes.c_int64 * nd)(*shape) if nd else (ctypes.c_int64 * 1)(1)
        acl_dt = ACL_DTYPE[dtype_name][0]
        handle = self.nnop.aclCreateTensor(
            dims, nd, acl_dt, None, 0, ACL_FORMAT_ND, dims, nd,
            ctypes.c_void_p(tensor.data_ptr()))
        if not handle:
            raise RuntimeError(f"aclCreateTensor failed for {dtype_name} {shape}")
        return handle

    def destroy(self, handle):
        self.nnop.aclDestroyTensor(handle)


def build_case_inputs(task_dir: Path, case: dict):
    meta = derive_meta(case)
    dtype_name = meta["dtype"]
    tensors = {}
    for desc in case["input_desc"]:
        canon = OFFICIAL_TO_CANON_IN.get(desc["name"], desc["name"])
        tensors[canon] = load_npu_tensor(resolve_input_path(task_dir, case, desc),
                                         desc["data_type"], desc["shape"])
    outs = {}
    for desc in case["output_desc"]:
        canon = OFFICIAL_TO_CANON_OUT.get(desc["name"], desc["name"])
        outs[canon] = torch.empty(tuple(desc["shape"]), dtype=ACL_DTYPE[dtype_name][1],
                                  device="npu")
    return tensors, outs


def make_callable(gate: AclnnGate, case: dict, tensors: dict, outs: dict):
    meta = derive_meta(case)
    dtype_name = meta["dtype"]
    handles_in = [gate.create_handle(tensors[name], name_dtype(case, name))
                  for name in INPUT_ORDER]
    handles_out = []
    for name in OUTPUT_ORDER:
        if name == "convCacheOut":
            # Same underlying storage as convCache (in-place alias), separate aclTensor handle.
            handles_out.append(gate.create_handle(tensors["convCache"], dtype_name))
        else:
            handles_out.append(gate.create_handle(outs[name], dtype_name))

    key_dim = int(meta["key_dim"])
    value_dim = int(meta["value_dim"])
    compute_gate = bool(meta["compute_gate"])
    col_offset = int(meta["cache_col_offset"])

    get_ws = gate.get_ws
    run = gate.run
    stream = gate.stream

    ws_size = ctypes.c_uint64(0)
    executor = ctypes.c_void_p()
    args = [ctypes.c_void_p(h) for h in handles_in] + [
        ctypes.c_int64(key_dim), ctypes.c_int64(value_dim), ctypes.c_bool(compute_gate),
        ctypes.c_int64(col_offset),
    ] + [ctypes.c_void_p(h) for h in handles_out] + [
        ctypes.byref(ws_size), ctypes.byref(executor)
    ]
    st = get_ws(*args)
    if st != 0:
        raise RuntimeError(f"GetWorkspaceSize failed: {st}")
    workspace = torch.empty(max(1, int(ws_size.value)), dtype=torch.uint8, device="npu")
    ws_ptr = ctypes.c_void_p(workspace.data_ptr())

    state = {"ws": int(ws_size.value)}

    def launch_once():
        ex = ctypes.c_void_p()
        ws_local = ctypes.c_uint64(0)
        a = [ctypes.c_void_p(h) for h in handles_in] + [
            ctypes.c_int64(key_dim), ctypes.c_int64(value_dim), ctypes.c_bool(compute_gate),
            ctypes.c_int64(col_offset),
        ] + [ctypes.c_void_p(h) for h in handles_out] + [
            ctypes.byref(ws_local), ctypes.byref(ex)
        ]
        s1 = get_ws(*a)
        if s1 != 0:
            raise RuntimeError(f"GetWorkspaceSize failed in loop: {s1}")
        s2 = run(ws_ptr, ctypes.c_uint64(ws_local.value), ex, stream)
        if s2 != 0:
            raise RuntimeError(f"aclnn run failed: {s2}")
        return s2

    return launch_once, state, handles_in, handles_out


def name_dtype(meta_or_case, name):
    # lightweight mapper for input dtypes as in case.json
    if isinstance(meta_or_case, dict) and "input_desc" in meta_or_case:
        wanted = CANON_TO_OFFICIAL_IN.get(name, name)
        for d in meta_or_case["input_desc"]:
            if d["name"] == wanted:
                return d["data_type"]
    meta = meta_or_case
    if name in ("cuSeqlens", "convReadIndices", "convWriteIndices"):
        return "int32"
    if name == "initialState":
        return "bool"
    if name in ("aLog", "dtBias"):
        return "float32"
    return meta["dtype"]


def parse_kernel_details(prof_root: Path, iters: int):
    files = glob.glob(str(prof_root / "**/kernel_details.csv"), recursive=True)
    if not files:
        raise RuntimeError(f"kernel_details.csv not found under {prof_root}")
    rows = []
    total_us = 0.0
    with open(files[0], newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("Name") or row.get("name") or ""
            if "fusedgdnconvqkvgate" not in name.lower().replace("_", ""):
                continue
            dur_key = None
            for k in row:
                if k.replace(" ", "").lower() in ("duration(us)", "duration_us", "deviceduration(us)"):
                    dur_key = k
                    break
            if dur_key is None:
                raise RuntimeError(f"no duration column in {row.keys()}")
            try:
                dur = float(str(row[dur_key]).strip())
            except ValueError:
                continue
            rows.append((name, dur))
            total_us += dur
    return {"kernel_rows": len(rows), "total_us": total_us,
            "avg_us": total_us / iters if iters else float("inf"),
            "names": sorted(set(n for n, _ in rows)), "csv": files[0]}


def compute_memory_bytes(case: dict, workspace_bytes: int):
    def numel(shape):
        p = 1
        for d in shape:
            p *= int(d)
        return p

    in_bytes = sum(numel(d["shape"]) * { "bfloat16": 2, "float16": 2, "float32": 4,
                                         "int32": 4, "bool": 1}[d["data_type"]]
                   for d in case["input_desc"])
    out_bytes = sum(numel(d["shape"]) * { "bfloat16": 2, "float16": 2, "float32": 4,
                                          "int32": 4, "bool": 1}[d["data_type"]]
                    for d in case["output_desc"])
    # conv_cache_out aliases conv_cache storage, so unique allocated bytes exclude one copy.
    cache_desc = [d for d in case["input_desc"]
                  if d["name"] in ("convCache", "conv_cache")][0]
    cache_bytes = numel(cache_desc["shape"]) * {"bfloat16": 2, "float16": 2, "float32": 4}[cache_desc["data_type"]]
    return {
        "input_bytes": in_bytes,
        "output_bytes": out_bytes,
        "workspace_bytes": workspace_bytes,
        "unique_device_bytes_excl_alias": in_bytes + out_bytes - cache_bytes + workspace_bytes,
        "conv_cache_shared_bytes": cache_bytes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", default=str(DEFAULT_TASK_DIR))
    ap.add_argument("--out-dir", default="/workspace/results/perf")
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--profile-dir", default="/workspace/scratch/perf_profiles")
    ap.add_argument("--keep-profiles", action="store_true")
    args = ap.parse_args()

    task_dir = Path(args.task_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prof_base = Path(args.profile_dir)
    if prof_base.exists() and not args.keep_profiles:
        shutil.rmtree(prof_base)
    prof_base.mkdir(parents=True, exist_ok=True)

    cases = json.loads((task_dir / "case.json").read_text())
    perf_cases = [c for c in cases if c.get("performance") or c["case_name"] in BASELINES_US]
    if args.cases:
        perf_cases = [c for c in perf_cases if c["case_name"] in set(args.cases)]
    gate = AclnnGate()
    report = {"suite": "performance", "env": {
        "ASCEND_RT_VISIBLE_DEVICES": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "device": str(torch.npu.get_device_name(0)),
        "torch": torch.__version__, "torch_npu": torch_npu.__version__,
    }, "cases": [], "memory": {}}

    for case in perf_cases:
        name = case["case_name"]
        meta = derive_meta(case)
        tensors, outs = build_case_inputs(task_dir, case)
        launch, state, h_in, h_out = make_callable(gate, case, tensors, outs)

        # warmup
        for _ in range(args.warmup):
            launch()
        torch.npu.synchronize()

        iters = args.iters if args.iters else (200 if name in TIERS["core"]["cases"] else 100)
        prof_dir = prof_base / name
        if prof_dir.exists():
            shutil.rmtree(prof_dir)
        prof_dir.mkdir(parents=True, exist_ok=True)

        # Run profiled iterations
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(prof_dir)),
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
            ),
        ) as prof:
            for _ in range(iters):
                launch()
            torch.npu.synchronize()

        timing = parse_kernel_details(prof_dir, iters)
        baseline = BASELINES_US[name]
        speedup = baseline / timing["avg_us"] if timing["avg_us"] > 0 else float("inf")
        total = timing["total_us"]
        entry = {
            "case": name, "category": case.get("category") or case_category(name), "dtype": meta["dtype"],
            "baseline_us": baseline, "iters": iters, "warmup": args.warmup,
            "device_total_us": total, "avg_us": timing["avg_us"],
            "speedup": speedup, "kernel_rows": timing["kernel_rows"],
            "kernel_names": timing["names"],
            "workspace_bytes": state["ws"],
        }
        entry["memory"] = compute_memory_bytes(case, state["ws"])
        report["memory"][name] = entry["memory"]
        report["cases"].append(entry)
        print(f"{name:<24} avg={timing['avg_us']:8.2f} us  baseline={baseline:8.2f}  "
              f"speedup={speedup:6.2f}x  rows={timing['kernel_rows']}/{iters}  ws={state['ws']}")

        for h in h_in + h_out:
            gate.destroy(h)
        del tensors, outs, launch
        torch.npu.empty_cache()

    # tier summaries (only meaningful when all cases in tier measured)
    summaries = {}
    all_ok = True
    for tier, cfg in TIERS.items():
        entries = [e for e in report["cases"] if e["case"] in cfg["cases"]]
        if not entries:
            continue
        min_sp = min(e["speedup"] for e in entries)
        avg_sp = sum(e["speedup"] for e in entries) / len(entries)
        passed = (len(entries) == len(cfg["cases"]) and min_sp >= cfg["min_speedup"]
                  and avg_sp >= cfg["avg_speedup"])
        summaries[tier] = {"count": len(entries), "expected": len(cfg["cases"]),
                           "min_speedup": min_sp, "avg_speedup": avg_sp,
                           "required_min": cfg["min_speedup"],
                           "required_avg": cfg["avg_speedup"], "passed": passed}
        all_ok = all_ok and passed
        print(f"tier {tier}: n={len(entries)}/{len(cfg['cases'])} min={min_sp:.2f}x "
              f"(req {cfg['min_speedup']}x) avg={avg_sp:.2f}x (req {cfg['avg_speedup']}x) "
              f"-> {'PASS' if passed else 'FAIL'}")
    report["tier_summary"] = summaries
    report["all_tiers_passed"] = all_ok
    (out_dir / "perf_report.json").write_text(json.dumps(report, indent=1))
    print(f"performance all_tiers_passed={all_ok}, report={out_dir/'perf_report.json'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
