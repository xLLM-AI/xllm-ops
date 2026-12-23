#!/usr/bin/env python3
"""Self-validation driver for FusedGdnConvQkvGate.

Three test groups:
  precision : all cases in task_package/case.json (default 66), compare every
              output against task_package/golden using the task book §3.2
              mixed-tolerance formula; convCacheOut must match bit-exactly.
  edge      : computeGate=false, empty tensors (T==0 / B==0), L==0 sequence in
              batch, read==write cache isolation and invalid-argument rejection.
  perf      : timing harness is provided separately
              (bench_fused_gdn_conv_qkv_gate.py).

Usage:
  python3 test_fused_gdn_conv_qkv_gate.py --mode all --out-dir /workspace/results/selfcheck
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

try:
    import ml_dtypes
    _BF16 = ml_dtypes.bfloat16
except ImportError:  # pragma: no cover
    ml_dtypes = None
    _BF16 = None

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TASK_DIR = Path("/workspace/task_package")
DEFAULT_RUNNER = Path("/workspace/build/aclnn_gate_runner")

INPUT_ORDER = [
    "qkv", "convWeight", "convCache", "cuSeqlens", "convReadIndices",
    "convWriteIndices", "initialState", "a", "b", "aLog", "dtBias",
]
OUTPUT_ORDER = ["qOut", "kOut", "vOut", "gOut", "betaOut", "convCacheOut"]

# Official task_package/case.json uses snake_case names; the ACLNN runner uses
# the camelCase names from the operator interface contract.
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
CANON_TO_OFFICIAL_OUT = {v: k for k, v in OFFICIAL_TO_CANON_OUT.items()}

CORE_CASES = {
    "dec_b1_d4096", "dec_b4_d4096", "dec_b8_d4096", "dec_b16_d4096",
    "mtp_b4_w4_d4096", "mtp_b16_w4_d4096",
}
GENERAL_CASES = {
    "prefill_b1_t256", "prefill_b1_t1024", "prefill_b1_t1024_cont",
    "prefill_b1_t2048", "prefill_b1_t4096", "varlen_b4_mixed",
    "varlen_b8_t2048", "tp1_d8192_t1024", "stride_offset_t1024", "fp16_b1_t1024",
}
FIXED_CASES = CORE_CASES | GENERAL_CASES


def case_category(name: str) -> str:
    if name in CORE_CASES:
        return "core"
    if name in GENERAL_CASES:
        return "general"
    if name.startswith("random_"):
        return "random"
    return "combination"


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


def resolve_golden_path(task_dir: Path, case: dict, desc: dict) -> Path:
    gp = desc.get("golden_path")
    if gp:
        p = Path(gp)
        return p if p.is_absolute() else (task_dir / p).resolve()
    return task_dir / "golden" / case["case_name"] / (desc["name"] + ".bin")

# Task book §3.2: (rtol, atol, required_matched_ratio, max_abs_error_limit)
# max_abs_error_limit = max(fixed limit, 32 * ULP_at_one)
TOLERANCE = {
    "bfloat16": (2.0 ** -7, 2.0 ** -7, 0.99, max(1e-1, 32 * 2.0 ** -7)),
    "float16": (2.0 ** -8, 2.0 ** -8, 0.99, max(5e-2, 32 * 2.0 ** -10)),
    "float32": (2.0 ** -13, 2.0 ** -13, 0.99, max(1e-2, 32 * 2.0 ** -23)),
}
ELEM_SIZE = {"bfloat16": 2, "float16": 2, "float32": 4, "int32": 4, "bool": 1}


def np_dtype(name: str):
    name = name.lower()
    if name == "bfloat16":
        if _BF16 is None:
            raise RuntimeError("ml_dtypes is required for bfloat16")
        return np.dtype(_BF16)
    if name == "float16":
        return np.dtype(np.float16)
    if name == "float32":
        return np.dtype(np.float32)
    if name == "int32":
        return np.dtype(np.int32)
    if name == "bool":
        return np.dtype(np.bool_)
    raise ValueError(f"unsupported dtype: {name}")


def load_bin(path: Path, dtype_name: str, shape) -> np.ndarray:
    dt = np_dtype(dtype_name)
    shape = tuple(int(x) for x in shape)
    numel = int(np.prod(shape)) if shape else 1
    if numel == 0:
        return np.zeros(shape, dtype=dt)
    data = np.fromfile(str(path), dtype=dt)
    if data.size != numel:
        raise ValueError(f"{path}: got {data.size} elements, expect {numel}")
    return data.reshape(shape)


def normalize_output(actual: np.ndarray, golden: np.ndarray, dtype_name: str, is_cache: bool) -> dict:
    """Task book §3.2 comparison for one output tensor."""
    res = {"shape": list(actual.shape), "dtype": dtype_name}
    if tuple(actual.shape) != tuple(golden.shape):
        res.update(passed=False, reason=f"shape mismatch {actual.shape} vs {golden.shape}")
        return res
    if actual.size == 0:
        res.update(passed=True, matched_ratio=1.0, max_abs_error=0.0,
                   is_cache=is_cache, exact=True)
        return res

    # Bitwise equality (for floats, canonical NaN handling is unnecessary: inputs are finite).
    a_bits = actual.view(np.uint16 if actual.dtype.itemsize == 2 else np.uint32)
    g_bits = golden.view(np.uint16 if golden.dtype.itemsize == 2 else np.uint32)
    bit_equal = int(np.count_nonzero(a_bits == g_bits))
    exact = bit_equal == actual.size
    res["exact"] = bool(exact)

    a_f = actual.astype(np.float32) if actual.dtype.itemsize <= 2 else actual.astype(np.float64)
    g_f = golden.astype(np.float32) if golden.dtype.itemsize <= 2 else golden.astype(np.float64)
    abs_err = np.abs(a_f - g_f)
    # Any NaN/inf actual where golden is finite must fail hard.
    bad = ~np.isfinite(abs_err.astype(np.float64))
    if is_cache:
        if np.any(bad):
            abs_err = np.where(np.isfinite(abs_err), abs_err, np.inf)
        max_abs = float(np.max(abs_err)) if abs_err.size else 0.0
        res.update(passed=bool(exact), matched_ratio=float(bit_equal) / actual.size,
                   max_abs_error=max_abs, max_abs_error_limit=0.0,
                   required_matched_ratio=1.0, rtol=0.0, atol=0.0,
                   mismatched=int(actual.size - bit_equal))
        if not exact:
            res["reason"] = f"convCacheOut not bit-exact: {actual.size - bit_equal} mismatches"
        return res

    rtol, atol, req_ratio, limit = TOLERANCE[dtype_name]
    threshold = atol + rtol * np.abs(g_f)
    passed_elem = (abs_err <= threshold) & ~bad
    matched_ratio = float(np.count_nonzero(passed_elem)) / actual.size
    max_abs = float(np.max(abs_err)) if abs_err.size else 0.0
    passed = (matched_ratio >= req_ratio) and (max_abs <= limit) and not np.any(bad)
    res.update(passed=bool(passed), matched_ratio=matched_ratio, max_abs_error=max_abs,
               max_abs_error_limit=float(limit), required_matched_ratio=req_ratio,
               rtol=rtol, atol=atol,
               mismatched=int(actual.size - np.count_nonzero(passed_elem)))
    if not passed:
        res["reason"] = (f"matched_ratio={matched_ratio:.6f} (req {req_ratio}), "
                         f"max_abs={max_abs:.6g} (limit {limit:.6g}), bad={int(np.count_nonzero(bad))}")
    return res


def write_manifest(path: Path, inputs, outputs, key_dim: int, value_dim: int,
                   compute_gate: bool, cache_col_offset: int, expect_error: bool = False):
    lines = []
    for tag, items in (("INPUT", inputs), ("OUTPUT", outputs)):
        for item in items:
            name, dtype_name, shape, data_path = item
            dims = " ".join(str(int(d)) for d in shape)
            lines.append(f"{tag} {name} {dtype_name} {len(shape)} {dims} {data_path}".rstrip())
    lines.append(f"ATTR {int(key_dim)} {int(value_dim)} {1 if compute_gate else 0} {int(cache_col_offset)}")
    if expect_error:
        lines.append("MODE expect_error")
    path.write_text("\n".join(lines) + "\n")


def run_runner(manifest_path: Path, expect_error: bool = False):
    env = os.environ.copy()
    cmd = [str(RUNNER), str(manifest_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    out = proc.stdout.strip()
    err = proc.stderr.strip()
    ret_get = ret_run = None
    workspace = None
    for tok in out.split():
        if tok.startswith("RET_GET="):
            ret_get = int(tok.split("=", 1)[1])
        elif tok.startswith("RET_RUN="):
            ret_run = int(tok.split("=", 1)[1])
        elif tok.startswith("WORKSPACE="):
            workspace = int(tok.split("=", 1)[1])
    if not expect_error and proc.returncode != 0:
        raise RuntimeError(f"runner failed rc={proc.returncode}\nstdout:\n{out}\nstderr:\n{err}")
    return {"rc": proc.returncode, "ret_get": ret_get, "ret_run": ret_run,
            "workspace": workspace, "stdout": out, "stderr": err}


def load_golden_module(task_dir: Path):
    spec = importlib.util.spec_from_file_location("task_golden", task_dir / "golden.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Precision suite over task_package/case.json
# ---------------------------------------------------------------------------

def run_precision_suite(task_dir: Path, work_root: Path, out_dir: Path,
                        case_filter=None, keep_all=False) -> dict:
    cases = json.loads((task_dir / "case.json").read_text())
    work_root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"suite": "precision", "task_dir": str(task_dir), "cases": []}
    for case in cases:
        name = case["case_name"]
        if case_filter and not any(f in name for f in case_filter):
            continue
        meta = derive_meta(case)
        dtype_name = meta["dtype"]
        work = work_root / name
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)

        in_by_canon = {}
        for desc in case["input_desc"]:
            canon = OFFICIAL_TO_CANON_IN.get(desc["name"], desc["name"])
            src = resolve_input_path(task_dir, case, desc)
            in_by_canon[canon] = (canon, desc["data_type"], desc["shape"], str(src))
        inputs = [in_by_canon[c] for c in INPUT_ORDER]

        outputs = []
        out_descs = {}
        for desc in case["output_desc"]:
            canon = OFFICIAL_TO_CANON_OUT.get(desc["name"], desc["name"])
            dst = work / f"{canon}.bin"
            outputs.append((canon, desc["data_type"], desc["shape"], str(dst)))
            out_descs[canon] = desc

        manifest = work / "manifest.txt"
        write_manifest(manifest, inputs, outputs,
                       meta["key_dim"], meta["value_dim"], meta["compute_gate"],
                       meta["cache_col_offset"])
        run_info = run_runner(manifest)

        entry = {"case": name, "category": case.get("category") or case_category(name),
                 "dtype": dtype_name, "workspace": run_info["workspace"],
                 "outputs": {}, "passed": True}
        if run_info["ret_get"] != 0 or run_info["ret_run"] != 0:
            entry["passed"] = False
            entry["error"] = f"ret_get={run_info['ret_get']} ret_run={run_info['ret_run']}"
            report["cases"].append(entry)
            print(f"[FAIL] {name}: {entry['error']}")
            continue
        for oname, desc in out_descs.items():
            actual = load_bin(work / f"{oname}.bin", desc["data_type"], desc["shape"])
            golden = load_bin(resolve_golden_path(task_dir, case, desc),
                              desc["data_type"], desc["shape"])
            r = normalize_output(actual, golden, desc["data_type"], oname == "convCacheOut")
            entry["outputs"][oname] = r
            if not r["passed"]:
                entry["passed"] = False
        report["cases"].append(entry)
        if entry["passed"]:
            worst = max((o["matched_ratio"] for o in entry["outputs"].values()), default=1.0)
            maxe = max((o["max_abs_error"] for o in entry["outputs"].values()), default=0.0)
            print(f"[PASS] {name:<26} {dtype_name:<8} worst_ratio={worst:.6f} max_abs={maxe:.5g} ws={run_info['workspace']}")
            if not keep_all:
                shutil.rmtree(work, ignore_errors=True)
        else:
            print(f"[FAIL] {name:<26} {dtype_name:<8}")
            for oname, r in entry["outputs"].items():
                if not r["passed"]:
                    print(f"        {oname}: {r.get('reason')}")

    passed = sum(1 for c in report["cases"] if c["passed"])
    report["summary"] = {"total": len(report["cases"]), "passed": passed,
                         "failed": len(report["cases"]) - passed}
    (out_dir / "precision_report.json").write_text(json.dumps(report, indent=1))
    print(f"Precision summary: {passed}/{len(report['cases'])} passed")
    return report


# ---------------------------------------------------------------------------
# Edge suite
# ---------------------------------------------------------------------------

def make_synthetic_dir(work: Path, tensors: dict, dtype_name: str, outputs_map: dict):
    work.mkdir(parents=True, exist_ok=True)
    inputs = []
    for name in INPUT_ORDER:
        arr, dt_name = tensors[name]
        path = work / f"{name}.bin"
        if np.asarray(arr).size > 0:
            np.asarray(arr).astype(np_dtype(dt_name)).tofile(path)
        else:
            path.write_bytes(b"")
        inputs.append((name, dt_name, tuple(np.asarray(arr).shape), str(path)))
    outputs = []
    for name in OUTPUT_ORDER:
        shape, dt_name = outputs_map[name]
        path = work / f"{name}.bin"
        outputs.append((name, dt_name, tuple(shape), str(path)))
    return inputs, outputs


def gen_inputs(rng, dtype_name, T, B, key_dim, value_dim, kernel_size, cache_hist,
               cache_stride, num_slots, cache_col_offset, seq_lens, read_idx, write_idx,
               initial_state, num_value_heads):
    conv_dim = 2 * key_dim + value_dim
    dt = np_dtype(dtype_name)
    f32 = np.float32

    def randn(shape, scale=1.0):
        return (rng.standard_normal(shape).astype(f32) * np.float32(scale)).astype(dt)

    qkv = randn((T, conv_dim))
    convWeight = randn((kernel_size, conv_dim), 0.5)
    convCache = randn((num_slots, cache_hist, cache_stride))
    cu = np.zeros(B + 1, dtype=np.int32)
    cu[1:] = np.cumsum(np.asarray(seq_lens, dtype=np.int32))
    return {
        "qkv": (qkv, dtype_name),
        "convWeight": (convWeight, dtype_name),
        "convCache": (convCache, dtype_name),
        "cuSeqlens": (cu, "int32"),
        "convReadIndices": (np.asarray(read_idx, dtype=np.int32), "int32"),
        "convWriteIndices": (np.asarray(write_idx, dtype=np.int32), "int32"),
        "initialState": (np.asarray(initial_state, dtype=np.bool_), "bool"),
        "a": (randn((T, num_value_heads)), dtype_name),
        "b": (randn((T, num_value_heads)), dtype_name),
        "aLog": (rng.standard_normal(num_value_heads).astype(f32), "float32"),
        "dtBias": (rng.standard_normal(num_value_heads).astype(f32), "float32"),
    }


def run_synthetic_case(work: Path, name: str, tensors: dict, dtype_name: str,
                       key_dim: int, value_dim: int, kernel_size: int, cache_hist: int,
                       cache_stride: int, num_slots: int, cache_col_offset: int,
                       num_value_heads: int, T: int, compute_gate: bool,
                       golden_mod, expect_error: bool = False,
                       ignore_gate_outputs: bool = False):
    conv_dim = 2 * key_dim + value_dim
    outputs_map = {
        "qOut": ((T, key_dim), dtype_name),
        "kOut": ((T, key_dim), dtype_name),
        "vOut": ((T, value_dim), dtype_name),
        "gOut": ((T, num_value_heads), dtype_name),
        "betaOut": ((T, num_value_heads), dtype_name),
        "convCacheOut": ((num_slots, cache_hist, cache_stride), dtype_name),
    }
    inputs, outputs = make_synthetic_dir(work, tensors, dtype_name, outputs_map)
    manifest = work / "manifest.txt"
    write_manifest(manifest, inputs, outputs, key_dim, value_dim, compute_gate,
                   cache_col_offset, expect_error=expect_error)
    info = run_runner(manifest, expect_error=expect_error)
    if expect_error:
        return info, None
    if info["ret_get"] != 0 or info["ret_run"] != 0:
        return info, {"passed": False, "reason": f"ret_get={info['ret_get']} ret_run={info['ret_run']}"}

    # Reference via task golden.py (read-only import).
    ref = golden_mod.calc_expect_func(
        np.asarray(tensors["qkv"][0], dtype=np_dtype(dtype_name)),
        np.asarray(tensors["convWeight"][0], dtype=np_dtype(dtype_name)),
        np.asarray(tensors["convCache"][0], dtype=np_dtype(dtype_name)),
        tensors["cuSeqlens"][0], tensors["convReadIndices"][0],
        tensors["convWriteIndices"][0], tensors["initialState"][0],
        np.asarray(tensors["a"][0], dtype=np_dtype(dtype_name)),
        np.asarray(tensors["b"][0], dtype=np_dtype(dtype_name)),
        tensors["aLog"][0], tensors["dtBias"][0],
        key_dim, value_dim, compute_gate, cache_col_offset,
    )
    results = {}
    passed = True
    for i, oname in enumerate(OUTPUT_ORDER):
        if ignore_gate_outputs and oname in ("gOut", "betaOut"):
            results[oname] = {"passed": True, "skipped": True}
            continue
        shape, dt_name = outputs_map[oname]
        actual = load_bin(work / f"{oname}.bin", dt_name, shape)
        golden = np.asarray(ref[i]).astype(np_dtype(dt_name))
        r = normalize_output(actual, golden, dt_name, oname == "convCacheOut")
        results[oname] = r
        if not r["passed"]:
            passed = False
    return info, {"passed": passed, "outputs": results}


def run_edge_suite(task_dir: Path, work_root: Path, out_dir: Path) -> dict:
    golden_mod = load_golden_module(task_dir)
    work_root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261221)
    report = {"suite": "edge", "tests": {}}

    def record(name, passed, detail):
        report["tests"][name] = {"passed": bool(passed), "detail": detail}
        print(f"[{'PASS' if passed else 'FAIL'}] edge/{name}: {detail}")

    # 1) computeGate=false
    work = work_root / "compute_gate_false"
    if work.exists():
        shutil.rmtree(work)
    key_dim, value_dim, K, H, stride, S, Hv = 16, 16, 4, 3, 64, 4, 2
    T, B = 5, 2
    seq_lens = [2, 3]
    tensors = gen_inputs(rng, "float32", T, B, key_dim, value_dim, K, H, stride, S,
                         4, seq_lens, [1, 0], [1, 2], [True, True], Hv)
    info, res = run_synthetic_case(work, "cg_false", tensors, "float32", key_dim, value_dim,
                                   K, H, stride, S, 4, Hv, T, False, golden_mod,
                                   ignore_gate_outputs=True)
    record("compute_gate_false", bool(res and res["passed"]), res or info)

    # 2) T==0, B==1 (cuSeqlens=[0,0])
    work = work_root / "empty_t0_b1"
    if work.exists():
        shutil.rmtree(work)
    key_dim, value_dim, K, H, stride, S, Hv = 8, 8, 4, 3, 24, 4, 2
    T, B = 0, 1
    tensors = gen_inputs(rng, "float32", T, B, key_dim, value_dim, K, H, stride, S,
                         0, [0], [0], [0], [True], Hv)
    info, res = run_synthetic_case(work, "empty_t0_b1", tensors, "float32", key_dim, value_dim,
                                   K, H, stride, S, 0, Hv, T, True, golden_mod)
    passed = res is not None and res.get("passed", False) and info["workspace"] == 0
    record("empty_tokens_T0", passed, {"ret": info["ret_get"], "res": res})

    # 3) B==0 (cuSeqlens=[0], T==0)
    work = work_root / "empty_b0"
    if work.exists():
        shutil.rmtree(work)
    T, B = 0, 0
    tensors = gen_inputs(rng, "float32", T, B, key_dim, value_dim, K, H, stride, S,
                         0, [], [], [], [], Hv)
    info, res = run_synthetic_case(work, "empty_b0", tensors, "float32", key_dim, value_dim,
                                   K, H, stride, S, 0, Hv, T, True, golden_mod)
    passed = res is not None and res.get("passed", False) and info["workspace"] == 0
    record("empty_seqs_B0", passed, {"ret": info["ret_get"], "res": res})

    # 4) L==0 sequence inside a batch must not touch cache
    work = work_root / "len0_seq"
    if work.exists():
        shutil.rmtree(work)
    K, H, stride, S, Hv = 4, 3, 32, 4, 2
    key_dim, value_dim = 8, 8
    T, B = 3, 2
    tensors = gen_inputs(rng, "float16", T, B, key_dim, value_dim, K, H, stride, S,
                         4, [0, 3], [0, 1], [0, 2], [True, True], Hv)
    cache_before = tensors["convCache"][0].copy()
    info, res = run_synthetic_case(work, "len0_seq", tensors, "float16", key_dim, value_dim,
                                   K, H, stride, S, 4, Hv, T, True, golden_mod)
    extra_ok = True
    if res and res.get("passed"):
        actual_cache = load_bin(work / "convCacheOut.bin", "float16", (S, H, stride))
        extra_ok = bool(np.array_equal(
            actual_cache[0].view(np.uint16), cache_before[0].view(np.uint16)))
    record("len0_seq_skipped", bool(res and res["passed"] and extra_ok),
           {"golden_match": bool(res and res["passed"]), "slot0_untouched": extra_ok})

    # 5) read == write with column offset + tail clear isolation
    work = work_root / "read_eq_write"
    if work.exists():
        shutil.rmtree(work)
    K, H, stride, S, Hv = 5, 6, 40, 4, 2
    key_dim, value_dim = 8, 8
    conv_dim = 24
    off = 6
    T, B = 2, 1
    tensors = gen_inputs(rng, "bfloat16", T, B, key_dim, value_dim, K, H, stride, S,
                         off, [2], [2], [2], [True], Hv)
    cache_before = tensors["convCache"][0].copy()
    info, res = run_synthetic_case(work, "read_eq_write", tensors, "bfloat16", key_dim, value_dim,
                                   K, H, stride, S, off, Hv, T, True, golden_mod)
    iso_ok = True
    if res and res.get("passed"):
        after = load_bin(work / "convCacheOut.bin", "bfloat16", (S, H, stride))
        before_u = cache_before.view(np.uint16)
        after_u = after.view(np.uint16)
        # untouched slots
        mask = np.ones((S, H, stride), dtype=bool)
        mask[2] = False
        iso_ok = bool(np.array_equal(before_u[mask], after_u[mask]))
        # columns outside [off, off+conv_dim) even in written slot
        col_mask = np.ones(stride, dtype=bool)
        col_mask[off:off + conv_dim] = False
        iso_ok = iso_ok and bool(np.array_equal(before_u[2][:, col_mask], after_u[2][:, col_mask]))
        # tail rows [K-1:H) zeroed
        tail_zero = bool(np.all(after_u[2][K - 1:H, off:off + conv_dim] == 0))
        iso_ok = iso_ok and tail_zero
    record("read_eq_write_isolation", bool(res and res["passed"] and iso_ok),
           {"golden_match": bool(res and res["passed"]), "isolation_ok": iso_ok})

    # 6) invalid arguments must be rejected by host API (GetWorkspaceSize != 0)
    base = gen_inputs(rng, "float32", 2, 1, 8, 8, 4, 3, 24, 2, 0, [2], [0], [0], [True], 2)
    invalid_mods = {}

    def mod_tensor(t, name, arr, dt=None):
        out = dict(t)
        orig_dt = t[name][1] if dt is None else dt
        out[name] = (arr if arr is not None else t[name][0], orig_dt)
        return out

    # 6a keyDim mismatch
    invalid_mods["keyDim_mismatch"] = (base, dict(key_dim=9))
    # 6b negative cacheColOffset
    invalid_mods["negative_offset"] = (base, dict(cache_col_offset=-1))
    # 6c offset + conv_dim > stride
    invalid_mods["offset_out_of_range"] = (base, dict(cache_col_offset=8))
    # 6d cuSeqlens dtype float32
    t = dict(base)
    t["cuSeqlens"] = (base["cuSeqlens"][0].astype(np.float32), "float32")
    invalid_mods["cuSeqlens_wrong_dtype"] = (t, {})
    # 6e initialState dtype int32
    t = dict(base)
    t["initialState"] = (base["initialState"][0].astype(np.int32), "int32")
    invalid_mods["initialState_wrong_dtype"] = (t, {})
    # 6f qkv vs convWeight dtype mismatch
    t = dict(base)
    t["convWeight"] = (base["convWeight"][0].astype(np.float16), "float16")
    invalid_mods["mixed_dtypes"] = (t, {})
    # 6g cuSeqlens wrong length
    t = dict(base)
    t["cuSeqlens"] = (np.array([0, 2, 2], dtype=np.int32), "int32")
    invalid_mods["cuSeqlens_len_mismatch"] = (t, {})
    # 6h K=9 exceeds supported range
    t = gen_inputs(rng, "float32", 2, 1, 8, 8, 9, 8, 24, 2, 0, [2], [0], [0], [True], 2)
    invalid_mods["kernel_size_9"] = (t, {})

    for iname, (tensors, overrides) in invalid_mods.items():
        work = work_root / f"invalid_{iname}"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        key_dim = overrides.get("key_dim", 8)
        value_dim = 8
        K = tensors["convWeight"][0].shape[0]
        H = tensors["convCache"][0].shape[1]
        stride = tensors["convCache"][0].shape[2]
        S = tensors["convCache"][0].shape[0]
        T = tensors["qkv"][0].shape[0]
        Hv = tensors["a"][0].shape[1]
        cache_col_offset = overrides.get("cache_col_offset", 0)
        outputs_map = {
            "qOut": ((T, key_dim), "float32"),
            "kOut": ((T, key_dim), "float32"),
            "vOut": ((T, value_dim), "float32"),
            "gOut": ((T, Hv), "float32"),
            "betaOut": ((T, Hv), "float32"),
            "convCacheOut": ((S, H, stride), "float32"),
        }
        inputs, outputs = make_synthetic_dir(work, tensors, "float32", outputs_map)
        manifest = work / "manifest.txt"
        write_manifest(manifest, inputs, outputs, key_dim, value_dim, True,
                       cache_col_offset, expect_error=True)
        info = run_runner(manifest, expect_error=True)
        ok = info["ret_get"] is not None and info["ret_get"] != 0
        record(f"invalid_{iname}", ok, {"ret_get": info["ret_get"]})

    passed = sum(1 for v in report["tests"].values() if v["passed"])
    report["summary"] = {"total": len(report["tests"]), "passed": passed}
    (out_dir / "edge_report.json").write_text(json.dumps(report, indent=1))
    print(f"Edge summary: {passed}/{len(report['tests'])} passed")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["precision", "edge", "all"], default="all")
    ap.add_argument("--task-dir", default=str(DEFAULT_TASK_DIR))
    ap.add_argument("--runner", default=str(DEFAULT_RUNNER))
    ap.add_argument("--out-dir", default="/workspace/results/selfcheck")
    ap.add_argument("--work-dir", default="/workspace/scratch/selfcheck")
    ap.add_argument("--case-filter", nargs="*", default=None)
    ap.add_argument("--keep-all", action="store_true")
    args = ap.parse_args()

    global RUNNER
    RUNNER = Path(args.runner)
    task_dir = Path(args.task_dir)
    out_dir = Path(args.out_dir)
    work_root = Path(args.work_dir)

    ok = True
    if args.mode in ("precision", "all"):
        rep = run_precision_suite(task_dir, work_root / "precision", out_dir,
                                  args.case_filter, args.keep_all)
        ok = ok and rep["summary"]["failed"] == 0
    if args.mode in ("edge", "all"):
        rep = run_edge_suite(task_dir, work_root / "edge", out_dir)
        ok = ok and rep["summary"]["passed"] == rep["summary"]["total"]
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
