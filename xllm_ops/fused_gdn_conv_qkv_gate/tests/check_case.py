#!/usr/bin/env python3
"""Verify FusedGdnConvQkvGate outputs against golden.py with taskbook §3.2 tolerance rules."""
import argparse
import json
import os
import sys
import numpy as np
from ml_dtypes import bfloat16

def _find_taskbook():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in [os.environ.get("GDN_TASKBOOK"), here, os.path.join(here, "..")]:
        if cand and os.path.isfile(os.path.join(cand, "golden.py")) and (
                os.path.isfile(os.path.join(cand, "generated_data/v1/manifest.json")) or
                os.path.isfile(os.path.join(cand, "inputs/v1/manifest.json"))):
            return cand
    return os.environ.get("GDN_TASKBOOK", here)


TASKBOOK = _find_taskbook()
sys.path.insert(0, TASKBOOK)


def default_manifest():
    for sub in ("generated_data/v1/manifest.json", "inputs/v1/manifest.json"):
        p = os.path.join(TASKBOOK, sub)
        if os.path.isfile(p):
            return p
    return os.path.join(TASKBOOK, "generated_data/v1/manifest.json")


def resolve_path(relpath):
    p = relpath if os.path.isabs(relpath) else os.path.join(TASKBOOK, relpath)
    if os.path.exists(p):
        return p
    norm = relpath.replace("\\", "/")
    prefix = "generated_data/v1/"
    if norm.startswith(prefix):
        alt = os.path.join(TASKBOOK, "inputs/v1", norm[len(prefix):])
        if os.path.exists(alt):
            return alt
    return p
import golden  # noqa: E402

DTYPE_MAP = {
    "bfloat16": bfloat16,
    "float16": np.float16,
    "float32": np.float32,
    "int32": np.int32,
    "bool": np.bool_,
}
OUT_NAMES = ["q_out", "k_out", "v_out", "g_out", "beta_out", "conv_cache_out"]


def load_bin(path, shape, dtype_name):
    dt = DTYPE_MAP[dtype_name]
    arr = np.fromfile(path, dtype=dt)
    return arr.reshape(shape)


def ulp_array(values, dtype_name):
    # spacing between adjacent representable numbers at |value|
    v = np.abs(np.asarray(values, dtype=np.float64))
    if dtype_name == "bfloat16":
        mant = 7
        emin = -126
    elif dtype_name == "float16":
        mant = 10
        emin = -14
    else:
        mant = 23
        emin = -126
    e = np.floor(np.log2(np.where(v > 0, v, 1.0)))
    e = np.maximum(e, emin)
    return np.ldexp(1.0, (e - mant).astype(np.int32))


def compare(actual, ref64, dtype_name, exact=False):
    act = np.asarray(actual)
    ref_narrow = np.asarray(ref64, dtype=DTYPE_MAP[dtype_name])
    ref = ref_narrow.astype(np.float64)
    act64 = act.astype(np.float64)
    diff = np.abs(act64 - ref)
    if exact:
        ok = (act.view(np.uint16) if act.dtype.itemsize == 2 else act.view(np.uint32)) == (
            ref_narrow.view(np.uint16) if ref_narrow.dtype.itemsize == 2 else ref_narrow.view(np.uint32)
        )
        matched_ratio = float(np.mean(ok)) if ok.size else 1.0
        max_abs = float(np.max(diff)) if diff.size else 0.0
        return matched_ratio, max_abs, bool(np.all(ok))
    if dtype_name == "bfloat16":
        rtol = atol = 2.0 ** -7
        limit = max(1e-1, 32.0 * float(np.max(ulp_array(ref, dtype_name))) if ref.size else 0.0)
    elif dtype_name == "float16":
        rtol = atol = 2.0 ** -8
        limit = max(5e-2, 32.0 * float(np.max(ulp_array(ref, dtype_name))) if ref.size else 0.0)
    else:
        rtol = atol = 2.0 ** -13
        limit = max(1e-2, 32.0 * float(np.max(ulp_array(ref, dtype_name))) if ref.size else 0.0)
    ok = diff <= (atol + rtol * np.abs(ref))
    matched_ratio = float(np.mean(ok)) if ok.size else 1.0
    max_abs = float(np.max(diff)) if diff.size else 0.0
    passed = (matched_ratio >= 0.99) and (max_abs <= limit)
    return matched_ratio, max_abs, passed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    manifest_path = args.manifest or default_manifest()
    manifest = json.load(open(manifest_path))
    entry = next(c for c in manifest["cases"] if c["case_name"] == args.case)
    cfg = entry["config"]
    inputs = []
    for name in ["qkv", "conv_weight", "conv_cache", "cu_seqlens", "conv_read_indices",
                 "conv_write_indices", "initial_state", "a", "b", "a_log", "dt_bias"]:
        item = entry["inputs"][name]
        path = resolve_path(item["path"])
        inputs.append(load_bin(path, item["shape"], item["dtype"]))
    refs = golden.calc_reference_float64(
        *inputs,
        key_dim=cfg["key_dim"], value_dim=cfg["value_dim"],
        compute_gate=cfg.get("compute_gate", True),
        cache_col_offset=cfg.get("cache_col_offset", 0),
    )
    results = {}
    all_pass = True
    for idx, name in enumerate(OUT_NAMES):
        path = os.path.join(args.outdir, name + ".bin")
        if not os.path.exists(path):
            results[name] = {"pass": False, "error": "missing output"}
            all_pass = False
            continue
        shape = refs[idx].shape
        act = load_bin(path, shape, cfg["dtype"])
        if cfg.get("compute_gate", True) is False and name in ("g_out", "beta_out"):
            results[name] = {"pass": True, "skipped": True}
            continue
        exact = (name == "conv_cache_out" and cfg["dtype"] == "bfloat16")
        mr, mae, passed = compare(act, refs[idx], cfg["dtype"], exact=exact)
        results[name] = {"pass": bool(passed), "matched_ratio": mr, "max_abs_error": mae, "exact": exact}
        if not passed:
            all_pass = False
    out = {"case": args.case, "pass": all_pass, "outputs": results}
    if args.json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
