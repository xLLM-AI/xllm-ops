#!/usr/bin/env python3
"""Official acceptance suite for FusedGdnConvQkvGate (Atlas 800T A3).

Orchestrates the C++ ACLNN runner (aclnn_fused_gdn_conv_qkv_gate_runner) over
the 66 official accuracy cases and the 16 fixed performance cases, then judges
results exactly per the task book:

  - mixed tolerance: |actual - golden| <= atol + rtol*|golden|,
    rtol=atol=2^-7 (BF16), 2^-8 (FP16), 2^-13 (FP32);
  - matched_ratio >= 0.99;
  - max_abs_error <= max(fallback, 32*ULP(g_low)) with g_low = golden value at
    the max-error point narrowed to the output dtype (RNE), ULP scaling with
    the magnitude of g_low (fallback 1e-1 BF16 / 5e-2 FP16 / 1e-2 FP32);
  - conv_cache_out must equal the reference exactly for BF16 cases;
  - performance: 20 warmup + 100 measured calls, per-case speedup against the
    task-book baseline device-task times (18x / avg 22x core tier,
    4x / avg 6.5x general tier). A full perf run is judged only when the run
    covers exactly the 16 official cases (name-set check, no duplicates);
    any runner failure, missing/empty/non-numeric/non-finite/non-positive
    sample, or sample-count mismatch fails that case and voids the verdict.
    --filter selects a debug subset explicitly labelled PARTIAL, which never
    produces an acceptance verdict.

Runner interface (locked):
  aclnn_fused_gdn_conv_qkv_gate_runner --manifest case.tsv --output-dir DIR
      [--device N] [--warmup W --iterations N] [--dump-inputs]
  manifest: header/attr rows `NAME<TAB>VALUE` and 11 tensor rows
      `NAME<TAB>DTYPE<TAB>SHAPE_CSV<TAB>PATH`; PATH may be absolute.
  outputs: q_out.bin k_out.bin v_out.bin g_out.bin beta_out.bin
      conv_cache_out.bin, workspace_meta.json; perf mode adds perf.tsv with
      per-call total device task time in microseconds.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

INPUT_NAMES = (
    "qkv", "conv_weight", "conv_cache", "cu_seqlens",
    "conv_read_indices", "conv_write_indices", "initial_state",
    "a", "b", "a_log", "dt_bias",
)
OUTPUT_NAMES = ("q_out", "k_out", "v_out", "g_out", "beta_out", "conv_cache_out")
DTYPE_NP = {"float32": np.float32, "float16": np.float16}

# Task book §3.3 fixed performance cases and Atlas 800T A3 baseline (us).
PERF_CASES = {
    "dec_b1_d4096": 260.64, "dec_b4_d4096": 305.77, "dec_b8_d4096": 356.40,
    "dec_b16_d4096": 439.43, "mtp_b4_w4_d4096": 346.32,
    "mtp_b16_w4_d4096": 482.00, "prefill_b1_t256": 378.11,
    "prefill_b1_t1024": 456.78, "prefill_b1_t1024_cont": 457.59,
    "prefill_b1_t2048": 620.30, "prefill_b1_t4096": 965.21,
    "varlen_b4_mixed": 1331.63, "varlen_b8_t2048": 2597.66,
    "tp1_d8192_t1024": 747.45, "stride_offset_t1024": 482.21,
    "fp16_b1_t1024": 457.31,
}
CORE_TIER = ("dec_b1_d4096", "dec_b4_d4096", "dec_b8_d4096",
             "dec_b16_d4096", "mtp_b4_w4_d4096", "mtp_b16_w4_d4096")


def bf16_to_f64(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def load_bin(path: Path, dtype: str, shape: list) -> np.ndarray:
    raw = Path(path).read_bytes()
    if not raw:
        raise ValueError(f"{path}: empty output file")
    if dtype == "bfloat16":
        bits = np.frombuffer(raw, dtype="<u2")
        return bf16_to_f64(bits).reshape(shape)
    arr = np.frombuffer(raw, dtype=DTYPE_NP[dtype])
    return arr.astype(np.float64).reshape(shape)


def narrow(v: np.ndarray, dtype: str) -> np.ndarray:
    """Round-to-nearest-even narrowing to the output dtype, as float64."""
    if dtype == "float32":
        return v.astype(np.float32).astype(np.float64)
    if dtype == "float16":
        return v.astype(np.float16).astype(np.float64)
    if dtype == "bfloat16":
        f32 = v.astype(np.float32)
        u = f32.view(np.uint32)
        # RNE: add lsb of the kept half + 0x7fff; NaN inputs not expected.
        rounded = ((u >> 16) & 1) + np.uint32(0x7FFF)
        bf = (u + rounded) >> 16
        return (bf.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    raise ValueError(dtype)


def ulp_at(dtype: str, v: float) -> float:
    """ULP spacing of the dtype at magnitude |v| (v already narrowed)."""
    a = abs(float(v))
    if dtype == "bfloat16":
        if a == 0.0:
            return 2.0 ** -133
        e = math.floor(math.log2(a))
        return 2.0 ** (e - 7) if e >= -126 else 2.0 ** -133
    if dtype == "float16":
        if a == 0.0:
            return 2.0 ** -24
        e = math.floor(math.log2(a))
        return 2.0 ** (e - 10) if e >= -14 else 2.0 ** -24
    if dtype == "float32":
        if a == 0.0:
            return 2.0 ** -149
        e = math.floor(math.log2(a))
        return 2.0 ** (e - 23) if e >= -126 else 2.0 ** -149
    raise ValueError(dtype)


TOL = {
    "bfloat16": {"rtol": 2.0 ** -7, "atol": 2.0 ** -7, "fallback": 1e-1},
    "float16": {"rtol": 2.0 ** -8, "atol": 2.0 ** -8, "fallback": 5e-2},
    "float32": {"rtol": 2.0 ** -13, "atol": 2.0 ** -13, "fallback": 1e-2},
}


def compare_output(name: str, actual: np.ndarray, golden: np.ndarray,
                   dtype: str) -> dict:
    if actual.shape != golden.shape:
        return {"name": name, "pass": False, "error": f"shape {actual.shape} != {golden.shape}"}
    if actual.size == 0:
        return {"name": name, "pass": False, "error": "empty output"}
    if not np.isfinite(actual).all():
        bad = int((~np.isfinite(actual)).sum())
        return {"name": name, "pass": False,
                "error": f"non-finite values in output (NaN/Inf count {bad})"}
    if not np.isfinite(golden).all():
        return {"name": name, "pass": False, "error": "non-finite values in golden"}
    if name == "conv_cache_out" and dtype == "bfloat16":
        exact = bool(np.array_equal(actual, golden))
        return {"name": name, "pass": exact, "matched_ratio": 1.0 if exact else 0.0,
                "max_abs_error": 0.0 if exact else float(np.abs(actual - golden).max()),
                "criterion": "bf16 cache exact"}
    diff = np.abs(actual - golden)
    finite = np.isfinite(diff)
    tol = TOL[dtype]
    matched = diff <= tol["atol"] + tol["rtol"] * np.abs(golden)
    matched_ratio = float(matched[finite].sum()) / float(finite.sum())
    if not finite.all():
        matched_ratio *= float(finite.sum()) / float(diff.size)
    idx = np.argmax(np.where(finite, diff, -1.0))
    max_abs = float(diff.reshape(-1)[idx])
    g_low = float(narrow(np.array([golden.reshape(-1)[idx]]), dtype)[0])
    limit = max(tol["fallback"], 32.0 * ulp_at(dtype, g_low))
    return {"name": name, "matched_ratio": matched_ratio, "max_abs_error": max_abs,
            "max_abs_limit": limit, "g_low": g_low,
            "pass": matched_ratio >= 0.99 and max_abs <= limit,
            "criterion": "mixed tolerance"}


def write_manifest(case: dict, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for a in case["attr_desc"]:
        v = a["value"]
        if isinstance(v, bool):
            v = "true" if v else "false"
        rows.append(f"{a['name']}\t{v}")
    for t in case["input_desc"]:
        shape_csv = ",".join(str(s) for s in t["shape"])
        rows.append(f"{t['name']}\t{t['data_type']}\t{shape_csv}\t{t['data_path']}")
    out.write_text("\n".join(rows) + "\n")
    return out


def run_runner(runner: str, manifest: Path, outdir: Path, device: int,
               warmup: int, iters: int) -> subprocess.CompletedProcess:
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [runner, "--manifest", str(manifest), "--output-dir", str(outdir),
           "--device", str(device)]
    if warmup or iters:
        cmd += ["--warmup", str(warmup), "--iterations", str(iters)]
    return subprocess.run(cmd, capture_output=True, text=True)


def case_out_dtypes(case: dict) -> dict:
    return {o["name"]: o["data_type"] for o in case["output_desc"]}


def case_out_shapes(case: dict) -> dict:
    return {o["name"]: list(o["shape"]) for o in case["output_desc"]}


def run_precision(cases: list, args, work: Path) -> int:
    failures = 0
    report = []
    for case in cases:
        name = case["case_name"]
        cdir = work / name
        manifest = write_manifest(case, cdir / "case.tsv")
        proc = run_runner(args.runner, manifest, cdir / "out", args.device, 0, 0)
        if proc.returncode != 0:
            print(f"[FAIL] {name}: runner rc={proc.returncode}\n{proc.stderr[-2000:]}")
            (cdir / "runner_stderr.txt").write_text(proc.stderr[-200000:])
            failures += 1
            report.append({"case": name, "pass": False, "error": "runner failed"})
            continue
        dts = case_out_dtypes(case)
        shps = case_out_shapes(case)
        outs, case_pass, detail = {}, True, {}
        for oname in OUTPUT_NAMES:
            f = cdir / "out" / f"{oname}.bin"
            if not f.exists():
                case_pass = False
                detail[oname] = {"pass": False, "error": "missing output"}
                continue
            golden = None
            try:
                actual = load_bin(f, dts[oname], shps[oname])
                golden = np.load(Path(args.golden_dir) / name / f"{oname}.npy")
                res = compare_output(oname, actual, golden, dts[oname])
            except (ValueError, OSError, KeyError) as e:
                res = {"name": oname, "pass": False, "error": f"load/compare error: {e}"}
            detail[oname] = res
            case_pass = case_pass and res["pass"]
            if not res["pass"]:
                fdir = cdir / "failed"
                fdir.mkdir(exist_ok=True)
                f.with_suffix(".bin").rename(fdir / f"{oname}.bin")
                # `golden` stays unbound when loading itself failed; archive
                # the reference only when it was actually read.
                if golden is not None:
                    np.save(fdir / f"{oname}_golden.npy", golden)
                if "max_abs_error" in res:
                    np.save(fdir / f"{oname}_abserr.npy", np.abs(actual - golden))
        # keep workspace evidence
        wm = cdir / "out" / "workspace_meta.json"
        if wm.exists():
            detail["workspace_meta"] = json.loads(wm.read_text())
        report.append({"case": name, "pass": case_pass, "outputs": detail})
        print(f"[{'PASS' if case_pass else 'FAIL'}] {name}")
        if not case_pass:
            failures += 1
    (work / "precision_report.json").write_text(json.dumps(report, indent=2))
    with (work / "precision_report.tsv").open("w") as f:
        f.write("case\toutput\tmatched_ratio\tmax_abs_error\tlimit\tpass\n")
        for r in report:
            for k, v in (r.get("outputs") or {}).items():
                if isinstance(v, dict) and "matched_ratio" in v:
                    f.write(f"{r['case']}\t{k}\t{v['matched_ratio']:.6f}\t"
                            f"{v.get('max_abs_error', float('nan')):.6g}\t"
                            f"{v.get('max_abs_limit', 0):.6g}\t{v['pass']}\n")
    print(f"precision: {len(report) - failures}/{len(report)} passed, {failures} failed")
    return 1 if failures else 0


class CaseFailure(Exception):
    """A per-case measurement failure that voids the run verdict."""


def parse_perf_tsv(path: Path, expect: int) -> np.ndarray:
    """Parse perf.tsv strictly: every token a finite, positive float; the
    sample count must equal the requested iteration count exactly."""
    try:
        text = path.read_text()
    except OSError as e:
        raise CaseFailure(f"perf.tsv unreadable: {e}")
    toks = text.split()
    if not toks:
        raise CaseFailure("perf.tsv empty")
    vals = []
    for t in toks:
        try:
            v = float(t)
        except ValueError:
            raise CaseFailure(f"non-numeric perf sample {t!r}")
        if not math.isfinite(v) or v <= 0.0:
            raise CaseFailure(f"non-finite or non-positive perf sample {t!r}")
        vals.append(v)
    if len(vals) != expect:
        raise CaseFailure(f"perf sample count {len(vals)} != iterations {expect}")
    return np.array(vals)


def run_perf(cases: list, args, work: Path) -> int:
    results, failures = [], []
    # The run must contain exactly the 16 official fixed cases (name-set
    # check, duplicates rejected). Failed cases stay in the verdict as
    # failures instead of being silently dropped from the tier stats.
    seen = set()
    perf_cases = []
    for case in cases:
        name = case["case_name"]
        if name in PERF_CASES:
            if name in seen:
                failures.append({"case": name, "reason": "duplicate case in cases-json"})
            else:
                perf_cases.append(case)
            seen.add(name)
    missing = sorted(set(PERF_CASES) - seen)
    is_partial = bool(args.filter)
    if is_partial:
        print("perf scope: PARTIAL (--filter debug subset) - "
              "NOT a full acceptance verdict")
    elif missing:
        print(f"[FAIL] perf scope incomplete: missing official cases {missing}")
    else:
        print("perf scope: FULL (all 16 official cases)")
    for case in perf_cases:
        name = case["case_name"]
        cdir = work / name
        manifest = write_manifest(case, cdir / "case.tsv")
        proc = run_runner(args.runner, manifest, cdir / "out", args.device,
                          args.warmup, args.iterations)
        (cdir / "runner_stderr.txt").write_text(proc.stderr[-200000:])
        (cdir / "runner_stdout.txt").write_text(proc.stdout[-200000:])
        if proc.returncode != 0:
            reason = f"runner failed rc={proc.returncode}"
            log = str(cdir / "runner_stderr.txt")
            print(f"[FAIL] {name}: {reason}\n{proc.stderr[-2000:]}")
            failures.append({"case": name, "reason": reason, "log": log})
            results.append({"case": name, "error": reason, "log": log})
            continue
        try:
            times = parse_perf_tsv(cdir / "out" / "perf.tsv", args.iterations)
        except CaseFailure as e:
            log = str(cdir / "out" / "perf.tsv")
            print(f"[FAIL] {name}: {e}")
            failures.append({"case": name, "reason": str(e), "log": log})
            results.append({"case": name, "error": str(e), "log": log})
            continue
        avg = float(times.mean())
        base = PERF_CASES[name]
        results.append({"case": name, "avg_us": avg, "baseline_us": base,
                        "speedup": base / avg, "samples": int(times.size),
                        "min_us": float(times.min()), "max_us": float(times.max())})
        print(f"[PERF] {name}: avg {avg:.2f} us, baseline {base:.2f}, "
              f"speedup {base / avg:.2f}x")
    tier = [r for r in results if "speedup" in r]
    core = [r["speedup"] for r in tier if r["case"] in CORE_TIER]
    gen = [r["speedup"] for r in tier if r["case"] not in CORE_TIER]
    cases_complete = (seen == set(PERF_CASES)) and not missing and not failures
    thresholds = {
        "core_per_case_ge_18": bool(core) and all(x >= 18.0 for x in core),
        "core_avg_ge_22": bool(core) and (sum(core) / len(core)) >= 22.0,
        "general_per_case_ge_4": bool(gen) and all(x >= 4.0 for x in gen),
        "general_avg_ge_6.5": bool(gen) and (sum(gen) / len(gen)) >= 6.5,
    }
    verdict = dict(thresholds)
    verdict.update({
        "cases_complete": cases_complete,
        "no_failures": not failures,
        "scope": "partial" if is_partial else "full",
        "full_acceptance": (not is_partial) and cases_complete
                           and all(thresholds.values()),
        "core_avg": sum(core) / len(core) if core else None,
        "general_avg": sum(gen) / len(gen) if gen else None,
        "missing_cases": missing,
    })
    (work / "perf_report.json").write_text(json.dumps(
        {"scope": verdict["scope"], "results": results,
         "failures": failures, "verdict": verdict}, indent=2))
    if is_partial:
        print("PARTIAL RESULT - not a full acceptance verdict; "
              f"{len(failures)} case failures")
        print("perf verdict:", json.dumps(verdict))
        return 1 if failures else 0
    print("perf verdict:", json.dumps(verdict))
    ok = cases_complete and not failures and all(thresholds.values())
    print("FULL ACCEPTANCE VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-json", required=True, help="inputs/case.generated.json")
    ap.add_argument("--golden-dir", required=True)
    ap.add_argument("--runner", default="./aclnn_fused_gdn_conv_qkv_gate_runner")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--mode", choices=("precision", "perf", "both"), default="precision")
    ap.add_argument("--filter", default="", help="substring on case name")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=100)
    args = ap.parse_args()

    cases = json.loads(Path(args.cases_json).read_text())
    names = [c["case_name"] for c in cases]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        print(f"[FAIL] duplicate case names in cases-json: {dups}")
        return 2
    if args.filter:
        cases = [c for c in cases if args.filter in c["case_name"]]
    work = Path(args.work_dir) / time.strftime("%Y%m%d_%H%M%S")
    work.mkdir(parents=True, exist_ok=True)
    print(f"suite work dir: {work}, {len(cases)} cases")

    rc = 0
    if args.mode in ("precision", "both"):
        rc |= run_precision(cases, args, work / "precision")
    if args.mode in ("perf", "both"):
        rc |= run_perf(cases, args, work / "perf")
    return rc


if __name__ == "__main__":
    sys.exit(main())
