import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

INT64_MIN = -(2 ** 63)
INT64_MAX = 2 ** 63 - 1


def write_inputs(cdir: Path) -> None:
    cdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(173)
    # Mini legal case: tokens=1, key_dim=1, value_dim=1, kernel_size=2,
    # conv_cache [1,1,4] so conv_dim=3 leaves exactly one legal column offset.
    arrays = {
        "qkv.bin": (rng.standard_normal((1, 3)) * 0.1).astype(np.float32),
        "conv_weight.bin": (rng.standard_normal((2, 3)) * 0.1).astype(np.float32),
        "conv_cache.bin": np.zeros((1, 1, 4), np.float32),
        "cu_seqlens.bin": np.array([0, 1], np.int32),
        "conv_read_indices.bin": np.array([0], np.int32),
        "conv_write_indices.bin": np.array([0], np.int32),
        "initial_state.bin": np.array([False], np.bool_),
        "a.bin": (rng.standard_normal((1, 1)) * 0.1).astype(np.float32),
        "b.bin": (rng.standard_normal((1, 1)) * 0.1).astype(np.float32),
        "a_log.bin": np.array([0.5], np.float32),
        "dt_bias.bin": np.array([-0.5], np.float32),
    }
    for name, arr in arrays.items():
        arr.tofile(cdir / name)


def write_manifest(cdir: Path) -> Path:
    shapes = {
        "qkv": (1, 3), "conv_weight": (2, 3), "conv_cache": (1, 1, 4),
        "cu_seqlens": (2,), "conv_read_indices": (1,), "conv_write_indices": (1,),
        "initial_state": (1,), "a": (1, 1), "b": (1, 1), "a_log": (1,), "dt_bias": (1,),
    }
    rows = ["key_dim\t1", "value_dim\t1", "cache_col_offset\t0", "compute_gate\ttrue"]
    for name, shape in shapes.items():
        dtype = "bool" if name == "initial_state" else (
            "int32" if name in ("cu_seqlens", "conv_read_indices", "conv_write_indices") else "float32")
        rows.append(f"{name}\t{dtype}\t{','.join(map(str, shape))}\t{name}.bin")
    manifest = cdir / "case.tsv"
    manifest.write_text("\n".join(rows) + "\n")
    return manifest


# (name, col_offset, key_dim, value_dim, expected_accepted, check)
CASES = [
    ("col_offset_neg1", -1, 1, 1, False,
     "negative cache_col_offset rejected while 0 is accepted"),
    ("col_offset_neg2", -2, 1, 1, False,
     "negative cache_col_offset rejected"),
    ("col_offset_int64_min", INT64_MIN, 1, 1, False,
     "most negative int64 cache_col_offset rejected"),
    ("col_offset_zero", 0, 1, 1, True,
     "zero offset positive control"),
    ("col_offset_max_legal", 1, 1, 1, True,
     "cache_stride(4) - conv_dim(3) = 1 is the largest legal offset"),
    ("col_offset_first_illegal", 2, 1, 1, False,
     "first illegal offset rejected while 1 is accepted (capacity check)"),
    ("col_offset_int64_max", INT64_MAX, 1, 1, False,
     "offset + conv_dim overflow form rejected at the capacity check"),
    ("key_dim_overflow", 0, 2 ** 62, 1, False,
     "2*key_dim + value_dim overflow guard (1/1 baseline accepted)"),
    ("value_dim_overflow", 0, 1, INT64_MAX, False,
     "2*key_dim + value_dim overflow guard (1/1 baseline accepted)"),
]


def main():
    parser = argparse.ArgumentParser(
        description="Verify host-side rejection of illegal cache_col_offset / key_dim / value_dim "
                    "through the public ACLNN API (no device kernel launch).")
    parser.add_argument("--runner", type=Path, required=True,
                        help="aclnn_fused_gdn_conv_qkv_gate_runner binary")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=False)
    cdir = work / "case"
    write_inputs(cdir)
    manifest = write_manifest(cdir)

    results = []
    failures = 0
    for name, col_offset, key_dim, value_dim, expected, check in CASES:
        out = work / "out" / name
        cmd = [str(args.runner), "--manifest", str(manifest), "--output-dir", str(out),
               "--device", str(args.device), "--validate-col-offset", str(col_offset),
               "--validate-key-dim", str(key_dim), "--validate-value-dim", str(value_dim)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        record = {"case": name, "col_offset": col_offset, "key_dim": key_dim,
                  "value_dim": value_dim, "expected_accepted": expected, "check": check}
        if proc.returncode != 0:
            record.update({"pass": False, "error": f"runner rc={proc.returncode}",
                           "stderr": proc.stderr[-2000:]})
            results.append(record)
            failures += 1
            continue
        report = json.loads((out / "host_validation.json").read_text())
        record["host_status"] = report["host_status"]
        record["host_accepted"] = report["host_accepted"]
        record["host_message"] = report["host_message"]
        # Informational: the operator macro prints an "[ERROR][<opname>]" line
        # on stdout when the tiling check fires (message text is framework
        # elided on this CANN build).
        record["op_named_error_in_stdout"] = "[ERROR][FusedGdnConvQkvGate]" in (proc.stdout + proc.stderr)
        problems = []
        if report["mode"] != "host_validation_only" or report["kernel_launched"]:
            problems.append("unexpected runner mode")
        if report["host_accepted"] != expected:
            problems.append(f"host_accepted={report['host_accepted']} expected {expected}")
        if not expected:
            if not report["host_message"]:
                problems.append("empty host error message")
        record["pass"] = not problems
        if problems:
            record["error"] = "; ".join(problems)
            failures += 1
        results.append(record)

    summary = {"runner": str(args.runner), "cases": results, "failures": failures,
               "pass": failures == 0}
    (work / "host_rejection_report.json").write_text(json.dumps(summary, indent=2))
    for r in results:
        mark = "PASS" if r["pass"] else "FAIL"
        msg = r.get("host_message", r.get("error", ""))[:110]
        print(f"[{mark}] {r['case']}: accepted={r.get('host_accepted')} | {r['check']} | {msg}")
    print(f"{'PASS' if failures == 0 else 'FAIL'}: {len(CASES) - failures}/{len(CASES)} host-validation cases")
    raise SystemExit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
