#!/usr/bin/env python3
"""把 NPU 实测输出（actual/<case>/{normed,residual_out}.bin）与测试用例包 golden 对拍。

判定口径（任务书 §3.2 混合容差）：
  逐元素 |actual - golden| <= atol + rtol*|golden|，matched_ratio >= 0.99
  且 max_abs_error <= max(常数上限, 32*ULP(golden))

用法：
  python verify_against_golden.py --package-dir <测试用例包> --actual-dir <实际输出目录> [--out report.json]
输出：逐例 PASS/FAIL 表 + JSON 报告；退出码 0 表示全 PASS。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

TOL = {
    "bfloat16": dict(rtol=2 ** -7, atol=2 ** -7, matched=0.99, max_abs=1e-1, ulp_bits=7),
    "float16": dict(rtol=2 ** -8, atol=2 ** -8, matched=0.99, max_abs=5e-2, ulp_bits=10),
    "float32": dict(rtol=2 ** -13, atol=2 ** -13, matched=0.99, max_abs=1e-2, ulp_bits=23),
}


def _np_dtype(name: str):
    if name == "bfloat16":
        import ml_dtypes
        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(name)


def load_bin(path: Path, dtype_name: str, shape) -> np.ndarray:
    if dtype_name == "bfloat16":
        return np.fromfile(path, dtype=np.uint16).view(_np_dtype("bfloat16")).reshape(shape)
    return np.fromfile(path, dtype=_np_dtype(dtype_name)).reshape(shape)


def ulp_of(x: np.ndarray, dtype_name: str) -> np.ndarray:
    t = TOL[dtype_name]
    ax = np.abs(np.asarray(x, dtype=np.float64))
    _, e = np.frexp(np.maximum(ax, np.finfo(np.float64).tiny))
    exp = np.maximum(e - 1, -126)
    return np.ldexp(np.ones_like(ax), exp - t["ulp_bits"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-dir", type=Path, required=True)
    ap.add_argument("--actual-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    pkg, actual_root = args.package_dir.resolve(), args.actual_dir.resolve()
    cases = json.loads((pkg / "inputs" / "case.generated.json").read_text(encoding="utf-8"))
    report, n_pass = [], 0
    for case in cases:
        name = case["case_name"]
        dt = case["output_desc"][0]["data_type"]
        tol = TOL[dt]
        per = {"case_name": name, "dtype": dt, "outputs": {}, "pass": True}
        for key in ("normed", "residual_out"):
            a_path = actual_root / name / f"{key}.bin"
            g_path = pkg / "golden" / name / f"{key}.bin"
            if not a_path.exists():
                per["outputs"][key] = {"error": f"missing {a_path}"}
                per["pass"] = False
                continue
            shape = case["output_desc"][0]["shape"]
            a = load_bin(a_path, dt, shape).astype(np.float32).astype(np.float64).ravel()
            g = load_bin(g_path, dt, shape).astype(np.float32).astype(np.float64).ravel()
            absd = np.abs(a - g)
            matched = float(np.count_nonzero(absd <= tol["atol"] + tol["rtol"] * np.abs(g)) / g.size)
            max_abs = float(absd.max()) if absd.size else 0.0
            max_ulp = float(np.max(absd / ulp_of(g, dt)))
            limit_ulp = 32.0 * float(2.0 ** (math.floor(math.log2(max(float(np.max(np.abs(g))), 1e-30))) - tol["ulp_bits"]))
            ok = matched >= tol["matched"] and (max_abs <= tol["max_abs"] or max_ulp <= 32.0)
            per["outputs"][key] = {"matched_ratio": matched, "max_abs": max_abs, "max_ulp_ratio": max_ulp,
                                   "limit_abs": max(tol["max_abs"], limit_ulp), "pass": bool(ok)}
            per["pass"] = per["pass"] and ok
        n_pass += int(per["pass"])
        report.append(per)
        print(f"{name}: {'PASS' if per['pass'] else 'FAIL'}")
    summary = {"total": len(cases), "passed": n_pass, "failed": len(cases) - n_pass}
    print(f"SUMMARY: {n_pass}/{len(cases)} PASS")
    out = args.out or (actual_root / "verify_report.json")
    out.write_text(json.dumps({"summary": summary, "cases": report}, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    return 0 if n_pass == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())