#!/usr/bin/env python3
"""把 NPU 实测输出（actual/<case>/{q_out,k_out,v_out,g_out,beta_out,conv_cache_out}.bin）与测试用例包 golden 对拍。

判定口径（任务书 §3.2 混合容差）：
  q_out/k_out/v_out/g_out/beta_out：逐元素 |actual - golden| <= atol + rtol*|golden|，matched_ratio >= 0.99
      且 max_abs_error <= max(常数上限, 32*ULP(golden))（compute_gate=false 时跳过 g_out/beta_out 的数值判定）
  conv_cache_out：与 golden 窄化结果逐位一致（0 容忍，比较全部槽位含未写槽位与区间外列）

用法：
  python verify_against_golden.py --package-dir <测试用例包> --actual-dir <实际输出目录> [--out report.json]
退出码 0 表示全 PASS。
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
OUTS = ("q_out", "k_out", "v_out", "g_out", "beta_out", "conv_cache_out")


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
        outs = {d["name"]: d for d in case["output_desc"]}
        attrs = {a["name"]: a["value"] for a in case["attr_desc"]}
        dt = outs["q_out"]["data_type"]
        gate = bool(attrs.get("compute_gate", True))
        tol = TOL[dt]
        per = {"case_name": name, "dtype": dt, "compute_gate": gate, "outputs": {}, "pass": True}
        for key in OUTS:
            a_path = actual_root / name / f"{key}.bin"
            g_path = pkg / "golden" / name / f"{key}.bin"
            if not a_path.exists():
                per["outputs"][key] = {"error": f"missing {a_path}"}
                per["pass"] = False
                continue
            shape = outs[key]["shape"]
            if key == "conv_cache_out":
                a = np.ascontiguousarray(load_bin(a_path, dt, shape))
                g = np.ascontiguousarray(load_bin(g_path, dt, shape))
                bits = int(np.count_nonzero(a.view(np.uint8) != g.view(np.uint8)))
                per["outputs"][key] = {"bit_mismatch": bits, "pass": bits == 0}
                per["pass"] = per["pass"] and (bits == 0)
                continue
            if not gate and key in ("g_out", "beta_out"):
                per["outputs"][key] = {"skipped": "compute_gate=false"}
                continue
            a = load_bin(a_path, dt, shape).astype(np.float32).astype(np.float64).ravel()
            g = load_bin(g_path, dt, shape).astype(np.float32).astype(np.float64).ravel()
            absd = np.abs(a - g)
            matched = float(np.count_nonzero(absd <= tol["atol"] + tol["rtol"] * np.abs(g)) / g.size) if g.size else 1.0
            max_abs = float(absd.max()) if absd.size else 0.0
            max_ulp = float(np.max(absd / ulp_of(g, dt))) if absd.size else 0.0
            ok = matched >= tol["matched"] and (max_abs <= tol["max_abs"] or max_ulp <= 32.0)
            per["outputs"][key] = {"matched_ratio": matched, "max_abs": max_abs, "max_ulp_ratio": max_ulp,
                                   "limit_abs": tol["max_abs"], "pass": bool(ok)}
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