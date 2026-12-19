#!/usr/bin/env python3
"""pytest 回归：FusedGatedInjectGroupRmsNorm。

两种运行形态（同一文件）：
  1) 无 NPU（本机 CPU，可随时跑）：验证 测试用例包 的 inputs/golden 与 golden.py 公式自洽
     （test_golden_consistency_cpu，按 dtype 抽最小用例逐 bit 对拍）。
  2) Ascend 800T A3（torch_npu + custom_ops 注册后的 NPU 算子）：跑全量 66 条精度对拍
     （test_accuracy_vs_golden_float64，混合容差 §3.2），无 NPU 时自动 skip。

环境变量：
  FGIGN_PACKAGE : 测试用例包目录（含 case.generated.json / inputs / golden / golden.py）
                  默认自动探测： ../../测试用例包（本骨架旁）或 ../../../测试用例包（交付件 目录下）
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent


def _find_package() -> Path | None:
    cands = []
    env = os.environ.get("FGIGN_PACKAGE")
    if env:
        cands.append(Path(env))
    cands += [
        HERE / ".." / ".." / "测试用例包",
        HERE / ".." / ".." / ".." / ".." / ".." / "测试用例包",
        HERE / ".." / ".." / ".." / "测试用例包",
    ]
    for c in cands:
        c = c.resolve()
        if (c / "inputs" / "case.generated.json").exists() and (c / "golden").exists() and (c / "golden.py").exists():
            return c
    return None


PKG = _find_package()
if PKG is not None and str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

HAS_NPU = False
try:  # pragma: no cover - NPU env only
    import torch_npu  # noqa: F401
    import custom_ops  # noqa: F401
    HAS_NPU = hasattr(custom_ops, "fused_gated_inject_group_rms_norm_npu")
except Exception:
    HAS_NPU = False

TOL = {
    "bfloat16": dict(rtol=2 ** -7, atol=2 ** -7, matched=0.99, max_abs=1e-1),
    "float16": dict(rtol=2 ** -8, atol=2 ** -8, matched=0.99, max_abs=5e-2),
    "float32": dict(rtol=2 ** -13, atol=2 ** -13, matched=0.99, max_abs=1e-2),
}


def _np_dtype(name: str):
    if name == "bfloat16":
        import ml_dtypes
        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(name)


def read_bin(path: Path, dtype_name: str, shape) -> np.ndarray:
    if dtype_name == "bfloat16":
        return np.fromfile(path, dtype=np.uint16).view(_np_dtype("bfloat16")).reshape(shape)
    return np.fromfile(path, dtype=_np_dtype(dtype_name)).reshape(shape)


def _cases():
    if PKG is None:
        return []
    return json.loads((PKG / "inputs" / "case.generated.json").read_text(encoding="utf-8"))


CASES = _cases()
SMALL = sorted(CASES, key=lambda c: int(np.prod(c["input_desc"][0]["shape"])))[:3]


def _attrs(case):
    eps = float(next(a["value"] for a in case["attr_desc"] if a["name"] == "epsilon"))
    add = bool(next(a["value"] for a in case["attr_desc"] if a["name"] == "add_gamma_offset"))
    return eps, add


@pytest.mark.skipif(PKG is None, reason="测试用例包 not found (set FGIGN_PACKAGE)")
@pytest.mark.parametrize("case", SMALL, ids=[c["case_name"] for c in SMALL])
def test_golden_consistency_cpu(case):
    """CPU：golden/*.bin 与 golden.py 公式复算完全一致（抽 3 条最小用例，逐字节对拍）。"""
    import golden

    name = case["case_name"]
    desc = {d["name"]: d for d in case["input_desc"]}
    dt = case["output_desc"][0]["data_type"]
    eps, add = _attrs(case)
    tensors = {n: read_bin(PKG / "inputs" / name / f"{n}.bin", dt, desc[n]["shape"])
               for n in ("residual", "output", "gate", "weight")}
    expect = golden.calc_expect_func(tensors["residual"], tensors["output"], tensors["gate"], tensors["weight"],
                                     epsilon=eps, add_gamma_offset=add)
    for key, out_name in zip(expect, ("normed", "residual_out")):
        disk = read_bin(PKG / "golden" / name / f"{out_name}.bin", dt, case["output_desc"][0]["shape"])
        assert np.array_equal(np.asarray(key), disk), f"{name}/{out_name}: recomputed golden != disk golden"


@pytest.mark.skipif(PKG is None, reason="测试用例包 not found (set FGIGN_PACKAGE)")
@pytest.mark.parametrize("case", CASES, ids=[c["case_name"] for c in CASES])
def test_accuracy_vs_golden_float64(case):
    """A3 上板精度：NPU 算子输出 vs golden.py float64 参考，混合容差 §3.2（无 NPU 自动 skip）。"""
    if not HAS_NPU:
        pytest.skip("torch_npu/custom_ops not available on this host; run on Atlas 800T A3")

    name = case["case_name"]
    desc = {d["name"]: d for d in case["input_desc"]}
    dt = case["output_desc"][0]["data_type"]
    eps, add = _attrs(case)
    to_torch = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dt]
    arrs = {n: read_bin(PKG / "inputs" / name / f"{n}.bin", dt, desc[n]["shape"]).astype(np.float32)
            for n in ("residual", "output", "gate", "weight")}
    t_in = {n: torch.from_numpy(a).to(to_torch).npu() for n, a in arrs.items()}
    normed, residual_out = custom_ops.fused_gated_inject_group_rms_norm_npu(  # noqa: F821
        t_in["residual"], t_in["output"], t_in["gate"], t_in["weight"], eps, add)
    torch.npu.synchronize()
    act = {"normed": normed.cpu().float().numpy().astype(np.float64).ravel(),
           "residual_out": residual_out.cpu().float().numpy().astype(np.float64).ravel()}
    # float64 golden on same inputs
    r64 = torch.from_numpy(arrs["residual"].astype(np.float64))
    o64 = torch.from_numpy(arrs["output"].astype(np.float64))
    g64 = torch.from_numpy(arrs["gate"].astype(np.float64))
    w64 = torch.from_numpy(arrs["weight"].astype(np.float64))
    width = arrs["residual"].shape[-1]
    T = r64.numel() // width
    H, G = arrs["gate"].shape[-1], arrs["output"].shape[-1]
    comb = r64.reshape(T, H, G) + g64.reshape(T, H, 1) * o64.reshape(T, 1, G)
    inv = torch.rsqrt(comb.square().mean(dim=-1, keepdim=True) + eps)
    gamma = w64.reshape(1, H, G) + (1.0 if add else 0.0)
    gold = {"normed": (comb * inv * gamma).reshape(-1).numpy(),
            "residual_out": comb.reshape(-1).numpy()}
    tol = TOL[dt]
    for key in ("normed", "residual_out"):
        a, g = act[key], gold[key]
        absd = np.abs(a - g)
        matched = float(np.count_nonzero(absd <= tol["atol"] + tol["rtol"] * np.abs(g)) / g.size)
        max_abs = float(absd.max()) if absd.size else 0.0
        assert matched >= tol["matched"], f"{name}/{key}: matched_ratio={matched:.6f} < {tol['matched']}"
        assert max_abs <= tol["max_abs"], f"{name}/{key}: max_abs={max_abs:.3e} > {tol['max_abs']}"