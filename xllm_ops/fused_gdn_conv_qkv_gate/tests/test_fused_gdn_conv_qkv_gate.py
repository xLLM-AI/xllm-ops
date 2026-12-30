#!/usr/bin/env python3
"""pytest 回归：FusedGdnConvQkvGate。

两种运行形态（同一文件）：
  1) 无 NPU（本机 CPU，可随时跑）：验证 测试用例包 的 inputs/golden 与 golden.py 公式自洽
     （test_golden_consistency_cpu，抽最小用例逐 bit 对拍）。
  2) Ascend 800T A3（torch_npu + custom_ops 注册后的 NPU 算子）：跑全量 66 条精度对拍
     （test_accuracy_vs_golden_float64，混合容差 §3.2；conv_cache_out 逐位一致），无 NPU 时自动 skip。

环境变量：
  FGDN_PACKAGE : 测试用例包目录（含 case.generated.json / inputs / golden / golden.py）
                 默认自动探测： ../../测试用例包（本骨架旁）或 ../../../测试用例包（交付件 目录下）
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
OUTS = ("q_out", "k_out", "v_out", "g_out", "beta_out", "conv_cache_out")


def _find_package():
    cands = []
    env = os.environ.get("FGDN_PACKAGE")
    if env:
        cands.append(Path(env))
    cands += [
        HERE / ".." / ".." / "测试用例包",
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
    import torch
    import torch_npu  # noqa: F401
    import custom_ops  # noqa: F401
    HAS_NPU = hasattr(custom_ops, "fused_gdn_conv_qkv_gate_npu")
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
# 取最小的 2 条（按 qkv 元素数）做 CPU 自洽抽检
SMALL = sorted(CASES, key=lambda c: int(np.prod(c["input_desc"][0]["shape"])))[:2]


def _attrs(case):
    return {a["name"]: a["value"] for a in case["attr_desc"]}


def _load_inputs(case):
    name = case["case_name"]
    desc = {d["name"]: d for d in case["input_desc"]}
    base = PKG / "inputs" / name
    out = {}
    for n, d in desc.items():
        dt = d["data_type"]
        out[n] = read_bin(base / f"{n}.bin", dt, d["shape"])
    return out


@pytest.mark.skipif(PKG is None, reason="测试用例包 not found (set FGDN_PACKAGE)")
@pytest.mark.parametrize("case", SMALL, ids=[c["case_name"] for c in SMALL])
def test_golden_consistency_cpu(case):
    """CPU：golden/*.bin 与 golden.py 公式复算逐字节一致（抽 2 条最小用例）。"""
    import golden

    t = _load_inputs(case)
    at = _attrs(case)
    res = golden.calc_expect_func(
        t["qkv"], t["conv_weight"], t["conv_cache"], t["cu_seqlens"], t["conv_read_indices"],
        t["conv_write_indices"], t["initial_state"], t["a"], t["b"], t["a_log"], t["dt_bias"],
        key_dim=int(at["key_dim"]), value_dim=int(at["value_dim"]),
        compute_gate=bool(at["compute_gate"]), cache_col_offset=int(at["cache_col_offset"]))
    for oname, arr in zip(OUTS, res):
        dt = case["output_desc"][0]["data_type"]
        disk = read_bin(PKG / "golden" / case["case_name"] / f"{oname}.bin", dt,
                        next(d["shape"] for d in case["output_desc"] if d["name"] == oname))
        assert np.array_equal(np.asarray(arr), disk), f"{case['case_name']}/{oname}: recomputed golden != disk golden"


@pytest.mark.skipif(PKG is None, reason="测试用例包 not found (set FGDN_PACKAGE)")
@pytest.mark.parametrize("case", CASES, ids=[c["case_name"] for c in CASES])
def test_accuracy_vs_golden_float64(case):
    """A3 上板精度：NPU 算子输出 vs golden.py float64 参考，混合容差 §3.2（无 NPU 自动 skip）。"""
    if not HAS_NPU:
        pytest.skip("torch_npu/custom_ops not available on this host; run on Atlas 800T A3")
    import golden
    import torch

    name = case["case_name"]
    t = _load_inputs(case)
    at = _attrs(case)
    dt = case["output_desc"][0]["data_type"]
    to_torch = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dt]

    def to_npu(n):
        return torch.from_numpy(np.ascontiguousarray(t[n].astype(np.float32))).to(to_torch).npu()

    qkv = to_npu("qkv")
    cw = to_npu("conv_weight")
    cc = to_npu("conv_cache")
    cu = torch.from_numpy(t["cu_seqlens"].astype(np.int32)).npu()
    ri = torch.from_numpy(t["conv_read_indices"].astype(np.int32)).npu()
    wi = torch.from_numpy(t["conv_write_indices"].astype(np.int32)).npu()
    ini = torch.from_numpy(t["initial_state"].astype(np.bool_)).npu()
    ta, tb = to_npu("a"), to_npu("b")
    alog = torch.from_numpy(t["a_log"].astype(np.float32)).npu()
    dtb = torch.from_numpy(t["dt_bias"].astype(np.float32)).npu()
    T = t["qkv"].shape[0]
    outs = custom_ops.fused_gdn_conv_qkv_gate_npu(
        qkv, cw, cc, cu, ri, wi, ini, ta, tb, alog, dtb,
        int(at["key_dim"]), int(at["value_dim"]), bool(at["compute_gate"]), int(at["cache_col_offset"]))
    torch.npu.synchronize()
    got = {k: v.cpu().numpy() for k, v in zip(OUTS, outs)}

    ref = golden.calc_reference_float64(
        t["qkv"], t["conv_weight"], t["conv_cache"], t["cu_seqlens"], t["conv_read_indices"],
        t["conv_write_indices"], t["initial_state"], t["a"], t["b"], t["a_log"], t["dt_bias"],
        key_dim=int(at["key_dim"]), value_dim=int(at["value_dim"]),
        compute_gate=bool(at["compute_gate"]), cache_col_offset=int(at["cache_col_offset"]))
    tol = TOL[dt]
    for oname, g_arr in zip(OUTS, ref):
        g = np.asarray(g_arr, dtype=np.float64).ravel()
        a = np.asarray(got[oname], dtype=np.float64).ravel()
        if oname == "conv_cache_out":
            disk = read_bin(PKG / "golden" / name / f"{oname}.bin", dt,
                            next(d["shape"] for d in case["output_desc"] if d["name"] == oname))
            assert np.array_equal(got[oname].view(np.uint8), np.ascontiguousarray(disk).view(np.uint8)), \
                f"{name}/{oname}: not bit-exact"
            continue
        if not bool(at["compute_gate"]) and oname in ("g_out", "beta_out"):
            continue
        absd = np.abs(a - g)
        matched = float(np.count_nonzero(absd <= tol["atol"] + tol["rtol"] * np.abs(g)) / g.size) if g.size else 1.0
        max_abs = float(absd.max()) if absd.size else 0.0
        assert matched >= tol["matched"], f"{name}/{oname}: matched_ratio={matched:.6f} < {tol['matched']}"
        assert max_abs <= tol["max_abs"], f"{name}/{oname}: max_abs={max_abs:.3e} > {tol['max_abs']}"