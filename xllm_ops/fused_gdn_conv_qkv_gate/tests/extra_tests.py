#!/usr/bin/env python3
"""Extra unit tests: compute_gate=false, empty inputs, sentinel protection."""
import json
import os
import sys
import numpy as np
import torch
import torch_npu  # noqa: F401
from ml_dtypes import bfloat16

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gdn_op  # noqa: E402
import check_case as cc  # noqa: E402

TASKBOOK = cc.TASKBOOK


def to_torch_npu(arr):
    if arr.dtype == bfloat16:
        raw = np.ascontiguousarray(arr).view(np.uint16)
        return torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).npu()
    t = torch.from_numpy(np.ascontiguousarray(arr).copy())
    if arr.dtype == np.float16:
        t = t.to(torch.float16)
    elif arr.dtype == np.float32:
        t = t.to(torch.float32)
    elif arr.dtype == np.int32:
        t = t.to(torch.int32)
    elif arr.dtype == np.bool_:
        t = t.to(torch.bool)
    return t.npu()


def to_np(t):
    if t.dtype == torch.bfloat16:
        return t.cpu().view(torch.int16).numpy().view(np.uint16).view(bfloat16)
    return t.cpu().numpy()


def run_case_inputs(case_name, compute_gate=True, sentinel=False):
    manifest = json.load(open(cc.default_manifest()))
    entry = next(c for c in manifest["cases"] if c["case_name"] == case_name)
    cfg = entry["config"]
    names = ["qkv", "conv_weight", "conv_cache", "cu_seqlens", "conv_read_indices",
             "conv_write_indices", "initial_state", "a", "b", "a_log", "dt_bias"]
    arrs = []
    for n in names:
        it = entry["inputs"][n]
        a = cc.load_bin(cc.resolve_path(it["path"]), it["shape"], it["dtype"])
        arrs.append(a)
    if sentinel:
        cache = arrs[2].copy()
        # Fill unwritten slots and out-of-range columns with sentinel pattern
        raw = cache.view(np.uint16)
        raw[:] = 0x5A5A
        arrs[2] = raw.view(bfloat16)
    tensors = [to_torch_npu(a) for a in arrs]
    return tensors, arrs, entry, cfg


def test_compute_gate_false(case_name):
    tensors, arrs, entry, cfg = run_case_inputs(case_name)
    kd, vd = cfg["key_dim"], cfg["value_dim"]
    out = gdn_op.run_op(*tensors, kd, vd, False, cfg.get("cache_col_offset", 0))
    torch.npu.synchronize()
    refs = cc.golden.calc_reference_float64(
        *arrs, key_dim=kd, value_dim=vd, compute_gate=False,
        cache_col_offset=cfg.get("cache_col_offset", 0))
    checks = {}
    ok = True
    for i, name in enumerate(["q_out", "k_out", "v_out", "conv_cache_out"]):
        idx = {"q_out": 0, "k_out": 1, "v_out": 2, "conv_cache_out": 5}[name]
        act = to_np(out[name]).reshape(refs[idx].shape)
        exact = (name == "conv_cache_out" and cfg["dtype"] == "bfloat16")
        mr, mae, p = cc.compare(act, refs[idx], cfg["dtype"], exact=exact)
        checks[name] = {"pass": p, "matched_ratio": mr, "max_abs_error": mae}
        ok = ok and p
    return {"test": f"compute_gate_false_{case_name}", "pass": ok, "outputs": checks}


def test_empty_inputs():
    results = {}
    # Case A: num_tokens=0, num_seqs=0
    C, kd, vd, hv, K, H, W = 768, 192, 384, 12, 4, 3, 768
    cache = torch.randn(4, H, W, dtype=torch.bfloat16, device="npu")
    cache_copy = cache.cpu().clone()
    qkv = torch.empty((0, C), dtype=torch.bfloat16, device="npu")
    w = torch.randn(K, C, dtype=torch.bfloat16, device="npu")
    cu = torch.tensor([0], dtype=torch.int32, device="npu")
    ridx = torch.empty((0,), dtype=torch.int32, device="npu")
    widx = torch.empty((0,), dtype=torch.int32, device="npu")
    ini = torch.empty((0,), dtype=torch.bool, device="npu")
    a = torch.empty((0, hv), dtype=torch.bfloat16, device="npu")
    b = torch.empty((0, hv), dtype=torch.bfloat16, device="npu")
    alog = torch.randn(hv, dtype=torch.float32, device="npu")
    dt = torch.randn(hv, dtype=torch.float32, device="npu")
    try:
        out = gdn_op.run_op(qkv, w, cache, cu, ridx, widx, ini, a, b, alog, dt, kd, vd, True, 0)
        torch.npu.synchronize()
        unchanged = torch.equal(cache.cpu().view(torch.int16), cache_copy.view(torch.int16))
        results["empty_T0_N0"] = {"pass": unchanged, "workspace_size": out["workspace_size"]}
    except Exception as e:  # noqa: BLE001
        results["empty_T0_N0"] = {"pass": False, "error": str(e)}

    # Case B: num_tokens>0 but num_seqs=0 (cu_seqlens=[0])
    T = 2
    qkv = torch.randn(T, C, dtype=torch.bfloat16, device="npu")
    a = torch.randn(T, hv, dtype=torch.bfloat16, device="npu")
    b = torch.randn(T, hv, dtype=torch.bfloat16, device="npu")
    q_out = torch.full((T, kd), 0x5A5A, dtype=torch.int16, device="npu").view(torch.bfloat16)
    k_out = torch.full((T, kd), 0x5A5A, dtype=torch.int16, device="npu").view(torch.bfloat16)
    v_out = torch.full((T, vd), 0x5A5A, dtype=torch.int16, device="npu").view(torch.bfloat16)
    g_out = torch.full((T, hv), 0x5A5A, dtype=torch.int16, device="npu").view(torch.bfloat16)
    beta_out = torch.full((T, hv), 0x5A5A, dtype=torch.int16, device="npu").view(torch.bfloat16)
    try:
        out = gdn_op.run_op(qkv, w, cache, cu, ridx, widx, ini, a, b, alog, dt, kd, vd, True, 0,
                            outputs=(q_out, k_out, v_out, g_out, beta_out))
        torch.npu.synchronize()
        untouched = all(torch.all(x.cpu().view(torch.int16) == 0x5A5A) for x in
                        (q_out, k_out, v_out, g_out, beta_out))
        cache_ok = torch.equal(cache.cpu().view(torch.int16), cache_copy.view(torch.int16))
        results["empty_N0_T2"] = {"pass": bool(untouched and cache_ok), "workspace_size": out["workspace_size"]}
    except Exception as e:  # noqa: BLE001
        results["empty_N0_T2"] = {"pass": False, "error": str(e)}
    return {"test": "empty_inputs", "pass": all(v["pass"] for v in results.values()), "details": results}


def test_sentinel_protection():
    """Synthetic case: sentinel cache; verify only target slot/column/rows touched."""
    torch.manual_seed(123)
    C, kd, vd, hv, K, H, W, off = 768, 192, 384, 12, 4, 4, 1024, 128  # hist=3, H=hist+1, stride>off+C
    T = 6
    seq_lens = [1, 2, 3]
    qkv = (torch.randn(T, C, dtype=torch.bfloat16, device="npu"))
    w = torch.randn(K, C, dtype=torch.bfloat16, device="npu")
    num_slots = 8
    cache_raw = torch.full((num_slots, H, W), 0x5A5A, dtype=torch.int16, device="npu").view(torch.bfloat16)
    cache_ref = cache_raw.cpu().clone()
    cu = torch.tensor([0, 1, 3, 6], dtype=torch.int32, device="npu")
    # seq0: read==write slot 0 (inplace), seq1: read 2 -> write 3 (disjoint), seq2: read -1 initial False -> write 5
    ridx = torch.tensor([0, 2, -1], dtype=torch.int32, device="npu")
    widx = torch.tensor([0, 3, 5], dtype=torch.int32, device="npu")
    ini = torch.tensor([True, True, False], dtype=torch.bool, device="npu")
    a = torch.randn(T, hv, dtype=torch.bfloat16, device="npu")
    b = torch.randn(T, hv, dtype=torch.bfloat16, device="npu")
    alog = torch.randn(hv, dtype=torch.float32, device="npu")
    dt = torch.randn(hv, dtype=torch.float32, device="npu")
    out = gdn_op.run_op(qkv, w, cache_raw, cu, ridx, widx, ini, a, b, alog, dt, kd, vd, True, off)
    torch.npu.synchronize()
    # Verify untouched regions bitwise against original sentinel cache
    cur = cache_raw.cpu()
    ok = True
    details = {}
    # Build expected changed mask: slots {0,3,5}, rows [0,hist) and [hist,H) within [off, off+C)
    for s in range(num_slots):
        if s in (0, 3, 5):
            # columns outside [off, off+C) unchanged
            left_ok = torch.equal(cur[s, :, :off].view(torch.int16), cache_ref[s, :, :off].view(torch.int16))
            right_ok = torch.equal(cur[s, :, off + C:].view(torch.int16), cache_ref[s, :, off + C:].view(torch.int16))
            details[f"slot{s}_outside_cols_unchanged"] = bool(left_ok and right_ok)
            ok = ok and left_ok and right_ok
            # extra rows [hist,H) within target cols must be zero
            zero_ok = bool(torch.all(cur[s, 3:4, off:off + C].view(torch.int16) == 0))
            details[f"slot{s}_extra_row_zero"] = zero_ok
            ok = ok and zero_ok
        else:
            same = torch.equal(cur[s].view(torch.int16), cache_ref[s].view(torch.int16))
            details[f"slot{s}_unwritten_unchanged"] = bool(same)
            ok = ok and same
    # Verify values of written regions against golden
    cache_in_np = cache_ref.view(torch.int16).numpy().view(np.uint16).view(bfloat16)
    arrs = [to_np(x) for x in (qkv, w, cache_raw, cu, ridx, widx, ini, a, b, alog, dt)]
    # golden expects original sentinel cache input
    refs = cc.golden.calc_reference_float64(
        arrs[0], arrs[1], cache_in_np, arrs[3], arrs[4], arrs[5], arrs[6],
        arrs[7], arrs[8], arrs[9], arrs[10], key_dim=kd, value_dim=vd,
        compute_gate=True, cache_col_offset=off)
    cur_bf = cur.view(torch.int16).numpy().view(np.uint16).view(bfloat16)
    ref_bf = refs[5].astype(np.float32).astype(bfloat16)
    same_all = np.array_equal(cur_bf.view(np.uint16), ref_bf.view(np.uint16))
    details["cache_out_exact_vs_golden"] = bool(same_all)
    ok = ok and same_all
    return {"test": "sentinel_protection", "pass": bool(ok), "details": details}


def main():
    res = []
    for c in ["dec_b1_d4096", "k2_float32_unaligned_neg_s7", "random_22"]:
        res.append(test_compute_gate_false(c))
    res.append(test_empty_inputs())
    res.append(test_sentinel_protection())
    out = {"pass": all(r["pass"] for r in res), "results": res}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra_tests_results.json"), "w"),
              ensure_ascii=False, indent=2)
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
