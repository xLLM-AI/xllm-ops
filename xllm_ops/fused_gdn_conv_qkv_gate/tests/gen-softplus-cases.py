import argparse
import json
from pathlib import Path

import numpy as np
import torch

A_VALUES = np.array([-100, -80, -40, -30, -25, -20, -18, -17, -16, -15, -10, -5,
                     -1, 0, 1, 5, 10, 12, 13, 14, 15, 16, 17, 18, 20, 40, 80, 100],
                    dtype=np.float64)
A_LOG_VALUES = np.array([-20, -10, 0, 5, 10, 15, 20, 30, 40, 60, 80], dtype=np.float64)
DT_BIAS_SWEEP = np.array([-30, -20, -10, -5, 0, 5, 10, 20, 30, -15, 15], dtype=np.float64)
OUTS = ("q_out", "k_out", "v_out", "g_out", "beta_out", "conv_cache_out")


def reference(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices,
              conv_write_indices, initial_state, a, b, a_log, dt_bias,
              key_dim, value_dim, compute_gate=True, cache_col_offset=0):
    """Exact float64 reference (task_submission/golden.py)."""
    qkv64 = qkv.double()
    w64 = conv_weight.double()
    cache_in = conv_cache.double()
    cache_out = cache_in.clone()
    kernel_size, conv_dim = w64.shape
    hist = kernel_size - 1
    cache_hist = cache_in.shape[1]
    col_off = int(cache_col_offset)
    cu = cu_seqlens.long().tolist()
    ri = conv_read_indices.long().tolist()
    wi = conv_write_indices.long().tolist()
    ini = initial_state.bool().tolist()
    num_tokens = qkv64.shape[0]
    conv_out = torch.zeros((num_tokens, conv_dim), dtype=torch.float64)
    for s in range(len(cu) - 1):
        s0, s1 = int(cu[s]), int(cu[s + 1])
        seq_len = s1 - s0
        if seq_len <= 0:
            continue
        seq = qkv64[s0:s1]
        if hist > 0:
            if ini[s] and ri[s] >= 0:
                prefix = cache_in[ri[s], :hist, col_off:col_off + conv_dim].clone()
            else:
                prefix = torch.zeros((hist, conv_dim), dtype=torch.float64)
            full = torch.cat([prefix, seq], dim=0)
        else:
            full = seq
        acc = torch.zeros((seq_len, conv_dim), dtype=torch.float64)
        for k in range(kernel_size):
            acc = acc + full[k:k + seq_len] * w64[k]
        conv_out[s0:s1] = acc * torch.sigmoid(acc)
        if wi[s] >= 0:
            if hist > 0:
                cache_out[wi[s], :hist, col_off:col_off + conv_dim] = full[-hist:]
            if cache_hist > hist:
                cache_out[wi[s], hist:cache_hist, col_off:col_off + conv_dim] = 0.0
    q_out, k_out, v_out = torch.split(conv_out, [int(key_dim), int(key_dim), int(value_dim)], dim=-1)
    if compute_gate:
        x = a.double() + dt_bias.double()
        softplus_x = torch.where(x > 0.0, x + torch.log1p(torch.exp(-x)), torch.log1p(torch.exp(x)))
        g_out = -torch.exp(a_log.double()) * softplus_x
        beta_out = torch.sigmoid(b.double())
    else:
        g_out = torch.zeros_like(a.double())
        beta_out = torch.zeros_like(b.double())
    return q_out, k_out, v_out, g_out, beta_out, cache_out


def quantize(arr, dtype):
    if dtype == "bfloat16":
        import ml_dtypes
        return arr.astype(ml_dtypes.bfloat16)
    return arr.astype(dtype)


def build_case(tokens, hv, dtype, compute_gate, seed, zero_bias):
    rng = np.random.default_rng(seed)
    # a sweeps the review grid per token; a_log/dt_bias sweep per head
    # (cyclically tiled when hv exceeds the 11-value sweep lists).
    a = np.broadcast_to(A_VALUES[:tokens].reshape(tokens, 1), (tokens, hv))
    b = ((np.add.outer(np.arange(tokens), 3 * np.arange(hv)) % 21) - 10) * 0.3
    conv_dim = 3
    qkv = rng.standard_normal((tokens, conv_dim)) * 0.5
    weight = rng.standard_normal((2, conv_dim)) * 0.5
    cache = rng.standard_normal((1, 1, conv_dim)) * 0.5
    cu = np.array([0, tokens], np.int32)
    ri = np.array([0], np.int32)
    wi = np.array([0], np.int32)
    ini = np.array([True], np.bool_)
    tq, tw, tc, ta, tb = (quantize(v, dtype) for v in (qkv, weight, cache, a, b))
    # a_log/dt_bias are per-head 1-D (hv,) float32 inputs (official manifest
    # convention); the float64 reference broadcasts them against (tokens, hv).
    tal = np.resize(A_LOG_VALUES, hv).astype(np.float32)
    tdt = np.zeros(hv, dtype=np.float32) if zero_bias else np.resize(DT_BIAS_SWEEP, hv).astype(np.float32)
    attrs = [("key_dim", "1"), ("value_dim", "1"), ("cache_col_offset", "0"),
             ("compute_gate", "true" if compute_gate else "false")]
    f64 = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float64))
    outs = reference(f64(tq), f64(tw), f64(tc), torch.from_numpy(cu), torch.from_numpy(ri),
                     torch.from_numpy(wi), torch.from_numpy(ini), f64(ta), f64(tb),
                     f64(tal), f64(tdt), key_dim=1, value_dim=1,
                     compute_gate=compute_gate, cache_col_offset=0)
    bins = {"qkv.bin": tq, "conv_weight.bin": tw, "conv_cache.bin": tc,
            "cu_seqlens.bin": cu, "conv_read_indices.bin": ri, "conv_write_indices.bin": wi,
            "initial_state.bin": ini, "a.bin": ta, "b.bin": tb,
            "a_log.bin": tal, "dt_bias.bin": tdt}
    shapes = {"qkv": (tokens, conv_dim), "conv_weight": (2, conv_dim), "conv_cache": (1, 1, conv_dim),
              "cu_seqlens": (2,), "conv_read_indices": (1,), "conv_write_indices": (1,),
              "initial_state": (1,), "a": (tokens, hv), "b": (tokens, hv),
              "a_log": (hv,), "dt_bias": (hv,)}
    dtypes = {n: ("bool" if n == "initial_state" else
                  "int32" if n in ("cu_seqlens", "conv_read_indices", "conv_write_indices") else
                  "float32" if n in ("a_log", "dt_bias") else dtype) for n in shapes}
    input_desc = [{"name": n, "data_type": dtypes[n], "shape": list(shapes[n]),
                   "data_path": None} for n in shapes]
    return attrs, bins, outs, input_desc


CASES = [
    # name, tokens, hv, dtype, compute_gate
    ("softplus_grid_float32", 28, 11, "float32", True),
    ("softplus_grid_float16", 28, 11, "float16", True),
    ("softplus_grid_bfloat16", 28, 11, "bfloat16", True),
    ("softplus_dtbias_float32", 28, 11, "float32", True),
    ("softplus_dtbias_float16", 28, 11, "float16", True),
    ("softplus_dtbias_bfloat16", 28, 11, "bfloat16", True),
    ("softplus_packed8_float16", 28, 8, "float16", True),
    ("softplus_packed8_bfloat16", 28, 8, "bfloat16", True),
    ("softplus_unpacked3_float32", 28, 3, "float32", True),
    ("softplus_unpacked3_float16", 28, 3, "float16", True),
    ("softplus_gate_off_float32", 6, 5, "float32", False),
    ("softplus_heads2048_float32", 28, 2048, "float32", True),
]


def main():
    parser = argparse.ArgumentParser(description="Generate Softplus regression inputs and FP64 references.")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="target dir receiving inputs/<case>, golden/<case>, cases_softplus.json")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    (out / "golden").mkdir(parents=True, exist_ok=True)
    cases = []
    for idx, (name, tokens, hv, dtype, compute_gate) in enumerate(CASES):
        attrs, bins, outs, input_desc = build_case(
            tokens, hv, dtype, compute_gate, 173 + idx, zero_bias=name.startswith("softplus_grid_")
        )
        cdir = out / "inputs" / name
        cdir.mkdir(parents=True, exist_ok=True)
        for fname, arr in bins.items():
            arr.tofile(cdir / fname)
        for desc in input_desc:
            desc["data_path"] = str(cdir / f"{desc['name']}.bin")
        gdir = out / "golden" / name
        gdir.mkdir(parents=True, exist_ok=True)
        output_desc = []
        for oname, arr in zip(OUTS, outs):
            np.save(gdir / f"{oname}.npy", arr.numpy())
            output_desc.append({"name": oname, "data_type": dtype, "shape": list(arr.shape)})
        cases.append({"case_name": name,
                      "attr_desc": [{"name": k, "value": v} for k, v in attrs],
                      "input_desc": input_desc, "output_desc": output_desc})
        gmax = float(np.abs(outs[3].numpy()).max())
        over16 = int((np.abs(outs[3].numpy()) > 65504.0).sum()) if dtype == "float16" else 0
        print(f"{name}: tokens={tokens} hv={hv} dtype={dtype} gate={compute_gate} "
              f"g_absmax={gmax:.3e} fp16_overflow_elems={over16}")
    (out / "cases_softplus.json").write_text(json.dumps(cases, indent=2))
    print(f"wrote {len(cases)} cases, {len(cases) * len(OUTS)} golden files under {out}")


if __name__ == "__main__":
    main()
