#!/usr/bin/env python3
"""Run one or more cases through gdn_runner and verify against golden.py."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_case as cc  # noqa: E402

TASKBOOK = cc.TASKBOOK

INPUT_NAMES = ["qkv", "conv_weight", "conv_cache", "cu_seqlens", "conv_read_indices",
               "conv_write_indices", "initial_state", "a", "b", "a_log", "dt_bias"]
OUT_NAMES = ["q_out", "k_out", "v_out", "g_out", "beta_out", "conv_cache_out"]
RUNNER = os.environ.get("GDN_RUNNER", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gdn_runner"))


def write_desc(case_name, out_dir, manifest_path):
    manifest = json.load(open(manifest_path))
    entry = next(c for c in manifest["cases"] if c["case_name"] == case_name)
    cfg = entry["config"]
    lines = []
    lines.append(f"ATTR {cfg['key_dim']} {cfg['value_dim']} {int(cfg.get('compute_gate', True))} {cfg.get('cache_col_offset', 0)}")
    for name in INPUT_NAMES:
        item = entry["inputs"][name]
        path = cc.resolve_path(item["path"])
        shape = " ".join(str(x) for x in item["shape"])
        lines.append(f"IN {name} {item['dtype']} {len(item['shape'])} {shape} {path}")
    for name in OUT_NAMES:
        dt = cfg["dtype"]
        if name in ("q_out", "k_out"):
            shape = [cfg["seq_lens"] and sum(cfg["seq_lens"]), cfg["key_dim"]]
        elif name == "v_out":
            shape = [sum(cfg["seq_lens"]), cfg["value_dim"]]
        elif name in ("g_out", "beta_out"):
            shape = [sum(cfg["seq_lens"]), cfg["num_value_heads"]]
        else:
            shape = [cfg["num_cache_slots"], cfg["cache_hist"], cfg["cache_stride"]]
        s = " ".join(str(x) for x in shape)
        lines.append(f"OUT {name} {dt} {len(shape)} {s} -")
    lines.append("ALIAS conv_cache_out conv_cache")
    desc = os.path.join(out_dir, "desc.txt")
    open(desc, "w").write("\n".join(lines) + "\n")
    return desc, entry, cfg


def run_case(case_name, manifest_path=None, iters=1, warmup=0):
    manifest_path = manifest_path or cc.default_manifest()
    with tempfile.TemporaryDirectory(prefix="gdn_") as tmp:
        desc, entry, cfg = write_desc(case_name, tmp, manifest_path)
        env = os.environ.copy()
        cmd = [RUNNER, desc, tmp, str(iters), str(warmup)]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            return {"case": case_name, "pass": False, "error": proc.stderr.strip() or proc.stdout.strip()}
        ws_line = next((l for l in proc.stdout.splitlines() if l.startswith("workspace_size=")), "")
        ws = int(ws_line.split("=")[1]) if ws_line else None
        # compare
        sys.argv = ["check_case.py", "--case", case_name, "--outdir", tmp, "--manifest", manifest_path]
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cc.main()
        res = json.loads(buf.getvalue())
        res["workspace_size"] = ws
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args()
    manifest_path = args.manifest or cc.default_manifest()
    if args.all:
        cases = [c["case_name"] for c in json.load(open(manifest_path))["cases"]]
    else:
        cases = args.cases
    ok = True
    for c in cases:
        res = run_case(c, manifest_path)
        print(json.dumps(res, ensure_ascii=False))
        ok = ok and res.get("pass", False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
