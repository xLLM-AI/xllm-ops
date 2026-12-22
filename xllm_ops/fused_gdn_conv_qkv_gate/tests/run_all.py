#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_one  # noqa: E402
import check_case as cc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="run all cases in manifest (default)")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "accuracy_results.json"))
    ap.add_argument("--cases", nargs="*", default=None)
    args = ap.parse_args()
    manifest_path = args.manifest or cc.default_manifest()
    manifest = json.load(open(manifest_path))
    names = args.cases if args.cases else [c["case_name"] for c in manifest["cases"]]
    results = []
    passed = 0
    t0 = time.time()
    for i, name in enumerate(names):
        r = run_one.run_case(name, manifest_path)
        results.append(r)
        ok = r.get("pass", False)
        passed += int(ok)
        print(f"[{i+1}/{len(names)}] {name}: {'PASS' if ok else 'FAIL'} ({time.time()-t0:.1f}s)", flush=True)
        if not ok:
            print(json.dumps(r, ensure_ascii=False), flush=True)
        json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"SUMMARY: {passed}/{len(names)} passed, elapsed {time.time()-t0:.1f}s")
    return 0 if passed == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
