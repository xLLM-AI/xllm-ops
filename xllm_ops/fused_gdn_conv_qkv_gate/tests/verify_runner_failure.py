import argparse
import json
from pathlib import Path
import subprocess
import sys

from suite import PERF_CASES


def main():
    parser = argparse.ArgumentParser(
        description="Check that one real ACLNN failure invalidates the entire performance run."
    )
    parser.add_argument("--cases-json", type=Path, required=True)
    parser.add_argument("--golden-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    tests = Path(__file__).resolve().parent
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=False)
    cases = [c for c in json.loads(args.cases_json.read_text()) if c["case_name"] in PERF_CASES]
    if sorted(c["case_name"] for c in cases) != sorted(PERF_CASES):
        raise ValueError("Expected each official performance case exactly once")

    # 只改变独立清单中的一个输入路径，保留所有原始张量和计时数据。
    target = "dec_b4_d4096"
    for case in cases:
        for desc in case["input_desc"]:
            original = Path(case.get("case_path", ".")) / desc["data_path"]
            desc["data_path"] = str(original.resolve(strict=True))
            if case["case_name"] == target and desc["name"] == "qkv":
                desc["data_path"] = str(work / "missing-qkv.bin")
    manifest = work / "cases.json"
    manifest.write_text(json.dumps(cases, indent=2))
    command = [
        sys.executable, tests / "suite.py", "--mode", "perf",
        "--runner", tests / "run_aclnn_fused_gdn_conv_qkv_gate.sh",
        "--cases-json", manifest, "--golden-dir", args.golden_dir, "--work-dir", work,
        "--device", str(args.device), "--warmup", "20", "--iterations", "100",
    ]
    with (work / "suite.log").open("x") as log:
        proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    report_path, = work.glob("*/perf/perf_report.json")
    report = json.loads(report_path.read_text())
    verdict = report["verdict"]
    if proc.returncode != 1 or verdict["scope"] != "full" or verdict["full_acceptance"]:
        raise RuntimeError(f"Expected a failed full run, got rc={proc.returncode}, {verdict}")
    failure, = report["failures"]
    if failure["case"] != target or not failure["reason"].startswith("runner failed rc="):
        raise RuntimeError(f"Unexpected failure: {failure}")
    logs = report_path.parent / target
    diagnostic = (logs / "runner_stdout.txt").read_text() + (logs / "runner_stderr.txt").read_text()
    if "missing-qkv.bin" not in diagnostic:
        raise RuntimeError(f"Expected a missing input diagnostic in {logs}")
    successful = [r["case"] for r in report["results"] if r.get("samples") == 100]
    if sorted(successful) != sorted(set(PERF_CASES) - {target}):
        raise RuntimeError(f"Incomplete results: {successful}")
    print(f"PASS: {target} failed on missing input, 15 cases measured, suite rc=1, full_acceptance=false")


if __name__ == "__main__":
    main()
