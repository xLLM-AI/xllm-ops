# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm-ops/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Measure the two implementations on one NPU with a fixed page distribution."""

import gc
import json
import platform
import random
import statistics
import time
from collections.abc import Callable
from importlib.metadata import version

import torch
from packed_cases import TARGET_US, TIMED, baseline, make_inputs, oracle, solution

_WARMUP = 50
_ROUNDS = 6
_ITERATIONS = 200


def summarize(baseline_us: list[float], candidate_us: list[float], limit: int | None) -> dict:
    """Resample paired differences, keeping both measurements from each round together."""
    if len(baseline_us) != _ROUNDS or len(candidate_us) != _ROUNDS:
        raise ValueError("expected six pairs of measurements")
    differences = [b - c for b, c in zip(baseline_us, candidate_us, strict=True)]
    rng = random.Random(20261031)
    samples = sorted(statistics.mean(differences[rng.randrange(_ROUNDS)] for _ in differences) for _ in range(10000))

    def percentile(q: float) -> float:
        pos = (len(samples) - 1) * q
        i = int(pos)
        return samples[i] + (pos - i) * (samples[i + 1] - samples[i])

    mean = statistics.mean(candidate_us)
    saved = statistics.mean(baseline_us) - mean
    median_saved = statistics.median(baseline_us) - statistics.median(candidate_us)
    interval = [percentile(0.025), percentile(0.975)]
    return {
        "baseline_us": baseline_us,
        "candidate_us": candidate_us,
        "candidate_mean_us": mean,
        "mean_saved_us": saved,
        "median_saved_us": median_saved,
        "mean_saved_ci95_us": interval,
        "max_mean_us": limit,
        "passed": None if limit is None else mean <= limit and min(saved, median_saved, interval[0]) > 0,
    }


def _elapsed(call: Callable[[], torch.Tensor]) -> float:
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(_ITERATIONS):
        call()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / (1000 * _ITERATIONS)


def _active_bytes() -> int:
    gc.collect()
    torch.npu.synchronize()
    return torch.npu.memory_allocated()


def _memory(call: Callable[[], torch.Tensor]) -> dict[str, int]:
    before = _active_bytes()
    torch.npu.reset_peak_memory_stats()
    output = call()
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated() - before
    size = output.numel() * output.element_size()
    del output
    for _ in range(20):
        call()
    return {"before": before, "peak_increment": peak, "output": size, "after": _active_bytes()}


def measure(name: str) -> dict:
    cpu = make_inputs(name)
    expected = oracle(cpu)
    inputs = [t.to("npu") for t in cpu]
    calls = {"baseline": baseline(inputs), "candidate": solution.prepare(inputs, {}).run}
    for label, call in calls.items():
        if not torch.equal(call().cpu(), expected):
            raise RuntimeError(f"{label} failed the oracle check for {name}")
        for _ in range(_WARMUP):
            call()
        torch.npu.synchronize()

    times = {key: [] for key in calls}
    for i in range(_ROUNDS):
        for key in reversed(calls) if i % 2 else calls:
            times[key].append(_elapsed(calls[key]))

    result = summarize(times["baseline"], times["candidate"], TARGET_US.get(name))
    if name in TARGET_US:
        memory = {key: _memory(fn) for key, fn in calls.items()}
        result["memory_bytes"] = memory
        result["passed"] &= all(record["before"] == record["after"] for record in memory.values())
    return result


def main() -> None:
    import torch_npu

    report = {
        "python": platform.python_version(),
        "device": torch.npu.get_device_name(torch.npu.current_device()),
        "versions": {name: version(name) for name in ("torch", "torch-npu", "triton-ascend")},
        "cases": {},
    }
    try:
        for name in TIMED:
            report["cases"][name] = measure(name)
        report["passed"] = all(report["cases"][name]["passed"] for name in TARGET_US)
    finally:
        print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
