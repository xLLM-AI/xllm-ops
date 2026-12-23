#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors. All Rights Reserved.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
runner=${ACLNN_RUNNER:-$script_dir/aclnn_fused_gdn_conv_qkv_gate_runner}

usage() {
    printf '%s\n' \
        "Usage: ${0##*/} --build" \
        "       ${0##*/} --manifest FILE --output-dir DIR [--device N] [--dump-inputs]" \
        "       ${0##*/} --profile --manifest FILE --output-dir DIR [--device N]" \
        'Set ASCEND_HOME_PATH to the CANN toolkit and CUST_OPS_API_INCLUDE and' \
        'CUST_OPS_API_LIB to the custom package op_api/include and op_api/lib directories.' \
        'Set ACLNN_RUNNER to override the executable path at build and run time.' \
        'Profiling defaults to 20 warmups and 100 measured iterations. Explicit --warmup or' \
        '--iterations options also enable profiling. The output directory retains the trace.'
}

if [[ ${1:-} == --help || $# == 0 ]]; then
    usage
    exit 0
fi

if [[ $1 == --build ]]; then
    if (( $# != 1 )); then
        usage >&2
        exit 2
    fi
    cann=${ASCEND_HOME_PATH:?Source the CANN toolkit environment before building}
    inc=${CUST_OPS_API_INCLUDE:?Set CUST_OPS_API_INCLUDE to the custom package include directory}
    lib=${CUST_OPS_API_LIB:?Set CUST_OPS_API_LIB to the custom package library directory}
    mkdir -p -- "$(dirname -- "$runner")"
    "${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror \
        -I"$cann/include" -I"$inc/aclnnop" \
        "$script_dir/aclnn_fused_gdn_conv_qkv_gate_runner.cpp" \
        "$lib/libcust_opapi.so" -L"$cann/lib64" -lascendcl -lnnopbase \
        -Wl,-rpath,"$lib" -Wl,-rpath,"$cann/lib64" -o "$runner"
    exit 0
fi

if [[ ! -x $runner ]]; then
    printf 'Runner executable missing: %s. Run %s --build first.\n' "$runner" "${0##*/}" >&2
    exit 2
fi
runner=$(cd -- "$(dirname -- "$runner")" && pwd -P)/${runner##*/}

profile=false
have_warmup=false
have_iterations=false
output_dir=
args=()
while (( $# > 0 )); do
    case "$1" in
        --profile)
            profile=true
            shift
            ;;
        --manifest|--output-dir|--device|--warmup|--iterations)
            if (( $# < 2 )); then
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            fi
            case "$1" in
                --output-dir) output_dir=$2 ;;
                --warmup) profile=true; have_warmup=true ;;
                --iterations) profile=true; have_iterations=true ;;
            esac
            args+=("$1" "$2")
            shift 2
            ;;
        --dump-inputs)
            args+=("$1")
            shift
            ;;
        *)
            printf 'Unknown option: %s\n' "$1" >&2
            exit 2
            ;;
    esac
done
if ! "$profile"; then
    exec "$runner" "${args[@]}"
fi
if [[ -z $output_dir ]]; then
    printf '%s\n' '--output-dir is required for profiling' >&2
    exit 2
fi
if ! "$have_warmup"; then args+=(--warmup 20); fi
if ! "$have_iterations"; then args+=(--iterations 100); fi
mkdir -p -- "$output_dir"
profile_dir=$(mktemp -d "$output_dir/msprof.XXXXXXXX")
FUSED_GDN_COLLECT_TASK_RANGES=1 msprof \
    --output="$profile_dir" --task-time=on --ai-core=off --ascendcl=on --ge-api=l0 \
    "$runner" "${args[@]}"

python3 - "$profile_dir" "$output_dir" <<'PY'
import csv
import json
import math
import re
import sys
from pathlib import Path

profile_path, output_path = map(Path, sys.argv[1:])
metadata = json.loads((output_path / "workspace_meta.json").read_text())
stream = metadata["measured_stream_id"]
ranges = metadata["measured_task_ranges"]
if len(ranges) != metadata["iterations"]:
    sys.exit("ACLNN runner did not record exactly one task range per measured call")

# Every open interval is delimited by two event tasks on the measured stream.
# Cache restoration is enqueued before the start event. H2D and D2H transfers
# are outside all ranges, and warmups use a separate stream.
if any(before >= after for before, after in ranges):
    sys.exit(f"Invalid or wrapped profiling task IDs on stream {stream}: {ranges}")
if any(left[1] >= right[0] for left, right in zip(ranges, ranges[1:])):
    sys.exit(f"Profiling task ranges overlap on stream {stream}")

summaries = sorted(profile_path.rglob("op_summary*.csv"))
if not summaries:
    sys.exit(f"msprof did not export op_summary CSV in {profile_path}")

samples = [[] for _ in ranges]
observed = set()
for path in summaries:
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            try:
                stream_id = int(row["Stream ID"])
                task_id = int(row["Task ID"])
            except (TypeError, ValueError, KeyError):
                continue
            if stream_id != stream:
                continue
            for i, (before, after) in enumerate(ranges):
                if before < task_id < after:
                    duration = float(row["Task Duration(us)"])
                    if not math.isfinite(duration) or duration < 0:
                        sys.exit(f"Invalid profiler duration for stream {stream}, task {task_id}: {duration}")
                    # Some export modes repeat identical rows across files.
                    key = (stream_id, task_id, row.get("Context ID"), row["Task Start Time(us)"], duration)
                    if key not in observed:
                        observed.add(key)
                        name = str(row.get("Op Name", "")) + str(row.get("OP Type", ""))
                        name = re.sub(r"[^a-z0-9]", "", name.lower())
                        samples[i].append((duration, name))
                    break

for i, (sample, task_range) in enumerate(zip(samples, ranges), start=1):
    if not any("fusedgdnconvqkvgate" in name for _, name in sample):
        sys.exit(f"No FusedGdnConvQkvGate device task for call {i}, stream {stream}, range {task_range}; "
                 f"see {profile_path}")
    if math.fsum(duration for duration, _ in sample) <= 0:
        sys.exit(f"Zero device duration for call {i}, stream {stream}, range {task_range}")

with (output_path / "perf.tsv").open("w", encoding="utf-8") as file:
    for sample in samples:
        file.write(f"{math.fsum(duration for duration, _ in sample):.9g}\n")
PY
