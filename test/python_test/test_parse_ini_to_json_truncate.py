# Copyright 2026 The xLLM Authors.
# Licensed under the Apache License, Version 2.0 (the "License").
# You may obtain a copy at https://www.apache.org/licenses/LICENSE-2.0
"""Check that parse_ini_to_json truncates stale content when rewriting the ops-info JSON."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "cmake/scripts/util/parse_ini_to_json.py"
LARGE_INI = """[LargeOp]
input0.name=x
input0.paramType=required
input0.dtype=float16
input0.format=ND
input1.name=w
input1.paramType=optional
input1.dtype=float16
input1.format=ND
output0.name=y
output0.paramType=required
"""
SMALL_INI = """[SmallOp]
input0.name=x
input0.paramType=required
output0.name=y
output0.paramType=required
"""


def run_script(ini: Path, out: Path) -> str:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(ini), str(out)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_rewrite_shorter_ops_info_truncates_previous_content(tmp_path: Path) -> None:
    large_ini = tmp_path / "large.ini"
    large_ini.write_text(LARGE_INI)
    small_ini = tmp_path / "small.ini"
    small_ini.write_text(SMALL_INI)
    out = tmp_path / "ops-info.json"

    run_script(large_ini, out)
    large_size = out.stat().st_size
    assert json.loads(out.read_text()) == {
        "LargeOp": {
            "input0": {
                "name": "x", "paramType": "required",
                "dtype": "float16", "format": "ND",
            },
            "input1": {
                "name": "w", "paramType": "optional",
                "dtype": "float16", "format": "ND",
            },
            "output0": {"name": "y", "paramType": "required"},
        },
    }

    run_script(small_ini, out)
    assert out.stat().st_size < large_size
    assert json.loads(out.read_text()) == {
        "SmallOp": {
            "input0": {"name": "x", "paramType": "required"},
            "output0": {"name": "y", "paramType": "required"},
        },
    }
