# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the test helper and call ACLNN with device tensors."""

import ctypes
import os
from pathlib import Path
import subprocess

import torch

HERE = Path(__file__).resolve().parent


def build_runner(output):
    cann_path = os.environ.get("CANN_PATH") or os.environ.get("ASCEND_HOME_PATH")
    if not cann_path:
        raise RuntimeError("Set CANN_PATH and source its set_env.sh")
    vendor_path = os.environ.get("ASCEND_CUSTOM_OPP_PATH")
    if not vendor_path:
        raise RuntimeError(
            "Set ASCEND_CUSTOM_OPP_PATH to the installed vendor directory"
        )
    cann, vendor = Path(cann_path).resolve(), Path(vendor_path).resolve()
    if not (
        vendor / "op_api/include/aclnnop/aclnn_segment_aware_ragged_attention.h"
    ).is_file():
        raise RuntimeError(
            "The vendor directory must contain the generated ACLNN header"
        )

    subprocess.run(
        [
            "g++",
            "-O2",
            "-std=c++17",
            "-fPIC",
            "-shared",
            str(HERE / "aclnn_runner.cpp"),
            f"-I{cann / 'include'}",
            f"-I{vendor / 'op_api/include'}",
            f"-L{cann / 'lib64'}",
            f"-L{vendor / 'op_api/lib'}",
            f"-Wl,-rpath,{vendor / 'op_api/lib'}",
            "-lcust_opapi",
            "-lascendcl",
            "-lnnopbase",
            "-o",
            str(output),
        ],
        check=True,
    )
    library = ctypes.CDLL(str(output))
    library.RunAccuracyCase.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
    ]
    library.RunAccuracyCase.restype = ctypes.c_int
    library.aclGetRecentErrMsg.restype = ctypes.c_char_p
    return library


def run_on_device(library, inputs):
    tensors = [tensor.npu() for tensor in inputs]
    query, key, _, _, offsets, rules, _, cache, _, table, _ = tensors
    output = torch.full_like(query, float("nan"))
    buffers = (ctypes.c_void_p * 12)(
        *[tensor.data_ptr() for tensor in [*tensors, output]]
    )
    geometry = (ctypes.c_int64 * 8)(
        query.shape[0],
        query.shape[1],
        key.shape[1],
        query.shape[2],
        offsets.shape[0],
        rules.numel(),
        cache.shape[0],
        table.shape[1],
    )
    stream = torch.npu.current_stream().npu_stream
    status = library.RunAccuracyCase(buffers, geometry, stream)
    if status != 0:
        message = (library.aclGetRecentErrMsg() or b"").decode(errors="replace")
        raise RuntimeError(f"ACLNN failed with status {status}. {message}")
    return output.cpu()
