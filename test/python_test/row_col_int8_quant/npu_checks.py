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

"""Exercise an installed ACLNN package in a dedicated pytest process on device 0."""

import ctypes as ct
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest

from .task import golden

_ACL_FLOAT, _ACL_FLOAT16, _ACL_INT8 = 0, 1, 2
_ACL_FORMAT_ND = 2
_HUGE_FIRST, _HOST_TO_DEVICE, _DEVICE_TO_HOST = 0, 1, 2
_CASES = {case["case_name"]: case for case in golden.CASES}
_EXTRA = golden.COVERAGE["extra_input_case_ids"]


def _check(status: int) -> None:
    assert status == 0, f"ACL status {status}"


@pytest.fixture(scope="module")
def runtime():
    vendor = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)[0]
    if not vendor:
        pytest.skip("Set ASCEND_CUSTOM_OPP_PATH to the installed RowColInt8Quant vendor")
    api = ct.CDLL(str((Path(vendor) / "op_api/lib/libcust_opapi.so").resolve(strict=True)))
    acl = ct.CDLL("libascendcl.so")
    meta = ct.CDLL("libnnopbase.so")
    ptr, size, dim = ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_int64)
    acl.aclrtCreateStream.argtypes = [ct.POINTER(ptr)]
    acl.aclrtDestroyStream.argtypes = acl.aclrtSynchronizeStream.argtypes = [ptr]
    acl.aclrtMalloc.argtypes = [ct.POINTER(ptr), size, ct.c_int]
    acl.aclrtFree.argtypes = [ptr]
    acl.aclrtMemcpy.argtypes = [ptr, size, ptr, size, ct.c_int]
    meta.aclCreateTensor.restype = ptr
    meta.aclCreateTensor.argtypes = [
        dim,
        ct.c_uint64,
        ct.c_int,
        dim,
        ct.c_int64,
        ct.c_int,
        dim,
        ct.c_uint64,
        ptr,
    ]
    meta.aclDestroyTensor.argtypes = [ptr]
    api.aclnnRowColInt8QuantGetWorkspaceSize.argtypes = [ptr] * 5 + [ct.POINTER(ct.c_uint64), ct.POINTER(ptr)]
    api.aclnnRowColInt8Quant.argtypes = [ptr, ct.c_uint64, ptr, ptr]

    with ExitStack() as cleanup:
        _check(acl.aclInit(None))
        cleanup.callback(lambda: _check(acl.aclFinalize()))
        _check(acl.aclrtSetDevice(0))
        cleanup.callback(lambda: _check(acl.aclrtResetDevice(0)))
        stream = ptr()
        _check(acl.aclrtCreateStream(ct.byref(stream)))
        cleanup.callback(lambda: _check(acl.aclrtDestroyStream(stream)))
        yield acl, meta, api, stream


@pytest.mark.parametrize("name", [*_CASES, *_EXTRA])
def test_installed_aclnn(runtime, name: str) -> None:
    acl, meta, api, stream = runtime
    case = _CASES[name.split("__extra_seed_")[0]]
    if name in _EXTRA:
        case = {**case, "case_name": name, "kind": "random", "performance": False}
    x = golden.generate(case)
    expected = golden.calculate(x)
    outputs = [np.empty_like(a) for a in expected]
    with ExitStack() as cleanup:

        def allocate(nbytes: int) -> int:
            address = ct.c_void_p()
            _check(acl.aclrtMalloc(ct.byref(address), nbytes, _HUGE_FIRST))
            cleanup.callback(lambda: _check(acl.aclrtFree(address)))
            assert address.value is not None
            return address.value

        descriptors, addresses = [], []
        types = (_ACL_FLOAT16, _ACL_INT8, _ACL_INT8, _ACL_FLOAT, _ACL_FLOAT)
        for index, (array, dtype) in enumerate(zip([x, *outputs], types, strict=True)):
            # Start the 12 extra inputs one FP16 element into their allocations.
            offset = x.itemsize if index == 0 and name in _EXTRA else 0
            address = allocate(array.nbytes + offset) + offset
            dims = (ct.c_int64 * array.ndim)(*array.shape)
            strides = (ct.c_int64 * array.ndim)(*(s // array.itemsize for s in array.strides))
            tensor = meta.aclCreateTensor(
                dims, array.ndim, dtype, strides, 0, _ACL_FORMAT_ND, dims, array.ndim, address
            )
            assert tensor
            cleanup.callback(lambda t=tensor: _check(meta.aclDestroyTensor(t)))
            descriptors.append(tensor)
            addresses.append(address)

        _check(acl.aclrtMemcpy(addresses[0], x.nbytes, x.ctypes.data, x.nbytes, _HOST_TO_DEVICE))
        size, executor = ct.c_uint64(), ct.c_void_p()
        _check(api.aclnnRowColInt8QuantGetWorkspaceSize(*descriptors, ct.byref(size), ct.byref(executor)))
        workspace = allocate(size.value) if size.value else None
        _check(api.aclnnRowColInt8Quant(workspace, size.value, executor, stream))
        _check(acl.aclrtSynchronizeStream(stream))
        for array, address in zip(outputs, addresses[1:], strict=True):
            _check(acl.aclrtMemcpy(array.ctypes.data, array.nbytes, address, array.nbytes, _DEVICE_TO_HOST))
        after = np.empty_like(x)
        _check(acl.aclrtMemcpy(after.ctypes.data, x.nbytes, addresses[0], x.nbytes, _DEVICE_TO_HOST))
        np.testing.assert_array_equal(after.view(np.uint16), x.view(np.uint16))

    for i in (2, 3):
        np.testing.assert_array_equal(outputs[i].view(np.uint32), expected[i].view(np.uint32))
    for i, maxima in enumerate((expected[2][:, None], expected[3][None, :])):
        golden.check_quantized(
            outputs[i],
            expected[i],
            golden.scaled(x, maxima),
            exact=case["kind"].startswith("ties") or case["kind"] in {"zeros", "signed_zero"},
        )
