"""ctypes wrapper to invoke the installed aclnn FusedGdnConvQkvGate op from Python/torch_npu."""
import ctypes
import os
import torch
import torch_npu  # noqa: F401

CANN = os.environ.get("ASCEND_HOME_PATH") or "/usr/local/Ascend/cann-9.2.2"
OPAPI = os.environ.get("GDN_OPAPI") or os.path.join(CANN, "opp/vendors/custom_xllm_math/op_api")


def _lib_path(name):
    for base in (os.path.join(CANN, "aarch64-linux/lib64"), os.path.join(CANN, "lib64")):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return os.path.join(CANN, "aarch64-linux/lib64", name)


_lib_nnopbase = ctypes.CDLL(_lib_path("libnnopbase.so"), mode=ctypes.RTLD_GLOBAL)
_lib_ascendcl = ctypes.CDLL(_lib_path("libascendcl.so"), mode=ctypes.RTLD_GLOBAL)
_lib_opapi = ctypes.CDLL(os.path.join(OPAPI, "lib/libcust_opapi.so"), mode=ctypes.RTLD_GLOBAL)

_lib_nnopbase.aclCreateTensor.restype = ctypes.c_void_p
_lib_nnopbase.aclCreateTensor.argtypes = [
    ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_void_p,
]
_lib_nnopbase.aclDestroyTensor.restype = ctypes.c_int
_lib_nnopbase.aclDestroyTensor.argtypes = [ctypes.c_void_p]

_get_ws = _lib_opapi.aclnnFusedGdnConvQkvGateGetWorkspaceSize
_get_ws.restype = ctypes.c_int
_get_ws.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int64, ctypes.c_int64, ctypes.c_bool, ctypes.c_int64] + \
    [ctypes.c_void_p] * 6 + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p)]
_exec = _lib_opapi.aclnnFusedGdnConvQkvGate
_exec.restype = ctypes.c_int
_exec.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]

_ACL_DTYPE = {
    torch.bfloat16: 27,
    torch.float16: 1,
    torch.float32: 0,
    torch.int32: 3,
    torch.bool: 12,
}


class _TensorHolder:
    def __init__(self, tensor):
        self.tensor = tensor
        shape = list(tensor.shape)
        self._shape = (ctypes.c_int64 * max(1, len(shape)))(*shape) if shape else (ctypes.c_int64 * 1)(0)
        self._ptr = _lib_nnopbase.aclCreateTensor(
            self._shape, len(shape), _ACL_DTYPE[tensor.dtype],
            None, 0, 2, self._shape, len(shape), tensor.data_ptr())

    def destroy(self):
        ptr = getattr(self, "_ptr", None)
        if ptr:
            _lib_nnopbase.aclDestroyTensor(ptr)
            self._ptr = None

    def __del__(self):
        self.destroy()


def run_op(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
           initial_state, a, b, a_log, dt_bias, key_dim, value_dim,
           compute_gate=True, cache_col_offset=0, outputs=None):
    """Run op on current torch_npu stream; conv_cache_out aliases conv_cache in-place."""
    num_tokens = qkv.shape[0]
    num_heads = a.shape[1]
    if outputs is None:
        q_out = torch.empty((num_tokens, key_dim), dtype=qkv.dtype, device=qkv.device)
        k_out = torch.empty((num_tokens, key_dim), dtype=qkv.dtype, device=qkv.device)
        v_out = torch.empty((num_tokens, value_dim), dtype=qkv.dtype, device=qkv.device)
        g_out = torch.empty((num_tokens, num_heads), dtype=qkv.dtype, device=qkv.device)
        beta_out = torch.empty((num_tokens, num_heads), dtype=qkv.dtype, device=qkv.device)
        outputs = (q_out, k_out, v_out, g_out, beta_out)
    q_out, k_out, v_out, g_out, beta_out = outputs

    holders = []
    out_holders = []
    try:
        for t in [qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices, conv_write_indices,
                  initial_state, a, b, a_log, dt_bias]:
            holders.append(_TensorHolder(t))
        for t in [q_out, k_out, v_out, g_out, beta_out]:
            out_holders.append(_TensorHolder(t))
        cache_holder = holders[2]  # in-place alias for conv_cache_out

        ws_size = ctypes.c_uint64(0)
        executor = ctypes.c_void_p()
        ret = _get_ws(
            holders[0]._ptr, holders[1]._ptr, holders[2]._ptr, holders[3]._ptr, holders[4]._ptr,
            holders[5]._ptr, holders[6]._ptr, holders[7]._ptr, holders[8]._ptr, holders[9]._ptr,
            holders[10]._ptr, key_dim, value_dim, bool(compute_gate), cache_col_offset,
            out_holders[0]._ptr, out_holders[1]._ptr, out_holders[2]._ptr, out_holders[3]._ptr,
            out_holders[4]._ptr, cache_holder._ptr,
            ctypes.byref(ws_size), ctypes.byref(executor))
        if ret != 0:
            raise RuntimeError(f"GetWorkspaceSize failed ret={ret}")
        ws_buf = None
        if ws_size.value > 0:
            ws_buf = torch.empty(ws_size.value, dtype=torch.uint8, device=qkv.device)
        stream = torch.npu.current_stream().npu_stream
        ret = _exec(ws_buf.data_ptr() if ws_buf is not None else None, ws_size.value,
                    executor, ctypes.c_void_p(stream))
        if ret != 0:
            raise RuntimeError(f"aclnnFusedGdnConvQkvGate failed ret={ret}")
        return {
            "q_out": q_out, "k_out": k_out, "v_out": v_out, "g_out": g_out,
            "beta_out": beta_out, "conv_cache_out": conv_cache,
            "workspace_size": ws_size.value,
        }
    finally:
        for h in holders:
            h.destroy()
        for h in out_holders:
            h.destroy()
