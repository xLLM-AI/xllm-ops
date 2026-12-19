"""CPU float64 reference for FusedGdnConvQkvGate; calc_expect_func narrows outputs for AscendOpTest."""
import os
import numpy as np
import torch
from ml_dtypes import bfloat16

torch.set_num_threads(int(os.environ.get("GDN_CONV_GOLDEN_THREADS", "8")))


def gdn_conv_qkv_gate_reference(qkv, conv_weight, conv_cache, cu_seqlens,
                                conv_read_indices, conv_write_indices,
                                initial_state, a, b, a_log, dt_bias,
                                key_dim, value_dim, compute_gate=True,
                                cache_col_offset=0):
    """Exact float64 reference implementation of FusedGdnConvQkvGate."""
    qkv64 = qkv.double()
    w64 = conv_weight.double()
    cache_in = conv_cache.double()
    cache_out = cache_in.clone()

    kernel_size, conv_dim = w64.shape
    assert 2 * int(key_dim) + int(value_dim) == conv_dim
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


def calc_reference_float64(qkv, conv_weight, conv_cache, cu_seqlens,
                           conv_read_indices, conv_write_indices,
                           initial_state, a, b, a_log, dt_bias,
                           key_dim, value_dim, compute_gate=True,
                           cache_col_offset=0):
    """Consume the exact input arrays, retaining unquantized float64 outputs."""
    flt = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32)).double()
    i32 = lambda x: torch.from_numpy(np.asarray(x, dtype=np.int32)).long()
    bl = lambda x: torch.from_numpy(np.asarray(x, dtype=np.bool_))
    outs = gdn_conv_qkv_gate_reference(
        flt(qkv), flt(conv_weight), flt(conv_cache),
        i32(cu_seqlens), i32(conv_read_indices), i32(conv_write_indices),
        bl(initial_state), flt(a), flt(b), flt(a_log), flt(dt_bias),
        key_dim=int(key_dim), value_dim=int(value_dim),
        compute_gate=bool(compute_gate), cache_col_offset=int(cache_col_offset),
    )
    return tuple(o.numpy() for o in outs)


def calc_expect_func(qkv, conv_weight, conv_cache, cu_seqlens,
                     conv_read_indices, conv_write_indices,
                     initial_state, a, b, a_log, dt_bias,
                     key_dim, value_dim, compute_gate=True,
                     cache_col_offset=0):
    """AscendOpTest expects outputs narrowed to target dtypes; strict checking uses calc_reference_float64."""
    outs = calc_reference_float64(
        qkv, conv_weight, conv_cache, cu_seqlens,
        conv_read_indices, conv_write_indices, initial_state,
        a, b, a_log, dt_bias,
        key_dim=key_dim, value_dim=value_dim,
        compute_gate=compute_gate, cache_col_offset=cache_col_offset,
    )
    q_arr = np.asarray(qkv)
    if q_arr.dtype == bfloat16:
        out_dt = bfloat16
    elif q_arr.dtype == np.float16:
        out_dt = np.float16
    else:
        out_dt = np.float32
    return [np.asarray(o, dtype=out_dt) for o in outs]
