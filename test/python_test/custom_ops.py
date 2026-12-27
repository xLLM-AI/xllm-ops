import torch
import custom_ops_lib


CHUNK_SIZE = 128


def ada_rms_norm_npu(x, scale, shift, weight=None, eps=1e-6):
    return custom_ops_lib.ada_rms_norm(x, scale, shift, weight, eps)


# rms_norm_channels: channel-axis RMSNorm on a contiguous [B, C, T, H, W] tensor.
def rms_norm_channels_npu(value, gamma, eps=1e-12):
    return custom_ops_lib.rms_norm_channels(value, gamma, eps)


# x_attention
def x_attention_npu(query, key_cache, value_cache, unshared_key, unshared_value, actual_shared_kvlen, decode_step, 
                    shared_block_tables = None, 
                    unshared_block_tables = None,
                    scale_value = None):
    if scale_value is None:
        scale_value = 0.0
    return custom_ops_lib.x_attention(query, key_cache, value_cache, unshared_key, unshared_value, 
                                      shared_block_tables, unshared_block_tables, actual_shared_kvlen, decode_step, scale_value)

# cross_attention
def cross_attention_npu(query, key_cache, value_cache, block_table, actual_kv_lens, scale_value=None):
    if scale_value is None:
        scale_value = 0.0
    return custom_ops_lib.cross_attention(query, key_cache, value_cache, block_table, actual_kv_lens, scale_value)

# reshape cache kv
def cache_unshared_kv_npu(x_key_block, x_value_block, curr_key, curr_value, block_table, decode_step):
    return custom_ops_lib.cache_unshared_kv(x_key_block, x_value_block, curr_key, curr_value, block_table, decode_step)


def reshape_and_cache_a5_npu(key, value, key_cache, value_cache, slot_mapping):
    return custom_ops_lib.reshape_and_cache_a5(
        key, value, key_cache, value_cache, slot_mapping)


# select unshared kv
def select_unshared_kv_npu(beam_index, x_key_block, x_value_block, block_table, group_token_num, decode_step, beam_size, layer_num):
    return custom_ops_lib.select_unshared_kv(beam_index, x_key_block, x_value_block, block_table, group_token_num, decode_step, beam_size, layer_num)

# beam search group
def beam_search_group_npu(log_probs, top_tokens, top_probs, sequence, current_step, top_k):
    return custom_ops_lib.beam_search_group(log_probs, top_tokens, top_probs, sequence, current_step, top_k)


def beam_search_npu(log_probs, top_tokens, top_probs):
    return custom_ops_lib.beam_search(log_probs, top_tokens, top_probs)


def beam_search_rec_final_select_npu(log_probs: torch.Tensor,
                                     top_tokens: torch.Tensor,
                                     top_probs: torch.Tensor,
                                     sequence: torch.Tensor,
                                     current_step: int,
                                     result_width: int
                                     ) -> tuple[torch.Tensor, torch.Tensor,
                                                torch.Tensor, torch.Tensor]:
    return custom_ops_lib.beam_search_rec_final_select(
        log_probs, top_tokens, top_probs, sequence, current_step, result_width
    )

# causal_conv1d_fn
def causal_conv1d_npu( x, weight, conv_state, bias_opt, query_start_loc_opt,
                    cache_indices_opt,
                    initial_state_mode_opt,
                    num_accepted_tokens_opt,
                    activation_mode,
                    pad_slot_id,
                    run_mode):
    return  custom_ops_lib.causal_conv1d( x, weight, conv_state, bias_opt, query_start_loc_opt,
                    cache_indices_opt,
                    initial_state_mode_opt,
                    num_accepted_tokens_opt,
                    activation_mode,
                    pad_slot_id,
                    run_mode)

# recurrent_gated_delta_rule
def recurrent_gated_delta_rule_npu(query, key, value, state, beta,
                                scale,
                                actual_seq_lengths,
                                ssm_state_indices,
                                num_accepted_tokens,
                                g,
                                gk):
    return  custom_ops_lib.recurrent_gated_delta_rule(query, key, value, state, beta,
                                scale,
                                actual_seq_lengths,
                                ssm_state_indices,
                                num_accepted_tokens,
                                g,
                                gk)


def rec_constrained_topk_npu(logits, sequence_group, first_token_ids,
                             prefix1_offsets, prefix1_values,
                             prefix1_pair_keys, prefix2_value_offsets,
                             prefix2_values, temperatures, current_step,
                             top_k, max_prefix1_degree,
                             max_prefix2_degree):
    return custom_ops_lib.rec_constrained_topk(
        logits,
        sequence_group,
        first_token_ids,
        prefix1_offsets,
        prefix1_values,
        prefix1_pair_keys,
        prefix2_value_offsets,
        prefix2_values,
        temperatures,
        current_step,
        top_k,
        max_prefix1_degree,
        max_prefix2_degree,
    )


_MEGA_MASK_CACHE = {}
_MEGA_MINUS_IDENTITY_CACHE = {}


def _mega_device_key(device):
    index = 0 if device.index is None else device.index
    return device.type, index


def _mega_get_masks(device):
    key = _mega_device_key(device)
    if key not in _MEGA_MASK_CACHE:
        mask_lower = torch.tril(torch.ones(CHUNK_SIZE, CHUNK_SIZE, device=device), diagonal=-1).float()
        mask_full = torch.tril(torch.ones(CHUNK_SIZE, CHUNK_SIZE, device=device), diagonal=0).float()
        _MEGA_MASK_CACHE[key] = (mask_lower, mask_full)
    return _MEGA_MASK_CACHE[key]


def _mega_get_minus_identity(device, dtype):
    key = (*_mega_device_key(device), dtype)
    if key not in _MEGA_MINUS_IDENTITY_CACHE:
        minus_identity = torch.zeros(CHUNK_SIZE, CHUNK_SIZE, device=device, dtype=dtype)
        minus_identity.fill_diagonal_(-1)
        _MEGA_MINUS_IDENTITY_CACHE[key] = minus_identity
    return _MEGA_MINUS_IDENTITY_CACHE[key]


def _mega_total_chunks(cu_seqlens):
    cu = cu_seqlens.cpu().tolist()
    return sum((int(end) - int(start) + CHUNK_SIZE - 1) // CHUNK_SIZE for start, end in zip(cu, cu[1:]))


# layer_norm_fwd (gated group (rms)norm, Mamba2-style)
def layer_norm_fwd_npu(x, weight, bias=None, z=None, eps=1e-6, group_size=-1,
                       norm_before_gate=True, is_rms_norm=False):
    return custom_ops_lib.layer_norm_fwd(
        x, weight, bias, z, eps, group_size, norm_before_gate, is_rms_norm)


# ecr_routing_normalize_compact (S4 top-p selection + weight normalization)
#   prob [E,S] fp32, tau_val/tau_idx [E,B], sums/cnts [S]; returns
#   (ids int32 [E,C], weights fp32 [E,C]) with unused slots -1/0.
#   Positions are written per sample slice in token order; tauIdx is
#   sample-local. Zero/one seq_lengths entry means one global sample whose
#   single value is ignored; otherwise nonnegative lengths sum to S.
def ecr_routing_normalize_compact_npu(prob, tau_val, tau_idx, sums, cnts,
                                      seq_lengths=(), top_p=1.0, eps=1e-9):
    if isinstance(seq_lengths, torch.Tensor):
        seq_lengths = seq_lengths.detach().cpu().tolist()
    else:
        seq_lengths = [int(item) for item in seq_lengths]
    return custom_ops_lib.ecr_routing_normalize_compact(
        prob, tau_val, tau_idx, sums, cnts, seq_lengths, top_p, eps)


# ecr_expert_selection_threshold (S2 top-p threshold detection)
#   prob [E,S] fp32; returns (tau_val fp32 [E,B], tau_idx int32 [E,B],
#   n_gt int32 [E,B]). tauIdx is sample-local, ties go to the smaller token.
#   Empty samples are thresholded as (2.0, -1, 0). Zero/one seq_lengths entry
#   means one global sample whose single value is ignored; otherwise
#   nonnegative lengths sum to S.
def ecr_expert_selection_threshold_npu(prob, seq_lengths=(), top_p=1.0):
    if isinstance(seq_lengths, torch.Tensor):
        seq_lengths = seq_lengths.detach().cpu().tolist()
    else:
        seq_lengths = [int(item) for item in seq_lengths]
    return custom_ops_lib.ecr_expert_selection_threshold(
        prob, seq_lengths, top_p)


# ecr_token_routing_statistics (S3 per-token selection statistics)
#   prob [E,S] fp32, tau_val fp32 [E,B], tau_idx int32 [E,B]; returns
#   (sums fp32 [S], cnts fp32 [S]). A token counts for an expert when its
#   probability is above tau_val, or equal to it with a sample-local index not
#   past tau_idx. Lengths follow the S2 convention.
def ecr_token_routing_statistics_npu(prob, tau_val, tau_idx, seq_lengths=()):
    if isinstance(seq_lengths, torch.Tensor):
        seq_lengths = seq_lengths.detach().cpu().tolist()
    else:
        seq_lengths = [int(item) for item in seq_lengths]
    return custom_ops_lib.ecr_token_routing_statistics(
        prob, tau_val, tau_idx, seq_lengths)


def mega_moe_ec_router_npu(x, weight, weight_nz):
    return custom_ops_lib.mega_moe_ec_router(x, weight, weight_nz)


# moe_fused_add_topk (MoE fused sigmoid + group topk routing)
def moe_fused_add_topk_npu(x, add_num, group_num, group_topk, top_n, top_k,
                           mapping_num=None, mapping_table=None,
                           activate_type=0, is_norm=True, scale=1.0,
                           enable_expert_mapping=False):
    return custom_ops_lib.moe_fused_add_topk(
        x, add_num, mapping_num, mapping_table,
        group_num, group_topk, top_n, top_k,
        activate_type, is_norm, scale, enable_expert_mapping)


# moe_fused_reducesum_div (row-wise normalization: x / sum(x, dim=-1))
def moe_fused_reducesum_div_npu(input):
    return custom_ops_lib.moe_fused_reducesum_div(input)


# replace_token (replace negative token ids with last-step output tokens)
def replace_token_npu(forked_token_ids, last_step_output_token_ids):
    return custom_ops_lib.replace_token(forked_token_ids,
                                        last_step_output_token_ids)

# rejection_sample (greedy or random speculative verification)
def rejection_sample_npu(target_logits, draft_ids, draft_logits=None,
                         uniforms=None, do_sample=None):
    return custom_ops_lib.rejection_sample(
        target_logits, draft_ids, draft_logits, uniforms, do_sample)


def mtp_prepare_next_draft_npu(accepted_tokens, accepted_embeddings,
                               embedding_placeholder, base_positions,
                               base_kv_seq_lens, block_tables, block_size):
    return custom_ops_lib.mtp_prepare_next_draft(
        accepted_tokens,
        accepted_embeddings,
        embedding_placeholder,
        base_positions,
        base_kv_seq_lens,
        block_tables,
        block_size,
    )


# convert_kv_cache_format (in-place ND2NZ rewrite of k/v cache blocks)
def convert_kv_cache_format_npu(k_cache_ptr, v_cache_ptr, kv_cache_offset,
                                kv_seq_len, is_prefill, num_kv_heads,
                                head_size_k, head_size_v):
    return custom_ops_lib.convert_kv_cache_format(
        k_cache_ptr, v_cache_ptr, kv_cache_offset, kv_seq_len,
        is_prefill, num_kv_heads, head_size_k, head_size_v)


# scatter_nd_update_v2 (in-place scatter: var.flat[gmIdx*L : ...] = updates[row])
def scatter_nd_update_v2_npu(var, indices, updates, strides):
    return custom_ops_lib.scatter_nd_update_v2(var, indices, updates, strides)


# quant_lightning_indexer_v2_metadata_va (AICPU-only metadata producer for the
# QLI V2 candidate path): builds the 1024 x int32 per-core tiling metadata that
# the fused top-k kernel consumes. Every tensor input is optional; the output
# device is resolved from the first present tensor. Returns the 1024-length
# int32 metadata tensor.
def quant_lightning_indexer_v2_metadata_va_npu(
        num_heads_q, num_heads_k, head_dim, topk, quant_mode,
        cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k,
        batch_size, max_seqlen_q, max_seqlen_k, layout_q, layout_k,
        mask_mode, cmp_ratio):
    return custom_ops_lib.quant_lightning_indexer_v2_metadata_va(
        num_heads_q, num_heads_k, head_dim, topk, quant_mode,
        cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k,
        batch_size, max_seqlen_q, max_seqlen_k, layout_q, layout_k,
        mask_mode, cmp_ratio)


# inplace_partial_rotary_mul (in-place interleaved partial RoPE on x[..., start:end])
#   x: [B, S, N, allHeadDim]; cos/sin: [B, S, 1, headDim] with headDim=end-start
#   mode must be 1 (interleave); partial_slice=[start, end]
def inplace_partial_rotary_mul_npu(x, cos, sin, mode, partial_slice):
    return custom_ops_lib.inplace_partial_rotary_mul(x, cos, sin, mode, partial_slice)


# hc_post (per-token fused combine:
#   y[b,hc,d] = sum_j residual[b,j,d]*comb[b,j,hc] + x[b,d]*post[b,hc])
def hc_post_npu(x, residual, post, comb):
    return custom_ops_lib.hc_post(x, residual, post, comb)


def hc_post_va_npu(x, residual, post, comb):
    return custom_ops_lib.hc_post_va(x, residual, post, comb)


def add_rms_norm_bias_npu(x1, x2, gamma, beta=None, eps=1e-6):
    return custom_ops_lib.add_rms_norm_bias(x1, x2, gamma, beta, eps)


# fused_matmul_add_rms_norm_bias: fused MatMul + AddRmsNormBias (bf16).
#   x:[rows,hidden] or [batch,seq,hidden], weight:[columns,hidden],
#   residual matching x leading dims + [columns], gamma:[columns],
#   optional beta:[columns].
#   Returns (y, rstd, x_out): y/x_out [rows,columns] bf16, rstd [rows,1] fp32
#   (flattened rows = batch*seq for 3D input).
def fused_matmul_add_rms_norm_bias_npu(x, weight, residual, gamma,
                                       beta=None, eps=1e-6):
    return custom_ops_lib.fused_matmul_add_rms_norm_bias(
        x, weight, residual, gamma, beta, eps)


# rms_norm_cast_va: RMSNorm + fp32 cast (dual output).
#   rstd = 1/sqrt(mean(x^2, -1) + eps); y = x*rstd*gamma (input dtype);
#   y_fp32 = y widened to fp32 (already-rounded result for MoE routing).
#   x:(...,H) fp16/bf16, gamma:(H,) same dtype. epsilon default 1e-6.
def rms_norm_cast_va_npu(x, gamma, epsilon=1e-6):
    return custom_ops_lib.rms_norm_cast_va(x, gamma, epsilon)


def gamma_add_rms_norm_npu(x1, x2, gamma, eps=1e-6,
                           add_gamma_offset=False):
    return custom_ops_lib.gamma_add_rms_norm(
        x1, x2, gamma, eps, add_gamma_offset)


def add_gamma_add_rms_norm_npu(x1, x2, x3, gamma, eps=1e-6,
                               add_gamma_offset=False):
    return custom_ops_lib.add_gamma_add_rms_norm(
        x1, x2, x3, gamma, eps, add_gamma_offset)


# sigmoid_mul: out = x * sigmoid(gate), bf16 2-D, gate [M,N] or [M,1].
def sigmoid_mul_npu(x, gate):
    return custom_ops_lib.sigmoid_mul(x, gate)


def segment_aware_ragged_attention(
    query, key, value, q_seq_starts, segment_offsets, segment_rules,
    prefix_lens, key_cache, value_cache, block_table, sm_scale,
):
    return custom_ops_lib.segment_aware_ragged_attention(
        query, key, value, q_seq_starts, segment_offsets, segment_rules,
        prefix_lens, key_cache, value_cache, block_table, sm_scale,
    )


# split_qkv_norm_rope: fused SplitQKV + QK-RMSNorm + RoPE (NeoX half-split).
#   qkv:[B,S,(Nq+2*Nk)*D+tail], gamma:[D], cos/sin:[B,S,rope_stride].
#   Returns (q, k, v): BSND [B,S,H*D] or BNSD [B,H,S,D] when layout_bnsd=True.
def split_qkv_norm_rope_npu(qkv, q_gamma, k_gamma, cos, sin, num_q_heads,
                            num_kv_heads, eps=1e-6, gqa_expand=False,
                            layout_bnsd=False, kv_interleaved=False,
                            rope_dim=0):
    return custom_ops_lib.split_qkv_norm_rope(
        qkv, q_gamma, k_gamma, cos, sin, num_q_heads, num_kv_heads, eps,
        gqa_expand, layout_bnsd, kv_interleaved, rope_dim)


# fused_qkv_rmsnorm_rope_pa_kv_cache: fused QKV projection + QK-RMSNorm + RoPE.
#   x:[batch,seq,hidden], weight:[(q_heads+2*kv_heads)*128,hidden],
#   q_gamma/k_gamma:[128], cos_sin_cache:[max_pos,2*rope_dim] fp32,
#   positions:[batch*seq] or [batch,seq] int64,
#   optional q_bias:[q_heads*128], k_bias:[kv_heads*128].
#   Returns (q, k, v) flattened [batch*seq, q_heads*128] / [batch*seq, kv_heads*128].
def fused_qkv_rmsnorm_rope_pa_kv_cache_npu(
        x, weight, q_gamma, k_gamma, cos_sin_cache, positions, q_bias=None,
        k_bias=None, q_heads=32, kv_heads=8, rope_dim=128, has_bias=0,
        slot_mapping=None, key_cache=None, value_cache=None):
    return custom_ops_lib.fused_qkv_rmsnorm_rope_pa_kv_cache(
        x, weight, q_gamma, k_gamma, cos_sin_cache, positions, q_bias,
        k_bias, q_heads, kv_heads, rope_dim, has_bias, slot_mapping,
        key_cache, value_cache)


# qkv_part_rmsnorm_rope: per-part QKV projection + post-processing.
# x [1,rows,6144] bf16, weight [nCols,6144] bf16, gamma [128] bf16,
# rope [rows,128] fp32 (0:64=cos, 64:128=sin), part 0=Q 1=K 2=V 3=gate.
def qkv_part_rmsnorm_rope_npu(x, weight, gamma, rope, part):
    return custom_ops_lib.qkv_part_rmsnorm_rope(x, weight, gamma, rope, part)


def hc_pre_va_npu(
    hidden: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_mix: torch.Tensor | None = None,
    hc_mult: int = 4,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-6,
    hc_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return custom_ops_lib.hc_pre_va(
        hidden, hc_fn, hc_scale, hc_base, pre_mix, hc_mult, hc_sinkhorn_iters, norm_eps, hc_eps
    )


# hc_pre_sinkhorn (per-token: pre/post gating + sinkhorn-normalized comb_frag)
# mixes last dim = 2*hc_mult + hc_mult^2 ([pre | post | comb]).
# returns (y[bs,d] bf16, post[bs,hc_mult] fp32, comb_frag[bs,hc_mult,hc_mult] fp32)
def hc_pre_sinkhorn_npu(mixes, rsqrt, hc_scale, hc_base, x,
                        hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6):
    return custom_ops_lib.hc_pre_sinkhorn(
        mixes, rsqrt, hc_scale, hc_base, x,
        hc_mult, hc_sinkhorn_iters, hc_eps)


# moe_init_routing_custom
# row_idx_type: GATHER=0 / SCATTER=1
# expert_tokens_num_type: CUMSUM=0 / COUNT=1 / KEY_VALUE=2
# drop_pad_mode: DROPLESS=0 / DROP_PAD=1
# quant_mode: UNQUANT=-1 / DYNAMIC_QUANT=1
def moe_init_routing_custom_npu(x, expert_idx, active_num=-1, expert_num=8,
                                drop_pad_mode=0, expert_tokens_num_type=1,
                                expert_tokens_num_flag=True, quant_mode=-1,
                                row_idx_type=0):
    return custom_ops_lib.moe_init_routing_custom(
        x, expert_idx, active_num, expert_num, drop_pad_mode,
        expert_tokens_num_type, expert_tokens_num_flag, quant_mode, row_idx_type)


# moe_init_routing_v3
# Same aclnn signature as moe_init_routing_custom (only the backend op differs).
# row_idx_type: GATHER=0 / SCATTER=1
# expert_tokens_num_type: CUMSUM=0 / COUNT=1 / KEY_VALUE=2
# drop_pad_mode: DROPLESS=0 / DROP_PAD=1
# quant_mode: UNQUANT=-1 / DYNAMIC_QUANT=1
def moe_init_routing_v3_npu(x, expert_idx, active_num=-1, expert_num=8,
                            drop_pad_mode=0, expert_tokens_num_type=1,
                            expert_tokens_num_flag=True, quant_mode=-1,
                            row_idx_type=0):
    return custom_ops_lib.moe_init_routing_v3(
        x, expert_idx, active_num, expert_num, drop_pad_mode,
        expert_tokens_num_type, expert_tokens_num_flag, quant_mode, row_idx_type)


# moe_gating_top_k
# norm_type: SOFTMAX=0 / SIGMOID=1 / SOFTPLUS=2
# renorm: only 0 (RENORM_NO) supported
# out_flag=True to also output the full-expert xnorm (rows, expert_num) fp32.
# Returns (y, expert_idx, out): y=(rows,k), expert_idx=(rows,k) int32,
# out=(rows,expert_num) fp32.
def moe_gating_top_k_npu(x, k, bias=None, k_group=1, group_count=1,
                         group_select_mode=0, renorm=0, norm_type=0,
                         out_flag=False, routed_scaling_factor=1.0,
                         eps=1e-20):
    return custom_ops_lib.moe_gating_top_k(
        x, bias, k, k_group, group_count, group_select_mode, renorm,
        norm_type, out_flag, routed_scaling_factor, eps)


# moe_gating_top_k_hash
# Superset of moe_gating_top_k. When both input_ids and tid2eid are provided
# (hashFlag=1), expert_idx is looked up from tid2eid[input_ids[row]*k : +k]
# instead of topk. input_ids/tid2eid should be int32 to hit the without_group
# <int32,int32> branch.
def moe_gating_top_k_hash_npu(x, k, bias=None, input_ids=None, tid2eid=None,
                              k_group=1, group_count=1, group_select_mode=0,
                              renorm=0, norm_type=0, out_flag=False,
                              routed_scaling_factor=1.0, eps=1e-20):
    return custom_ops_lib.moe_gating_top_k_hash(
        x, bias, input_ids, tid2eid, k, k_group, group_count,
        group_select_mode, renorm, norm_type, out_flag,
        routed_scaling_factor, eps)


# hc_pre_inv_rms
# y = 1/sqrt(mean(x^2 over last two dims) + eps), output always fp32.
# x: (b,s,hc,d) -> y: (b,s,1)  or  x: (t,hc,d) -> y: (t,1).
# NOTE: large_d kernel path is only enabled when R = hc*d == 28672.
def hc_pre_inv_rms_npu(x, epsilon=1e-6):
    return custom_ops_lib.hc_pre_inv_rms(x, epsilon)


# BSND takes unscaled BF16 Q/K/V and the ordinary attention scale on A3.
# BNSD keeps its original dtype rules (FP32 output unless Q/K and V are mixed).
def laser_attention_npu(query, key, value, scale_value, head_num,
                        input_layout="BNSD", atten_mask=None, alibi_mask=None,
                        drop_mask=None, keep_prob=1.0, pre_tokens=2147483647,
                        next_tokens=1, is_high_precision=True, return_lse=False):
    """Return (lse, output). Request FP32 LSE for merging Ring blocks, otherwise lse is None."""
    return custom_ops_lib.laser_attention(
        query, key, value, atten_mask, alibi_mask, drop_mask,
        scale_value, head_num, input_layout, keep_prob, pre_tokens,
        next_tokens, is_high_precision, return_lse,
    )


# ring_attention_merge: one-shot merge of the partial attention outputs of ring
# attention. partial_out [blocks, heads, padded_rows, cols] bf16 holds one
# exp-sum-normalised output per K/V block, row_max and row_sum
# [blocks, heads, padded_rows] fp32 their softmax statistics. Returns the merged
# output [heads, padded_rows, cols] bf16; rows whose blocks are all empty
# (row_max=-inf, row_sum=0) come out as zeros.
def ring_attention_merge_npu(partial_out, row_max, row_sum):
    return custom_ops_lib.ring_attention_merge(partial_out, row_max, row_sum)


# x_flash_attention_infer: paged-KV flash-decoding attention (TND layout, causal mask).
# extra_tiling encodes per-core KV-split task assignment (SplitKvExtraInfo).
# The host tiling does NOT fill this; we build a single-core layout: core 0 handles
# the whole (batch x kvHead) range without KV-split (isSplitKV=false -> writes attn_out
# directly), all other cores are skipped (startBIdx = 0xFFFFFFFF).
# Layout (matches op_kernel SplitKvExtraInfo, ALL sizes fixed by struct):
#   CoreNode  = 6*uint32 + 2*uint64 = 40 bytes = 10 uint32 slots
#   SplitNode = 6*uint32 + 2*uint64 = 40 bytes = 10 uint32 slots
#   SplitKvExtraInfo = CoreNode[25] + SplitNode[25] +uint32 totalSplitNodeNum
#                    = 25*40 + 25*40 + 4 = 2004 bytes = 501 int32 elements
# NOTE: arrays are ALWAYS 25 (fixed by struct). cube core num (24) only decides
#       how many entries beyond core 0 are marked as "skip" (startBIdx=UINT32_MAX).
_XFA_MAX_KV_STACK_LEN = 512    # op_kernel MAX_KV_STACK_LEN
_XFA_NODE_ARRAY_LEN = 25       # coreInfo[25] / splitInfo[25] (fixed by struct)
_XFA_NODE_U32 = 10             # 6 u32 + 2 u64 (=4 u32) per node


def _build_xfa_extra_tiling(batch, kv_heads, kv_seqlen, device):
    import numpy as np
    UINT32_MAX = 0xFFFFFFFF
    cur_ks_block_num = (kv_seqlen + _XFA_MAX_KV_STACK_LEN - 1) // _XFA_MAX_KV_STACK_LEN
    n = _XFA_NODE_ARRAY_LEN
    core_info = np.zeros((n, _XFA_NODE_U32), dtype=np.uint32)
    # core 0 = single worker covering the whole (batch x kvHead) range, no KV split.
    # CoreNode u32 slots: [startBIdx, startN1Idx, startS2Idx, endBIdx, endN1Idx,
    #                      endS2Idx, lseOff_lo, lseOff_hi, oOff_lo, oOff_hi]
    core_info[0, 3] = batch - 1            # endBIdx
    core_info[0, 4] = kv_heads - 1         # endN1Idx
    core_info[0, 5] = cur_ks_block_num     # endS2Idx (== curKSBlockNum -> isSplitKV false)
    # start* and u64 offsets already 0
    for c in range(1, n):
        core_info[c, 0] = UINT32_MAX       # startBIdx -> skip core -> SyncAll only
    split_info = np.zeros((n, _XFA_NODE_U32), dtype=np.uint32)  # unused (totalSplitNodeNum=0)
    total_split_node_num = np.zeros((1,), dtype=np.uint32)      # 0 -> no combineScale work
    buf = np.concatenate([core_info.reshape(-1), split_info.reshape(-1),
                          total_split_node_num])
    t = torch.from_numpy(buf.view(np.int32).copy()).to(device)
    return t


# query: [numTokens, qHead, headDim] fp16/bf16 (TND). key_cache/value_cache paged:
# [numBlocks, blockSize, kvHead, headDim]. Returns attn_out [numTokens, qHead, headDim].
def x_flash_attention_infer_npu(query, key_cache, value_cache, block_table,
                                actual_q_lens, actual_kv_lens, q_head, kv_head,
                                scale, batch, kv_seqlen, mask=None, layout="TND"):
    extra_tiling = _build_xfa_extra_tiling(batch, kv_head, kv_seqlen, query.device)
    return custom_ops_lib.x_flash_attention_infer(
        query, key_cache, value_cache, mask, block_table,
        actual_q_lens, actual_kv_lens, extra_tiling,
        layout, q_head, kv_head, scale,
    )


# multi_latent_attention: DeepSeek MLA split-cache paged decode.
# Q/KV split into a NoPE (latent, 512-dim) part and a RoPE (64-dim) part; the
# kernel hardcodes embedding=512, rope=64. K = [kvCache|kvCacheRope] (576),
# V = kvCache NoPE part (512). Host tiling is fully automatic (no extra_tiling).
#   query      [numTokens, q_head, 512] fp16       queryRope   [numTokens, q_head, 64]
#   kvCache    [numBlocks, blockSize, kv_head, 512] kvCacheRope [numBlocks, blockSize, kv_head, 64]
#   block_tables [batch, maxBlocks] int32           contextLens [batch] int32
# Returns attenOut [numTokens, q_head, 512]. type=0 SPLIT_CACHE, maskType=0 NONE,
# isRing=0 (no lse). Use q_head < 128 to avoid the MTP TP1 special path.
def multi_latent_attention_npu(query, query_rope, kv_cache, kv_cache_rope,
                               block_tables, context_lens, q_head, kv_head,
                               scale, kv_seqlen, q_seqlen=None, mask=None,
                               mask_type=0, is_ring=0):
    if q_seqlen is None:
        q_seqlen = [-1]
    return custom_ops_lib.multi_latent_attention(
        query, query_rope, kv_cache, kv_cache_rope, block_tables, context_lens,
        mask, None, None, None,
        0, q_head, scale, kv_head, mask_type,
        q_seqlen, kv_seqlen, is_ring,
    )


# kv_quant_sparse_flash_attention_va: paged KV int8-quant sparse flash
# attention (vLLM variant). Returns (attention_out, softmax_max, softmax_sum);
# softmax outputs are empty unless return_softmax_lse=True.
# layout_query: "BSND" (query 4D) or "TND" (query 3D).
# layout_kv: e.g. "BSND" / "PA_BSND" / "PA_ND".
def kv_quant_sparse_flash_attention_va_npu(
        query, key, value, sparse_indices,
        scale_value=1.0, key_quant_mode=1, value_quant_mode=1,
        key_dequant_scale=None, value_dequant_scale=None,
        block_table=None, actual_seq_lengths_query=None,
        actual_seq_lengths_kv=None,
        sparse_block_size=1, layout_query="BSND", layout_kv="BSND",
        sparse_mode=3, pre_tokens=9223372036854775807,
        next_tokens=9223372036854775807, attention_mode=0,
        quant_scale_repo_mode=1, tile_size=128, rope_head_dim=64,
        return_softmax_lse=False):
    return custom_ops_lib.kv_quant_sparse_flash_attention_va(
        query, key, value, sparse_indices,
        scale_value, key_quant_mode, value_quant_mode,
        key_dequant_scale, value_dequant_scale,
        block_table, actual_seq_lengths_query, actual_seq_lengths_kv,
        sparse_block_size, layout_query, layout_kv,
        sparse_mode, pre_tokens, next_tokens, attention_mode,
        quant_scale_repo_mode, tile_size, rope_head_dim,
        return_softmax_lse)


# mega_chunk_gdn
def mega_chunk_gdn_npu(q, k, v, g, beta, scale=None, initial_state=None,
                       output_final_state=False, cu_seqlens=None):
    if scale is None:
        scale = k.shape[-1] ** -0.5

    q_dtype, k_dtype, v_dtype = q.dtype, k.dtype, v.dtype
    supported_compute_dtypes = (torch.float16, torch.bfloat16)
    compute_dtype = (
        q.dtype
        if q.dtype in supported_compute_dtypes and k.dtype == q.dtype and v.dtype == q.dtype
        else torch.float16
    )
    q, k, v, beta = (t.to(compute_dtype) for t in (q, k, v, beta))

    _, total_tokens, _, _ = q.shape
    num_value_heads = v.shape[-2]
    if cu_seqlens is None:
        cu32 = torch.tensor([0, total_tokens], dtype=torch.int32, device=q.device)
    else:
        cu32 = cu_seqlens.to(device=q.device, dtype=torch.int32)

    num_sequences = cu32.numel() - 1
    num_chunks = _mega_total_chunks(cu32)
    num_matrices = num_chunks * num_value_heads
    has_initial_state = initial_state is not None
    if has_initial_state:
        initial_state_arg = initial_state.to(compute_dtype)
    else:
        initial_state_arg = torch.zeros(
            num_sequences,
            num_value_heads,
            q.shape[-1],
            q.shape[-1],
            device=q.device,
            dtype=compute_dtype,
        )

    mask_lower, mask_full = _mega_get_masks(q.device)
    minus_identity = _mega_get_minus_identity(q.device, compute_dtype)

    (out, g_sum, _, _, _, _, a_inv, w, _, h, v_new, final_state) = custom_ops_lib.mega_chunk_gdn(
        q,
        k,
        v,
        g,
        beta,
        mask_lower,
        mask_full,
        minus_identity,
        cu32,
        initial_state_arg,
        num_matrices,
        has_initial_state,
    )

    h = h.view(1, num_chunks, num_value_heads, q.shape[-1], q.shape[-1])
    final_state_out = None
    if output_final_state:
        final_state_out = final_state.view(num_sequences, num_value_heads, q.shape[-1], q.shape[-1]).to(torch.float32)

    return (
        g_sum,
        (out * scale).to(q_dtype),
        a_inv.to(k_dtype),
        final_state_out,
        w.to(k_dtype),
        h.to(k_dtype),
        v_new.to(v_dtype),
    )


# pp_matmul_opt: c = a @ b^T
# a:(M,K), b:(N,K) -> c:(M,N), dtype bf16/fp16.
# constraints: K % 256 == 0, N % 256 == 0, M <= 24.
def pp_matmul_opt_npu(a, b):
    return custom_ops_lib.pp_matmul_opt(a, b)


# moe_grouped_matmul: grouped matmul, no quantization.
# x:(M,K) ND, weight:(G,K,N) ND ((G,N,K) when transpose_weight),
# group_list:(G,2) int32/int64 key-value [group_idx, count], y:(M,N).
def moe_grouped_matmul_npu(x, weight, group_list, transpose_weight=False):
    return custom_ops_lib.moe_grouped_matmul(x, weight, group_list, transpose_weight)


# grouped_matmul_weight_nz_qwen: bf16 grouped matmul over a single FRACTAL_NZ
# weight tensor, split_item=2 / group_type=0.
# x:(M,K) bf16 ND, weight:(E,K,N) bf16 logical view of the NZ pack
# (E,N/16,K/16,16,16), group_list:(G,) int64 (cumsum when group_list_type=0,
# per-group token count when 1), y:(M,N) bf16.
def grouped_matmul_weight_nz_qwen_npu(x, weight, group_list, group_list_type=0):
    return custom_ops_lib.grouped_matmul_weight_nz_qwen(
        x, weight, group_list, group_list_type)


# index_group_matmul: int8 grouped matmul + dequant.
# a:(M,K) int8, b:(G,K,N) int8, scale:(G,N) bf16, per_token_scale:(M,) float,
# group_list:(G,) int64 cumulative offset. Output c:(M,N) bf16.
def index_group_matmul_npu(a, b, scale, per_token_scale, group_list):
    return custom_ops_lib.index_group_matmul(a, b, scale, per_token_scale, group_list)


# dequant_swiglu_quant: swiglu + dynamic per-token quant.
# x:(rows,H) bf16/fp16 (simplest path, no bias/scale). Output y:(rows,H/2) int8, scale:(rows,) fp32.
# when activate_left=False, gate=x[:,H/2:], up=x[:,:H/2].
def dequant_swiglu_quant_npu(x, activate_left=False, quant_mode="dynamic"):
    return custom_ops_lib.dequant_swiglu_quant(x, activate_left, quant_mode)


# moe_grouped_matmul_swiglu_quant: int8 grouped matmul + dequant + swiglu + dynamic quant.
# x:(M,K) int8, weight:(G,K,2N) int8 (passed as ND, framework converts to NZ), weight_scale:(G,2N) float,
# x_scale:(M,) float, group_list:(G,) int64 cumulative offset.
# Output y:(M,N) int8, y_scale:(M,) fp32. N=2N/2.
def moe_grouped_matmul_swiglu_quant_npu(x, weight, weight_scale, x_scale, group_list):
    return custom_ops_lib.moe_grouped_matmul_swiglu_quant(
        x, weight, weight_scale, x_scale, group_list)


# grouped_matmul_swiglu_quant_v2: int8 pertoken chain identical to v1. The v2
# aclnn WeightNz entry only accepts MXFP8/MXFP4 (E4M3/E5M2 + E8M0 scale) on
# CANN 8.5.0, incompatible with our int8 golden. The C++ impl therefore routes
# to the v1 aclnnGroupedMatmulSwigluQuantWeightNZ (true int8 A8W8 path):
#   x=int8 (M,K) ND, weight=int8 (K,2N) NZ single tensor, weight_scale float32
#   (2N,), x_scale float32 (M,), group_list int64 CUMULATIVE offsets.
# Wrapper takes packed weight (G,K,2N) ND / weight_scale (G,2N) and a per-group
# COUNT group_list (groupListType=0); it casts weight to NZ and converts the
# count list to the cumulative form the v1 kernel expects.
def grouped_matmul_swiglu_quant_v2_npu(x, weight, weight_scale, x_scale,
                                    group_list, group_list_type=0):
    import torch
    import torch_npu
    torch_npu.npu.config.allow_internal_format = True
    E, K, N2 = weight.shape
    # v1 WeightNZ expects int8 weight in FRACTAL_NZ (single 3D tensor per the
    # packed (E,K,2N) layout). Cast the whole tensor once; op keeps NZ storage.
    weight_nz = torch_npu.npu_format_cast(weight.clone().contiguous(), 29)
    weight_scale = weight_scale.contiguous()  # (E, 2N) float32 ND
    # group_list_type 0 = per-group count -> convert to cumulative offsets that
    # the v1 kernel consumes.
    if group_list_type == 0:
        group_list = torch.cumsum(group_list.to(torch.int64), dim=0)
    return custom_ops_lib.grouped_matmul_swiglu_quant_v2(
        x, weight_nz, weight_scale, x_scale, group_list,
        group_list_type)


# rms_norm_dynamic_quant: RmsNorm + dynamic per-token int8 quant (dual output).
#   rstd = 1/sqrt(mean(x^2, -1) + eps); out = x*rstd*gamma (+ beta).
#   t1 = out*smooth1 (or out); scale1 = max(|t1|,-1)/127; y1 = round(t1/scale1).
#   t2/y2/scale2 mirror via smooth2. x:(...,H) bf16/fp16, gamma:(H,).
#   smooth1/smooth2:(H,) optional, beta:(H,) optional. Full-output path
#   (output_mask empty) writes all four: y1,y2 int8 (x shape), scale1,scale2
#   fp32 (x shape without last dim). H should be a multiple of 32.
def rms_norm_dynamic_quant_npu(x, gamma, smooth_scale1=None, smooth_scale2=None,
                               beta=None, epsilon=1e-6):
    return custom_ops_lib.rms_norm_dynamic_quant(
        x, gamma, smooth_scale1, smooth_scale2, beta, epsilon)


# lightning_indexer_quant: int8 grouped weighted dot-product indexer + topk.
#   query:(B,S1,N,128) int8, key:(B,S2,1,128) int8 (keyHeadNum must be 1),
#   weights/query_scale:(B,S1,N) fp16, key_scale:(B,S2,1) fp16.
#   score[b,s1,s2] = sum_n(w * qScale * kScale * sum_d(q*k)); topk descending
#   over valid s2 (causal when sparse_mode==3). Output int32
#   [B,S1,keyHeadNum,sparse_count], -1 padded. Non-PA (BSND key): block_table
#   / actual_seq_lengths are null and layout_query must equal layout_key.
def lightning_indexer_quant_npu(query, key, weights, query_scale, key_scale,
                                query_quant_mode=0, key_quant_mode=0,
                                layout_query="BSND", layout_key="BSND",
                                sparse_count=128, sparse_mode=0):
    return custom_ops_lib.lightning_indexer_quant(
        query, key, weights, query_scale, key_scale,
        query_quant_mode, key_quant_mode,
        layout_query, layout_key, sparse_count, sparse_mode)


# compressor: single-step fusion (matmul + gate + softmax + compressKV + RmsNorm + RoPE).
#   x:(B,S,HIDDEN), wkv/wgate:(COFF_D,HIDDEN), kv_state/score_state:(blockNum,blockSize,COFF_D) fp32 in-place,
#   ape:(CMP_RATIO,COFF_D) fp32, norm_weight:(HEAD_DIM), rope_sin/cos:(B,SR,ROPE_HEAD_DIM),
#   kv/score_block_table:(B,maxBlock) int32.
#   Output: cmp_kv (B, SR, HEAD_DIM). enable_grad=False -> auxiliary outputs are placeholder.
def compressor_npu(x, wkv, wgate, kv_state, score_state, ape, norm_weight,
                   rope_sin, rope_cos, kv_block_table, score_block_table,
                   rope_head_dim=64, cmp_ratio=128, coff=1,
                   norm_eps=1e-6, rotary_mode=1, enable_grad=False):
    return custom_ops_lib.compressor(
        x, wkv, wgate, kv_state, score_state, ape, norm_weight,
        rope_sin, rope_cos, kv_block_table, score_block_table,
        rope_head_dim, cmp_ratio, coff, norm_eps, rotary_mode, enable_grad)


# sparse_attn_sharedkv: two-stage (metadata + main) flash-attention with sliding window + sink.
#   query:(B,S1,N1,D), ori_kv:(blockNum,blockSize,KV_N,D) paged, ori_bt:(B,maxBlocks) int32,
#   seqused_kv:(B,) int32, sinks:(N1,) fp32.
#   Output: attn_out (B, S1, N1, D).
def sparse_attn_sharedkv_npu(query, ori_kv, ori_bt, seqused_kv, sinks,
                              n1=64, kv_n=1, d=512, s1=4, s2=16,
                              ori_mask_mode=4, cmp_mask_mode=3,
                              ori_win_left=127, ori_win_right=0,
                              softmax_scale=None, cmp_ratio=1,
                              layout_q="BSND", layout_kv="PA_ND"):
    import math
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(d)
    return custom_ops_lib.sparse_attn_sharedkv(
        query, ori_kv, ori_bt, seqused_kv, sinks,
        n1, kv_n, d, s1, s2,
        ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right,
        softmax_scale, cmp_ratio, layout_q, layout_kv)


# quant_lightning_indexer: two-stage (metadata + main) fp8 quantized indexer with PA.
#   query:(B,qSeq,numHeadsQ,headDim) fp8_e4m3, key:(blockNum,blockSize,numHeadsK,headDim) fp8_e4m3,
#   weights:(B,qSeq,numHeadsQ) fp32, q_scale:(B,qSeq,numHeadsQ) fp32,
#   k_scale:(blockNum,blockSize,numHeadsK) fp32, aslq/aslk:(B,) int32, block_table:(B,maxBlocks) int32.
#   Output: idx_out (B, qSeq, numHeadsK, sparseCount) int32.
def quant_lightning_indexer_npu(query, key, weights, q_scale, k_scale,
                                aslq, aslk, block_table,
                                num_heads_q=64, num_heads_k=1, head_dim=128,
                                query_quant_mode=0, key_quant_mode=0,
                                layout_query="BSND", layout_key="PA_BSND",
                                sparse_count=8, sparse_mode=3,
                                pre_token=9223372036854775807,
                                next_token=9223372036854775807,
                                cmp_ratio=1):
    return custom_ops_lib.quant_lightning_indexer(
        query, key, weights, q_scale, k_scale, aslq, aslk, block_table,
        num_heads_q, num_heads_k, head_dim,
        query_quant_mode, key_quant_mode,
        layout_query, layout_key,
        sparse_count, sparse_mode, pre_token, next_token, cmp_ratio)


# dispatch_ffn_combine (multi-card MoE dispatch+FFN+combine fusion, int8 path)
# weight1/weight2: list of tensors (per-expert NZ int8), scale1/scale2: list of tensors,
# probs:(M,topk) fp32, group: HCCL comm name string.
# out/expert_token_nums: pre-allocated output tensors (in-place write).
def dispatch_ffn_combine_npu(x, weight1, weight2, expert_idx,
                              scale1, scale2, probs, group,
                              max_output_size, out, expert_token_nums,
                              x_active_mask=None, swiglu_limit=0.0):
    return custom_ops_lib.dispatch_ffn_combine(
        x, weight1, weight2, expert_idx, scale1, scale2, probs,
        group, max_output_size, out, expert_token_nums,
        x_active_mask, swiglu_limit)


# dispatch_gmm_combine_decode (multi-card MoE dispatch+GMM+combine decode fusion)
# gmm1/gmm2 weight/scale: list of tensors.
# group_ep: HCCL comm name string. Returns (output, expert_token_nums).
def dispatch_gmm_combine_decode_npu(x, expert_ids, gmm1_permuted_weight,
                                     gmm1_permuted_weight_scale,
                                     gmm2_weight, gmm2_weight_scale,
                                     expert_scales, group_ep,
                                     ep_rank_size, ep_rank_id,
                                     moe_expert_num, shared_expert_num=1,
                                     shared_expert_rank_num=0, quant_mode=0,
                                     global_bs=0, expert_smooth_scales=None,
                                     x_active_mask=None):
    return custom_ops_lib.dispatch_gmm_combine_decode(
        x, expert_ids, gmm1_permuted_weight, gmm1_permuted_weight_scale,
        gmm2_weight, gmm2_weight_scale, expert_scales,
        expert_smooth_scales, x_active_mask,
        group_ep, ep_rank_size, ep_rank_id, moe_expert_num,
        shared_expert_num, shared_expert_rank_num, quant_mode, global_bs)


# ==================== mc2 all-to-all + matmul operators (Ascend 910_93) ====================
# These operators talk over the HCCL window of `group` (the HCCL comm name string), so the process group must
# have run one collective before the first call. The xllm-ops implementations select the window direct-write
# communicator with XLLM_A2AMM_WINCOMM=1.

# alltoall_gate_matmul: y = (alltoall(x1) * gate) @ x2.
#   x1 [rankSize * rows, headsPerRank * headDim], x2 [headsPerRank * headDim * rankSize, N],
#   gate [rows, rankSize * headsPerRank]. out is written in place.
def alltoall_gate_matmul_npu(x1, x2, gate, group, transpose_x2, heads_per_rank, head_dim, out):
    return custom_ops_lib.alltoall_gate_matmul(
        x1, x2, gate, group, transpose_x2, heads_per_rank, head_dim, out)


# alltoall_gate_matmul_rmsnorm_gate_add: the operator above followed by the post-attention normalisation,
#   h = residual + rmsnorm(y) * gate_table[ids], ffn_in = rmsnorm(h) * (1 + scale[ids]) + shift[ids].
#   y, h, ffn_in are written in place.
def alltoall_gate_matmul_rmsnorm_gate_add_npu(x1, x2, gate, residual, norm_weight, gate_table, next_weight,
                                              scale, shift, ids, group, transpose_x2, heads_per_rank, head_dim,
                                              epsilon, y, h, ffn_in):
    return custom_ops_lib.alltoall_gate_matmul_rmsnorm_gate_add(
        x1, x2, gate, residual, norm_weight, gate_table, next_weight, scale, shift, ids,
        group, transpose_x2, heads_per_rank, head_dim, epsilon, y, h, ffn_in)


# qkv_projection_rmsnorm_rope_gate: the unfused projection. The head counts are decoded from the weight shape.
#   x [1, rows, hidden], weight [(qHeads + 2 * kvHeads) * headDim + qHeads, hidden]; q, k, v [rows, heads, headDim]
#   and gate [1, rows, qHeads] are written in place.
def qkv_projection_rmsnorm_rope_gate_npu(x, weight, q_gamma, k_gamma, rope, k_shift, q, k, v, gate):
    return custom_ops_lib.qkv_projection_rmsnorm_rope_gate(
        x, weight, q_gamma, k_gamma, rope, k_shift, q, k, v, gate)


# qkv_projection_rmsnorm_rope_gate_alltoall: the operator above fused with the Ulysses head all-to-all.
#   q, k, v come out in the resharded layout [rows * rankSize, heads / rankSize, headDim], gate unchanged.
#   call_tag must differ from call to call.
def qkv_projection_rmsnorm_rope_gate_alltoall_npu(x, weight, q_gamma, k_gamma, rope, group, world_size, k_shift,
                                                  call_tag, q, k, v, gate):
    return custom_ops_lib.qkv_projection_rmsnorm_rope_gate_alltoall(
        x, weight, q_gamma, k_gamma, rope, group, world_size, k_shift, call_tag, q, k, v, gate)


# ==================== standalone metadata ops ====================

# sparse_attn_sharedkv_metadata: AICPU metadata op for sparse_attn_sharedkv.
#   Computes tiling/scheduling metadata for the two-stage sparse attention.
#   Output: int32 tensor of size 1024 (opaque scheduling metadata).
def sparse_attn_sharedkv_metadata_npu(cu_seq_q, cu_seq_ori_kv, cu_seq_cmp_kv,
                                       seqused_q, seqused_kv,
                                       num_heads_q=64, num_heads_kv=1, head_dim=512,
                                       batch_size=1, max_seq_q=4, max_seq_kv=16,
                                       ori_top_k=0, cmp_top_k=0, cmp_ratio=1,
                                       ori_mask_mode=4, cmp_mask_mode=3,
                                       ori_win_left=127, ori_win_right=0,
                                       layout_q="BSND", layout_kv="PA_ND",
                                       has_ori_kv=True, has_cmp_kv=False):
    return custom_ops_lib.sparse_attn_sharedkv_metadata(
        cu_seq_q, cu_seq_ori_kv, cu_seq_cmp_kv, seqused_q, seqused_kv,
        num_heads_q, num_heads_kv, head_dim,
        batch_size, max_seq_q, max_seq_kv,
        ori_top_k, cmp_top_k, cmp_ratio,
        ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right,
        layout_q, layout_kv, has_ori_kv, has_cmp_kv)


# quant_lightning_indexer_metadata: AICPU metadata op for quant_lightning_indexer.
#   Computes tiling/scheduling metadata for two-stage fp8 quantized indexer.
#   Output: int32 tensor of size 1024 (opaque scheduling metadata).
def quant_lightning_indexer_metadata_npu(aslq, aslk,
                                         num_heads_q=64, num_heads_k=1, head_dim=128,
                                         query_quant_mode=0, key_quant_mode=0,
                                         batch_size=1, max_seq_q=1, max_seq_k=128,
                                         layout_query="BSND", layout_key="PA_BSND",
                                         sparse_count=8, sparse_mode=3,
                                         pre_token=9223372036854775807,
                                         next_token=9223372036854775807,
                                         cmp_ratio=1):
    return custom_ops_lib.quant_lightning_indexer_metadata(
        aslq, aslk,
        num_heads_q, num_heads_k, head_dim,
        query_quant_mode, key_quant_mode,
        batch_size, max_seq_q, max_seq_k,
        layout_query, layout_key,
        sparse_count, sparse_mode, pre_token, next_token, cmp_ratio)


# lightning_indexer_quant_metadata: AICPU metadata op for lightning_indexer_quant.
#   Similar to quant_lightning_indexer_metadata but with additional isFd parameter.
#   Output: int32 tensor of size 1024 (opaque scheduling metadata).
def lightning_indexer_quant_metadata_npu(aslq, aslk,
                                         num_heads_q=64, num_heads_k=1, head_dim=128,
                                         query_quant_mode=0, key_quant_mode=0,
                                         batch_size=1, max_seq_q=1, max_seq_k=128,
                                         layout_query="BSND", layout_key="BSND",
                                         sparse_count=128, sparse_mode=0,
                                         is_fd=False,
                                         pre_token=9223372036854775807,
                                         next_token=9223372036854775807,
                                         cmp_ratio=1):
    return custom_ops_lib.lightning_indexer_quant_metadata(
        aslq, aslk,
        num_heads_q, num_heads_k, head_dim,
        query_quant_mode, key_quant_mode,
        batch_size, max_seq_q, max_seq_k,
        layout_query, layout_key,
        sparse_count, sparse_mode, is_fd, pre_token, next_token, cmp_ratio)

# fused_gated_inject_group_rms_norm: Zero-workspace gated residual inject + GroupRMSNorm.
def fused_gated_inject_group_rms_norm_npu(
    residual,
    output,
    gate,
    weight,
    epsilon=1e-6,
    add_gamma_offset=True,
):
    return custom_ops_lib.fused_gated_inject_group_rms_norm(
        residual,
        output,
        gate,
        weight,
        epsilon,
        add_gamma_offset,
    )

# fused_gdn_conv_qkv_gate: Fused GDN causal Conv1d + SiLU + Q/K/V split + (g, beta) gate.
def fused_gdn_conv_qkv_gate_npu(
    qkv,
    conv_weight,
    conv_cache,
    cu_seqlens,
    conv_read_indices,
    conv_write_indices,
    initial_state,
    a,
    b,
    a_log,
    dt_bias,
    key_dim,
    value_dim,
    compute_gate=True,
    cache_col_offset=0,
    inplace_cache=True,
):
    return custom_ops_lib.fused_gdn_conv_qkv_gate(
        qkv,
        conv_weight,
        conv_cache,
        cu_seqlens,
        conv_read_indices,
        conv_write_indices,
        initial_state,
        a,
        b,
        a_log,
        dt_bias,
        key_dim,
        value_dim,
        compute_gate,
        cache_col_offset,
        inplace_cache,
    )
