/* Copyright 2025 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://gitcode.com/xLLM-AI/xllm_ops/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <dlfcn.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "acl/acl_rt.h"
#include "mega_kda_ops.h"
#include "pytorch_npu_helper.hpp"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "xvae_ops.h"

void select_unshared_kv_impl_npu(
    const at::Tensor& beam_index,
    std::vector<at::Tensor> x_key_block,
    std::vector<at::Tensor> x_value_block,
    const at::Tensor& block_table,
    const at::Tensor& group_token_num,
    int64_t decode_step,
    int64_t beam_size,
    int64_t layer_num) {
  at::TensorList x_key_block_list = at::TensorList(x_key_block);
  at::TensorList x_value_block_list = at::TensorList(x_value_block);
  EXEC_NPU_CMD(aclnnSelectUnsharedKV,
               beam_index,
               block_table,
               x_key_block_list,
               x_value_block_list,
               group_token_num,
               decode_step,
               beam_size,
               layer_num,
               x_key_block_list,
               x_value_block_list);
  return ;
}

std::tuple<at::Tensor&, at::Tensor&> cache_unshared_kv_impl_npu(
    at::Tensor& x_key_block,
    at::Tensor& x_value_block,
    const at::Tensor& curr_key,
    const at::Tensor& curr_value,
    const at::Tensor& block_table,
    const at::Tensor& decode_step) {
  EXEC_NPU_CMD(aclnnCacheUnsharedKv,
               x_key_block,
               x_value_block,
               curr_key,
               curr_value,
               block_table,
               decode_step,
               x_key_block,
               x_value_block);
  return std::tuple<at::Tensor&, at::Tensor&>(x_key_block, x_value_block);
}

at::Tensor x_attention_impl_npu(const at::Tensor& query,
                                const at::Tensor& key_cache,
                                const at::Tensor& value_cache,
                                const at::Tensor& unshared_key,
                                const at::Tensor& unshared_value,
                                const c10::optional<at::Tensor>& shared_block_tables,
                                const c10::optional<at::Tensor>& unshared_block_tables,
                                const at::Tensor& actual_shared_kvlen,
                                const at::Tensor& decode_step,
                                double scale_value = 0.0) {
  at::Tensor attnOut = at::empty_like(query);
  
  EXEC_NPU_CMD(aclnnXAttention,
               query,
               key_cache,
               value_cache,
               unshared_key,
               unshared_value,
               unshared_block_tables,
               actual_shared_kvlen,
               decode_step,
               shared_block_tables,
               scale_value,
               attnOut);

  return attnOut;
}

at::Tensor cross_attention_impl_npu(const at::Tensor& query,
                                    const at::Tensor& key_cache,
                                    const at::Tensor& value_cache,
                                    const at::Tensor& block_table,
                                    const at::Tensor& actual_kv_lens,
                                    double scale_value = 0.0) {
  at::Tensor attnOut = at::empty_like(query);

  EXEC_NPU_CMD(aclnnCrossAttention,
               query,
               key_cache,
               value_cache,
               block_table,
               actual_kv_lens,
               scale_value,
               attnOut);

  return attnOut;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> beam_search_impl_npu(
                                const at::Tensor& log_probs,
                                const at::Tensor& top_tokens,
                                const at::Tensor& top_probs
                              ) {
  auto beam_width = top_tokens.size(1);
  auto request_num = log_probs.size(0) / beam_width;
  at::Tensor out_token_ids = at::zeros({request_num * beam_width}, top_tokens.options());
  at::Tensor out_token_index = at::zeros({request_num * beam_width}, top_tokens.options());
  at::Tensor out_log_probs = at::zeros({request_num * beam_width}, log_probs.options());
  EXEC_NPU_CMD(aclnnBeamSearch,
               log_probs, top_tokens, top_probs,
               out_token_ids, out_token_index, out_log_probs);
  return std::make_tuple(out_token_ids, out_token_index, out_log_probs);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> beam_search_group_impl_npu(
                                const at::Tensor& log_probs,
                                const at::Tensor& top_tokens,
                                const at::Tensor& top_probs,
                                const at::Tensor& sequence,
                                int64_t current_step,
                                int64_t top_k
                              ) {
  auto output_shape = log_probs.sizes();
  // Allocate outputs on the same device with appropriate dtypes
  auto beam_width = top_tokens.size(1);
  auto request_num = output_shape[0] / beam_width;
  at::Tensor out_token_ids = at::zeros({request_num, top_k}, top_tokens.options());
  at::Tensor out_token_index = at::zeros({request_num, top_k}, top_tokens.options());
  at::Tensor out_log_probs = at::zeros({request_num, top_k}, log_probs.options());
  at::Tensor out_beam_count_prefix_sums = at::zeros({request_num, beam_width}, top_tokens.options());
  at::Tensor out_sequence = at::zeros({request_num, top_k, current_step + 1}, top_tokens.options());
  EXEC_NPU_CMD(aclnnBeamSearchGroup,
               log_probs, top_tokens, top_probs, sequence, current_step, top_k,
               out_token_ids, out_token_index, out_log_probs, out_beam_count_prefix_sums, out_sequence);
  return std::make_tuple(out_token_ids, out_token_index, out_log_probs, out_beam_count_prefix_sums, out_sequence);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
beam_search_rec_final_select_impl_npu(const at::Tensor& log_probs,
                                      const at::Tensor& top_tokens,
                                      const at::Tensor& top_probs,
                                      const at::Tensor& sequence,
                                      int64_t current_step,
                                      int64_t result_width) {
  auto output_shape = log_probs.sizes().vec();
  output_shape[0] = sequence.size(0) * result_width;
  at::Tensor out_token_ids = at::zeros(output_shape, top_tokens.options());
  at::Tensor out_token_index = at::zeros(output_shape, top_tokens.options());
  at::Tensor out_log_probs = at::zeros(output_shape, log_probs.options());
  at::Tensor out_sequence =
      at::zeros({sequence.size(0), result_width, sequence.size(2)},
                top_tokens.options());
  EXEC_NPU_CMD(aclnnOnerecFinalBeamSelect,
               log_probs,
               top_tokens,
               top_probs,
               sequence,
               current_step,
               out_token_ids,
               out_token_index,
               out_log_probs,
               out_sequence);
  return std::make_tuple(
      out_token_ids, out_token_index, out_log_probs, out_sequence);
}

std::tuple<c10::optional<at::Tensor>, at::Tensor> laser_attention_impl_npu(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const c10::optional<at::Tensor>& atten_mask,
    const c10::optional<at::Tensor>& alibi_mask,
    const c10::optional<at::Tensor>& drop_mask,
    double scale_value,
    int64_t head_num,
    std::string input_layout,
    double keep_prob,
    int64_t pre_tokens,
    int64_t next_tokens,
    bool is_high_precision,
    bool return_lse) {
  TORCH_CHECK(query.dim() == 4, "LaserAttention expects a 4D query");
  const bool raw_bsnd = input_layout == "BSND";
  if (raw_bsnd) {
    TORCH_CHECK(query.is_contiguous() && key.is_contiguous() && value.is_contiguous(),
                "LaserAttention BSND expects contiguous Q, K and V");
  }
  auto q_sizes = query.sizes().vec();
  int64_t B = q_sizes[0];
  int64_t N = q_sizes[raw_bsnd ? 2 : 1];
  int64_t S = q_sizes[raw_bsnd ? 1 : 2];
  const auto float_opts = query.options().dtype(at::kFloat);
  const bool mixed_inputs = query.scalar_type() == at::kBFloat16 &&
                            key.scalar_type() == at::kBFloat16 &&
                            value.scalar_type() == at::kHalf;
  const auto attention_opts =
      query.options().dtype((mixed_inputs || raw_bsnd) ? at::kBFloat16 : at::kFloat);
  c10::optional<at::Tensor> softmax_log_max_sum;
  if (return_lse) {
    const int64_t rows = raw_bsnd ? (S + 255) / 256 * 256 : S;
    softmax_log_max_sum = at::empty({B, N, rows}, float_opts);
  }
  at::Tensor attention_out = raw_bsnd ? at::empty(q_sizes, attention_opts)
                                      : at::zeros(q_sizes, attention_opts);
  // aclnn expects inputLayout as char* (1 slot). Passing c10::string_view
  // (16 bytes = 2 slots) shifts all subsequent args and corrupts the output
  // tensor pointers -> SIGSEGV. Convert to char* like dequant_swiglu_quant.
  char* input_layout_c = const_cast<char*>(input_layout.c_str());
  EXEC_NPU_CMD(aclnnLaserAttention,
               query,
               key,
               value,
               atten_mask,
               alibi_mask,
               drop_mask,
               scale_value,
               head_num,
               input_layout_c,
               keep_prob,
               pre_tokens,
               next_tokens,
               is_high_precision,
               softmax_log_max_sum,
               attention_out);
  if (raw_bsnd && return_lse) {
    softmax_log_max_sum = softmax_log_max_sum->narrow(2, 0, S);
  }
  return std::make_tuple(softmax_log_max_sum, attention_out);
}

// ring_attention_merge: one-shot merge of the partial attention outputs of ring
// attention. partial_out [blocks, heads, padded_rows, cols] bf16, row_max and
// row_sum [blocks, heads, padded_rows] fp32; out [heads, padded_rows, cols] bf16.
at::Tensor ring_attention_merge_impl_npu(
    const at::Tensor& partial_out,
    const at::Tensor& row_max,
    const at::Tensor& row_sum) {
  const auto sizes = partial_out.sizes().vec();
  at::Tensor out = at::empty({sizes[1], sizes[2], sizes[3]}, partial_out.options());
  EXEC_NPU_CMD(aclnnRingAttentionMerge,
               partial_out,
               row_max,
               row_sum,
               out);
  return out;
}

at::Tensor x_flash_attention_infer_impl_npu(
    const at::Tensor& query,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const c10::optional<at::Tensor>& mask,
    const at::Tensor& block_table,
    const at::Tensor& actual_q_lens,
    const at::Tensor& actual_kv_lens,
    const at::Tensor& extra_tiling,
    std::string layout,
    int64_t qHead,
    int64_t kvHead,
    double scale) {
  // query TND layout: [numTokens, qHead, headDim]
  auto q_sizes = query.sizes().vec();
  at::Tensor attn_out = at::empty(q_sizes, query.options());
  // aclnn expects layout as char* (1 slot). Passing c10::string_view
  // (16 bytes = 2 slots) shifts subsequent args -> SIGSEGV.
  char* layout_c = const_cast<char*>(layout.c_str());
  // ConvertTypes(Ts&...) binds by lvalue ref; optional args must be named
  // lvalues (an rvalue temporary fails to compile).
  const c10::optional<at::Tensor> kvstarts_opt = c10::nullopt;
  EXEC_NPU_CMD(aclnnXFlashAttentionInfer,
               query,
               key_cache,
               value_cache,
               mask,
               block_table,
               actual_q_lens,
               actual_kv_lens,
               extra_tiling,
               kvstarts_opt,  // kvstarts: full KV prefix
               layout_c,
               qHead,
               kvHead,
               scale,
               attn_out);
  return attn_out;
}

// multi_latent_attention (MLA, DeepSeek split-cache decode).
// MLA splits Q/KV into a NoPE (latent, 512) part and a RoPE (64) part; kernel
// dims are hardcoded (embedding=512, rope=64, hidden=576). K = [kvCache|kvCacheRope],
// V = kvCache (NoPE only). attenOut = softmax((q_nope@k_nope^T + q_rope@k_rope^T)*tor) @ v_nope.
// Attr order matches op def: type, headSize, tor, kvHead, maskType, qSeqLen(ListInt),
// kvSeqLen(ListInt), isRing. lseOut only produced when isRing=1 (we pass nullopt).
at::Tensor multi_latent_attention_impl_npu(
    const at::Tensor& query,
    const at::Tensor& queryRope,
    const at::Tensor& kvCache,
    const at::Tensor& kvCacheRope,
    const at::Tensor& block_tables,
    const at::Tensor& contextLens,
    const c10::optional<at::Tensor>& mask,
    const c10::optional<at::Tensor>& qSeqlen,
    const c10::optional<at::Tensor>& qkDescale,
    const c10::optional<at::Tensor>& pvDescale,
    int64_t type,
    int64_t headSize,
    double tor,
    int64_t kvHead,
    int64_t maskType,
    at::IntArrayRef qSeqLen,
    at::IntArrayRef kvSeqLen,
    int64_t isRing) {
  // attenOut: [numTokens, qHead, embeddingSize(=512)]. query is NoPE part.
  auto out_sizes = query.sizes().vec();
  at::Tensor atten_out = at::empty(out_sizes, query.options());
  c10::optional<at::Tensor> lse_out = c10::nullopt;
  EXEC_NPU_CMD(aclnnMultiLatentAttention,
               query,
               queryRope,
               kvCache,
               kvCacheRope,
               block_tables,
               contextLens,
               mask,
               qSeqlen,
               qkDescale,
               pvDescale,
               type,
               headSize,
               tor,
               kvHead,
               maskType,
               qSeqLen,
               kvSeqLen,
               isRing,
               atten_out,
               lse_out);
  return atten_out;
}

// kv_quant_sparse_flash_attention_va: paged KV int8-quant sparse flash
// attention (vLLM variant, separate NoPE/RoPE head dim). Signature mirrors
// xllm_ops op_adpt kv_quant_sparse_flash_attention_va_torch_adpt.h.
// Returns (attention_out, softmax_max, softmax_sum); softmax outputs are
// empty ({0}) unless return_softmax_lse is true.
std::tuple<at::Tensor, at::Tensor, at::Tensor>
kv_quant_sparse_flash_attention_va_impl_npu(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& sparse_indices,
    double scale_value,
    int64_t key_quant_mode,
    int64_t value_quant_mode,
    const c10::optional<at::Tensor>& key_dequant_scale,
    const c10::optional<at::Tensor>& value_dequant_scale,
    const c10::optional<at::Tensor>& block_table,
    const c10::optional<at::Tensor>& actual_seq_lengths_query,
    const c10::optional<at::Tensor>& actual_seq_lengths_kv,
    int64_t sparse_block_size,
    const std::string& layout_query,
    const std::string& layout_kv,
    int64_t sparse_mode,
    int64_t pre_tokens,
    int64_t next_tokens,
    int64_t attention_mode,
    int64_t quant_scale_repo_mode,
    int64_t tile_size,
    int64_t rope_head_dim,
    bool return_softmax_lse) {
  constexpr int64_t DIM_0 = 0;
  constexpr int64_t DIM_1 = 1;
  constexpr int64_t DIM_2 = 2;
  constexpr int64_t DIM_3 = 3;

  TORCH_CHECK(layout_query == "BSND" || layout_query == "TND",
              "The layout of query only support BSND and TND, but got ",
              layout_query);
  for (size_t i = 0; i < query.sizes().size(); ++i) {
    TORCH_CHECK(query.size(i) > 0,
                "All values within query's shape should be greater than 0, "
                "but shape[", i, "] is ", query.size(i));
  }

  at::SmallVector<int64_t, 8> out_size;
  if (layout_query == "BSND") {
    TORCH_CHECK(query.dim() == 4,
                "When the layout of query is BSND, the query dimension must "
                "be 4, but got ", query.dim());
    out_size = {query.size(DIM_0), query.size(DIM_1), query.size(DIM_2),
                query.size(DIM_3) - rope_head_dim};
  } else {
    TORCH_CHECK(query.dim() == 3,
                "When the layout of query is TND, the query dimension must "
                "be 3, but got ", query.dim());
    out_size = {query.size(DIM_0), query.size(DIM_1),
                query.size(DIM_2) - rope_head_dim};
  }
  at::Tensor attention_out = at::empty(out_size, query.options());

  at::SmallVector<int64_t, 8> softmax_size;
  if (return_softmax_lse) {
    if (query.dim() == 3) {
      const int64_t kv_head_dim =
          layout_kv == "PA_BSND" ? key.size(DIM_2) : key.size(DIM_1);
      softmax_size = {kv_head_dim, query.size(DIM_0),
                      query.size(DIM_1) / kv_head_dim};
    } else {
      softmax_size = {query.size(DIM_0), key.size(DIM_2), query.size(DIM_1),
                      query.size(DIM_2) / key.size(DIM_2)};
    }
  } else {
    softmax_size = {0};
  }
  at::Tensor softmax_max =
      at::empty(softmax_size, query.options().dtype(at::kFloat));
  at::Tensor softmax_sum =
      at::empty(softmax_size, query.options().dtype(at::kFloat));

  // layout strings must be passed via named char* lvalues; a temporary's
  // c_str() in the varargs below -> SIGSEGV (see laser_attention).
  char* layout_query_ptr = const_cast<char*>(layout_query.c_str());
  char* layout_kv_ptr = const_cast<char*>(layout_kv.c_str());

  EXEC_NPU_CMD(aclnnKvQuantSparseFlashAttentionVa,
               query,
               key,
               value,
               sparse_indices,
               key_dequant_scale,
               value_dequant_scale,
               block_table,
               actual_seq_lengths_query,
               actual_seq_lengths_kv,
               scale_value,
               key_quant_mode,
               value_quant_mode,
               sparse_block_size,
               layout_query_ptr,
               layout_kv_ptr,
               sparse_mode,
               pre_tokens,
               next_tokens,
               attention_mode,
               quant_scale_repo_mode,
               tile_size,
               rope_head_dim,
               return_softmax_lse,
               attention_out,
               softmax_max,
               softmax_sum);
  return std::tuple<at::Tensor, at::Tensor, at::Tensor>(
      attention_out, softmax_max, softmax_sum);
}

at::Tensor causal_conv1d(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& conv_state,    
    const c10::optional<at::Tensor>& bias_opt,
    at::IntArrayRef query_start_loc_opt,
    at::IntArrayRef cache_indices_opt,
    at::IntArrayRef initial_state_mode_opt,
    at::IntArrayRef num_accepted_tokens_opt,
    int64_t  activation_mode,
    int64_t  pad_slot_id,
    int64_t  run_mode)
{
    at::Tensor output = at::empty(x.sizes(), x.options());
    EXEC_NPU_CMD(aclnnCausalConv1d,
                    x,                 
                    weight,
                    bias_opt,
                    conv_state,
                    query_start_loc_opt,
                    cache_indices_opt,
                    initial_state_mode_opt,
                    num_accepted_tokens_opt,
                    activation_mode,
                    pad_slot_id,
                    run_mode,
                    output		    
                ); 

    return output;
}

at::Tensor causal_conv1d_packed_qkv_general_impl(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& conv_state,
    at::IntArrayRef query_start_loc_opt,
    at::IntArrayRef cache_indices_opt,
    at::IntArrayRef initial_state_mode_opt,
    int64_t q_dim,
    int64_t k_dim,
    int64_t v_dim,
    int64_t head_dim,
    at::ScalarType output_dtype)
{
    constexpr int64_t kPackedQkvActivationMode = 2;
    constexpr int64_t kPadSlotId = -1;
    constexpr int64_t kForwardRunMode = 0;
    at::Tensor output = at::empty(x.sizes(), x.options().dtype(output_dtype));
    c10::optional<at::Tensor> bias_opt = c10::nullopt;
    at::IntArrayRef num_accepted_tokens_opt;
    EXEC_NPU_CMD(aclnnCausalConv1dQkv,
                 x,
                 weight,
                 bias_opt,
                 conv_state,
                 query_start_loc_opt,
                 cache_indices_opt,
                 initial_state_mode_opt,
                 num_accepted_tokens_opt,
                 kPackedQkvActivationMode,
                 kPadSlotId,
                 kForwardRunMode,
                 q_dim,
                 k_dim,
                 v_dim,
                 head_dim,
                 output);
    return output;
}

at::Tensor causal_conv1d_packed_qkv_general(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& conv_state,
    at::IntArrayRef query_start_loc_opt,
    at::IntArrayRef cache_indices_opt,
    at::IntArrayRef initial_state_mode_opt,
    int64_t q_dim,
    int64_t k_dim,
    int64_t v_dim,
    int64_t head_dim)
{
    return causal_conv1d_packed_qkv_general_impl(x,
                                                 weight,
                                                 conv_state,
                                                 query_start_loc_opt,
                                                 cache_indices_opt,
                                                 initial_state_mode_opt,
                                                 q_dim,
                                                 k_dim,
                                                 v_dim,
                                                 head_dim,
                                                 at::kHalf);
}

at::Tensor causal_conv1d_packed_qkv_general_bf16(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& conv_state,
    at::IntArrayRef query_start_loc_opt,
    at::IntArrayRef cache_indices_opt,
    at::IntArrayRef initial_state_mode_opt,
    int64_t q_dim,
    int64_t k_dim,
    int64_t v_dim,
    int64_t head_dim)
{
    return causal_conv1d_packed_qkv_general_impl(x,
                                                 weight,
                                                 conv_state,
                                                 query_start_loc_opt,
                                                 cache_indices_opt,
                                                 initial_state_mode_opt,
                                                 q_dim,
                                                 k_dim,
                                                 v_dim,
                                                 head_dim,
                                                 at::kBFloat16);
}

at::Tensor causal_conv1d_packed_qkv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& conv_state,
    at::IntArrayRef query_start_loc_opt,
    at::IntArrayRef cache_indices_opt,
    at::IntArrayRef initial_state_mode_opt)
{
    return causal_conv1d_packed_qkv_general(x,
                                            weight,
                                            conv_state,
                                            query_start_loc_opt,
                                            cache_indices_opt,
                                            initial_state_mode_opt,
                                            1024,
                                            1024,
                                            3072,
                                            128);
}

at::Tensor recurrent_gated_delta_rule(
    const at::Tensor &query,
    const at::Tensor &key,
    const at::Tensor &value,
    at::Tensor &state,
    const c10::optional<at::Tensor> &beta,
    const c10::optional<double> scale,
    const c10::optional<at::Tensor> &actual_seq_lengths,
    const c10::optional<at::Tensor> &ssm_state_indices,
    const c10::optional<at::Tensor> &num_accepted_tokens,
    const c10::optional<at::Tensor> &g,
    const c10::optional<at::Tensor> &gk)
{
    at::Tensor outResult = at::empty_like(value);
    float scale_real = static_cast<float>(scale.value());

    EXEC_NPU_CMD(aclnnRecurrentGatedDeltaRule, query, key, value, beta, state, actual_seq_lengths, ssm_state_indices,
                 g, gk, num_accepted_tokens, scale_real, outResult);

    return outResult;
}

std::tuple<at::Tensor, at::Tensor> rec_constrained_topk_impl_npu(
    const at::Tensor& logits,
    const at::Tensor& sequence_group,
    const at::Tensor& first_token_ids,
    const at::Tensor& prefix1_offsets,
    const at::Tensor& prefix1_values,
    const at::Tensor& prefix1_pair_keys,
    const at::Tensor& prefix2_value_offsets,
    const at::Tensor& prefix2_values,
    const at::Tensor& temperatures,
    int64_t current_step,
    int64_t top_k,
    int64_t max_prefix1_degree,
    int64_t max_prefix2_degree) {
  at::Tensor out_tokens =
      at::empty({logits.size(0), top_k},
                logits.options().dtype(at::ScalarType::Int));
  at::Tensor out_logprobs =
      at::empty({logits.size(0), top_k},
                logits.options().dtype(at::ScalarType::Float));
  EXEC_NPU_CMD(aclnnRecConstrainedTopK,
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
               out_tokens,
               out_logprobs);
  return std::make_tuple(out_tokens, out_logprobs);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
           at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
mega_chunk_gdn(
    const at::Tensor &q,
    const at::Tensor &k,
    const at::Tensor &v,
    const at::Tensor &g,
    const at::Tensor &beta,
    const at::Tensor &mask_lower,
    const at::Tensor &mask_full,
    const at::Tensor &minus_identity,
    const at::Tensor &cu_seqlens,
    const at::Tensor &initial_state,
    int64_t num_matrices,
    bool has_initial_state)
{
    constexpr int64_t kChunkSize = 128;

    TORCH_CHECK(q.dim() == 4, "q must have shape [1, total_tokens, num_key_heads, head_dim]");
    TORCH_CHECK(k.dim() == 4, "k must have shape [1, total_tokens, num_key_heads, head_dim]");
    TORCH_CHECK(v.dim() == 4, "v must have shape [1, total_tokens, num_value_heads, head_dim]");
    TORCH_CHECK(g.dim() == 3, "g must have shape [1, total_tokens, num_value_heads]");
    TORCH_CHECK(beta.dim() == 3, "beta must have shape [1, total_tokens, num_value_heads]");
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.numel() >= 2, "cu_seqlens must be a 1-D tensor");
    TORCH_CHECK(num_matrices > 0, "num_matrices must be positive");

    const int64_t total_tokens = q.size(1);
    const int64_t num_heads = v.size(2);
    const int64_t head_dim = q.size(3);
    const int64_t num_sequences = cu_seqlens.numel() - 1;

    at::Tensor out = at::empty_like(v);
    at::Tensor g_sum = at::empty(g.sizes(), g.options().dtype(at::kFloat));
    at::Tensor g_t = at::empty({num_heads, total_tokens}, g.options().dtype(at::kFloat));
    at::Tensor beta_t = at::empty({num_heads, total_tokens}, beta.options());
    at::Tensor a = at::zeros({1, total_tokens, num_heads, kChunkSize}, beta.options());
    at::Tensor a_inv_f32 = at::zeros({1, total_tokens, num_heads, kChunkSize}, g.options().dtype(at::kFloat));
    at::Tensor a_inv = at::zeros({1, total_tokens, num_heads, kChunkSize}, beta.options());
    at::Tensor w = at::empty_like(v);
    at::Tensor u = at::empty_like(v);
    at::Tensor h = at::zeros({num_matrices, head_dim, head_dim}, v.options());
    at::Tensor v_new = at::empty_like(v);
    at::Tensor final_state = at::zeros({num_sequences * num_heads, head_dim, head_dim}, v.options());

    EXEC_NPU_CMD(aclnnMegaChunkGdn,
                 q,
                 k,
                 v,
                 g,
                 beta,
                 mask_lower,
                 mask_full,
                 minus_identity,
                 cu_seqlens,
                 initial_state,
                 num_matrices,
                 has_initial_state,
                 out,
                 g_sum,
                 g_t,
                 beta_t,
                 a,
                 a_inv_f32,
                 a_inv,
                 w,
                 u,
                 h,
                 v_new,
                 final_state);

    return std::make_tuple(out, g_sum, g_t, beta_t, a, a_inv_f32, a_inv, w, u, h, v_new, final_state);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> layer_norm_fwd_impl_npu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& z,
    double eps,
    int64_t group_size,
    bool norm_before_gate,
    bool is_rms_norm) {
  auto sizes = x.sizes().vec();
  const int64_t dim_num = sizes.size();
  int64_t full_n = sizes[dim_num - 1];
  int64_t m = 1;
  for (int64_t i = 0; i < dim_num - 1; ++i) {
    m *= sizes[i];
  }
  int64_t gs = group_size <= 0 ? full_n : group_size;
  int64_t ngroups = gs > 0 ? full_n / gs : 1;

  at::Tensor y = at::empty(sizes, x.options());
  at::Tensor mean = at::zeros({is_rms_norm ? 0 : ngroups * m},
                              x.options().dtype(at::ScalarType::Float));
  at::Tensor rstd = at::zeros({ngroups * m},
                              x.options().dtype(at::ScalarType::Float));

  EXEC_NPU_CMD(aclnnLayerNormFwd,
               x,
               weight,
               bias,
               z,
               eps,
               group_size,
               norm_before_gate,
               is_rms_norm,
               y,
               mean,
               rstd);
  return std::make_tuple(y, mean, rstd);
}

// Output capacity of ecr_routing_normalize_compact: C = sum over samples of
// ceil(len * float32(top_p) - 1e-12) clamped to [1, len] (0 for an empty
// sample). Mirrors the host tiling so outputs are allocated before the launch.
static int64_t EcrCompactCapacity(const at::Tensor& prob,
                                  at::IntArrayRef seq_lengths,
                                  double top_p) {
  TORCH_CHECK(prob.dim() == 2, "prob must be rank two [E,S], got ",
              prob.dim());
  const int64_t s = prob.size(1);
  const int64_t b = seq_lengths.size() <= 1 ? 1 : seq_lengths.size();
  TORCH_CHECK(b <= 32, "seq_lengths supports at most 32 samples, got ", b);
  const double p = static_cast<double>(static_cast<float>(top_p));
  int64_t base = 0;
  int64_t capacity = 0;
  for (int64_t sample = 0; sample < b; ++sample) {
    const int64_t len = seq_lengths.size() <= 1 ? s : seq_lengths[sample];
    TORCH_CHECK(len >= 0, "seq_lengths entries must be nonnegative, got ",
                len);
    base += len;
    if (len == 0) {
      continue;
    }
    const double rounded = std::ceil(static_cast<double>(len) * p - 1e-12);
    capacity += static_cast<int64_t>(
        std::min(static_cast<double>(len), std::max(1.0, rounded)));
  }
  TORCH_CHECK(base == s, "seq_lengths must sum to prob.size(1)=", s, ", got ",
              base);
  return capacity;
}

std::tuple<at::Tensor, at::Tensor> ecr_routing_normalize_compact_impl_npu(
    const at::Tensor& prob,
    const at::Tensor& tau_val,
    const at::Tensor& tau_idx,
    const at::Tensor& sums,
    const at::Tensor& cnts,
    at::IntArrayRef seq_lengths,
    double top_p,
    double eps) {
  const int64_t capacity = EcrCompactCapacity(prob, seq_lengths, top_p);
  const int64_t e = prob.size(0);
  at::Tensor ids =
      at::empty({e, capacity}, prob.options().dtype(at::ScalarType::Int));
  at::Tensor weights = at::empty({e, capacity}, prob.options());
  // Capacity 0 can only mean S == 0; the source extension skipped the launch
  // there and so does this binding (there is no slot to write).
  if (capacity == 0) {
    return std::make_tuple(ids, weights);
  }
  // aclnn signature: (prob, tauVal, tauIdx, sums, cnts, seqLengths, topP, eps,
  // ids, weights). Unused slots are written as -1/0 by the kernel.
  // A zero-entry list means one global sample; spell it as [S] so the attr
  // array is never empty, which the aclnn attr conversion rejects.
  const std::vector<int64_t> global_lengths{prob.size(1)};
  const at::IntArrayRef lengths_arg =
      seq_lengths.size() <= 1 ? at::IntArrayRef(global_lengths) : seq_lengths;
  EXEC_NPU_CMD(aclnnEcrRoutingNormalizeCompact,
               prob,
               tau_val,
               tau_idx,
               sums,
               cnts,
               lengths_arg,
               top_p,
               eps,
               ids,
               weights);
  return std::make_tuple(ids, weights);
}

// Threshold outputs are [E,B]: the sample-local k-th value, its token index
// and the count of strictly greater values. Validate the sampling layout here
// so the launch matches the host tiling contract.
std::tuple<at::Tensor, at::Tensor, at::Tensor>
ecr_expert_selection_threshold_impl_npu(const at::Tensor& prob,
                                        at::IntArrayRef seq_lengths,
                                        double top_p) {
  TORCH_CHECK(prob.dim() == 2, "prob must be rank two [E,S], got ",
              prob.dim());
  const int64_t e = prob.size(0);
  const int64_t s = prob.size(1);
  TORCH_CHECK(e >= 1 && e <= 64, "prob.size(0) must be in [1,64], got ", e);
  const int64_t b = seq_lengths.size() <= 1 ? 1 : seq_lengths.size();
  TORCH_CHECK(b <= 32, "seq_lengths supports at most 32 samples, got ", b);
  int64_t base = 0;
  for (int64_t sample = 0; sample < b; ++sample) {
    const int64_t len = seq_lengths.size() <= 1 ? s : seq_lengths[sample];
    TORCH_CHECK(len >= 0, "seq_lengths entries must be nonnegative, got ",
                len);
    base += len;
  }
  TORCH_CHECK(base == s, "seq_lengths must sum to prob.size(1)=", s, ", got ",
              base);
  at::Tensor tau_val = at::empty({e, b}, prob.options());
  at::Tensor tau_idx =
      at::empty({e, b}, prob.options().dtype(at::ScalarType::Int));
  at::Tensor n_gt =
      at::empty({e, b}, prob.options().dtype(at::ScalarType::Int));
  // A zero-entry list means one global sample; spell it as [S] so the attr
  // array is never empty, which the aclnn attr conversion rejects.
  const std::vector<int64_t> global_lengths{s};
  const at::IntArrayRef lengths_arg =
      seq_lengths.size() <= 1 ? at::IntArrayRef(global_lengths) : seq_lengths;
  // aclnn signature: (prob, seqLengths, topP, tauVal, tauIdx, nGt). Empty
  // samples still launch so the kernel writes the 2/-1/0 sentinels.
  EXEC_NPU_CMD(aclnnEcrExpertSelectionThreshold,
               prob,
               lengths_arg,
               top_p,
               tau_val,
               tau_idx,
               n_gt);
  return std::make_tuple(tau_val, tau_idx, n_gt);
}

// Token statistics consume the S2 thresholds: sums/cnts are [S], accumulated
// over experts per token. Threshold shapes must be [E,B] so the kernel's
// [expert, sample] table walk stays inside the inputs.
std::tuple<at::Tensor, at::Tensor> ecr_token_routing_statistics_impl_npu(
    const at::Tensor& prob,
    const at::Tensor& tau_val,
    const at::Tensor& tau_idx,
    at::IntArrayRef seq_lengths) {
  TORCH_CHECK(prob.dim() == 2, "prob must be rank two [E,S], got ",
              prob.dim());
  const int64_t e = prob.size(0);
  const int64_t s = prob.size(1);
  TORCH_CHECK(e >= 1 && e <= 64, "prob.size(0) must be in [1,64], got ", e);
  const int64_t b = seq_lengths.size() <= 1 ? 1 : seq_lengths.size();
  TORCH_CHECK(b <= 32, "seq_lengths supports at most 32 samples, got ", b);
  int64_t base = 0;
  for (int64_t sample = 0; sample < b; ++sample) {
    const int64_t len = seq_lengths.size() <= 1 ? s : seq_lengths[sample];
    TORCH_CHECK(len >= 0, "seq_lengths entries must be nonnegative, got ",
                len);
    TORCH_CHECK(len <= 2097152, "seq_lengths entries must be at most 2097152");
    base += len;
  }
  TORCH_CHECK(base == s, "seq_lengths must sum to prob.size(1)=", s, ", got ",
              base);
  TORCH_CHECK(tau_val.dim() == 2 && tau_val.size(0) == e &&
                  tau_val.size(1) == b,
              "tau_val must be [E,B]=[", e, ",", b, "]");
  TORCH_CHECK(tau_idx.dim() == 2 && tau_idx.size(0) == e &&
                  tau_idx.size(1) == b,
              "tau_idx must be [E,B]=[", e, ",", b, "]");
  at::Tensor sums = at::empty({s}, prob.options());
  at::Tensor cnts = at::empty({s}, prob.options());
  if (s == 0) {
    return std::make_tuple(sums, cnts);
  }
  // A zero-entry list means one global sample; spell it as [S] so the attr
  // array is never empty, which the aclnn attr conversion rejects.
  const std::vector<int64_t> global_lengths{s};
  const at::IntArrayRef lengths_arg =
      seq_lengths.size() <= 1 ? at::IntArrayRef(global_lengths) : seq_lengths;
  // aclnn signature: (prob, tauVal, tauIdx, seqLengths, sums, cnts).
  EXEC_NPU_CMD(aclnnEcrTokenRoutingStatistics,
               prob,
               tau_val,
               tau_idx,
               lengths_arg,
               sums,
               cnts);
  return std::make_tuple(sums, cnts);
}

std::tuple<at::Tensor, at::Tensor> moe_fused_add_topk_impl_npu(
    const at::Tensor& x,
    const at::Tensor& add_num,
    const c10::optional<at::Tensor>& mapping_num,
    const c10::optional<at::Tensor>& mapping_table,
    int64_t group_num,
    int64_t group_topk,
    int64_t top_n,
    int64_t top_k,
    int64_t activate_type,
    bool is_norm,
    double scale,
    bool enable_expert_mapping) {
  const int64_t batch = x.size(0);

  at::Tensor y = at::empty({batch, top_k},
                           x.options().dtype(at::ScalarType::Float));
  at::Tensor indices = at::empty({batch, top_k},
                                 x.options().dtype(at::ScalarType::Int));

  EXEC_NPU_CMD(aclnnMoeFusedAddTopk,
               x,
               add_num,
               mapping_num,
               mapping_table,
               group_num,
               group_topk,
               top_n,
               top_k,
               activate_type,
               is_norm,
               scale,
               enable_expert_mapping,
               y,
               indices);
  return std::make_tuple(y, indices);
}

at::Tensor moe_fused_reducesum_div_impl_npu(const at::Tensor& input) {
  at::Tensor output = at::empty(input.sizes(), input.options());
  EXEC_NPU_CMD(aclnnMoeFusedReducesumDiv, input, output);
  return output;
}

at::Tensor replace_token_impl_npu(const at::Tensor& forked_token_ids,
                                  const at::Tensor& last_step_output_token_ids) {
  at::Tensor output = at::empty(forked_token_ids.sizes(), forked_token_ids.options());
  EXEC_NPU_CMD(aclnnReplaceToken, forked_token_ids, last_step_output_token_ids, output);
  return output;
}

at::Tensor rejection_sample_impl_npu(
    const at::Tensor& target_logits,
    const at::Tensor& draft_ids,
    const c10::optional<at::Tensor>& draft_logits,
    const c10::optional<at::Tensor>& uniforms,
    const c10::optional<at::Tensor>& do_sample) {
  at::Tensor tokens = at::empty({target_logits.size(0), target_logits.size(1)},
                                target_logits.options().dtype(at::kLong));
  EXEC_NPU_CMD(aclnnRejectionSample,
               target_logits,
               draft_ids,
               draft_logits,
               uniforms,
               do_sample,
               tokens);
  return tokens;
}

std::tuple<at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor>
mtp_prepare_next_draft_impl_npu(
    const at::Tensor& accepted_tokens,
    const at::Tensor& accepted_embeddings,
    const at::Tensor& embedding_placeholder,
    const at::Tensor& base_positions,
    const at::Tensor& base_kv_seq_lens,
    const at::Tensor& block_tables,
    int64_t block_size) {
  const int64_t batch_size = accepted_tokens.size(0);
  const int64_t hidden_size = accepted_embeddings.size(2);
  at::Tensor draft_token_ids = at::empty(
      {batch_size * 2}, accepted_tokens.options().dtype(at::kInt));
  at::Tensor draft_embeddings = at::empty(
      {batch_size * 2, hidden_size}, accepted_embeddings.options());
  at::Tensor draft_positions =
      at::empty({batch_size * 2}, base_positions.options());
  at::Tensor draft_kv_seq_lens =
      at::empty({batch_size}, base_kv_seq_lens.options());
  at::Tensor draft_cache_slots =
      at::empty({batch_size * 2}, base_positions.options());

  EXEC_NPU_CMD(aclnnMtpPrepareNextDraft,
               accepted_tokens,
               accepted_embeddings,
               embedding_placeholder,
               base_positions,
               base_kv_seq_lens,
               block_tables,
               block_size,
               draft_token_ids,
               draft_embeddings,
               draft_positions,
               draft_kv_seq_lens,
               draft_cache_slots);
  return std::make_tuple(draft_token_ids,
                         draft_embeddings,
                         draft_positions,
                         draft_kv_seq_lens,
                         draft_cache_slots);
}

std::tuple<at::Tensor&, at::Tensor&> convert_kv_cache_format_impl_npu(
    at::Tensor& k_cache_ptr,
    at::Tensor& v_cache_ptr,
    const at::Tensor& kv_cache_offset,
    const at::Tensor& kv_seq_len,
    bool is_prefill,
    int64_t num_kv_heads,
    int64_t head_size_k,
    int64_t head_size_v) {
  // In-place ND2NZ rewrite: k_cache_ptr / v_cache_ptr are modified in place;
  // the aclnn interface takes only the 4 inputs + 4 attrs (no extra outputs).
  EXEC_NPU_CMD(aclnnConvertKvCacheFormat,
               k_cache_ptr,
               v_cache_ptr,
               kv_cache_offset,
               kv_seq_len,
               is_prefill,
               num_kv_heads,
               head_size_k,
               head_size_v);
  return std::tuple<at::Tensor&, at::Tensor&>(k_cache_ptr, v_cache_ptr);
}

at::Tensor& inplace_partial_rotary_mul_impl_npu(
    at::Tensor& x,
    const at::Tensor& cos,
    const at::Tensor& sin,
    int64_t mode,
    at::IntArrayRef partial_slice) {
  // In-place interleaved partial RoPE: x[..., start:end] is rotated in place.
  // aclnn signature: (xRef, cos, sin, int64 mode, aclIntArray* partialSlice).
  // mode must be 1 (interleave); partial_slice = {start, end}.
  EXEC_NPU_CMD(aclnnInplacePartialRotaryMul, x, cos, sin, mode, partial_slice);
  return x;
}

at::Tensor& scatter_nd_update_v2_impl_npu(
    at::Tensor& var,
    const at::Tensor& indices,
    const at::Tensor& updates,
    at::IntArrayRef strides) {
  // In-place scatter: var is modified in place; the aclnn interface takes
  // (varRef, indices, updates, strides) with no extra output tensor.
  EXEC_NPU_CMD(aclnnScatterNdUpdateV2, var, indices, updates, strides);
  return var;
}

at::Tensor quant_lightning_indexer_v2_metadata_va_impl_npu(
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t head_dim,
    int64_t topk,
    int64_t quant_mode,
    const c10::optional<at::Tensor>& cu_seqlens_q,
    const c10::optional<at::Tensor>& cu_seqlens_k,
    const c10::optional<at::Tensor>& seqused_q,
    const c10::optional<at::Tensor>& seqused_k,
    const c10::optional<at::Tensor>& cmp_residual_k,
    int64_t batch_size,
    int64_t max_seqlen_q,
    int64_t max_seqlen_k,
    std::string layout_q,
    std::string layout_k,
    int64_t mask_mode,
    int64_t cmp_ratio) {
  // Every Tensor argument may be omitted, so the output device has to be
  // resolved explicitly: the first present optional Tensor wins.
  at::Device output_device = at::Device("npu");
  if (cu_seqlens_q.has_value() && cu_seqlens_q.value().defined()) {
    output_device = cu_seqlens_q.value().device();
  } else if (cu_seqlens_k.has_value() && cu_seqlens_k.value().defined()) {
    output_device = cu_seqlens_k.value().device();
  } else if (seqused_q.has_value() && seqused_q.value().defined()) {
    output_device = seqused_q.value().device();
  } else if (seqused_k.has_value() && seqused_k.value().defined()) {
    output_device = seqused_k.value().device();
  } else if (cmp_residual_k.has_value() && cmp_residual_k.value().defined()) {
    output_device = cmp_residual_k.value().device();
  }

  at::Tensor output = at::zeros({1024},
      at::TensorOptions().dtype(at::kInt).device(output_device));

  char* layout_q_ptr = const_cast<char*>(layout_q.c_str());
  char* layout_k_ptr = const_cast<char*>(layout_k.c_str());

  EXEC_NPU_CMD(aclnnQuantLightningIndexerV2MetadataVa,
               cu_seqlens_q,
               cu_seqlens_k,
               seqused_q,
               seqused_k,
               cmp_residual_k,
               num_heads_q,
               num_heads_k,
               head_dim,
               topk,
               quant_mode,
               batch_size,
               max_seqlen_q,
               max_seqlen_k,
               layout_q_ptr,
               layout_k_ptr,
               mask_mode,
               cmp_ratio,
               output);
  return output;
}

std::tuple<at::Tensor&, at::Tensor&> reshape_and_cache_a5_impl_npu(
    const at::Tensor& key,
    const at::Tensor& value,
    at::Tensor& key_cache,
    at::Tensor& value_cache,
    const at::Tensor& slot_mapping) {
  EXEC_NPU_CMD(aclnnReshapeAndCacheA5,
               key,
               value,
               key_cache,
               value_cache,
               slot_mapping,
               key_cache,
               value_cache);
  return {key_cache, value_cache};
}

at::Tensor hc_post_impl_npu(const at::Tensor& x,
                            const at::Tensor& residual,
                            const at::Tensor& post,
                            const at::Tensor& comb) {
  // y has the same shape / dtype as residual ([bs, hc, d]).
  at::Tensor y = at::empty(residual.sizes(), residual.options());
  EXEC_NPU_CMD(aclnnHcPost, x, residual, post, comb, y);
  return y;
}

at::Tensor hc_post_va_impl_npu(const at::Tensor& x,
                               const at::Tensor& residual,
                               const at::Tensor& post,
                               const at::Tensor& comb) {
  // y has the same shape / dtype as residual ([bs, hc, d]).
  at::Tensor y = at::empty(residual.sizes(), residual.options());
  EXEC_NPU_CMD(aclnnHcPostVa, x, residual, post, comb, y);
  return y;
}

at::Tensor ada_rms_norm_impl_npu(const at::Tensor& x,
                               const at::Tensor& scale,
                               const at::Tensor& shift,
                               const c10::optional<at::Tensor>& weight,
                               double epsilon) {
  TORCH_CHECK(x.is_privateuseone(), "x must be on NPU");
  TORCH_CHECK(std::isfinite(epsilon) && epsilon > 0.0 &&
              std::isfinite(static_cast<float>(epsilon)) &&
              static_cast<float>(epsilon) > 0.0f,
              "eps must remain finite and > 0 after conversion to FP32");
  at::Tensor out = at::empty(x.sizes(), x.options());
  if (x.numel() != 0) {
    EXEC_NPU_CMD(aclnnAdaRmsNorm, x, scale, shift, weight, epsilon, out);
  }
  return out;
}

at::Tensor rms_norm_channels_impl_npu(const at::Tensor& value,
                                      const at::Tensor& gamma,
                                      double epsilon) {
  // Channel-axis RMSNorm on a contiguous [B, C, T, H, W] tensor.
  TORCH_CHECK(value.dim() == 5, "value must be 5D [B, C, T, H, W]");
  TORCH_CHECK(gamma.dim() == 1, "gamma must be 1D");
  TORCH_CHECK(value.size(1) == gamma.size(0),
              "gamma numel must match the channel dimension");
  TORCH_CHECK(value.scalar_type() == gamma.scalar_type(),
              "value and gamma must have the same dtype");
  TORCH_CHECK(value.is_contiguous(), "value must be contiguous");
  TORCH_CHECK(gamma.is_contiguous(), "gamma must be contiguous");
  TORCH_CHECK(std::isfinite(epsilon) && epsilon >= 0.0,
              "eps must be finite and non-negative");
  at::Tensor out = at::empty(value.sizes(), value.options());
  if (value.numel() != 0) {
    EXEC_NPU_CMD(aclnnRmsNormChannels, value, gamma, epsilon, out);
  }
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> add_rms_norm_bias_impl_npu(
    const at::Tensor& x1,
    const at::Tensor& x2,
    const at::Tensor& gamma,
    const c10::optional<at::Tensor>& beta,
    double epsilon) {
  // x = x1 + x2; rstd = 1/sqrt(mean(x^2, last dim) + eps); y = x*rstd*gamma+beta.
  // rstd keeps the leading dims of x1 with the last (gamma) dims collapsed to 1.
  auto sizes = x1.sizes().vec();
  const int64_t dim_x = static_cast<int64_t>(sizes.size());
  const int64_t dim_gamma = gamma.dim();
  std::vector<int64_t> rstd_shape(sizes.begin(), sizes.end());
  for (int64_t i = dim_x - dim_gamma; i < dim_x && i >= 0; ++i) {
    rstd_shape[i] = 1;
  }

  at::Tensor y = at::empty(sizes, x1.options());
  at::Tensor x = at::empty(sizes, x1.options());
  at::Tensor rstd = at::empty(rstd_shape,
                              x1.options().dtype(at::ScalarType::Float));

  EXEC_NPU_CMD(aclnnAddRmsNormBias, x1, x2, gamma, beta, epsilon, y, rstd, x);
  return std::make_tuple(y, rstd, x);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
fused_matmul_add_rms_norm_bias_impl_npu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& residual,
    const at::Tensor& gamma,
    const c10::optional<at::Tensor>& beta,
    double epsilon) {
  // proj = bf16(x @ weight^T); x = proj + residual;
  // rstd = 1/sqrt(mean(x^2, last dim) + eps); y = x*rstd*gamma+beta.
  // x is [rows, hidden] or [batch, seq, hidden]; outputs are flattened.
  TORCH_CHECK(x.dim() == 2 || x.dim() == 3,
              "x must be rank-2 [rows,hidden] or rank-3 [batch,seq,hidden], got rank ",
              x.dim());
  const int64_t rows = x.dim() == 3 ? x.size(0) * x.size(1) : x.size(0);
  const int64_t columns = weight.size(0);
  at::Tensor y = at::empty({rows, columns}, x.options());
  at::Tensor rstd =
      at::empty({rows, 1}, x.options().dtype(at::ScalarType::Float));
  at::Tensor xOut = at::empty({rows, columns}, x.options());
  if (rows != 0) {
    EXEC_NPU_CMD(aclnnFusedMatmulAddRmsNormBias,
                 x,
                 weight,
                 residual,
                 gamma,
                 beta,
                 epsilon,
                 y,
                 rstd,
                 xOut);
  }
  return std::make_tuple(y, rstd, xOut);
}

std::tuple<at::Tensor, at::Tensor> rms_norm_cast_va_impl_npu(
    const at::Tensor& x,
    const at::Tensor& gamma,
    double epsilon) {
  // rstd = 1/sqrt(mean(x^2, -1) + eps); y = x*rstd*gamma (input dtype);
  // y_fp32 = y widened to fp32 (already-rounded result for MoE routing).
  at::Tensor y = at::empty(x.sizes(), x.options());
  at::Tensor y_fp32 =
      at::empty(x.sizes(), x.options().dtype(at::ScalarType::Float));
  EXEC_NPU_CMD(aclnnRmsNormCastVa, x, gamma, epsilon, y, y_fp32);
  return std::make_tuple(y, y_fp32);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
gamma_add_rms_norm_impl_npu(const at::Tensor& x1,
                            const at::Tensor& x2,
                            const at::Tensor& gamma,
                            double epsilon,
                            bool add_gamma_offset) {
  auto sizes = x1.sizes().vec();
  const int64_t dim_x = static_cast<int64_t>(sizes.size());
  const int64_t dim_gamma = gamma.dim();
  std::vector<int64_t> rstd_shape(sizes.begin(), sizes.end());
  for (int64_t i = dim_x - dim_gamma; i < dim_x && i >= 0; ++i) {
    rstd_shape[i] = 1;
  }

  at::Tensor y = at::empty(sizes, x1.options());
  at::Tensor rstd =
      at::empty(rstd_shape, x1.options().dtype(at::ScalarType::Float));
  at::Tensor x = at::empty(sizes, x1.options());

  EXEC_NPU_CMD(aclnnGammaAddRmsNorm,
               x1,
               x2,
               gamma,
               epsilon,
               add_gamma_offset,
               y,
               rstd,
               x);
  return std::make_tuple(y, rstd, x);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
add_gamma_add_rms_norm_impl_npu(const at::Tensor& x1,
                                const at::Tensor& x2,
                                const at::Tensor& x3,
                                const at::Tensor& gamma,
                                double epsilon,
                                bool add_gamma_offset) {
  // x = x1 + x2 + x3; rstd = 1/sqrt(mean(x^2, gamma dims) + eps);
  // y = x*rstd*(gamma + add_gamma_offset).
  auto sizes = x1.sizes().vec();
  const int64_t dim_x = static_cast<int64_t>(sizes.size());
  const int64_t dim_gamma = gamma.dim();
  std::vector<int64_t> rstd_shape(sizes.begin(), sizes.end());
  for (int64_t i = dim_x - dim_gamma; i < dim_x && i >= 0; ++i) {
    rstd_shape[i] = 1;
  }

  at::Tensor y = at::empty(sizes, x1.options());
  at::Tensor rstd =
      at::empty(rstd_shape, x1.options().dtype(at::ScalarType::Float));
  at::Tensor x = at::empty(sizes, x1.options());

  EXEC_NPU_CMD(aclnnAddGammaAddRmsNorm,
               x1,
               x2,
               x3,
               gamma,
               epsilon,
               add_gamma_offset,
               y,
               rstd,
               x);
  return std::make_tuple(y, rstd, x);
}

at::Tensor sigmoid_mul_impl_npu(const at::Tensor& x, const at::Tensor& gate) {
  at::Tensor out = at::empty_like(x);
  EXEC_NPU_CMD(aclnnSigmoidMul, x, gate, out);
  return out;
}

at::Tensor segment_aware_ragged_attention_impl_npu(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& q_seq_starts,
    const at::Tensor& segment_offsets,
    const at::Tensor& segment_rules,
    const at::Tensor& prefix_lens,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& block_table,
    const at::Tensor& sm_scale) {
  auto output = at::full_like(query, std::numeric_limits<float>::quiet_NaN());
  EXEC_NPU_CMD(aclnnSegmentAwareRaggedAttention,
               query, key, value, q_seq_starts, segment_offsets, segment_rules,
               prefix_lens, key_cache, value_cache, block_table, sm_scale, output);
  return output;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> split_qkv_norm_rope_impl_npu(
    const at::Tensor& qkv,
    const at::Tensor& q_gamma,
    const at::Tensor& k_gamma,
    const at::Tensor& cos,
    const at::Tensor& sin,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    double epsilon,
    bool gqa_expand,
    bool layout_bnsd,
    bool kv_interleaved,
    int64_t rope_dim) {
  constexpr int64_t kHeadDimFallback = 128;
  const int64_t kHeadDim = q_gamma.dim() > 0 ? q_gamma.size(-1) : kHeadDimFallback;
  // rank<2 时 std::vector::operator[] 会越界读（.vec() 已无 TORCH_CHECK），先校验
  TORCH_CHECK(qkv.dim() == 3, "qkv must be rank-3 [B,S,stride], got rank ", qkv.dim());
  auto sizes = qkv.sizes().vec();
  const int64_t batch = sizes[0];
  const int64_t seq_len = sizes[1];
  const int64_t kv_heads = gqa_expand ? num_q_heads : num_kv_heads;

  auto make_shape = [&](int64_t heads) {
    if (layout_bnsd) {
      return std::vector<int64_t>{batch, heads, seq_len, kHeadDim};
    }
    return std::vector<int64_t>{batch, seq_len, heads * kHeadDim};
  };

  at::Tensor q = at::empty(make_shape(num_q_heads), qkv.options());
  at::Tensor k = at::empty(make_shape(kv_heads), qkv.options());
  at::Tensor v = at::empty(make_shape(kv_heads), qkv.options());
  // 生成的 aclnn 接口按 OpDef 的 Float 属性取 float（EXEC_NPU_CMD 需要左值）
  float eps_f = static_cast<float>(epsilon);

  EXEC_NPU_CMD(aclnnSplitQkvNormRope,
               qkv,
               q_gamma,
               k_gamma,
               cos,
               sin,
               num_q_heads,
               num_kv_heads,
               eps_f,
               gqa_expand,
               layout_bnsd,
               kv_interleaved,
               rope_dim,
               q,
               k,
               v);
  return std::make_tuple(q, k, v);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_qkv_rmsnorm_rope_pa_kv_cache_impl_npu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& q_gamma,
    const at::Tensor& k_gamma,
    const at::Tensor& cos_sin_cache,
    const at::Tensor& positions,
    const c10::optional<at::Tensor>& q_bias,
    const c10::optional<at::Tensor>& k_bias,
    int64_t q_heads,
    int64_t kv_heads,
    int64_t rope_dim,
    int64_t has_bias,
    const c10::optional<at::Tensor>& slot_mapping,
    const c10::optional<at::Tensor>& key_cache,
    const c10::optional<at::Tensor>& value_cache) {
  constexpr int64_t kHeadDim = 128;
  TORCH_CHECK(x.dim() == 3, "x must be rank-3 [batch,seq,hidden], got rank ", x.dim());
  const int64_t rows = x.size(0) * x.size(1);
  at::Tensor q = at::empty({rows, q_heads * kHeadDim}, x.options());
  at::Tensor k = at::empty({rows, kv_heads * kHeadDim}, x.options());
  at::Tensor v = at::empty({rows, kv_heads * kHeadDim}, x.options());
  if (rows != 0) {
    EXEC_NPU_CMD(aclnnFusedQkvRmsnormRopePaKvCache,
                 x,
                 weight,
                 q_gamma,
                 k_gamma,
                 cos_sin_cache,
                 positions,
                 q_bias,
                 k_bias,
                 slot_mapping,
                 key_cache,
                 value_cache,
                 q_heads,
                 kv_heads,
                 rope_dim,
                 has_bias,
                 q,
                 k,
                 v,
                 key_cache,
                 value_cache);
  }
  return std::make_tuple(q, k, v);
}

// qkv_part_rmsnorm_rope: per-part split of the fused QKV projection.
// part: 0=Q(rmsnorm+rope) 1=K(rmsnorm+rope) 2=V(pure projection) 3=gate(sigmoid)
at::Tensor qkv_part_rmsnorm_rope_impl_npu(const at::Tensor& x,
                                          const at::Tensor& weight,
                                          const at::Tensor& gamma,
                                          const at::Tensor& rope,
                                          int64_t part) {
  TORCH_CHECK(x.dim() == 3, "x must be rank-3 [1,rows,6144], got rank ", x.dim());
  TORCH_CHECK(weight.dim() == 2, "weight must be rank-2 [nCols,6144], got rank ",
              weight.dim());
  const int64_t rows = x.size(1);
  const int64_t n_cols = weight.size(0);
  at::Tensor y = at::empty({1, rows, n_cols}, x.options());
  EXEC_NPU_CMD(aclnnQkvPartRmsnormRope, x, weight, gamma, rope, part, y);
  return y;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
moe_init_routing_custom_impl_npu(const at::Tensor& x,
                                 const at::Tensor& expert_idx,
                                 int64_t active_num,
                                 int64_t expert_num,
                                 int64_t drop_pad_mode,
                                 int64_t expert_tokens_num_type,
                                 bool expert_tokens_num_flag,
                                 int64_t quant_mode,
                                 int64_t row_idx_type) {
  // Minimal-config wrapper: unquant + dropless + GATHER + COUNT is the target.
  // active_expert_range defaults to [0, expert_num]; scale/offset are unused.
  constexpr int64_t QUANT_MODE_UNQUANT = -1;
  constexpr int64_t CUMSUM = 0;
  constexpr int64_t COUNT = 1;
  constexpr int64_t KEY_VALUE = 2;
  constexpr int64_t expert_capacity = -1;

  c10::optional<at::Tensor> scale = c10::nullopt;
  c10::optional<at::Tensor> offset = c10::nullopt;

  auto x_size = x.sizes();
  auto expert_idx_size = expert_idx.sizes();
  const int64_t bs = x_size[0];
  const int64_t h = x_size[1];
  const int64_t k = expert_idx_size[1];

  std::vector<int64_t> active_expert_range_vec = {0, expert_num};
  at::IntArrayRef active_expert_range(active_expert_range_vec);
  const int64_t expert_length = active_expert_range_vec[1] - active_expert_range_vec[0];

  int64_t expanded_scale_len = 0;
  at::Tensor expanded_x;
  if (drop_pad_mode == 1) {
    if (quant_mode == QUANT_MODE_UNQUANT) {
      expanded_x = at::empty({expert_num, expert_capacity, h}, x.options());
    } else {
      expanded_x =
          at::empty({expert_num, expert_capacity, h}, x.options().dtype(at::kChar));
    }
    expanded_scale_len = expert_num * expert_capacity;
  } else {
    if (active_num > 0) {
      int64_t num_out_tokens = std::min(bs * k, active_num);
      if (quant_mode == QUANT_MODE_UNQUANT) {
        expanded_x = at::empty({num_out_tokens, h}, x.options());
      } else {
        expanded_x = at::empty({num_out_tokens, h}, x.options().dtype(at::kChar));
      }
      expanded_scale_len = num_out_tokens;
    } else {
      if (quant_mode == QUANT_MODE_UNQUANT) {
        expanded_x = at::empty({bs * k, h}, x.options());
      } else {
        expanded_x = at::empty({bs * k, h}, x.options().dtype(at::kChar));
      }
      expanded_scale_len = bs * k;
    }
  }

  at::Tensor expanded_row_idx = at::empty({bs * k}, expert_idx.options());
  at::Tensor expert_tokens_count_or_cumsum;
  if (expert_tokens_num_type >= CUMSUM && expert_tokens_num_type <= COUNT) {
    expert_tokens_count_or_cumsum =
        at::empty({expert_length}, x.options().dtype(at::kLong));
  } else if (expert_tokens_num_type == KEY_VALUE) {
    expert_tokens_count_or_cumsum =
        at::empty({expert_num, 2}, x.options().dtype(at::kLong));
  }
  at::Tensor expanded_scale =
      at::empty({expanded_scale_len}, x.options().dtype(at::kFloat));

  EXEC_NPU_CMD(aclnnMoeInitRoutingCustom,
               x,
               expert_idx,
               scale,
               offset,
               active_num,
               expert_capacity,
               expert_num,
               drop_pad_mode,
               expert_tokens_num_type,
               expert_tokens_num_flag,
               quant_mode,
               active_expert_range,
               row_idx_type,
               expanded_x,
               expanded_row_idx,
               expert_tokens_count_or_cumsum,
               expanded_scale);
  return std::make_tuple(expanded_x,
                         expanded_row_idx,
                         expert_tokens_count_or_cumsum,
                         expanded_scale);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
moe_init_routing_v3_impl_npu(const at::Tensor& x,
                             const at::Tensor& expert_idx,
                             int64_t active_num,
                             int64_t expert_num,
                             int64_t drop_pad_mode,
                             int64_t expert_tokens_num_type,
                             bool expert_tokens_num_flag,
                             int64_t quant_mode,
                             int64_t row_idx_type) {
  // Minimal-config wrapper mirroring moe_init_routing_custom: the target config
  // is unquant + dropless + GATHER + COUNT. active_expert_range defaults to
  // [0, expert_num]; scale/offset are unused. Only the underlying aclnn op name
  // differs (aclnnMoeInitRoutingV3 instead of aclnnMoeInitRoutingCustom).
  constexpr int64_t QUANT_MODE_UNQUANT = -1;
  constexpr int64_t CUMSUM = 0;
  constexpr int64_t COUNT = 1;
  constexpr int64_t KEY_VALUE = 2;
  constexpr int64_t expert_capacity = -1;

  c10::optional<at::Tensor> scale = c10::nullopt;
  c10::optional<at::Tensor> offset = c10::nullopt;

  auto x_size = x.sizes();
  auto expert_idx_size = expert_idx.sizes();
  const int64_t bs = x_size[0];
  const int64_t h = x_size[1];
  const int64_t k = expert_idx_size[1];

  std::vector<int64_t> active_expert_range_vec = {0, expert_num};
  at::IntArrayRef active_expert_range(active_expert_range_vec);
  const int64_t expert_length = active_expert_range_vec[1] - active_expert_range_vec[0];

  int64_t expanded_scale_len = 0;
  at::Tensor expanded_x;
  if (drop_pad_mode == 1) {
    if (quant_mode == QUANT_MODE_UNQUANT) {
      expanded_x = at::empty({expert_num, expert_capacity, h}, x.options());
    } else {
      expanded_x =
          at::empty({expert_num, expert_capacity, h}, x.options().dtype(at::kChar));
    }
    expanded_scale_len = expert_num * expert_capacity;
  } else {
    if (active_num > 0) {
      int64_t num_out_tokens = std::min(bs * k, active_num);
      if (quant_mode == QUANT_MODE_UNQUANT) {
        expanded_x = at::empty({num_out_tokens, h}, x.options());
      } else {
        expanded_x = at::empty({num_out_tokens, h}, x.options().dtype(at::kChar));
      }
      expanded_scale_len = num_out_tokens;
    } else {
      if (quant_mode == QUANT_MODE_UNQUANT) {
        expanded_x = at::empty({bs * k, h}, x.options());
      } else {
        expanded_x = at::empty({bs * k, h}, x.options().dtype(at::kChar));
      }
      expanded_scale_len = bs * k;
    }
  }

  at::Tensor expanded_row_idx = at::empty({bs * k}, expert_idx.options());
  at::Tensor expert_tokens_count_or_cumsum;
  if (expert_tokens_num_type >= CUMSUM && expert_tokens_num_type <= COUNT) {
    expert_tokens_count_or_cumsum =
        at::empty({expert_length}, x.options().dtype(at::kLong));
  } else if (expert_tokens_num_type == KEY_VALUE) {
    expert_tokens_count_or_cumsum =
        at::empty({expert_num, 2}, x.options().dtype(at::kLong));
  }
  at::Tensor expanded_scale =
      at::empty({expanded_scale_len}, x.options().dtype(at::kFloat));

  EXEC_NPU_CMD(aclnnMoeInitRoutingV3,
               x,
               expert_idx,
               scale,
               offset,
               active_num,
               expert_capacity,
               expert_num,
               drop_pad_mode,
               expert_tokens_num_type,
               expert_tokens_num_flag,
               quant_mode,
               active_expert_range,
               row_idx_type,
               expanded_x,
               expanded_row_idx,
               expert_tokens_count_or_cumsum,
               expanded_scale);
  return std::make_tuple(expanded_x,
                         expanded_row_idx,
                         expert_tokens_count_or_cumsum,
                         expanded_scale);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_pre_sinkhorn_impl_npu(
    const at::Tensor& mixes,
    const at::Tensor& rsqrt,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& x,
    int64_t hc_mult,
    int64_t hc_sinkhorn_iters,
    double hc_eps) {
  // y = sum_m(pre[b,m] * x[b,:]) -> (bs, d), same dtype as x (bf16).
  // post -> (bs, hc_mult) fp32; comb_frag -> (bs, hc_mult, hc_mult) fp32.
  auto x_sizes = x.sizes();
  const int64_t bs = x_sizes[0];
  const int64_t d = x_sizes[x_sizes.size() - 1];

  at::Tensor y = at::empty({bs, d}, x.options());
  at::Tensor post =
      at::empty({bs, hc_mult}, x.options().dtype(at::ScalarType::Float));
  at::Tensor comb_frag =
      at::empty({bs, hc_mult, hc_mult}, x.options().dtype(at::ScalarType::Float));

  EXEC_NPU_CMD(aclnnHcPreSinkhorn,
               mixes,
               rsqrt,
               hc_scale,
               hc_base,
               x,
               hc_mult,
               hc_sinkhorn_iters,
               hc_eps,
               y,
               post,
               comb_frag);
  return std::make_tuple(y, post, comb_frag);
}

at::Tensor hc_pre_inv_rms_impl_npu(const at::Tensor& x, double epsilon) {
  // y = 1/sqrt(mean(x^2 over last two dims) + eps), output always fp32.
  // x: (b, s, hc, d) -> y: (b, s, 1)   or   x: (t, hc, d) -> y: (t, 1)
  auto x_sizes = x.sizes();
  const auto ndim = x_sizes.size();
  std::vector<int64_t> y_sizes(x_sizes.begin(), x_sizes.end());
  y_sizes[ndim - 1] = 1;
  y_sizes[ndim - 2] = 1;
  // collapse last two dims into one dim of size 1: keep leading dims, last = 1.
  std::vector<int64_t> out_sizes;
  for (size_t i = 0; i + 2 < ndim; ++i) {
    out_sizes.push_back(x_sizes[i]);
  }
  out_sizes.push_back(1);

  at::Tensor y =
      at::empty(out_sizes, x.options().dtype(at::ScalarType::Float));

  EXEC_NPU_CMD(aclnnHcPreInvRms, x, epsilon, y);
  return y;
}

at::Tensor pp_matmul_opt_impl_npu(const at::Tensor& a, const at::Tensor& b) {
  // c = a @ b^T, a:(M,K), b:(N,K) -> c:(M,N), same dtype as a (bf16/fp16).
  auto a_sizes = a.sizes();
  auto b_sizes = b.sizes();
  const int64_t M = a_sizes[a_sizes.size() - 2];
  const int64_t N = b_sizes[b_sizes.size() - 2];
  at::Tensor c = at::empty({M, N}, a.options());
  EXEC_NPU_CMD(aclnnPpMatmulOpt, a, b, c);
  return c;
}

at::Tensor moe_grouped_matmul_impl_npu(const at::Tensor& x,
                                       const at::Tensor& weight,
                                       const at::Tensor& group_list,
                                       bool transpose_weight = false) {
  // x:(M,K) ND, weight:(G,K,N) ND (or (G,N,K) when transpose_weight),
  // group_list:(G,2) int32/int64 key-value [group_idx, count], y:(M,N).
  const int64_t M = x.sizes()[x.dim() - 2];
  const int64_t N = transpose_weight ? weight.sizes()[weight.dim() - 2]
                                     : weight.sizes()[weight.dim() - 1];
  at::Tensor y = at::empty({M, N}, x.options());
  std::vector<at::Tensor> x_vec{x};
  std::vector<at::Tensor> w_vec{weight};
  std::vector<at::Tensor> y_vec{y};
  at::TensorList x_list = at::TensorList(x_vec);
  at::TensorList w_list = at::TensorList(w_vec);
  at::TensorList y_list = at::TensorList(y_vec);
  EXEC_NPU_CMD(aclnnMoeGroupedMatmul,
               x_list,
               w_list,
               group_list,
               transpose_weight,
               y_list);
  return y;
}

at::Tensor index_group_matmul_impl_npu(const at::Tensor& a,
                                       const at::Tensor& b,
                                       const at::Tensor& scale,
                                       const at::Tensor& per_token_scale,
                                       const at::Tensor& group_list) {
  // int8 grouped matmul + dequant.
  // a:(M,K) int8 ND, b:(G,K,N) int8 (ND passed, framework -> NZ),
  // scale:(G,N) bf16, per_token_scale:(M,) float, group_list:(G,) int64
  // cumulative offset. c:(M,N) bf16 = dequant(a_g@b_g) * scale_g * pts[i].
  const int64_t M = a.sizes()[a.dim() - 2];
  const int64_t N = b.sizes()[b.dim() - 1];
  at::Tensor c = at::empty({M, N}, a.options().dtype(at::kBFloat16));
  std::vector<at::Tensor> a_vec{a};
  std::vector<at::Tensor> b_vec{b};
  std::vector<at::Tensor> scale_vec{scale};
  std::vector<at::Tensor> pts_vec{per_token_scale};
  std::vector<at::Tensor> c_vec{c};
  at::TensorList a_list = at::TensorList(a_vec);
  at::TensorList b_list = at::TensorList(b_vec);
  at::TensorList scale_list = at::TensorList(scale_vec);
  at::TensorList pts_list = at::TensorList(pts_vec);
  at::TensorList c_list = at::TensorList(c_vec);
  EXEC_NPU_CMD(aclnnIndexGroupMatmul,
               a_list,
               b_list,
               scale_list,
               pts_list,
               group_list,
               c_list);
  return c;
}

std::tuple<at::Tensor, at::Tensor> dequant_swiglu_quant_impl_npu(
    const at::Tensor& x,
    bool activate_left,
    std::string quant_mode) {
  // swiglu + dynamic per-token quant (minimal path: no bias/scale inputs).
  // x:(rows,H) bf16/fp16. y:(rows,H/2) int8, scale:(rows,) fp32.
  // aclnn signature: x, weightScale, activationScale, bias, quantScale,
  //   quantOffset, groupIndex, activateLeft(bool), quantMode(char*),
  //   yOut, scaleOut.
  auto sizes = x.sizes().vec();
  const int64_t dim_x = static_cast<int64_t>(sizes.size());
  const int64_t H = sizes[dim_x - 1];

  std::vector<int64_t> y_shape(sizes.begin(), sizes.end());
  y_shape[dim_x - 1] = H / 2;
  std::vector<int64_t> scale_shape(sizes.begin(), sizes.end() - 1);

  at::Tensor y = at::empty(y_shape, x.options().dtype(at::ScalarType::Char));
  at::Tensor scale = at::empty(scale_shape,
                               x.options().dtype(at::ScalarType::Float));

  c10::optional<at::Tensor> weight_scale = c10::nullopt;
  c10::optional<at::Tensor> activation_scale = c10::nullopt;
  c10::optional<at::Tensor> bias = c10::nullopt;
  c10::optional<at::Tensor> quant_scale = c10::nullopt;
  c10::optional<at::Tensor> quant_offset = c10::nullopt;
  c10::optional<at::Tensor> group_index = c10::nullopt;

  char* quant_mode_c = const_cast<char*>(quant_mode.c_str());

  EXEC_NPU_CMD(aclnnDequantSwigluQuant,
               x,
               weight_scale,
               activation_scale,
               bias,
               quant_scale,
               quant_offset,
               group_index,
               activate_left,
               quant_mode_c,
               y,
               scale);
  return std::make_tuple(y, scale);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
rms_norm_dynamic_quant_impl_npu(
    const at::Tensor& x,
    const at::Tensor& gamma,
    const c10::optional<at::Tensor>& smooth_scale1,
    const c10::optional<at::Tensor>& smooth_scale2,
    const c10::optional<at::Tensor>& beta,
    double epsilon) {
  // RmsNorm + dynamic per-token int8 quant.
  //   rstd = 1/sqrt(mean(x^2, last dim) + eps); out = x*rstd*gamma (+ beta).
  //   t1 = out*smooth1 (or out); scale1 = max(|t1|)/127; y1 = round(t1/scale1).
  //   t2/y2/scale2 mirror t1 via smooth2. y1/y2:(x shape) int8,
  //   scale1/scale2:(x shape without last dim) fp32.
  // aclnn signature: x, gamma, smoothScale1, smoothScale2, beta, epsilon(double),
  //   outputMask(aclBoolArray), dstType(int64), y1, y2, scale1, scale2.
  // Empty outputMask -> "isOld" full-output path (all four tensors written).
  auto sizes = x.sizes().vec();
  std::vector<int64_t> scale_shape(sizes.begin(), sizes.end() - 1);

  at::Tensor y1 = at::empty(sizes, x.options().dtype(at::ScalarType::Char));
  at::Tensor y2 = at::empty(sizes, x.options().dtype(at::ScalarType::Char));
  at::Tensor scale1 = at::zeros(scale_shape,
                                x.options().dtype(at::ScalarType::Float));
  at::Tensor scale2 = at::zeros(scale_shape,
                                x.options().dtype(at::ScalarType::Float));

  // outputMask semantics (see rms_norm_dynamic_quant_tiling.cpp):
  //   size == 2 -> parse [outQuant1Flag, outQuant2Flag] (0/1); this "oldDouble"
  //     path has a per-row scale-init bug on small shapes.
  //   size != 2 (or nullptr) -> outQuant1Flag = outQuant2Flag = -1, the correct
  //     "isOld" full-output path.
  // Empty array is rejected by aclnn (NnopbaseAddBoolArrayAttr failed), so we
  // pass a single-element array (size == 1) to hit the isOld path safely.
  const bool output_mask_data[1] = {true};
  at::ArrayRef<bool> output_mask(output_mask_data, 1);
  // dstType = ACL_INT8 (2): quantized outputs are int8.
  constexpr int64_t DST_TYPE_INT8 = 2;

  EXEC_NPU_CMD(aclnnRmsNormDynamicQuant,
               x,
               gamma,
               smooth_scale1,
               smooth_scale2,
               beta,
               epsilon,
               output_mask,
               DST_TYPE_INT8,
               y1,
               y2,
               scale1,
               scale2);
  return std::make_tuple(y1, y2, scale1, scale2);
}

at::Tensor lightning_indexer_quant_impl_npu(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& weights,
    const at::Tensor& query_dequant_scale,
    const at::Tensor& key_dequant_scale,
    int64_t query_quant_mode,
    int64_t key_quant_mode,
    std::string layout_query,
    std::string layout_key,
    int64_t sparse_count,
    int64_t sparse_mode) {
  // int8 grouped weighted dot-product indexer + topk sparse index selection.
  //   query : int8 [B, S1, N, 128] BSND (N = qHeadNum, headDim must be 128)
  //   key   : int8 [B, S2, 1, 128] BSND (keyHeadNum must be 1)
  //   weights / query_dequant_scale : fp16 [B, S1, N]
  //   key_dequant_scale             : fp16 [B, S2, 1]
  //   score[b,s1,s2] = sum_n( w * qScale * kScale * sum_d(q*k) ), then
  //   topk descending over valid s2 (causal when sparse_mode == 3).
  //   output int32 [B, S1, keyHeadNum, sparse_count] (BSND), -1 padded.
  // aclnn signature: query, key, weights, queryDequantScale, keyDequantScale,
  //   actualSeqLengthsQuery(opt), actualSeqLengthsKey(opt), blockTable(opt),
  //   queryQuantMode(i64), keyQuantMode(i64), layoutQuery(char*),
  //   layoutKey(char*), sparseCount(i64), sparseMode(i64), out.
  // Non-PA (BSND key) path: block_table / actual_seq_lengths must be null,
  //   and layout_query must equal layout_key.
  auto q_sizes = query.sizes().vec();
  const int64_t B = q_sizes[0];
  const int64_t S1 = q_sizes[1];
  const int64_t key_head_num = key.sizes()[2];
  at::Tensor out = at::empty({B, S1, key_head_num, sparse_count},
                             query.options().dtype(at::ScalarType::Int));
  // aclnn expects layout as char* (1 slot). Passing c10::string_view shifts
  // subsequent args -> SIGSEGV (see laser_attention).
  char* layout_query_c = const_cast<char*>(layout_query.c_str());
  char* layout_key_c = const_cast<char*>(layout_key.c_str());
  const c10::optional<at::Tensor> null_opt;  // non-PA: all null.
  EXEC_NPU_CMD(aclnnLightningIndexerQuant,
               query,
               key,
               weights,
               query_dequant_scale,
               key_dequant_scale,
               null_opt,
               null_opt,
               null_opt,
               query_quant_mode,
               key_quant_mode,
               layout_query_c,
               layout_key_c,
               sparse_count,
               sparse_mode,
               out);
  return out;
}

std::tuple<at::Tensor, at::Tensor> moe_grouped_matmul_swiglu_quant_impl_npu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& x_scale,
    const at::Tensor& group_list) {
  // int8 grouped matmul + dequant + swiglu + dynamic per-token int8 quant.
  // x:(M,K) int8 ND, weight:(G,K,2N) int8 (ND passed, framework -> NZ),
  // weight_scale:(G,2N) float, x_scale:(M,) float, group_list:(G,) int64
  // cumulative offset. aclnn signature: x, weight, weightScale, xScale,
  // groupList, output, outputScale. output:(M,N) int8, outputScale:(M,) fp32.
  const int64_t M = x.sizes()[x.dim() - 2];
  const int64_t W = weight.sizes()[weight.dim() - 1];  // 2N
  const int64_t N = W / 2;
  at::Tensor y = at::empty({M, N}, x.options().dtype(at::ScalarType::Char));
  at::Tensor y_scale = at::empty({M},
                                 x.options().dtype(at::ScalarType::Float));
  EXEC_NPU_CMD(aclnnMoeGroupedMatmulSwigluQuant,
               x,
               weight,
               weight_scale,
               x_scale,
               group_list,
               y,
               y_scale);
  return std::make_tuple(y, y_scale);
}

// grouped_matmul_weight_nz_qwen: bf16 grouped matmul over a single FRACTAL_NZ
// weight tensor, split_item=2 / group_type=0 semantics of
// aclnnGroupedMatmulWeightNz.
// x:(M,K) bf16 ND, weight:(E,K,N) bf16 logical view of the NZ pack
// (E,N/16,K/16,16,16), group_list:(G,) int64 (cumsum when group_list_type=0,
// per-group token count when 1), y:(M,N) bf16.
at::Tensor grouped_matmul_weight_nz_qwen_impl_npu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& group_list,
    int64_t group_list_type) {
  const int64_t M = x.sizes()[0];
  int64_t N = 0;
  if (weight.dim() == 3) {
    N = weight.sizes()[2];
  } else {
    N = weight.sizes()[1] * weight.sizes()[4];
  }
  TORCH_CHECK(N > 0, "weight must be 3D (E,K,N) or 5D NZ");
  at::Tensor bias = at::Tensor();
  at::Tensor scale = at::Tensor();
  at::Tensor offset = at::Tensor();
  at::Tensor antiquant_scale = at::Tensor();
  at::Tensor antiquant_offset = at::Tensor();
  at::Tensor per_token_scale = at::Tensor();
  at::Tensor y = at::empty({M, N}, x.options().dtype(at::ScalarType::BFloat16));
  int64_t split_item = 2;
  int64_t group_type = 0;
  int64_t act_type = 0;
  EXEC_NPU_CMD(aclnnGroupedMatmulWeightNzQwen,
               x, weight, bias, scale, offset, antiquant_scale,
               antiquant_offset, per_token_scale, group_list,
               split_item, group_type, group_list_type, act_type, y);
  return y;
}

// grouped_matmul_swiglu_quant_v2: same int8 pertoken chain as v1 but weight and
// weight_scale are TensorLists (one tensor per expert) and group_list is a 1D
// int64 per-group token count (groupListType=0).
// Wrapper passes per-expert lists directly: weight[g]:(K,2N) int8 already
// carrying FRACTAL_NZ format (set on the Python side via npu_format_cast, which
// performs the physical repack); weight_scale[g]:(2N,) float. Splitting on the
// C++ side would drop the NZ format back to ND, so lists are received as-is.
// x:(M,K) int8, x_scale:(M,) float, group_list:(G,) int64. Output y:(M,N) int8,
// y_scale:(M,) fp32. Optional inputs (weightAssistMatrix/bias/smoothScale/
// tuningConfig) must be empty (CheckAttrs enforces nullptr in this version).
// aclnn signature: x, weight(List), weightScale(List), weightAssistMatrix(List),
//   bias, xScale, smoothScale, groupList, dequantMode(i64), dequantDtype(i64),
//   quantMode(i64), groupListType(i64), tuningConfig(aclIntArray), swigluLimit
//   (double), output, outputScale.
std::tuple<at::Tensor, at::Tensor> grouped_matmul_swiglu_quant_v2_impl_npu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& x_scale,
    const at::Tensor& group_list,
    int64_t group_list_type) {
  const int64_t M = x.sizes()[x.dim() - 2];
  // Pertoken SINGLE-tensor scenario (CheckInputOutDimsForPertoken):
  // weight is 3D (E, K, 2N) FRACTAL_NZ; weight_scale is 2D (E, 2N). Both wrapped
  // in one-element TensorLists. Derive N (= half of 2N) from weight_scale.
  const int64_t W = weight_scale.sizes()[weight_scale.dim() - 1];  // 2N
  const int64_t N = W / 2;

  (void)group_list_type;  // v1 WeightNZ uses cumulative group_list (type-fixed)

  // Empty optional inputs for the int8 A8W8 path.
  at::Tensor bias = at::Tensor();
  at::Tensor offset = at::Tensor();

  at::Tensor y = at::empty({M, N}, x.options().dtype(at::ScalarType::Char));
  at::Tensor y_scale = at::empty({M},
                                 x.options().dtype(at::ScalarType::Float));
  // v1 WeightNZ has an outputOffset output; unused for pertoken int8, pass empty.
  at::Tensor y_offset = at::Tensor();

  // aclnnGroupedMatmulSwigluQuantWeightNZ (v1) IS the int8 A8W8 path:
  // x=INT8, weight=INT8(NZ, single tensor), weightScale=FLOAT32, xScale=FLOAT32,
  // output=INT8, outputScale=FLOAT32. The v2 WeightNz entry only accepts
  // MXFP8/MXFP4 (E4M3/E5M2 + E8M0 scale), incompatible with our int8 golden.
  // Signature: x, weight, bias, offset, weightScale, xScale, groupList,
  //            output, outputScale, outputOffset.
  EXEC_NPU_CMD(aclnnGroupedMatmulSwigluQuantWeightNZ,
               x,
               weight,
               bias,
               offset,
               weight_scale,
               x_scale,
               group_list,
               y,
               y_scale,
               y_offset);
  return std::make_tuple(y, y_scale);
}

// moe_gating_top_k: normalize (softmax/sigmoid/softplus) + topk + gather +
// optional renorm + scale. Mirrors moe_gating_top_k_torch_adpt.h signature.
// Outputs: y=(rows,k) x.dtype; expert_idx=(rows,k) int32; out=(rows,expert_num)
// float (valid when out_flag=true).
std::tuple<at::Tensor, at::Tensor, at::Tensor> moe_gating_top_k_impl_npu(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& bias_opt,
    int64_t k,
    int64_t k_group,
    int64_t group_count,
    int64_t group_select_mode,
    int64_t renorm,
    int64_t norm_type,
    bool out_flag,
    double routed_scaling_factor,
    double eps) {
  const at::Tensor& bias =
      c10::value_or_else(bias_opt, [] { return at::Tensor(); });
  auto x_size = x.sizes();
  const int64_t rows = x_size[0];
  const int64_t expert_num = x_size[1];

  at::Tensor y = at::empty({rows, k}, x.options());
  at::Tensor expert_idx = at::empty({rows, k}, x.options().dtype(at::kInt));
  at::Tensor out = at::empty({rows, expert_num}, x.options().dtype(at::kFloat));

  EXEC_NPU_CMD(aclnnMoeGatingTopK,
               x,
               bias,
               k,
               k_group,
               group_count,
               group_select_mode,
               renorm,
               norm_type,
               out_flag,
               routed_scaling_factor,
               eps,
               y,
               expert_idx,
               out);
  return std::make_tuple(y, expert_idx, out);
}

// moe_gating_top_k_hash: superset of moe_gating_top_k. When both input_ids and
// tid2eid are provided, expert_idx is looked up from the hash table
// (tid2eid[input_ids[row]*k : +k]) instead of running topk; otherwise falls
// back to topk. input_ids/tid2eid use int32 to hit the without_group
// <int32_t,int32_t> tilingbranch.
std::tuple<at::Tensor, at::Tensor, at::Tensor> moe_gating_top_k_hash_impl_npu(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& input_ids_opt,
    const c10::optional<at::Tensor>& tid2eid_opt,
    int64_t k,
    int64_t k_group,
    int64_t group_count,
    int64_t group_select_mode,
    int64_t renorm,
    int64_t norm_type,
    bool out_flag,
    double routed_scaling_factor,
    double eps) {
  const at::Tensor& bias =
      c10::value_or_else(bias_opt, [] { return at::Tensor(); });
  const at::Tensor& input_ids =
      c10::value_or_else(input_ids_opt,[] { return at::Tensor(); });
  const at::Tensor& tid2eid =
      c10::value_or_else(tid2eid_opt, [] { return at::Tensor(); });
  auto x_size = x.sizes();
  const int64_t rows = x_size[0];
  const int64_t expert_num = x_size[1];

  at::Tensor y = at::empty({rows, k}, x.options());
  at::Tensor expert_idx = at::empty({rows, k}, x.options().dtype(at::kInt));
  at::Tensor out = at::empty({rows, expert_num}, x.options().dtype(at::kFloat));

  EXEC_NPU_CMD(aclnnMoeGatingTopKHash,
               x,
               bias,
               input_ids,
               tid2eid,
               k,
               k_group,
               group_count,
               group_select_mode,
               renorm,
               norm_type,
               out_flag,
               routed_scaling_factor,
               eps,
               y,
               expert_idx,
               out);
  return std::make_tuple(y, expert_idx, out);
}

// ==================== compressor ====================
// Single-step op (25 params). kv_state/score_state are in-place (Ref).
// When enable_grad=false, wkvProj/softmaxRes/normX/normRstd are {1} placeholders.
at::Tensor compressor_impl_npu(
    const at::Tensor& x,
    const at::Tensor& wkv,
    const at::Tensor& wgate,
    at::Tensor& kv_state,
    at::Tensor& score_state,
    const at::Tensor& ape,
    const at::Tensor& norm_weight,
    const at::Tensor& rope_sin,
    const at::Tensor& rope_cos,
    const at::Tensor& kv_block_table,
    const at::Tensor& score_block_table,
    int64_t rope_head_dim,
    int64_t cmp_ratio,
    int64_t coff,
    double norm_eps,
    int64_t rotary_mode,
    bool enable_grad) {
  auto x_sizes = x.sizes().vec();
  const int64_t B = x_sizes[0];
  const int64_t S = x_sizes[1];
  const int64_t HEAD_DIM = wkv.sizes()[0] / coff;  // coff_d / coff
  const int64_t SR = (S + cmp_ratio - 1) / cmp_ratio;
  at::Tensor cmp_kv = at::empty({B, SR, HEAD_DIM}, x.options());
  at::Tensor wkv_proj = at::empty({1}, x.options());
  at::Tensor softmax_res = at::empty({1}, x.options());
  at::Tensor norm_x = at::empty({1}, x.options());
  at::Tensor norm_rstd = at::empty({1}, x.options());
  const c10::optional<at::Tensor> null_opt;
  EXEC_NPU_CMD(aclnnCompressor,
               x, wkv, wgate, kv_state, score_state, ape, norm_weight,
            rope_sin, rope_cos, kv_block_table, score_block_table,
               null_opt, null_opt, null_opt,
               rope_head_dim, cmp_ratio, coff, norm_eps, rotary_mode, enable_grad,
               cmp_kv, wkv_proj, softmax_res, norm_x, norm_rstd);
  return cmp_kv;
}

// ==================== sparse_attn_sharedkv (two-stage) ====================
// Helper: metadata op (AICPU). Must be in separate function due to
// EXEC_NPU_CMD static variable binding.
static void sparse_attn_sharedkv_metadata_helper(
    const at::Tensor& cu_seq_q,
    const at::Tensor& cu_seq_ori_kv,
    const at::Tensor& cu_seq_cmp_kv,
    const at::Tensor& seqused_q,
    const at::Tensor& seqused_kv,
    int64_t n1, int64_t kv_n, int64_t d,
    int64_t batch, int64_t s1, int64_t s2,
    int64_t ori_top_k, int64_t cmp_top_k, int64_t cmp_ratio,
    int64_t ori_mask_mode, int64_t cmp_mask_mode,
    int64_t ori_win_left, int64_t ori_win_right,
    char* layout_q_c, char* layout_kv_c,
    bool is_prefill, bool return_metadata_only,
    at::Tensor& meta_t) {
  EXEC_NPU_CMD(aclnnSparseAttnSharedkvMetadata,
               cu_seq_q, cu_seq_ori_kv, cu_seq_cmp_kv, seqused_q, seqused_kv,
               n1, kv_n, d, batch, s1, s2,
               ori_top_k, cmp_top_k, cmp_ratio,
               ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right,
               layout_q_c, layout_kv_c, is_prefill, return_metadata_only,
               meta_t);
}

// Helper: main op.
static void sparse_attn_sharedkv_main_helper(
    const at::Tensor& query,
    const at::Tensor& ori_kv,
    const c10::optional<at::Tensor>& cmp_kv,
    const c10::optional<at::Tensor>& ori_sparse_idx,
    const c10::optional<at::Tensor>& cmp_sparse_idx,
    const at::Tensor& ori_bt,
    const c10::optional<at::Tensor>& cmp_bt,
    const c10::optional<at::Tensor>& cu_seq_q,
    const c10::optional<at::Tensor>& cu_seq_ori_kv,
    const c10::optional<at::Tensor>& cu_seq_cmp_kv,
    const c10::optional<at::Tensor>& seqused_q,
    const at::Tensor& seqused_kv,
    const at::Tensor& sinks,
    const at::Tensor& meta_t,
    double softmax_scale, int64_t cmp_ratio,
    int64_t ori_mask_mode, int64_t cmp_mask_mode,
    int64_t ori_kv_stride, int64_t cmp_kv_stride,
    int64_t ori_win_left, int64_t ori_win_right,
    char* layout_q_c, char* layout_kv_c,
    bool return_softmax_lse,
    at::Tensor& attn_out, at::Tensor& lse_out) {
  EXEC_NPU_CMD(aclnnSparseAttnSharedkv,
               query, ori_kv, cmp_kv, ori_sparse_idx, cmp_sparse_idx,
               ori_bt, cmp_bt,
               cu_seq_q, cu_seq_ori_kv, cu_seq_cmp_kv, seqused_q,
               seqused_kv, sinks, meta_t,
               softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode,
               ori_kv_stride, cmp_kv_stride,
               ori_win_left, ori_win_right,
               layout_q_c, layout_kv_c, return_softmax_lse,
               attn_out, lse_out);
}

// Public impl: runs metadata then main, returns attn_out.
at::Tensor sparse_attn_sharedkv_impl_npu(
    const at::Tensor& query,
    const at::Tensor& ori_kv,
    const at::Tensor& ori_bt,
    const at::Tensor& seqused_kv,
    const at::Tensor& sinks,
    int64_t n1, int64_t kv_n, int64_t d,
    int64_t s1, int64_t s2,
    int64_t ori_mask_mode, int64_t cmp_mask_mode,
    int64_t ori_win_left, int64_t ori_win_right,
    double softmax_scale, int64_t cmp_ratio,
    std::string layout_q, std::string layout_kv) {
  auto q_sizes = query.sizes().vec();
  const int64_t B = q_sizes[0];
  // Metadata inputs: cu_seqlens (prefix-sum of lengths), seqused_q
  auto opts_i32 = query.options().dtype(at::kInt);
  std::vector<int32_t> cu_q_h(B + 1, 0), cu_ori_h(B + 1, 0), cu_cmp_h(B + 1, 0);
  std::vector<int32_t> sused_q_h(B, (int32_t)s1);
  for (int64_t i = 0; i < B; ++i) {
    cu_q_h[i + 1] = cu_q_h[i] + (int32_t)s1;
    cu_ori_h[i + 1] = cu_ori_h[i] + (int32_t)s2;
    cu_cmp_h[i + 1] = cu_cmp_h[i] + (int32_t)s2;
  }
  at::Tensor cu_seq_q = at::from_blob(cu_q_h.data(), {B + 1}, at::kInt).to(query.device());
  at::Tensor cu_seq_ori_kv = at::from_blob(cu_ori_h.data(), {B + 1}, at::kInt).to(query.device());
  at::Tensor cu_seq_cmp_kv = at::from_blob(cu_cmp_h.data(), {B + 1}, at::kInt).to(query.device());
  at::Tensor seqused_q = at::from_blob(sused_q_h.data(), {B}, at::kInt).to(query.device());
  const int64_t SAS_META_SIZE = 1024;
  at::Tensor meta_t = at::empty({SAS_META_SIZE}, opts_i32.device(query.device()));
  char* lq = const_cast<char*>(layout_q.c_str());
  char* lk = const_cast<char*>(layout_kv.c_str());
  // Step 1: metadata
  sparse_attn_sharedkv_metadata_helper(
      cu_seq_q, cu_seq_ori_kv, cu_seq_cmp_kv, seqused_q, seqused_kv,
      n1, kv_n, d, B, s1, s2,
      512, 512, cmp_ratio,  // ori_top_k, cmp_top_k
      ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right,
      lq, lk, true, false, meta_t);
  // Step 2: main
  at::Tensor attn_out = at::empty({B, s1, n1, d}, query.options());
  at::Tensor lse_out = at::empty({B, s1, n1}, query.options().dtype(at::kFloat));
  const c10::optional<at::Tensor> null_opt;
  sparse_attn_sharedkv_main_helper(
      query, ori_kv, null_opt, null_opt, null_opt, ori_bt, null_opt,
      null_opt, null_opt, null_opt, null_opt,
      seqused_kv, sinks, meta_t,
      softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode, 0, 0,
      ori_win_left, ori_win_right, lq, lk, false,
      attn_out, lse_out);
  return attn_out;
}

// ==================== quant_lightning_indexer (two-stage) ====================
// Helper: metadata op.
static void quant_lightning_indexer_metadata_helper(
    const at::Tensor& aslq, const at::Tensor& aslk,
    int64_t num_heads_q, int64_t num_heads_k, int64_t head_dim,
    int64_t query_quant_mode, int64_t key_quant_mode,
    int64_t batch_size, int64_t max_seq_q, int64_t max_seq_k,
    char* layout_query_c, char* layout_key_c,
    int64_t sparse_count, int64_t sparse_mode,
    int64_t pre_token, int64_t next_token, int64_t cmp_ratio,
    at::Tensor& meta_t) {
  EXEC_NPU_CMD(aclnnQuantLightningIndexerMetadata,
               aslq, aslk, num_heads_q, num_heads_k, head_dim,
               query_quant_mode, key_quant_mode,
               batch_size, max_seq_q, max_seq_k,
               layout_query_c, layout_key_c,
               sparse_count, sparse_mode, pre_token, next_token, cmp_ratio,
               meta_t);
}

// Helper: main op.
static void quant_lightning_indexer_main_helper(
    const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& weights, const at::Tensor& q_scale, const at::Tensor& k_scale,
    const at::Tensor& aslq, const at::Tensor& aslk,
    const at::Tensor& bt, const at::Tensor& meta_t,
    int64_t query_quant_mode, int64_t key_quant_mode,
    char* layout_query_c, char* layout_key_c,
    int64_t sparse_count, int64_t sparse_mode,
    int64_t pre_token, int64_t next_token, int64_t cmp_ratio,
    bool return_values, int64_t stride, int64_t scale_stride,
    at::Tensor& idx_out, at::Tensor& val_out) {
  EXEC_NPU_CMD(aclnnQuantLightningIndexer,
               query, key, weights, q_scale, k_scale,
               aslq, aslk, bt, meta_t,
               query_quant_mode, key_quant_mode,
               layout_query_c, layout_key_c,
               sparse_count, sparse_mode, pre_token, next_token, cmp_ratio,
               return_values, stride, scale_stride,
               idx_out, val_out);
}

// Public impl: runs metadata then main, returns idx_out.
at::Tensor quant_lightning_indexer_impl_npu(
    const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& weights, const at::Tensor& q_scale, const at::Tensor& k_scale,
    const at::Tensor& aslq, const at::Tensor& aslk,
    const at::Tensor& block_table,
    int64_t num_heads_q, int64_t num_heads_k, int64_t head_dim,
    int64_t query_quant_mode, int64_t key_quant_mode,
    std::string layout_query, std::string layout_key,
    int64_t sparse_count, int64_t sparse_mode,
    int64_t pre_token, int64_t next_token, int64_t cmp_ratio) {
  auto q_sizes = query.sizes().vec();
  const int64_t batch_size = q_sizes[0];
  const int64_t max_seq_q = q_sizes[1];
  const int64_t max_seq_k = aslk.max().item<int64_t>();
  const int64_t QLI_META_SIZE = 1024;
  auto opts_i32 = query.options().dtype(at::kInt);
  at::Tensor meta_t = at::empty({QLI_META_SIZE}, opts_i32.device(query.device()));
  char* lq = const_cast<char*>(layout_query.c_str());
  char* lk = const_cast<char*>(layout_key.c_str());
  // Step 1: metadata
  quant_lightning_indexer_metadata_helper(
      aslq, aslk, num_heads_q, num_heads_k, head_dim,
      query_quant_mode, key_quant_mode,
      batch_size, max_seq_q, max_seq_k, lq, lk,
      sparse_count, sparse_mode, pre_token, next_token, cmp_ratio, meta_t);
  // Step 2: main
  at::Tensor idx_out = at::empty({batch_size, max_seq_q, num_heads_k, sparse_count}, opts_i32.device(query.device()));
  at::Tensor val_out = at::empty({batch_size, max_seq_q, num_heads_k, sparse_count},
                                  query.options().dtype(at::kFloat));
  quant_lightning_indexer_main_helper(
      query, key, weights, q_scale, k_scale, aslq, aslk, block_table, meta_t,
      query_quant_mode, key_quant_mode, lq, lk,
      sparse_count, sparse_mode, pre_token, next_token, cmp_ratio,
      false, 1, 1, idx_out, val_out);
  return idx_out;
}

// dispatch_ffn_combine (int8 path: aclnnDispatchFFNCombine)
std::tuple<at::Tensor, at::Tensor> dispatch_ffn_combine_impl_npu(
    const at::Tensor& x,
    std::vector<at::Tensor> weight1,
    std::vector<at::Tensor> weight2,
    const at::Tensor& expert_idx,
    std::vector<at::Tensor> scale1,
    std::vector<at::Tensor> scale2,
    const at::Tensor& probs,
    std::string group,
    int64_t max_output_size,
    at::Tensor& out,
    at::Tensor& expert_token_nums,
    const c10::optional<at::Tensor>& x_active_mask,
    double swiglu_limit) {
  at::TensorList weight1_list = at::TensorList(weight1);
  at::TensorList weight2_list = at::TensorList(weight2);
  at::TensorList scale1_list = at::TensorList(scale1);
  at::TensorList scale2_list = at::TensorList(scale2);
  char* group_ep_ptr = const_cast<char*>(group.c_str());
  at::Tensor mask_tensor = x_active_mask.has_value() ? x_active_mask.value() : at::Tensor();
  EXEC_NPU_CMD(aclnnDispatchFFNCombine,
               x,
               weight1_list,
               weight2_list,
               expert_idx,
               scale1_list,
               scale2_list,
               probs,
               mask_tensor,
               group_ep_ptr,
               max_output_size,
               swiglu_limit,
               out,
               expert_token_nums);
  return std::make_tuple(out, expert_token_nums);
}

// dispatch_gmm_combine_decode (aclnnDispatchGmmCombineDecode)
std::tuple<at::Tensor, at::Tensor> dispatch_gmm_combine_decode_impl_npu(
    const at::Tensor& x,
    const at::Tensor& expert_ids,
    std::vector<at::Tensor> gmm1_permuted_weight,
    std::vector<at::Tensor> gmm1_permuted_weight_scale,
    std::vector<at::Tensor> gmm2_weight,
    std::vector<at::Tensor> gmm2_weight_scale,
    const at::Tensor& expert_scales,
    const c10::optional<at::Tensor>& expert_smooth_scales,
    const c10::optional<at::Tensor>& x_active_mask,
    std::string group_ep,
    int64_t ep_rank_size,
    int64_t ep_rank_id,
    int64_t moe_expert_num,
    int64_t shared_expert_num,
    int64_t shared_expert_rank_num,
    int64_t quant_mode,
    int64_t global_bs) {
  auto x_shape = x.sizes();
  int bs = x_shape[0];
  int h = x_shape[1];
  at::Tensor output = at::empty({bs, h}, x.options());

  bool is_shared_expert = (ep_rank_id < shared_expert_rank_num);
  int64_t num_local_experts = is_shared_expert ? 1 : moe_expert_num / (ep_rank_size - shared_expert_rank_num);
  at::Tensor expert_token_nums = at::empty({num_local_experts}, expert_ids.options().dtype(at::kLong));

  at::TensorList gmm1_w_list = at::TensorList(gmm1_permuted_weight);
  at::TensorList gmm1_ws_list = at::TensorList(gmm1_permuted_weight_scale);
  at::TensorList gmm2_w_list = at::TensorList(gmm2_weight);
  at::TensorList gmm2_ws_list = at::TensorList(gmm2_weight_scale);

  std::vector<char> group_ep_chrs(group_ep.begin(), group_ep.end());
  group_ep_chrs.push_back('\0');
  char* group_ep_ptr = &group_ep_chrs[0];

  EXEC_NPU_CMD(aclnnDispatchGmmCombineDecode,
               x,
        expert_ids,
               gmm1_w_list,
               gmm1_ws_list,
               gmm2_w_list,
               gmm2_ws_list,
               expert_scales,
               expert_smooth_scales,
               x_active_mask,
               group_ep_ptr,
               ep_rank_size,
               ep_rank_id,
               moe_expert_num,
               shared_expert_num,
      shared_expert_rank_num,
               quant_mode,
               global_bs,
               output,
               expert_token_nums);
  return std::make_tuple(output, expert_token_nums);
}

// ==================== standalone metadata ops ====================

// sparse_attn_sharedkv_metadata (standalone entry)
at::Tensor sparse_attn_sharedkv_metadata_impl_npu(
    const at::Tensor& cu_seq_q,
    const at::Tensor& cu_seq_ori_kv,
    const at::Tensor& cu_seq_cmp_kv,
    const at::Tensor& seqused_q,
    const at::Tensor& seqused_kv,
    int64_t num_heads_q, int64_t num_heads_kv, int64_t head_dim,
    int64_t batch_size, int64_t max_seq_q, int64_t max_seq_kv,
    int64_t ori_top_k, int64_t cmp_top_k, int64_t cmp_ratio,
    int64_t ori_mask_mode, int64_t cmp_mask_mode,
    int64_t ori_win_left, int64_t ori_win_right,
    std::string layout_q, std::string layout_kv,
    bool has_ori_kv, bool has_cmp_kv) {
  const int64_t META_SIZE = 1024;
  auto opts_i32 = cu_seq_q.options().dtype(at::kInt);
  at::Tensor meta_t = at::empty({META_SIZE}, opts_i32.device(cu_seq_q.device()));
  char* lq = const_cast<char*>(layout_q.c_str());
  char* lkv = const_cast<char*>(layout_kv.c_str());
  EXEC_NPU_CMD(aclnnSparseAttnSharedkvMetadata,
               cu_seq_q, cu_seq_ori_kv, cu_seq_cmp_kv, seqused_q, seqused_kv,
               num_heads_q, num_heads_kv, head_dim,
               batch_size, max_seq_q, max_seq_kv,
               ori_top_k, cmp_top_k, cmp_ratio,
               ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right,
               lq, lkv, has_ori_kv, has_cmp_kv,
               meta_t);
  return meta_t;
}

// quant_lightning_indexer_metadata (standalone entry)
at::Tensor quant_lightning_indexer_metadata_impl_npu(
    const at::Tensor& aslq, const at::Tensor& aslk,
    int64_t num_heads_q, int64_t num_heads_k, int64_t head_dim,
    int64_t query_quant_mode, int64_t key_quant_mode,
    int64_t batch_size, int64_t max_seq_q, int64_t max_seq_k,
    std::string layout_query, std::string layout_key,
    int64_t sparse_count, int64_t sparse_mode,
    int64_t pre_token, int64_t next_token, int64_t cmp_ratio) {
  const int64_t QLI_META_SIZE = 1024;
  auto opts_i32 = aslq.options().dtype(at::kInt);
  at::Tensor meta_t = at::empty({QLI_META_SIZE}, opts_i32.device(aslq.device()));
  char* lq = const_cast<char*>(layout_query.c_str());
  char* lk = const_cast<char*>(layout_key.c_str());
  EXEC_NPU_CMD(aclnnQuantLightningIndexerMetadata,
               aslq, aslk, num_heads_q, num_heads_k, head_dim,
               query_quant_mode, key_quant_mode,
               batch_size, max_seq_q, max_seq_k,
               lq, lk,
               sparse_count, sparse_mode, pre_token, next_token, cmp_ratio,
               meta_t);
  return meta_t;
}

// lightning_indexer_quant_metadata (standalone entry)
at::Tensor lightning_indexer_quant_metadata_impl_npu(
    const at::Tensor& aslq, const at::Tensor& aslk,
    int64_t num_heads_q, int64_t num_heads_k, int64_t head_dim,
    int64_t query_quant_mode, int64_t key_quant_mode,
    int64_t batch_size, int64_t max_seq_q, int64_t max_seq_k,
    std::string layout_query, std::string layout_key,
    int64_t sparse_count, int64_t sparse_mode,
    bool is_fd,
    int64_t pre_token, int64_t next_token, int64_t cmp_ratio) {
  const int64_t LIQ_META_SIZE = 1024;
  auto opts_i32 = aslq.options().dtype(at::kInt);
  at::Tensor meta_t = at::empty({LIQ_META_SIZE}, opts_i32.device(aslq.device()));
  char* lq = const_cast<char*>(layout_query.c_str());
  char* lk = const_cast<char*>(layout_key.c_str());
  EXEC_NPU_CMD(aclnnLightningIndexerQuantMetadata,
               aslq, aslk, num_heads_q, num_heads_k, head_dim,
               query_quant_mode, key_quant_mode,
               batch_size, max_seq_q, max_seq_k,
               lq, lk,
               sparse_count, sparse_mode, is_fd, pre_token, next_token, cmp_ratio,
               meta_t);
  return meta_t;
}

std::tuple<at::Tensor, at::Tensor&, at::Tensor&, at::Tensor>
mega_gdn_decode(
    const at::Tensor& qkv,
    const at::Tensor& z,
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& conv_weight,
    at::Tensor& conv_state,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    at::Tensor& ssm_state,
    const at::Tensor& read_state_indices,
    const at::Tensor& write_state_indices,
    const at::Tensor& norm_weight,
    bool fla_ssm_state_layout) {
  TORCH_CHECK(conv_state.is_contiguous(),
              "mega_gdn_decode: conv_state must be contiguous");
  TORCH_CHECK(ssm_state.is_contiguous(),
              "mega_gdn_decode: ssm_state must be contiguous");
  at::Tensor conv_out = at::empty(qkv.sizes(), qkv.options());
  at::Tensor out = at::empty(z.sizes(), z.options());
  EXEC_NPU_CMD(aclnnMegaGdnDecode,
               qkv,
               z,
               b,
               a,
               conv_weight,
               conv_state,
               a_log,
               dt_bias,
               ssm_state,
               read_state_indices,
               write_state_indices,
               norm_weight,
               fla_ssm_state_layout,
               conv_out,
               conv_state,
               ssm_state,
               out);
  return std::tuple<at::Tensor, at::Tensor&, at::Tensor&, at::Tensor>(
      conv_out, conv_state, ssm_state, out);
}

std::tuple<at::Tensor, at::Tensor&, at::Tensor&, at::Tensor>
mega_gdn_mtp_decode(
    const at::Tensor& qkv,
    const at::Tensor& z,
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& conv_weight,
    at::Tensor& conv_state,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    at::Tensor& ssm_state,
    const at::Tensor& read_state_indices,
    const at::Tensor& write_state_indices,
    const at::Tensor& num_accepted_tokens,
    const at::Tensor& norm_weight,
    bool fla_ssm_state_layout) {
  TORCH_CHECK(conv_state.is_contiguous(),
              "mega_gdn_mtp_decode: conv_state must be contiguous");
  TORCH_CHECK(ssm_state.is_contiguous(),
              "mega_gdn_mtp_decode: ssm_state must be contiguous");
  at::Tensor conv_out = at::empty(qkv.sizes(), qkv.options());
  at::Tensor out = at::empty(z.sizes(), z.options());
  EXEC_NPU_CMD(aclnnMegaGdnMtpDecode,
               qkv,
               z,
               b,
               a,
               conv_weight,
               conv_state,
               a_log,
               dt_bias,
               ssm_state,
               read_state_indices,
               write_state_indices,
               num_accepted_tokens,
               norm_weight,
               fla_ssm_state_layout,
               conv_out,
               conv_state,
               ssm_state,
               out);
  return std::tuple<at::Tensor, at::Tensor&, at::Tensor&, at::Tensor>(
      conv_out, conv_state, ssm_state, out);
}

at::Tensor mega_gdn_prefill_op(
    const at::Tensor& mixed_qkv,
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& z,
    const at::Tensor& conv_weight,
    at::Tensor& conv_state,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    const at::Tensor& conv_state_read_indices,
    const at::Tensor& conv_state_write_indices,
    const at::Tensor& ssm_state_read_indices,
    const at::Tensor& ssm_state_write_indices,
    at::Tensor& ssm_cache,
    const at::Tensor& mask_lower,
    const at::Tensor& mask_full,
    const at::Tensor& minus_identity,
    const at::Tensor& cu_seqlens,
    const at::Tensor& norm_weight,
    int64_t num_matrices) {
  TORCH_CHECK(conv_state.is_contiguous(),
              "mega_gdn_prefill_op: conv_state must be contiguous");
  TORCH_CHECK(ssm_cache.is_contiguous(),
              "mega_gdn_prefill_op: ssm_cache must be contiguous");
  uint64_t ffts_addr = 0;
  const char* soc_name = aclrtGetSocName();
  const bool is_ascend950 =
      soc_name != nullptr &&
      std::string(soc_name).find("Ascend950") != std::string::npos;
  // Ascend950 uses the operator's GM-based software synchronization and does
  // not consume an FFTS address. Keep the required ACLNN attribute at zero.
  // A2/A3 retain the hardware FFTS address path used by their kernel.
  if (!is_ascend950) {
    using RtGetC2cCtrlAddr = int32_t (*)(uint64_t*, uint32_t*);
    static RtGetC2cCtrlAddr get_c2c_ctrl_addr = [] {
      void* runtime = dlopen("libruntime.so", RTLD_LAZY | RTLD_LOCAL);
      TORCH_CHECK(runtime != nullptr,
                  "failed to load libruntime.so: ", dlerror());
      void* symbol = dlsym(runtime, "rtGetC2cCtrlAddr");
      TORCH_CHECK(symbol != nullptr,
                  "failed to resolve rtGetC2cCtrlAddr: ", dlerror());
      return reinterpret_cast<RtGetC2cCtrlAddr>(symbol);
    }();
    uint32_t ffts_len = 0;
    TORCH_CHECK(get_c2c_ctrl_addr(&ffts_addr, &ffts_len) == 0,
                "rtGetC2cCtrlAddr failed");
    TORCH_CHECK(ffts_len > 0,
                "rtGetC2cCtrlAddr returned an empty region");
  }
  TORCH_CHECK(num_matrices > 0, "num_matrices must be positive");
  int64_t ffts_addr_arg = static_cast<int64_t>(ffts_addr);

  at::Tensor out = at::empty(z.sizes(), z.options());
  EXEC_NPU_CMD(aclnnMegaGdnPrefillOp,
               mixed_qkv,
               b,
               a,
               z,
               conv_weight,
               conv_state,
               a_log,
               dt_bias,
               conv_state_read_indices,
               conv_state_write_indices,
               ssm_state_read_indices,
               ssm_state_write_indices,
               ssm_cache,
               mask_lower,
               mask_full,
               minus_identity,
               cu_seqlens,
               norm_weight,
               ffts_addr_arg,
               num_matrices,
               out,
               conv_state,
               ssm_cache);
  return out;
}

namespace xllm_ops_hc_pre_va {
std::tuple<at::Tensor, at::Tensor, at::Tensor> construct_hc_pre_output_tensor(
    const at::Tensor& x,
    int64_t hc_mult) {
  auto xDims = x.dim();
  at::SmallVector<int64_t, 8> y_size;
  at::SmallVector<int64_t, 8> post_size;
  at::SmallVector<int64_t, 8> comb_frag_size;
  if (xDims == 4) {
    auto batch = x.size(0);
    auto size = x.size(1);
    auto d = x.size(3);
    y_size = {batch, size, d};
    post_size = {batch, size, hc_mult};
    comb_frag_size = {batch, size, hc_mult, hc_mult};
  } else if (xDims == 3) {
    auto bs = x.size(0);
    auto d = x.size(2);
    y_size = {bs, d};
    post_size = {bs, hc_mult};
    comb_frag_size = {bs, hc_mult, hc_mult};
  }

  at::Tensor y = at::empty(y_size, x.options().dtype(at::kBFloat16));
  at::Tensor post = at::empty(post_size, x.options().dtype(at::kFloat));
  at::Tensor comb_frag =
      at::empty(comb_frag_size, x.options().dtype(at::kFloat));

  return std::tuple<at::Tensor, at::Tensor, at::Tensor>(y, post, comb_frag);
}

at::Tensor construct_hc_pre_pre_output_tensor(const at::Tensor& x,
                                              int64_t hc_mult) {
  at::SmallVector<int64_t, 8> pre_size;
  if (x.dim() == 4) {
    pre_size = {x.size(0), x.size(1), hc_mult};
  } else if (x.dim() == 3) {
    pre_size = {x.size(0), hc_mult};
  }
  return at::empty(pre_size, x.options().dtype(at::kFloat));
}

void check_hc_pre_shape_and_dtype(const at::Tensor& x,
                                  const at::Tensor& hc_fn,
                                  const at::Tensor& hc_scale,
                                  const at::Tensor& hc_base,
                                  const c10::optional<at::Tensor>& pre_mix,
                                  int64_t hc_mult) {
  constexpr int64_t HC_PRE_HC_LIMIT = 4;
  constexpr int64_t HC_PRE_MIX_HC_LIMIT = 24;
  constexpr int64_t HC_SCALE_SIZE = 3;
  auto x_dims = x.dim();
  TORCH_CHECK(x_dims == 3 || x_dims == 4,
              "Input tensor x's dim num should be 3 or 4, actual ",
              x_dims,
              ".");
  for (auto i = 0; i < x_dims; i++) {
    TORCH_CHECK(x.size(i) > 0,
                "Input tensor x's shape should be positive, but x.shape[",
                i,
                "] is ",
                x.size(i),
                ".");
  }

  auto hc = x_dims == 4 ? x.size(2) : x.size(1);
  auto d = x_dims == 4 ? x.size(3) : x.size(2);
  TORCH_CHECK(hc_mult == HC_PRE_HC_LIMIT,
              "hc_mult only supports ",
              HC_PRE_HC_LIMIT,
              ", actual ",
              hc_mult,
              ".");
  TORCH_CHECK(hc == HC_PRE_HC_LIMIT,
              "The hc of x only supports ",
              HC_PRE_HC_LIMIT,
              ", actual ",
              hc,
              ".");
  TORCH_CHECK(hc_fn.dim() == 2,
              "Input tensor hc_fn's dim num should be 2, actual ",
              hc_fn.dim(),
              ".");
  TORCH_CHECK(hc_fn.size(0) == HC_PRE_MIX_HC_LIMIT,
              "The hc_fn.shape[0] only supports ",
              HC_PRE_MIX_HC_LIMIT,
              ", actual ",
              hc_fn.size(0),
              ".");
  TORCH_CHECK(hc_fn.size(1) == hc * d,
              "The hc_fn.shape[1] should be hc * d, actual hc_fn.shape[1] is ",
              hc_fn.size(1),
              ", hc is ",
              hc,
              ", d is ",
              d,
              ".");
  TORCH_CHECK(hc_scale.dim() == 1,
              "Input tensor hc_scale's dim num should be 1, actual ",
              hc_scale.dim(),
              ".");
  TORCH_CHECK(hc_scale.size(0) == HC_SCALE_SIZE,
              "Input tensor hc_scale's shape should be [",
              HC_SCALE_SIZE,
              "], actual [",
              hc_scale.size(0),
              "].");
  TORCH_CHECK(hc_base.dim() == 1,
              "Input tensor hc_base's dim num should be 1, actual ",
              hc_base.dim(),
              ".");
  TORCH_CHECK(hc_base.size(0) == HC_PRE_MIX_HC_LIMIT,
              "The hc_base.shape[0] only supports ",
              HC_PRE_MIX_HC_LIMIT,
              ", actual ",
              hc_base.size(0),
              ".");

  TORCH_CHECK(x.dtype() == at::kBFloat16, "x's dtype should be BFLOAT16.");
  TORCH_CHECK(hc_fn.dtype() == at::kFloat, "hc_fn's dtype should be FLOAT32.");
  TORCH_CHECK(hc_scale.dtype() == at::kFloat,
              "hc_scale's dtype should be FLOAT32.");
  TORCH_CHECK(hc_base.dtype() == at::kFloat,
              "hc_base's dtype should be FLOAT32.");
  if (pre_mix.has_value() && pre_mix->defined()) {
    TORCH_CHECK(pre_mix->dtype() == at::kFloat,
                "pre_mix's dtype should be FLOAT32.");
    TORCH_CHECK(pre_mix->dim() == x_dims - 1,
                "pre_mix's dim num should be ",
                x_dims - 1,
                ", actual ",
                pre_mix->dim(),
                ".");
    for (auto i = 0; i < x_dims - 1; i++) {
      TORCH_CHECK(pre_mix->size(i) == x.size(i),
                  "pre_mix.shape[",
                  i,
                  "] should equal x.shape[",
                  i,
                  "], actual ",
                  pre_mix->size(i),
                  " vs ",
                  x.size(i),
                  ".");
    }
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> run_hc_pre_fusion(
    const at::Tensor& x,
    const at::Tensor& hc_fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const c10::optional<at::Tensor>& pre_mix,
    int64_t hc_mult,
    int64_t hc_sinkhorn_iters,
    double norm_eps,
    double hc_eps) {
  auto output_tensors = construct_hc_pre_output_tensor(x, hc_mult);
  at::Tensor y = std::get<0>(output_tensors);
  at::Tensor post = std::get<1>(output_tensors);
  at::Tensor comb_frag = std::get<2>(output_tensors);
  at::Tensor pre = construct_hc_pre_pre_output_tensor(x, hc_mult);
  EXEC_NPU_CMD(aclnnHcPreVa,
               x,
               hc_fn,
               hc_scale,
               hc_base,
               pre_mix,
               hc_mult,
               hc_sinkhorn_iters,
               hc_eps,
               norm_eps,
               y,
               post,
               comb_frag,
               pre);

  return std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>(
      y, post, comb_frag, pre);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> hc_pre_va_impl_npu(
    const at::Tensor& x,
    const at::Tensor& hc_fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const c10::optional<at::Tensor>& pre_mix,
    int64_t hc_mult,
    int64_t hc_sinkhorn_iters,
    double norm_eps,
    double hc_eps) {
  TORCH_CHECK(x.device().type() == torch_npu::utils::get_npu_device_type(),
              "x must be on an NPU");
  check_hc_pre_shape_and_dtype(x, hc_fn, hc_scale, hc_base, pre_mix, hc_mult);
  TORCH_CHECK(hc_sinkhorn_iters > 0 && std::isfinite(norm_eps) &&
                  norm_eps > 0 && std::isfinite(hc_eps) && hc_eps > 0,
              "iterations and finite epsilon values must be positive");
  for (const at::Tensor& tensor : {x, hc_fn, hc_scale, hc_base}) {
    TORCH_CHECK(tensor.device() == x.device() && tensor.is_contiguous(),
                "all inputs must be contiguous on the same NPU");
  }
  if (pre_mix.has_value() && pre_mix->defined()) {
    TORCH_CHECK(pre_mix->device() == x.device() && pre_mix->is_contiguous(),
                "pre_mix must be contiguous on the same NPU");
  }
  return run_hc_pre_fusion(x,
                           hc_fn,
                           hc_scale,
                           hc_base,
                           pre_mix,
                           hc_mult,
                           hc_sinkhorn_iters,
                           norm_eps,
                           hc_eps);
}

}  // namespace xllm_ops_hc_pre_va

namespace xllm_ops {
constexpr int64_t DIM_0 = 0;
constexpr int64_t DIM_1 = 1;
constexpr int64_t DIM_2 = 2;
constexpr int64_t DIM_3 = 3;
constexpr int64_t DIM_4 = 4;

constexpr int64_t SMLA_METADATA_SIZE = 1024;

inline at::Tensor GetValidSmlaVaTensor(
    const c10::optional<at::Tensor> &tensor, const at::Device &device)
{
    return tensor.has_value()
               ? tensor.value()
               : at::empty({0}, at::TensorOptions().dtype(at::kInt).device(device));
}

at::Tensor smla_va_metadata(
    int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDim, const c10::optional<at::Tensor> &cuSeqlensQ,
    const c10::optional<at::Tensor> &cuSeqlensOriKv, const c10::optional<at::Tensor> &cuSeqlensCmpKv,
    const c10::optional<at::Tensor> &sequsedQ, const c10::optional<at::Tensor> &sequsedOriKv,
    const c10::optional<at::Tensor> &sequsedCmpKv, const c10::optional<at::Tensor> &cmpResidualKv,
    const c10::optional<at::Tensor> &oriTopkLength, const c10::optional<at::Tensor> &cmpTopkLength, int64_t batchSize,
    int64_t maxSeqlenQ, int64_t maxSeqlenOriKv, int64_t maxSeqlenCmpKv, int64_t oriTopk, int64_t cmpTopk,
    int64_t cmpRatio, int64_t oriMaskMode, int64_t cmpMaskMode, int64_t oriWinLeft, int64_t oriWinRight,
    c10::string_view layoutQ, c10::string_view layoutKv, bool hasOriKv, bool hasCmpKv)
{
    at::Device outputDevice = at::Device(std::string("npu"));
    if (cuSeqlensQ.has_value()) {
        outputDevice = cuSeqlensQ.value().device();
    } else if (cuSeqlensOriKv.has_value()) {
        outputDevice = cuSeqlensOriKv.value().device();
    } else if (cuSeqlensCmpKv.has_value()) {
        outputDevice = cuSeqlensCmpKv.value().device();
    } else if (sequsedQ.has_value()) {
        outputDevice = sequsedQ.value().device();
    } else if (sequsedOriKv.has_value()) {
        outputDevice = sequsedOriKv.value().device();
    } else if (sequsedCmpKv.has_value()) {
        outputDevice = sequsedCmpKv.value().device();
    } else if (cmpResidualKv.has_value()) {
        outputDevice = cmpResidualKv.value().device();
    } else if (oriTopkLength.has_value()) {
        outputDevice = oriTopkLength.value().device();
    } else if (cmpTopkLength.has_value()) {
        outputDevice = cmpTopkLength.value().device();
    }

    at::Tensor output = torch::empty({SMLA_METADATA_SIZE}, torch::dtype(torch::kInt32).device(outputDevice));
    auto cuSeqlensQVal = GetValidSmlaVaTensor(cuSeqlensQ, outputDevice);
    auto cuSeqlensOriKvVal = GetValidSmlaVaTensor(cuSeqlensOriKv, outputDevice);
    auto cuSeqlensCmpKvVal = GetValidSmlaVaTensor(cuSeqlensCmpKv, outputDevice);
    auto sequsedQVal = GetValidSmlaVaTensor(sequsedQ, outputDevice);
    auto sequsedOriKvVal = GetValidSmlaVaTensor(sequsedOriKv, outputDevice);
    auto sequsedCmpKvVal = GetValidSmlaVaTensor(sequsedCmpKv, outputDevice);
    auto cmpResidualKvVal = GetValidSmlaVaTensor(cmpResidualKv, outputDevice);
    auto oriTopkLengthVal = GetValidSmlaVaTensor(oriTopkLength, outputDevice);
    auto cmpTopkLengthVal = GetValidSmlaVaTensor(cmpTopkLength, outputDevice);

    // convert str
    std::string layoutQStr = std::string(layoutQ);
    std::string layoutKvStr = std::string(layoutKv);
    char *layoutQPtr = const_cast<char *>(layoutQStr.c_str());
    char *layoutKvPtr = const_cast<char *>(layoutKvStr.c_str());

    EXEC_NPU_CMD(aclnnSmlaVaMetadata, cuSeqlensQVal, cuSeqlensOriKvVal, cuSeqlensCmpKvVal, sequsedQVal,
              sequsedOriKvVal, sequsedCmpKvVal, cmpResidualKvVal, oriTopkLengthVal, cmpTopkLengthVal, numHeadsQ,
              numHeadsKv, headDim, batchSize, maxSeqlenQ, maxSeqlenOriKv, maxSeqlenCmpKv, oriTopk, cmpTopk, cmpRatio,
              oriMaskMode, cmpMaskMode, oriWinLeft, oriWinRight, layoutQPtr, layoutKvPtr, hasOriKv, hasCmpKv, output);
    return output;
}

void CheckQueryShape(const at::Tensor &q, const std::string &layoutQStr)
{
    TORCH_CHECK(layoutQStr == "BSND" || layoutQStr == "TND", "The layout of query only support BSND and TND, but got ",
                layoutQStr);
    TORCH_CHECK(q.numel() > 0, "Tensor query is empty.");
    for (int64_t i = 0; i < q.dim(); i++) {
        TORCH_CHECK(q.size(i) > 0,
                    "All values within query's shape should be greater "
                    "than 0, but shape[",
                    i, "] is ", q.size(i));
    }
    if (layoutQStr == "BSND") {
        TORCH_CHECK(q.dim() == DIM_4, "When the layout of query is BSND, the query dimension must be 4, but got ",
                    q.dim());
    } else {
        TORCH_CHECK(q.dim() == DIM_3, "When the layout of query is TND, the query dimension must be 3, but got ",
                    q.dim());
    }
}

int64_t GetKvHeadNum(const c10::optional<at::Tensor> &oriKv, const c10::optional<at::Tensor> &cmpKv,
                     const std::string &layoutKvStr)
{
    TORCH_CHECK(oriKv.has_value() || cmpKv.has_value(),
                "ori_kv or cmp_kv is required when return_softmax_lse is true.");
    const at::Tensor &kv = oriKv.has_value() ? oriKv.value() : cmpKv.value();
    if (layoutKvStr == "TND") {
        return kv.size(DIM_1);
    }
    return kv.size(DIM_2);
}

std::tuple<at::Tensor, at::Tensor> MakeSmlaVaOutputs(const at::Tensor &q,
                                                             const c10::optional<at::Tensor> &oriKv,
                                                             const c10::optional<at::Tensor> &cmpKv,
                                                             const std::string &layoutQStr,
                                                             const std::string &layoutKvStr, bool returnSoftmaxLse)
{
    CheckQueryShape(q, layoutQStr);
    at::Tensor attenOut = at::empty_like(q);
    at::Tensor softmaxLse;
    if (!returnSoftmaxLse) {
        softmaxLse = at::empty({0}, q.options().dtype(torch::kFloat32));
        return {attenOut, softmaxLse};
    }

    int64_t kvHeadNum = GetKvHeadNum(oriKv, cmpKv, layoutKvStr);
    TORCH_CHECK(kvHeadNum > 0, "head num of ori_kv or cmp_kv must be greater than 0, but got ", kvHeadNum);
    if (layoutQStr == "BSND") {
        softmaxLse = at::empty({q.size(DIM_0), kvHeadNum, q.size(DIM_1), q.size(DIM_2) / kvHeadNum},
                               q.options().dtype(torch::kFloat32));
    } else {
        softmaxLse =
            at::empty({kvHeadNum, q.size(DIM_0), q.size(DIM_1) / kvHeadNum}, q.options().dtype(torch::kFloat32));
    }
    return {attenOut, softmaxLse};
}

std::tuple<at::Tensor, at::Tensor> smla_va(
    const at::Tensor &q, const c10::optional<at::Tensor> &oriKv, const c10::optional<at::Tensor> &cmpKv,
    const c10::optional<at::Tensor> &oriSparseIndices, const c10::optional<at::Tensor> &cmpSparseIndices,
    const c10::optional<at::Tensor> &oriBlockTable, const c10::optional<at::Tensor> &cmpBlockTable,
    const c10::optional<at::Tensor> &cuSeqlensQ, const c10::optional<at::Tensor> &cuSeqlensOriKv,
    const c10::optional<at::Tensor> &cuSeqlensCmpKv, const c10::optional<at::Tensor> &sequsedQ,
    const c10::optional<at::Tensor> &sequsedOriKv, const c10::optional<at::Tensor> &sequsedCmpKv,
    const c10::optional<at::Tensor> &cmpResidualKv, const c10::optional<at::Tensor> &oriTopkLength,
    const c10::optional<at::Tensor> &cmpTopkLength, const c10::optional<at::Tensor> &sinks,
    const c10::optional<at::Tensor> &metadata, double softmaxScale, int64_t cmpRatio, int64_t oriMaskMode,
    int64_t cmpMaskMode, int64_t oriWinLeft, int64_t oriWinRight, c10::string_view layoutQ, c10::string_view layoutKv,
    int64_t topkValueMode, bool returnSoftmaxLse)
{
    std::string layoutQStr = std::string(layoutQ);
    std::string layoutKvStr = std::string(layoutKv);
    // convert str
    char *layoutQPtr = const_cast<char *>(layoutQStr.c_str());
    char *layoutKvPtr = const_cast<char *>(layoutKvStr.c_str());

    // construct the atten_out tensor
    std::tuple<at::Tensor, at::Tensor> sparseFlashMlaAttenOut =
        MakeSmlaVaOutputs(q, oriKv, cmpKv, layoutQStr, layoutKvStr, returnSoftmaxLse);
    at::Tensor attenOut = std::get<0>(sparseFlashMlaAttenOut);
    at::Tensor softmaxLse = std::get<1>(sparseFlashMlaAttenOut);

    EXEC_NPU_CMD(aclnnSmlaVa, q, oriKv, cmpKv, oriSparseIndices, cmpSparseIndices, oriBlockTable, cmpBlockTable,
              cuSeqlensQ, cuSeqlensOriKv, cuSeqlensCmpKv, sequsedQ, sequsedOriKv, sequsedCmpKv, cmpResidualKv,
              oriTopkLength, cmpTopkLength, sinks, metadata, softmaxScale, cmpRatio, oriMaskMode, cmpMaskMode,
              oriWinLeft, oriWinRight, layoutQPtr, layoutKvPtr, topkValueMode, returnSoftmaxLse, attenOut, softmaxLse);
    return std::tuple<at::Tensor, at::Tensor>(attenOut, softmaxLse);
}

// alltoall_gate_matmul (xllm-ops mc2, Ascend 910_93; aclnnAlltoallGateMatmulWithGate):
//   y = (alltoall(x1) * gate) @ x2. x1 is this rank's slice [rankSize * rows, headsPerRank * headDim], x2 is
//   [headsPerRank * headDim * rankSize, N]; gate is [rows, rankSize * headsPerRank]. y is written in place.
at::Tensor alltoall_gate_matmul_impl_npu(
    const at::Tensor& x1,
    const at::Tensor& x2,
    const at::Tensor& gate,
    std::string group,
    bool transpose_x2,
    int64_t heads_per_rank,
    int64_t head_dim,
    at::Tensor& out) {
  // EXEC_NPU_CMD forwards every argument as a non-const lvalue reference, so the string needs owned
  // storage and the scalars need named locals.
  std::vector<char> group_buf(group.begin(), group.end());
  group_buf.push_back('\0');
  char* group_ptr = group_buf.data();
  bool trans_x2 = transpose_x2;
  int64_t hl = heads_per_rank;
  int64_t hd = head_dim;
  aclTensor* bias = nullptr;
  aclIntArray* axes = nullptr;
  aclTensor* all2all_out = nullptr;
  EXEC_NPU_CMD(aclnnAlltoallGateMatmulWithGate, x1, x2, bias, gate, axes, group_ptr, trans_x2, hl, hd, out,
               all2all_out);
  return out;
}

// alltoall_gate_matmul_rmsnorm_gate_add (xllm-ops mc2, Ascend 910_93; aclnnAlltoallGateMatmulRmsnormGateAdd):
//   the operator above followed by the post-attention normalisation of joyo v2, with
//   h = residual + rmsnorm(y) * gate_table[ids] and ffn_in = rmsnorm(h) * (1 + scale[ids]) + shift[ids].
//   y, h and ffn_in are written in place.
std::tuple<at::Tensor, at::Tensor, at::Tensor> alltoall_gate_matmul_rmsnorm_gate_add_impl_npu(
    const at::Tensor& x1,
    const at::Tensor& x2,
    const at::Tensor& gate,
    const at::Tensor& residual,
    const at::Tensor& norm_weight,
    const at::Tensor& gate_table,
    const at::Tensor& next_weight,
    const at::Tensor& scale,
    const at::Tensor& shift,
    const at::Tensor& ids,
    std::string group,
    bool transpose_x2,
    int64_t heads_per_rank,
    int64_t head_dim,
    double epsilon,
    at::Tensor& y,
    at::Tensor& h,
    at::Tensor& ffn_in) {
  std::vector<char> group_buf(group.begin(), group.end());
  group_buf.push_back('\0');
  char* group_ptr = group_buf.data();
  bool trans_x2 = transpose_x2;
  int64_t hl = heads_per_rank;
  int64_t hd = head_dim;
  float eps = static_cast<float>(epsilon);
  aclIntArray* axes = nullptr;
  EXEC_NPU_CMD(aclnnAlltoallGateMatmulRmsnormGateAdd, x1, x2, gate, residual, norm_weight, gate_table, next_weight,
               scale, shift, ids, axes, group_ptr, trans_x2, hl, hd, eps, y, h, ffn_in);
  return std::make_tuple(y, h, ffn_in);
}

// The generic test adapter labels every 2-D tensor ND. Preserve the NZ
// descriptor for QKV weights without changing conversion for other operators.
struct QkvWeight {
  const at::Tensor& tensor;
};

inline aclTensor* ConvertType(const QkvWeight& input) {
  const auto& tensor = input.tensor;
  if (at_npu::native::get_npu_format(tensor) != ACL_FORMAT_FRACTAL_NZ) {
    return ::ConvertType(tensor);
  }
  TORCH_CHECK(tensor.dim() == 2 && tensor.scalar_type() == at::kBFloat16 &&
                  tensor.storage_offset() == 0 && tensor.is_contiguous(),
              "QKV requires a contiguous 2-D BF16 NZ weight");
  static const auto create = GET_OP_API_FUNC(aclCreateTensor);
  TORCH_CHECK(create != nullptr, "aclCreateTensor is unavailable");
  const auto storage = at_npu::native::get_npu_storage_sizes(tensor);
  return create(tensor.sizes().data(),
                2,
                ACL_BF16,
                tensor.strides().data(),
                0,
                ACL_FORMAT_FRACTAL_NZ,
                storage.data(),
                storage.size(),
                tensor.storage().mutable_data());
}

// qkv_projection_rmsnorm_rope_gate (aclnnQkvProjectionRmsnormRopeGate): the unfused projection; the head counts
// are decoded from the weight shape. q, k, v [rows, heads, headDim] and gate [1, rows, qHeads] are in-place.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> qkv_projection_rmsnorm_rope_gate_impl_npu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& q_gamma,
    const at::Tensor& k_gamma,
    const at::Tensor& rope,
    int64_t k_shift,
    at::Tensor& q,
    at::Tensor& k,
    at::Tensor& v,
    const c10::optional<at::Tensor>& gate_output) {
  int64_t shift = k_shift;
  auto gate = gate_output.value_or(at::Tensor{});
  QkvWeight packed{weight};
  EXEC_NPU_CMD(aclnnQkvProjectionRmsnormRopeGate,
               x,
               packed,
               q_gamma,
               k_gamma,
               rope,
               shift,
               q,
               k,
               v,
               gate);
  return std::make_tuple(q, k, v, gate);
}

// qkv_projection_rmsnorm_rope_gate_alltoall (xllm-ops mc2; aclnnQkvProjectionRmsnormRopeGateAlltoall): the
// operator above fused with the Ulysses head all-to-all, so q, k, v come out already in the resharded layout
// [rows * rankSize, heads / rankSize, headDim]; gate is unchanged [1, rows, qHeads]. call_tag must differ
// from call to call (it tags the communicator's window slots).
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> qkv_projection_rmsnorm_rope_gate_alltoall_impl_npu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& q_gamma,
    const at::Tensor& k_gamma,
    const at::Tensor& rope,
    std::string group,
    int64_t world_size,
    int64_t k_shift,
    int64_t call_tag,
    at::Tensor& q,
    at::Tensor& k,
    at::Tensor& v,
    at::Tensor& gate) {
  std::vector<char> group_buf(group.begin(), group.end());
  group_buf.push_back('\0');
  char* group_ptr = group_buf.data();
  int64_t ws = world_size;
  int64_t shift = k_shift;
  int64_t tag = call_tag;
  QkvWeight packed{weight};
  EXEC_NPU_CMD(aclnnQkvProjectionRmsnormRopeGateAlltoall,
               x,
               packed,
               q_gamma,
               k_gamma,
               rope,
               group_ptr,
               ws,
               shift,
               tag,
               q,
               k,
               v,
               gate);
  return std::make_tuple(q, k, v, gate);
}

} // namespace xllm_ops

std::tuple<at::Tensor, at::Tensor>
fused_gated_inject_group_rms_norm_impl_npu(const at::Tensor& residual,
                                           const at::Tensor& output,
                                           const at::Tensor& gate,
                                           const at::Tensor& weight,
                                           double epsilon,
                                           bool add_gamma_offset) {
  at::Tensor normed = at::empty(residual.sizes(), residual.options());
  at::Tensor residual_out = at::empty(residual.sizes(), residual.options());

  EXEC_NPU_CMD(aclnnFusedGatedInjectGroupRmsNorm,
               residual,
               output,
               gate,
               weight,
               epsilon,
               add_gamma_offset,
               normed,
               residual_out);
  return std::make_tuple(normed, residual_out);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
fused_gdn_conv_qkv_gate_impl_npu(const at::Tensor& qkv,
                                 const at::Tensor& conv_weight,
                                 const at::Tensor& conv_cache,
                                 const at::Tensor& cu_seqlens,
                                 const at::Tensor& conv_read_indices,
                                 const at::Tensor& conv_write_indices,
                                 const at::Tensor& initial_state,
                                 const at::Tensor& a,
                                 const at::Tensor& b,
                                 const at::Tensor& a_log,
                                 const at::Tensor& dt_bias,
                                 int64_t key_dim,
                                 int64_t value_dim,
                                 bool compute_gate,
                                 int64_t cache_col_offset,
                                 bool inplace_cache) {
  TORCH_CHECK(qkv.dim() == 2, "qkv must be 2D [T, conv_dim]");
  TORCH_CHECK(a.dim() == 2, "a must be 2D [T, num_value_heads]");
  const int64_t T = qkv.size(0);
  const int64_t Hv = a.size(1);
  auto opts = qkv.options();
  at::Tensor q_out = at::empty({T, key_dim}, opts);
  at::Tensor k_out = at::empty({T, key_dim}, opts);
  at::Tensor v_out = at::empty({T, value_dim}, opts);
  at::Tensor g_out = at::empty({T, Hv}, opts);
  at::Tensor beta_out = at::empty({T, Hv}, opts);
  at::Tensor conv_cache_out = inplace_cache ? conv_cache : conv_cache.clone();

  EXEC_NPU_CMD(aclnnFusedGdnConvQkvGate,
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
               q_out,
               k_out,
               v_out,
               g_out,
               beta_out,
               conv_cache_out);
  return std::make_tuple(q_out, k_out, v_out, g_out, beta_out, conv_cache_out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  register_mega_kda_ops(m);
  register_xvae_ops(m);
  m.def("select_unshared_kv", &select_unshared_kv_impl_npu, "select_unshared_kv");
  m.def("cache_unshared_kv", &cache_unshared_kv_impl_npu, "cache_unshared_kv");
  m.def("x_attention", &x_attention_impl_npu, "x_attention");
  m.def("cross_attention", &cross_attention_impl_npu, "cross_attention");
  m.def("beam_search", &beam_search_impl_npu, "beam_search");
  m.def("beam_search_group", &beam_search_group_impl_npu, "beam_search_group");
  m.def("ada_rms_norm", &ada_rms_norm_impl_npu, "ada_rms_norm",
        pybind11::arg("x"), pybind11::arg("scale"), pybind11::arg("shift"),
        pybind11::arg("weight") = pybind11::none(),
        pybind11::arg("eps") = 1e-6);
  m.def("rms_norm_channels", &rms_norm_channels_impl_npu, "rms_norm_channels",
        pybind11::arg("value"), pybind11::arg("gamma"),
        pybind11::arg("eps") = 1e-12);
  m.def("beam_search_rec_final_select",
        &beam_search_rec_final_select_impl_npu,
        "beam_search_rec_final_select");
  m.def("causal_conv1d", &causal_conv1d, "causal_conv1d");
  m.def("causal_conv1d_packed_qkv",
        &causal_conv1d_packed_qkv,
        "causal_conv1d_packed_qkv");
  m.def("causal_conv1d_packed_qkv_general",
        &causal_conv1d_packed_qkv_general,
        "causal_conv1d_packed_qkv_general");
  m.def("causal_conv1d_packed_qkv_general_bf16",
        &causal_conv1d_packed_qkv_general_bf16,
        "causal_conv1d_packed_qkv_general_bf16");
  m.def("recurrent_gated_delta_rule", &recurrent_gated_delta_rule, "recurrent_gated_delta_rule");
  m.def("rec_constrained_topk", &rec_constrained_topk_impl_npu, "rec_constrained_topk");
  m.def("mega_chunk_gdn", &mega_chunk_gdn, "mega_chunk_gdn");
  m.def("mega_gdn_decode",
        &mega_gdn_decode,
        "mega_gdn_decode",
        pybind11::arg("qkv"),
        pybind11::arg("z"),
        pybind11::arg("b"),
        pybind11::arg("a"),
        pybind11::arg("conv_weight"),
        pybind11::arg("conv_state"),
        pybind11::arg("a_log"),
        pybind11::arg("dt_bias"),
        pybind11::arg("ssm_state"),
        pybind11::arg("read_state_indices"),
        pybind11::arg("write_state_indices"),
        pybind11::arg("norm_weight"),
        pybind11::arg("fla_ssm_state_layout") = true);
  m.def("mega_gdn_mtp_decode",
        &mega_gdn_mtp_decode,
        "mega_gdn_mtp_decode",
        pybind11::arg("qkv"),
        pybind11::arg("z"),
        pybind11::arg("b"),
        pybind11::arg("a"),
        pybind11::arg("conv_weight"),
        pybind11::arg("conv_state"),
        pybind11::arg("a_log"),
        pybind11::arg("dt_bias"),
        pybind11::arg("ssm_state"),
        pybind11::arg("read_state_indices"),
        pybind11::arg("write_state_indices"),
        pybind11::arg("num_accepted_tokens"),
        pybind11::arg("norm_weight"),
        pybind11::arg("fla_ssm_state_layout") = true);
  m.def("mega_gdn_prefill_op",
        &mega_gdn_prefill_op,
        "mega_gdn_prefill_op");
  m.def("layer_norm_fwd", &layer_norm_fwd_impl_npu, "layer_norm_fwd");
  m.def("ecr_routing_normalize_compact", &ecr_routing_normalize_compact_impl_npu,
        "ecr_routing_normalize_compact");
  m.def("ecr_expert_selection_threshold",
        &ecr_expert_selection_threshold_impl_npu,
        "ecr_expert_selection_threshold");
  m.def("ecr_token_routing_statistics",
        &ecr_token_routing_statistics_impl_npu,
        "ecr_token_routing_statistics");
  m.def("moe_fused_add_topk", &moe_fused_add_topk_impl_npu, "moe_fused_add_topk");
  m.def("moe_fused_reducesum_div", &moe_fused_reducesum_div_impl_npu, "moe_fused_reducesum_div");
  m.def("replace_token", &replace_token_impl_npu, "replace_token");
  m.def("rejection_sample",
        &rejection_sample_impl_npu,
        "rejection_sample",
        pybind11::arg("target_logits"),
        pybind11::arg("draft_ids"),
        pybind11::arg("draft_logits") = pybind11::none(),
        pybind11::arg("uniforms") = pybind11::none(),
        pybind11::arg("do_sample") = pybind11::none());
  m.def("mtp_prepare_next_draft",
        &mtp_prepare_next_draft_impl_npu,
        "mtp_prepare_next_draft");
  m.def("convert_kv_cache_format", &convert_kv_cache_format_impl_npu, "convert_kv_cache_format");
  m.def("scatter_nd_update_v2", &scatter_nd_update_v2_impl_npu, "scatter_nd_update_v2");
  m.def("quant_lightning_indexer_v2_metadata_va",
        &quant_lightning_indexer_v2_metadata_va_impl_npu,
        "quant_lightning_indexer_v2_metadata_va");
  m.def("reshape_and_cache_a5",
        &reshape_and_cache_a5_impl_npu,
        "reshape_and_cache_a5");
  m.def("inplace_partial_rotary_mul", &inplace_partial_rotary_mul_impl_npu, "inplace_partial_rotary_mul");
  m.def("hc_post", &hc_post_impl_npu, "hc_post");
  m.def("hc_post_va", &hc_post_va_impl_npu, "hc_post_va");
  m.def("add_rms_norm_bias", &add_rms_norm_bias_impl_npu, "add_rms_norm_bias");
  m.def("fused_matmul_add_rms_norm_bias",
        &fused_matmul_add_rms_norm_bias_impl_npu,
        "fused_matmul_add_rms_norm_bias");
  m.def("rms_norm_cast_va", &rms_norm_cast_va_impl_npu, "rms_norm_cast_va");
  m.def("gamma_add_rms_norm",
        &gamma_add_rms_norm_impl_npu,
        "gamma_add_rms_norm");
  m.def("add_gamma_add_rms_norm",
        &add_gamma_add_rms_norm_impl_npu,
        "add_gamma_add_rms_norm");
  m.def("segment_aware_ragged_attention", &segment_aware_ragged_attention_impl_npu,
        "segment_aware_ragged_attention");
  m.def("sigmoid_mul",
        &sigmoid_mul_impl_npu,
        "sigmoid_mul");
  m.def("split_qkv_norm_rope",
        &split_qkv_norm_rope_impl_npu,
        "split_qkv_norm_rope");
  m.def("fused_qkv_rmsnorm_rope_pa_kv_cache",
        &fused_qkv_rmsnorm_rope_pa_kv_cache_impl_npu,
        "fused_qkv_rmsnorm_rope_pa_kv_cache");
  m.def("qkv_part_rmsnorm_rope",
        &qkv_part_rmsnorm_rope_impl_npu,
        "qkv_part_rmsnorm_rope");
  m.def("moe_init_routing_custom", &moe_init_routing_custom_impl_npu, "moe_init_routing_custom");
  m.def("moe_init_routing_v3", &moe_init_routing_v3_impl_npu, "moe_init_routing_v3");
  m.def("hc_pre_sinkhorn", &hc_pre_sinkhorn_impl_npu, "hc_pre_sinkhorn");
  m.def("hc_pre_va", &xllm_ops_hc_pre_va::hc_pre_va_impl_npu, "DSV4.1 hc_pre_va");
  m.def("pp_matmul_opt", &pp_matmul_opt_impl_npu, "pp_matmul_opt");
  m.def("moe_grouped_matmul", &moe_grouped_matmul_impl_npu, "moe_grouped_matmul");
  m.def("index_group_matmul", &index_group_matmul_impl_npu, "index_group_matmul");
  m.def("dequant_swiglu_quant", &dequant_swiglu_quant_impl_npu, "dequant_swiglu_quant");
  m.def("moe_grouped_matmul_swiglu_quant", &moe_grouped_matmul_swiglu_quant_impl_npu, "moe_grouped_matmul_swiglu_quant");
  m.def("grouped_matmul_swiglu_quant_v2", &grouped_matmul_swiglu_quant_v2_impl_npu, "grouped_matmul_swiglu_quant_v2");
  m.def("grouped_matmul_weight_nz_qwen", &grouped_matmul_weight_nz_qwen_impl_npu, "grouped_matmul_weight_nz_qwen");
  m.def("moe_gating_top_k", &moe_gating_top_k_impl_npu, "moe_gating_top_k");
  m.def("moe_gating_top_k_hash", &moe_gating_top_k_hash_impl_npu, "moe_gating_top_k_hash");
  m.def("hc_pre_inv_rms", &hc_pre_inv_rms_impl_npu, "hc_pre_inv_rms");
  m.def("laser_attention", &laser_attention_impl_npu, "laser_attention",
        pybind11::arg("query"), pybind11::arg("key"), pybind11::arg("value"),
        pybind11::arg("atten_mask"), pybind11::arg("alibi_mask"),
        pybind11::arg("drop_mask"), pybind11::arg("scale_value"),
        pybind11::arg("head_num"), pybind11::arg("input_layout"),
        pybind11::arg("keep_prob"), pybind11::arg("pre_tokens"),
        pybind11::arg("next_tokens"), pybind11::arg("is_high_precision"),
        pybind11::arg("return_lse") = false);
  m.def("ring_attention_merge", &ring_attention_merge_impl_npu, "ring_attention_merge");
  m.def("x_flash_attention_infer", &x_flash_attention_infer_impl_npu, "x_flash_attention_infer");
  m.def("multi_latent_attention", &multi_latent_attention_impl_npu, "multi_latent_attention");
  m.def("kv_quant_sparse_flash_attention_va",
        &kv_quant_sparse_flash_attention_va_impl_npu,
        "kv_quant_sparse_flash_attention_va");
  m.def("rms_norm_dynamic_quant", &rms_norm_dynamic_quant_impl_npu, "rms_norm_dynamic_quant");
  m.def("lightning_indexer_quant", &lightning_indexer_quant_impl_npu, "lightning_indexer_quant");
  m.def("compressor", &compressor_impl_npu, "compressor");
  m.def("sparse_attn_sharedkv", &sparse_attn_sharedkv_impl_npu, "sparse_attn_sharedkv");
  m.def("quant_lightning_indexer", &quant_lightning_indexer_impl_npu, "quant_lightning_indexer");
  m.def("dispatch_ffn_combine", &dispatch_ffn_combine_impl_npu, "dispatch_ffn_combine");
  m.def("dispatch_gmm_combine_decode", &dispatch_gmm_combine_decode_impl_npu, "dispatch_gmm_combine_decode");
  m.def("alltoall_gate_matmul", &xllm_ops::alltoall_gate_matmul_impl_npu, "alltoall_gate_matmul");
  m.def("alltoall_gate_matmul_rmsnorm_gate_add", &xllm_ops::alltoall_gate_matmul_rmsnorm_gate_add_impl_npu,
        "alltoall_gate_matmul_rmsnorm_gate_add");
  m.def("qkv_projection_rmsnorm_rope_gate", &xllm_ops::qkv_projection_rmsnorm_rope_gate_impl_npu,
        "qkv_projection_rmsnorm_rope_gate");
  m.def("qkv_projection_rmsnorm_rope_gate_alltoall", &xllm_ops::qkv_projection_rmsnorm_rope_gate_alltoall_impl_npu,
        "qkv_projection_rmsnorm_rope_gate_alltoall");
  m.def("sparse_attn_sharedkv_metadata", &sparse_attn_sharedkv_metadata_impl_npu, "sparse_attn_sharedkv_metadata");
  m.def("quant_lightning_indexer_metadata", &quant_lightning_indexer_metadata_impl_npu, "quant_lightning_indexer_metadata");
  m.def("lightning_indexer_quant_metadata", &lightning_indexer_quant_metadata_impl_npu, "lightning_indexer_quant_metadata");
  m.def("fused_gated_inject_group_rms_norm",
        &fused_gated_inject_group_rms_norm_impl_npu,
        "fused_gated_inject_group_rms_norm",
        pybind11::arg("residual"),
        pybind11::arg("output"),
        pybind11::arg("gate"),
        pybind11::arg("weight"),
        pybind11::arg("epsilon") = 1e-6,
        pybind11::arg("add_gamma_offset") = true);
  m.def("fused_gdn_conv_qkv_gate",
        &fused_gdn_conv_qkv_gate_impl_npu,
        "fused_gdn_conv_qkv_gate",
        pybind11::arg("qkv"),
        pybind11::arg("conv_weight"),
        pybind11::arg("conv_cache"),
        pybind11::arg("cu_seqlens"),
        pybind11::arg("conv_read_indices"),
        pybind11::arg("conv_write_indices"),
        pybind11::arg("initial_state"),
        pybind11::arg("a"),
        pybind11::arg("b"),
        pybind11::arg("a_log"),
        pybind11::arg("dt_bias"),
        pybind11::arg("key_dim"),
        pybind11::arg("value_dim"),
        pybind11::arg("compute_gate") = true,
        pybind11::arg("cache_col_offset") = 0,
        pybind11::arg("inplace_cache") = true);
}

TORCH_LIBRARY_FRAGMENT(xllm_ops, ops) {
    ops.def(
        "smla_va_metadata(int num_heads_q, int num_heads_kv, int head_dim, *, "
        "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, Tensor? cu_seqlens_cmp_kv=None, "
        "Tensor? seqused_q=None, Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
        "Tensor? cmp_residual_kv=None, Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, "
        "int batch_size=0, int max_seqlen_q=0, int max_seqlen_ori_kv=0, int max_seqlen_cmp_kv=0, "
        "int ori_topk=0, int cmp_topk=0, int cmp_ratio=0, int ori_mask_mode=0, int cmp_mask_mode=0, "
        "int ori_win_left=-1, int ori_win_right=-1, str layout_q='BSND', str layout_kv='BSND', "
        "bool has_ori_kv=True, bool has_cmp_kv=True) -> Tensor"
    );
    ops.impl("smla_va_metadata", torch::kPrivateUse1,
             &xllm_ops::smla_va_metadata);

    ops.def(
        "smla_va(Tensor q, *, Tensor? ori_kv=None, Tensor? cmp_kv=None, "
        "Tensor? ori_sparse_indices=None, Tensor? cmp_sparse_indices=None, "
        "Tensor? ori_block_table=None, Tensor? cmp_block_table=None, "
        "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, Tensor? cu_seqlens_cmp_kv=None, "
        "Tensor? seqused_q=None, Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
        "Tensor? cmp_residual_kv=None, Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, "
        "Tensor? sinks=None, Tensor? metadata=None, float softmax_scale=1.0, int cmp_ratio=0, "
        "int ori_mask_mode=0, int cmp_mask_mode=0, int ori_win_left=-1, int ori_win_right=-1, "
        "str layout_q='BSND', str layout_kv='BSND', int topk_value_mode=1, "
        "bool return_softmax_lse=False) -> (Tensor, Tensor)"
    );
    ops.impl("smla_va", torch::kPrivateUse1,
             &xllm_ops::smla_va);
}
