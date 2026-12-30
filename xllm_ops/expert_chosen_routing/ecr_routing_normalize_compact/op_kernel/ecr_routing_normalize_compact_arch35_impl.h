/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "ecr_routing_normalize_compact_vf.h"

namespace ecr_routing_normalize_compact_impl {

template <typename Tiling>
__aicore__ inline void OutputCompact(GM_ADDR prob_gm,
                                     GM_ADDR tau_val_gm,
                                     GM_ADDR tau_idx_gm,
                                     GM_ADDR sums_gm,
                                     GM_ADDR cnts_gm,
                                     GM_ADDR ids_gm,
                                     GM_ADDR weights_gm,
                                     const Tiling& t) {
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> scan_buffer;
  pipe.InitBuffer(scan_buffer, 2 * kSimtThreads * sizeof(uint32_t));
  auto scan_tensor = scan_buffer.Get<uint32_t>();
  const uint32_t total_tasks = t.e * t.b;
  const uint32_t core_num = AscendC::GetBlockNum();
  // Tasks own disjoint output slices; same-core VF calls serialize UB reuse.
  for (uint32_t task = AscendC::GetBlockIdx(); task < total_tasks;
       task += core_num) {
    const uint32_t expert = task / t.b;
    const uint32_t sample = task % t.b;
    const uint32_t length = t.seq_len[sample];
    const uint32_t selected_limit = t.seq_k[sample];
    if (length == 0 || selected_limit == 0) {
      continue;
    }
    const uint32_t base = t.seq_base[sample];
    const uint64_t prob_offset = static_cast<uint64_t>(expert) * t.s + base;
    const uint64_t output_offset =
        static_cast<uint64_t>(expert) * t.capacity_c + t.c_offset[sample];
    AscendC::Simt::VF_CALL<ecr_routing_normalize_compact_impl::OutputCompactVf>(
        AscendC::Simt::Dim3(kSimtThreads),
        reinterpret_cast<__gm__ float*>(prob_gm),
        reinterpret_cast<__gm__ float*>(tau_val_gm),
        reinterpret_cast<__gm__ int32_t*>(tau_idx_gm),
        reinterpret_cast<__gm__ float*>(sums_gm),
        reinterpret_cast<__gm__ float*>(cnts_gm),
        reinterpret_cast<__gm__ int32_t*>(ids_gm),
        reinterpret_cast<__gm__ float*>(weights_gm),
        reinterpret_cast<__ubuf__ uint32_t*>(scan_tensor.GetPhyAddr()),
        prob_offset,
        output_offset,
        task,
        base,
        length,
        selected_limit,
        t.eps);
  }
}

}  // namespace ecr_routing_normalize_compact_impl

