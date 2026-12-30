/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#if defined(__DAV_C310__) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || \
    (defined(__CCE_AICORE__) && __CCE_AICORE__ == 310)
#include "arch35/mega_gdn_inproj_nd_decode.cpp"
#else

#include "mega_gdn_inproj_nd_decode_kernel.h"

struct MegaGdnInprojNdDecodeTilingData {
  int64_t batch_size;
  int64_t hidden_size;
  int64_t num_k_heads;
  int64_t num_v_heads;
  int64_t n_total;
  int64_t aic_core_num;
  int64_t aiv_active_cores;
  int64_t ws_z_offset;
  int64_t ws_ba_offset;
  int64_t ba_stride;
  int64_t num_cache_slots;
};

extern "C" __global__ __aicore__ void mega_gdn_inproj_nd_decode(
    GM_ADDR hidden,
    GM_ADDR inProjQkvzWeight,
    GM_ADDR inProjBaWeight,
    GM_ADDR convWeight,
    GM_ADDR convState,
    GM_ADDR aLog,
    GM_ADDR dtBias,
    GM_ADDR ssmState,
    GM_ADDR readStateIndices,
    GM_ADDR writeStateIndices,
    GM_ADDR normWeight,
    GM_ADDR convStateOut,
    GM_ADDR ssmStateOut,
    GM_ADDR out,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  REGISTER_TILING_DEFAULT(MegaGdnInprojNdDecodeTilingData);
  GET_TILING_DATA_WITH_STRUCT(MegaGdnInprojNdDecodeTilingData, td, tiling);

  GM_ADDR userWs = AscendC::GetUserWorkspace(workspace);
  if (userWs == nullptr) {
    return;
  }

  const int32_t B = static_cast<int32_t>(td.batch_size);
  const int32_t K = static_cast<int32_t>(td.hidden_size);
  const int32_t NK = static_cast<int32_t>(td.num_k_heads);
  const int32_t NV = static_cast<int32_t>(td.num_v_heads);
  const uint32_t convDim = static_cast<uint32_t>((2 * NK + NV) * 128);
  const uint32_t valueDim = static_cast<uint32_t>(NV * 128);
  const uint32_t aicCoreNum = static_cast<uint32_t>(td.aic_core_num);
  const int32_t aivActiveCores = static_cast<int32_t>(td.aiv_active_cores);
  const int32_t baStride = static_cast<int32_t>(td.ba_stride);
  const int32_t numCacheSlots = static_cast<int32_t>(td.num_cache_slots);

  GM_ADDR wsQkvAddr = userWs;
  GM_ADDR wsZAddr   = userWs + td.ws_z_offset;
  GM_ADDR wsBaAddr  = userWs + td.ws_ba_offset;

  const bool isFp32State =
      TILING_KEY_IS(104) || TILING_KEY_IS(114) || TILING_KEY_IS(103) || TILING_KEY_IS(113) ||
      TILING_KEY_IS(1104) || TILING_KEY_IS(1114) || TILING_KEY_IS(1103) || TILING_KEY_IS(1113);
  const uint32_t waveMode = mega_gdn_inproj_opt::ComputeDecodeWaveMode(
      static_cast<uint32_t>(B), static_cast<uint32_t>(NK), static_cast<uint32_t>(NV), isFp32State);
  const uint32_t splitHk = mega_gdn_inproj_opt::ComputeDecodeSplitHk(
      waveMode, static_cast<uint32_t>(B), static_cast<uint32_t>(NK), static_cast<uint32_t>(NV));

  if ASCEND_IS_AIC {
    if (TILING_KEY_IS(104) || TILING_KEY_IS(114) || TILING_KEY_IS(103) || TILING_KEY_IS(113) ||
        TILING_KEY_IS(10104) || TILING_KEY_IS(10114) || TILING_KEY_IS(10103) || TILING_KEY_IS(10113) ||
        TILING_KEY_IS(20104) || TILING_KEY_IS(20114) || TILING_KEY_IS(20103) || TILING_KEY_IS(20113)) {
      mega_gdn_inproj_opt::RunInProjNdAic<16>(
          hidden, inProjQkvzWeight, inProjBaWeight, wsQkvAddr, wsZAddr, wsBaAddr,
          static_cast<uint32_t>(B), static_cast<uint32_t>(K),
          static_cast<uint32_t>(NK), static_cast<uint32_t>(NV), waveMode, splitHk,
          convDim, valueDim,
          static_cast<uint32_t>(baStride), aicCoreNum);
    } else {
      mega_gdn_inproj_opt::RunInProjNdAic<32>(
          hidden, inProjQkvzWeight, inProjBaWeight, wsQkvAddr, wsZAddr, wsBaAddr,
          static_cast<uint32_t>(B), static_cast<uint32_t>(K),
          static_cast<uint32_t>(NK), static_cast<uint32_t>(NV), waveMode, splitHk,
          convDim, valueDim,
          static_cast<uint32_t>(baStride), aicCoreNum);
    }
    return;
  }

  // AIV side (100% bit-for-bit identical to opp_v28!):
  const int32_t waveModeI32 = static_cast<int32_t>(waveMode);
  const int32_t splitHkI32 = static_cast<int32_t>(splitHk);
  auto* pWsQkv = reinterpret_cast<__gm__ bfloat16_t*>(wsQkvAddr);
  auto* pWsZ   = reinterpret_cast<__gm__ bfloat16_t*>(wsZAddr);
  auto* pWsBa  = reinterpret_cast<__gm__ bfloat16_t*>(wsBaAddr);
  auto* pCW    = reinterpret_cast<__gm__ bfloat16_t*>(convWeight);
  auto* pCS    = reinterpret_cast<__gm__ bfloat16_t*>(convState);
  auto* pAL    = reinterpret_cast<__gm__ float*>(aLog);
  auto* pDT    = reinterpret_cast<__gm__ float*>(dtBias);
  auto* pRI    = reinterpret_cast<__gm__ int32_t*>(readStateIndices);
  auto* pWI    = reinterpret_cast<__gm__ int32_t*>(writeStateIndices);
  auto* pNW    = reinterpret_cast<__gm__ bfloat16_t*>(normWeight);
  auto* pCSO   = reinterpret_cast<__gm__ bfloat16_t*>(convStateOut);
  auto* pOut   = reinterpret_cast<__gm__ bfloat16_t*>(out);

  // ---- FP32 ssm_state ----
  if (TILING_KEY_IS(104) || TILING_KEY_IS(1104)) {
    mega_gdn_inproj_opt::RunFusedUpfrontPureFp32<true>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ float*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ float*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  } else if (TILING_KEY_IS(114) || TILING_KEY_IS(1114)) {
    mega_gdn_inproj_opt::RunFusedUpfrontPureFp32<false>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ float*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ float*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  } else if (TILING_KEY_IS(103) || TILING_KEY_IS(1103)) {
    mega_gdn_inproj_opt::RunFusedStreamFp32<true>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ float*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ float*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  } else if (TILING_KEY_IS(113) || TILING_KEY_IS(1113)) {
    mega_gdn_inproj_opt::RunFusedStreamFp32<false>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ float*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ float*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  }
  // ---- FP16 ssm_state ----
  else if (TILING_KEY_IS(10104) || TILING_KEY_IS(11104)) {
    mega_gdn_inproj_opt::RunFusedUpfrontPureLowPrec<true, half>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ half*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ half*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  } else if (TILING_KEY_IS(10114) || TILING_KEY_IS(11114)) {
    mega_gdn_inproj_opt::RunFusedUpfrontPureLowPrec<false, half>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ half*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ half*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  } else if (TILING_KEY_IS(10103) || TILING_KEY_IS(11103)) {
    mega_gdn_inproj_opt::RunFusedStreamLowPrec<true, half>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ half*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ half*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  } else if (TILING_KEY_IS(10113) || TILING_KEY_IS(11113)) {
    mega_gdn_inproj_opt::RunFusedStreamLowPrec<false, half>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ half*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ half*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  }
  // ---- BF16 ssm_state ----
  else if (TILING_KEY_IS(20104) || TILING_KEY_IS(21104)) {
    mega_gdn_inproj_opt::RunFusedUpfrontPureLowPrec<true, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ bfloat16_t*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ bfloat16_t*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  } else if (TILING_KEY_IS(20114) || TILING_KEY_IS(21114)) {
    mega_gdn_inproj_opt::RunFusedUpfrontPureLowPrec<false, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ bfloat16_t*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ bfloat16_t*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  } else if (TILING_KEY_IS(20103) || TILING_KEY_IS(21103)) {
    mega_gdn_inproj_opt::RunFusedStreamLowPrec<true, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ bfloat16_t*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ bfloat16_t*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  } else if (TILING_KEY_IS(20113) || TILING_KEY_IS(21113)) {
    mega_gdn_inproj_opt::RunFusedStreamLowPrec<false, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, reinterpret_cast<__gm__ bfloat16_t*>(ssmState),
        pRI, pWI, pNW, pCSO, reinterpret_cast<__gm__ bfloat16_t*>(ssmStateOut), pOut,
        B, NK, NV, waveModeI32, splitHkI32, baStride, aivActiveCores, numCacheSlots);
  }
}
#endif
