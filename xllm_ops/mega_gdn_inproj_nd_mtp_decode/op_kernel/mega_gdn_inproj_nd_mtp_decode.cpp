/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#if defined(__DAV_C310__) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || \
    (defined(__CCE_AICORE__) && __CCE_AICORE__ == 310)
#include "arch35/mega_gdn_inproj_nd_mtp_decode.cpp"
#else

#include "mega_gdn_inproj_nd_mtp_decode_kernel.h"

struct MegaGdnInprojNdMtpDecodeTilingData {
  int64_t batch_size;
  int64_t sequence_length;
  int64_t hidden_size;
  int64_t num_k_heads;
  int64_t num_v_heads;
  int64_t state_index_width;
  int64_t aic_core_num;
  int64_t aiv_active_cores;
  int64_t ws_z_offset;
  int64_t ws_ba_offset;
  int64_t ws_conv_out_offset;
  int64_t ba_stride;
  int64_t conv_cache_slots;
  int64_t ssm_cache_slots;
};

extern "C" __global__ __aicore__ void mega_gdn_inproj_nd_mtp_decode(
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
    GM_ADDR numAcceptedTokens,
    GM_ADDR normWeight,
    GM_ADDR convStateOut,
    GM_ADDR ssmStateOut,
    GM_ADDR out,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  REGISTER_TILING_DEFAULT(MegaGdnInprojNdMtpDecodeTilingData);
  GET_TILING_DATA_WITH_STRUCT(MegaGdnInprojNdMtpDecodeTilingData, td, tiling);

  GM_ADDR userWs = AscendC::GetUserWorkspace(workspace);
  if (userWs == nullptr) {
    return;
  }

  const int32_t B   = static_cast<int32_t>(td.batch_size);
  const int32_t S   = static_cast<int32_t>(td.sequence_length);
  const int32_t K   = static_cast<int32_t>(td.hidden_size);
  const int32_t NK  = static_cast<int32_t>(td.num_k_heads);
  const int32_t NV  = static_cast<int32_t>(td.num_v_heads);
  const int32_t SIW = static_cast<int32_t>(td.state_index_width);
  const uint32_t convDim  = static_cast<uint32_t>((2 * NK + NV) * 128);
  const uint32_t valueDim = static_cast<uint32_t>(NV * 128);
  const uint32_t aicCoreNum     = static_cast<uint32_t>(td.aic_core_num);
  const int32_t  aivActiveCores = static_cast<int32_t>(td.aiv_active_cores);
  const int32_t  baStride       = static_cast<int32_t>(td.ba_stride);
  const int32_t  convCacheSlots = static_cast<int32_t>(td.conv_cache_slots);
  const int32_t  ssmCacheSlots  = static_cast<int32_t>(td.ssm_cache_slots);

  GM_ADDR wsQkvAddr     = userWs;
  GM_ADDR wsZAddr       = userWs + td.ws_z_offset;
  GM_ADDR wsBaAddr      = userWs + td.ws_ba_offset;
  GM_ADDR wsConvOutAddr = userWs + td.ws_conv_out_offset;
  const uint64_t wsConvOutBytes =
      (static_cast<uint64_t>(B) * static_cast<uint64_t>(S) * static_cast<uint64_t>(convDim) * 2ULL + 511ULL) & ~511ULL;
  GM_ADDR wsRoAddr      = wsConvOutAddr + wsConvOutBytes;

  const uint64_t wsConvVBytes =
      (static_cast<uint64_t>(B) * 4ULL * static_cast<uint64_t>(valueDim) * 2ULL + 511ULL) & ~511ULL;
  const uint64_t wsNormQkBytes =
      (static_cast<uint64_t>(B) * static_cast<uint64_t>(NK) * 16ULL * 128ULL * 2ULL + 511ULL) & ~511ULL;
  GM_ADDR wsConvVAddr   = wsConvOutAddr;
  GM_ADDR wsNormQkAddr  = wsConvVAddr + wsConvVBytes;
  GM_ADDR wsProjAddr    = wsNormQkAddr + wsNormQkBytes;

  const bool isHeadBalanced =
      TILING_KEY_IS(204) || TILING_KEY_IS(214) || TILING_KEY_IS(200) || TILING_KEY_IS(210) ||
      TILING_KEY_IS(10204) || TILING_KEY_IS(10214) || TILING_KEY_IS(10200) || TILING_KEY_IS(10210) ||
      TILING_KEY_IS(20204) || TILING_KEY_IS(20214) || TILING_KEY_IS(20200) || TILING_KEY_IS(20210);
  const bool isFlaKey =
      TILING_KEY_IS(104) || TILING_KEY_IS(100) || TILING_KEY_IS(204) || TILING_KEY_IS(200) ||
      TILING_KEY_IS(10104) || TILING_KEY_IS(10100) || TILING_KEY_IS(10204) || TILING_KEY_IS(10200) ||
      TILING_KEY_IS(20104) || TILING_KEY_IS(20100) || TILING_KEY_IS(20204) || TILING_KEY_IS(20200);
  const bool isBf16Key =
      TILING_KEY_IS(20104) || TILING_KEY_IS(20114) || TILING_KEY_IS(20100) || TILING_KEY_IS(20110) ||
      TILING_KEY_IS(20204) || TILING_KEY_IS(20214) || TILING_KEY_IS(20200) || TILING_KEY_IS(20210);

  const bool useCubeGdn =
      (S == 4) && isFlaKey && (B >= 16) && (B <= 32) && (NK == 8) && (NV == 16) && (SIW == 1) &&
      (aicCoreNum == 24U) && (aivActiveCores == 48) && isBf16Key;
  const bool useAsymB16Fp32 =
      !useCubeGdn && TILING_KEY_IS(104) && (B == 16) && (NK == 8) && (NV == 16) && (SIW == 1) &&
      (aivActiveCores == 48);

  const uint32_t splitHk = useCubeGdn
      ? static_cast<uint32_t>(NK)
      : (useAsymB16Fp32
             ? 3U
             : mega_gdn_inproj_mtp_opt::ComputeMtpSplitHk(
                   static_cast<uint32_t>(B), static_cast<uint32_t>(NK),
                   static_cast<uint32_t>(aivActiveCores), isHeadBalanced));

  if ASCEND_IS_AIC {
    if (useCubeGdn && (B >= 32)) {
      mega_gdn_inproj_mtp_opt::RunInProjNdMtpAicDualM64OrderB(
          hidden, inProjQkvzWeight, inProjBaWeight, wsQkvAddr, wsZAddr, wsBaAddr,
          static_cast<uint32_t>(B * S), static_cast<uint32_t>(K),
          static_cast<uint32_t>(NK), static_cast<uint32_t>(NV), splitHk,
          convDim, valueDim,
          static_cast<uint32_t>(baStride), aicCoreNum, 1U);
      mega_gdn_inproj_mtp_opt::RunMtpCubeStateProj<bfloat16_t, true>(
          ssmState, readStateIndices, writeStateIndices, numAcceptedTokens,
          wsNormQkAddr, wsProjAddr,
          static_cast<uint32_t>(B), static_cast<uint32_t>(NK), static_cast<uint32_t>(NV), aicCoreNum,
          convCacheSlots, ssmCacheSlots);
      mega_gdn_inproj_mtp_opt::RunInProjNdMtpAicDualM64OrderB(
          hidden, inProjQkvzWeight, inProjBaWeight, wsQkvAddr, wsZAddr, wsBaAddr,
          static_cast<uint32_t>(B * S), static_cast<uint32_t>(K),
          static_cast<uint32_t>(NK), static_cast<uint32_t>(NV), splitHk,
          convDim, valueDim,
          static_cast<uint32_t>(baStride), aicCoreNum, 2U);
    } else {
      mega_gdn_inproj_mtp_opt::RunInProjNdMtpAicDispatch(
          hidden, inProjQkvzWeight, inProjBaWeight, wsQkvAddr, wsZAddr, wsBaAddr,
          static_cast<uint32_t>(B * S), static_cast<uint32_t>(K),
          static_cast<uint32_t>(NK), static_cast<uint32_t>(NV), splitHk,
          convDim, valueDim,
          static_cast<uint32_t>(baStride), aicCoreNum, useCubeGdn);
      if (useCubeGdn) {
        mega_gdn_inproj_mtp_opt::RunMtpCubeStateProj<bfloat16_t, false>(
            ssmState, readStateIndices, writeStateIndices, numAcceptedTokens,
            wsNormQkAddr, wsProjAddr,
            static_cast<uint32_t>(B), static_cast<uint32_t>(NK), static_cast<uint32_t>(NV), aicCoreNum,
            convCacheSlots, ssmCacheSlots);
      }
    }
    return;
  }

  // AIV side (100% bit-for-bit identical to opp_v28!):
  const int32_t splitHkI32 = static_cast<int32_t>(splitHk);
  auto* pWsQkv     = reinterpret_cast<__gm__ bfloat16_t*>(wsQkvAddr);
  auto* pWsZ       = reinterpret_cast<__gm__ bfloat16_t*>(wsZAddr);
  auto* pWsBa      = reinterpret_cast<__gm__ bfloat16_t*>(wsBaAddr);
  auto* pWsConvOut = reinterpret_cast<__gm__ bfloat16_t*>(wsConvOutAddr);
  auto* pWsRo      = reinterpret_cast<__gm__ bfloat16_t*>(wsRoAddr);
  auto* pCW  = reinterpret_cast<__gm__ bfloat16_t*>(convWeight);
  auto* pCS  = reinterpret_cast<__gm__ bfloat16_t*>(convState);
  auto* pAL  = reinterpret_cast<__gm__ float*>(aLog);
  auto* pDT  = reinterpret_cast<__gm__ float*>(dtBias);
  auto* pRI  = reinterpret_cast<__gm__ int32_t*>(readStateIndices);
  auto* pWI  = reinterpret_cast<__gm__ int32_t*>(writeStateIndices);
  auto* pAcc = reinterpret_cast<__gm__ int32_t*>(numAcceptedTokens);
  auto* pNW  = reinterpret_cast<__gm__ bfloat16_t*>(normWeight);
  auto* pCSO = reinterpret_cast<__gm__ bfloat16_t*>(convStateOut);
  auto* pOut = reinterpret_cast<__gm__ bfloat16_t*>(out);

  auto* pSS_f32   = reinterpret_cast<__gm__ float*>(ssmState);
  auto* pSSO_f32  = reinterpret_cast<__gm__ float*>(ssmStateOut);
  auto* pSS_f16   = reinterpret_cast<__gm__ half*>(ssmState);
  auto* pSSO_f16  = reinterpret_cast<__gm__ half*>(ssmStateOut);
  auto* pSS_bf16  = reinterpret_cast<__gm__ bfloat16_t*>(ssmState);
  auto* pSSO_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(ssmStateOut);

  if (useCubeGdn) {
    auto* pWsConvV  = reinterpret_cast<__gm__ bfloat16_t*>(wsConvVAddr);
    auto* pWsProj   = reinterpret_cast<__gm__ float*>(wsProjAddr);
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpCubeAssisted<bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pWsConvV,
        reinterpret_cast<__gm__ bfloat16_t*>(wsNormQkAddr), pWsProj,
        pCW, pCS, pAL, pDT, pSS_bf16, pRI, pWI, pAcc, pNW, pCSO, pSSO_bf16, pOut,
        B, NK, NV, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
    return;
  }

  // ---- FP32 ssm_state ----
  if (TILING_KEY_IS(104)) {
    if (useAsymB16Fp32) {
      mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<true, 4, float>(
          pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_f32, pRI, pWI, pAcc, pNW, pCSO, pSSO_f32, pOut,
          B, 4, NK, NV, splitHkI32, 1, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
    } else {
      mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<true, 4, float>(
          pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_f32, pRI, pWI, pAcc, pNW, pCSO, pSSO_f32, pOut,
          B, 4, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
    }
  } else if (TILING_KEY_IS(114)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<false, 4, float>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_f32, pRI, pWI, pAcc, pNW, pCSO, pSSO_f32, pOut,
        B, 4, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(100)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<true, 0, float>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_f32, pRI, pWI, pAcc, pNW, pCSO, pSSO_f32, pOut,
        B, S, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(110)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<false, 0, float>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_f32, pRI, pWI, pAcc, pNW, pCSO, pSSO_f32, pOut,
        B, S, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(204)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<true, 4, float>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_f32, pRI, pWI, pAcc, pNW, pCSO, pSSO_f32, pOut,
        B, 4, NK, NV, splitHkI32, 1, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(214)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<false, 4, float>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_f32, pRI, pWI, pAcc, pNW, pCSO, pSSO_f32, pOut,
        B, 4, NK, NV, splitHkI32, 1, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(200)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<true, 0, float>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_f32, pRI, pWI, pAcc, pNW, pCSO, pSSO_f32, pOut,
        B, S, NK, NV, splitHkI32, SIW, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(210)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<false, 0, float>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_f32, pRI, pWI, pAcc, pNW, pCSO, pSSO_f32, pOut,
        B, S, NK, NV, splitHkI32, SIW, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  }
  // ---- FP16 ssm_state ----
  else if (TILING_KEY_IS(10104)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<true, 4, half>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_f16, pRI, pWI, pAcc, pNW, pCSO, pSSO_f16, pOut,
        B, 4, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(10114)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<false, 4, half>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_f16, pRI, pWI, pAcc, pNW, pCSO, pSSO_f16, pOut,
        B, 4, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(10100)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<true, 0, half>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_f16, pRI, pWI, pAcc, pNW, pCSO, pSSO_f16, pOut,
        B, S, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(10110)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<false, 0, half>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_f16, pRI, pWI, pAcc, pNW, pCSO, pSSO_f16, pOut,
        B, S, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(10204)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<true, 4, half>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_f16, pRI, pWI, pAcc, pNW, pCSO, pSSO_f16, pOut,
        B, 4, NK, NV, splitHkI32, 1, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(10214)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<false, 4, half>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_f16, pRI, pWI, pAcc, pNW, pCSO, pSSO_f16, pOut,
        B, 4, NK, NV, splitHkI32, 1, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(10200)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<true, 0, half>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_f16, pRI, pWI, pAcc, pNW, pCSO, pSSO_f16, pOut,
        B, S, NK, NV, splitHkI32, SIW, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(10210)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<false, 0, half>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_f16, pRI, pWI, pAcc, pNW, pCSO, pSSO_f16, pOut,
        B, S, NK, NV, splitHkI32, SIW, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  }
  // ---- BF16 ssm_state ----
  else if (TILING_KEY_IS(20104)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<true, 4, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_bf16, pRI, pWI, pAcc, pNW, pCSO, pSSO_bf16, pOut,
        B, 4, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(20114)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<false, 4, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_bf16, pRI, pWI, pAcc, pNW, pCSO, pSSO_bf16, pOut,
        B, 4, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(20100)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<true, 0, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_bf16, pRI, pWI, pAcc, pNW, pCSO, pSSO_bf16, pOut,
        B, S, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(20110)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpQkGroup<false, 0, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pCW, pCS, pAL, pDT, pSS_bf16, pRI, pWI, pAcc, pNW, pCSO, pSSO_bf16, pOut,
        B, S, NK, NV, splitHkI32, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(20204)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<true, 4, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_bf16, pRI, pWI, pAcc, pNW, pCSO, pSSO_bf16, pOut,
        B, 4, NK, NV, splitHkI32, 1, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(20214)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<false, 4, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_bf16, pRI, pWI, pAcc, pNW, pCSO, pSSO_bf16, pOut,
        B, 4, NK, NV, splitHkI32, 1, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(20200)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<true, 0, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_bf16, pRI, pWI, pAcc, pNW, pCSO, pSSO_bf16, pOut,
        B, S, NK, NV, splitHkI32, SIW, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(20210)) {
    mega_gdn_inproj_mtp_opt::RunFusedInprojMtpHeadBalanced<false, 0, bfloat16_t>(
        pWsQkv, pWsZ, pWsBa, pWsConvOut, pWsRo, pCW, pCS, pAL, pDT, pSS_bf16, pRI, pWI, pAcc, pNW, pCSO, pSSO_bf16, pOut,
        B, S, NK, NV, splitHkI32, SIW, baStride, aivActiveCores, convCacheSlots, ssmCacheSlots);
  }
}
#endif
