/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "mega_gdn_inproj_nd_mtp_decode_a5_kernel.h"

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
  const uint32_t M        = static_cast<uint32_t>(B * S);
  const uint32_t convDim  = static_cast<uint32_t>((2 * NK + NV) * 128);
  const uint32_t valueDim = static_cast<uint32_t>(NV * 128);
  const uint32_t aicCoreNum     = static_cast<uint32_t>(td.aic_core_num);
  const int32_t  aivCoreNum     = static_cast<int32_t>(td.aiv_active_cores);
  const int32_t  baStride       = static_cast<int32_t>(td.ba_stride);
  const int32_t  convCacheSlots = static_cast<int32_t>(td.conv_cache_slots);
  const int32_t  ssmCacheSlots  = static_cast<int32_t>(td.ssm_cache_slots);

  GM_ADDR wsQkvAddr     = userWs;
  GM_ADDR wsZAddr       = userWs + td.ws_z_offset;
  GM_ADDR wsBaAddr      = userWs + td.ws_ba_offset;
  GM_ADDR wsConvOutAddr = userWs + td.ws_conv_out_offset;

  if ASCEND_IS_AIC {
    bool useInlineGroup = false;
    int32_t numQkvWaves = 1;
    mega_gdn_inproj_mtp_a5::ResolveA5WavePlan(B, NK, NV, aivCoreNum, useInlineGroup, numQkvWaves);
    if (K == 2048) {
      if (M <= 16U) {
        mega_gdn_inproj_mtp_a5::InProjNdMtpK2048A5Engine<16> eng;
        eng.Run(hidden, inProjQkvzWeight, inProjBaWeight, wsQkvAddr, wsZAddr, wsBaAddr,
                M, static_cast<uint32_t>(NK), static_cast<uint32_t>(NV),
                static_cast<uint32_t>(numQkvWaves),
                convDim, valueDim, static_cast<uint32_t>(baStride), aicCoreNum);
      } else if (M <= 32U) {
        mega_gdn_inproj_mtp_a5::InProjNdMtpK2048A5Engine<32> eng;
        eng.Run(hidden, inProjQkvzWeight, inProjBaWeight, wsQkvAddr, wsZAddr, wsBaAddr,
                M, static_cast<uint32_t>(NK), static_cast<uint32_t>(NV),
                static_cast<uint32_t>(numQkvWaves),
                convDim, valueDim, static_cast<uint32_t>(baStride), aicCoreNum);
      } else {
        mega_gdn_inproj_mtp_a5::InProjNdMtpK2048A5Engine<64> eng;
        eng.Run(hidden, inProjQkvzWeight, inProjBaWeight, wsQkvAddr, wsZAddr, wsBaAddr,
                M, static_cast<uint32_t>(NK), static_cast<uint32_t>(NV),
                static_cast<uint32_t>(numQkvWaves),
                convDim, valueDim, static_cast<uint32_t>(baStride), aicCoreNum);
      }
    } else {
      if (M <= 16U) {
        mega_gdn_inproj_mtp_a5::InProjNdMtpAicA5Engine<16> eng;
        eng.Run(hidden, inProjQkvzWeight, inProjBaWeight, wsQkvAddr, wsZAddr, wsBaAddr,
                M, static_cast<uint32_t>(K), static_cast<uint32_t>(NK), static_cast<uint32_t>(NV),
                static_cast<uint32_t>(numQkvWaves),
                convDim, valueDim, static_cast<uint32_t>(baStride), aicCoreNum);
      } else if (M <= 32U) {
        mega_gdn_inproj_mtp_a5::InProjNdMtpAicA5Engine<32> eng;
        eng.Run(hidden, inProjQkvzWeight, inProjBaWeight, wsQkvAddr, wsZAddr, wsBaAddr,
                M, static_cast<uint32_t>(K), static_cast<uint32_t>(NK), static_cast<uint32_t>(NV),
                static_cast<uint32_t>(numQkvWaves),
                convDim, valueDim, static_cast<uint32_t>(baStride), aicCoreNum);
      } else {
        mega_gdn_inproj_mtp_a5::InProjNdMtpAicA5Engine<64> eng;
        eng.Run(hidden, inProjQkvzWeight, inProjBaWeight, wsQkvAddr, wsZAddr, wsBaAddr,
                M, static_cast<uint32_t>(K), static_cast<uint32_t>(NK), static_cast<uint32_t>(NV),
                static_cast<uint32_t>(numQkvWaves),
                convDim, valueDim, static_cast<uint32_t>(baStride), aicCoreNum);
      }
    }
    return;
  }

  if (TILING_KEY_IS(50001)) {
    mega_gdn_inproj_mtp_a5::GdnMtpDecodeAivA5Engine<true, float> eng;
    eng.Run(wsQkvAddr, wsZAddr, wsBaAddr, wsConvOutAddr,
            convWeight, convState, aLog, dtBias, ssmState,
            readStateIndices, writeStateIndices, numAcceptedTokens, normWeight,
            convStateOut, ssmStateOut, out,
            B, S, NK, NV, SIW, baStride, aivCoreNum, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(50002)) {
    mega_gdn_inproj_mtp_a5::GdnMtpDecodeAivA5Engine<false, float> eng;
    eng.Run(wsQkvAddr, wsZAddr, wsBaAddr, wsConvOutAddr,
            convWeight, convState, aLog, dtBias, ssmState,
            readStateIndices, writeStateIndices, numAcceptedTokens, normWeight,
            convStateOut, ssmStateOut, out,
            B, S, NK, NV, SIW, baStride, aivCoreNum, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(60001)) {
    mega_gdn_inproj_mtp_a5::GdnMtpDecodeAivA5Engine<true, half> eng;
    eng.Run(wsQkvAddr, wsZAddr, wsBaAddr, wsConvOutAddr,
            convWeight, convState, aLog, dtBias, ssmState,
            readStateIndices, writeStateIndices, numAcceptedTokens, normWeight,
            convStateOut, ssmStateOut, out,
            B, S, NK, NV, SIW, baStride, aivCoreNum, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(60002)) {
    mega_gdn_inproj_mtp_a5::GdnMtpDecodeAivA5Engine<false, half> eng;
    eng.Run(wsQkvAddr, wsZAddr, wsBaAddr, wsConvOutAddr,
            convWeight, convState, aLog, dtBias, ssmState,
            readStateIndices, writeStateIndices, numAcceptedTokens, normWeight,
            convStateOut, ssmStateOut, out,
            B, S, NK, NV, SIW, baStride, aivCoreNum, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(70001)) {
    mega_gdn_inproj_mtp_a5::GdnMtpDecodeAivA5Engine<true, bfloat16_t> eng;
    eng.Run(wsQkvAddr, wsZAddr, wsBaAddr, wsConvOutAddr,
            convWeight, convState, aLog, dtBias, ssmState,
            readStateIndices, writeStateIndices, numAcceptedTokens, normWeight,
            convStateOut, ssmStateOut, out,
            B, S, NK, NV, SIW, baStride, aivCoreNum, convCacheSlots, ssmCacheSlots);
  } else if (TILING_KEY_IS(70002)) {
    mega_gdn_inproj_mtp_a5::GdnMtpDecodeAivA5Engine<false, bfloat16_t> eng;
    eng.Run(wsQkvAddr, wsZAddr, wsBaAddr, wsConvOutAddr,
            convWeight, convState, aLog, dtBias, ssmState,
            readStateIndices, writeStateIndices, numAcceptedTokens, normWeight,
            convStateOut, ssmStateOut, out,
            B, S, NK, NV, SIW, baStride, aivCoreNum, convCacheSlots, ssmCacheSlots);
  }
}
