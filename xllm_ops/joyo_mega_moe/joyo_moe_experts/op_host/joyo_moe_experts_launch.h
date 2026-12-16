/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

// Router and expert launches share the same published token shard.
extern "C" int joyo_moe_forward(void* stream,
                                uint8_t* x,
                                uint8_t* ids,
                                uint8_t* w1,
                                uint8_t* w2,
                                uint8_t* sw1,
                                uint8_t* sw2,
                                uint8_t* gate,
                                uint8_t* slots,
                                uint8_t* scales,
                                uint8_t* bias,
                                uint8_t* out) {
  if (!window || !x || !ids || !w1 || !w2 || !sw1 || !sw2 || !gate || !slots ||
      !scales || !bias || !out)
    return -1;
  const auto& s = schedule;
  const auto& r = request;
  const uint32_t upSlot = UpSlotBytes(s.rows, s.sharedRows, r.width);
  const uint32_t actSlot = ActSlotBytes(s.rows, s.sharedRows, r.width);
  if (upOffset + 2ULL * upSlot > tileHeap ||
      actOffset + 2ULL * actSlot > sharedOffset)
    return -1;
  uint32_t cores =
      platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
  const StripeArgs params{window,
                          x,
                          ids,
                          w1,
                          w2,
                          sw1,
                          sw2,
                          gate,
                          slots,
                          scales,
                          bias,
                          window + packedOffset,
                          window + upOffset,
                          window + actOffset,
                          window + sharedOffset,
                          window + gateOffset,
                          out,
                          window + weightOffset,
                          shmemx_get_ffts_config(),
                          cores * 2,
                          r.width,
                          s.rows,
                          s.sharedRows,
                          s.head,
                          s.overlap,
                          upSlot,
                          actSlot,
                          r.validTokens,
                          r.capacity,
                          r.firstCapacity,
                          r.routedScale};
  joyo_moe_experts<<<cores, nullptr, stream>>>(params);
  return 0;
}
