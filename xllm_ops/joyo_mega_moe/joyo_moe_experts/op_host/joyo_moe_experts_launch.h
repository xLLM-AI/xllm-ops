/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

// Router and expert launches share the same published token shard.
static int prepareTileForward(StripeArgs& params,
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
                              uint8_t* externalUp,
                              uint8_t* out,
                              uint32_t width,
                              uint32_t rows,
                              uint32_t sharedRows,
                              uint32_t head,
                              uint32_t overlap) {
  if (!window || (width != 8192 && width != 16384) || !sharedRows ||
      sharedRows > rows || sharedRows % 256 || head % 256 || overlap > 2 ||
      !rows || rows % 256 || rows > 8192 || !x || !ids || !w1 || !w2 || !sw1 ||
      !sw2 || !gate || !slots || !scales || !bias || !out)
    return -1;
  const uint32_t upSlot = UpSlotBytes(rows, sharedRows, width);
  const uint32_t actSlot = ActSlotBytes(rows, sharedRows, width);
  uint8_t* up =
      upOffset + 2 * upSlot <= tileHeap ? window + upOffset : externalUp;
  if (!up || actOffset + 2 * actSlot > sharedOffset) return -1;
  uint32_t cores =
      platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
  // A fixed return protocol keeps barriers identical on all ranks.
  constexpr uint32_t returnMode = 1;
  params = StripeArgs{window,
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
                      up,
                      window + actOffset,
                      window + sharedOffset,
                      window + gateOffset,
                      out,
                      window + weightOffset,
                      shmemx_get_ffts_config(),
                      cores * 2,
                      width,
                      rows,
                      sharedRows,
                      head,
                      overlap,
                      upSlot,
                      actSlot,
                      1U,
                      returnMode};
  return 0;
}

extern "C" int joyo_ep16_tile_forward_published(void* stream,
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
                                                uint8_t* externalUp,
                                                uint8_t* out,
                                                uint32_t width,
                                                uint32_t rows,
                                                uint32_t sharedRows,
                                                uint32_t head,
                                                uint32_t overlap) {
  StripeArgs params;
  int rc = prepareTileForward(params,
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
                              externalUp,
                              out,
                              width,
                              rows,
                              sharedRows,
                              head,
                              overlap);
  if (rc) return rc;
  uint32_t cores = params.workers / 2;
  joyo_ep16_routed_shared_tile_pipeline<<<cores, nullptr, stream>>>(params);
  return 0;
}
