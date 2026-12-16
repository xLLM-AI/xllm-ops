/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "joyo_moe_slots_tiling.h"

#include "../../common/joyo_moe_metadata_tiling.h"

namespace optiling {
namespace {

ge::graphStatus TilingFunc(gert::TilingContext* context) {
  return ops::joyo_metadata::Tile<JoyoMoeSlotsTilingData>(
      context, ops::joyo_metadata::kSlots);
}

}  // namespace

IMPL_OP_OPTILING(JoyoMoeSlots).Tiling(TilingFunc);
}  // namespace optiling
