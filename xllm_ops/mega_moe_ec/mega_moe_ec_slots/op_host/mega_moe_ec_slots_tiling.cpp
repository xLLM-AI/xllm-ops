/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "mega_moe_ec_slots_tiling.h"

#include "../../common/mega_moe_ec_metadata_tiling.h"

namespace optiling {
namespace {

ge::graphStatus TilingFunc(gert::TilingContext* context) {
  return ops::mega_moe_ec_metadata::Tile<MegaMoeEcSlotsTilingData>(
      context, ops::mega_moe_ec_metadata::kSlots);
}

}  // namespace

IMPL_OP_OPTILING(MegaMoeEcSlots).Tiling(TilingFunc);
}  // namespace optiling
