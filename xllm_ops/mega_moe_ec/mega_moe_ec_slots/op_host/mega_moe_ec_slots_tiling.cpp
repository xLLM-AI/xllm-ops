/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 调用共用分块逻辑，校验每卡槽位切片的对齐要求并配置跨卡交换。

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
