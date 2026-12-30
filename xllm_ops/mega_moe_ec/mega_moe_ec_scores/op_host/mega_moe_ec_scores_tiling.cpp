/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// 调用共用分块逻辑，根据本卡路由分数行数和 EP 规模配置跨卡汇聚。

#include "mega_moe_ec_scores_tiling.h"

#include "../../common/mega_moe_ec_metadata_tiling.h"

namespace optiling {
namespace {

ge::graphStatus TilingFunc(gert::TilingContext* context) {
  return ops::mega_moe_ec_metadata::Tile<MegaMoeEcScoresTilingData>(
      context, ops::mega_moe_ec_metadata::kScores);
}

}  // namespace

IMPL_OP_OPTILING(MegaMoeEcScores).Tiling(TilingFunc);
}  // namespace optiling
