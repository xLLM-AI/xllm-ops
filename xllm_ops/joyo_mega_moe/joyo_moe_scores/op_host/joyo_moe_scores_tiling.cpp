/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "joyo_moe_scores_tiling.h"

#include "../../common/joyo_moe_metadata_tiling.h"

namespace optiling {
namespace {

ge::graphStatus TilingFunc(gert::TilingContext* context) {
  return ops::joyo_metadata::Tile<JoyoMoeScoresTilingData>(
      context, ops::joyo_metadata::kScores);
}

}  // namespace

IMPL_OP_OPTILING(JoyoMoeScores).Tiling(TilingFunc);
}  // namespace optiling
