/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include <climits>
#include <cmath>
#include <initializer_list>

#include "../op_kernel/mega_sfa_dcp_tiling_data.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

using mega_sfa_dcp_tiling::Attr;
using mega_sfa_dcp_tiling::Input;

bool ShapeMatches(const gert::StorageShape* s,
                  std::initializer_list<int64_t> dims) {
  if (!s || s->GetStorageShape().GetDimNum() != dims.size()) {
    return false;
  }
  size_t i = 0;
  for (int64_t n : dims) {
    if (s->GetStorageShape().GetDim(i++) != n) {
      return false;
    }
  }
  return true;
}

ge::graphStatus TilingMegaSfaDcp(gert::TilingContext* ctx) {
  const auto* attrs = ctx->GetAttrs();
  if (!attrs || !ctx->GetPlatformInfo()) {
    return ge::GRAPH_FAILED;
  }

  const auto* scale_ptr =
      attrs->GetFloat(static_cast<uint32_t>(Attr::SCALE));
  const auto* rank_ptr =
      attrs->GetInt(static_cast<uint32_t>(Attr::DCP_RANK));
  const auto* dcp_size_ptr =
      attrs->GetInt(static_cast<uint32_t>(Attr::DCP_SIZE));
  const auto* splits_ptr =
      attrs->GetInt(static_cast<uint32_t>(Attr::SPLITS));

  const int64_t dcp_size = dcp_size_ptr ? *dcp_size_ptr : 4;
  const int64_t splits_in = splits_ptr ? *splits_ptr : 0;

  if (!scale_ptr || !std::isfinite(*scale_ptr) || !rank_ptr ||
      !mega_sfa_dcp_tiling::IsValidDcpSize(dcp_size) || *rank_ptr < 0 ||
      *rank_ptr >= dcp_size || splits_in < 0 ||
      splits_in > mega_sfa_dcp_tiling::kMaxSplits) {
    return ge::GRAPH_FAILED;
  }

  for (uint32_t i = 0; i < static_cast<uint32_t>(Input::INPUT_COUNT); ++i) {
    if (!ctx->GetInputShape(i)) {
      return ge::GRAPH_FAILED;
    }
  }

  const auto& q =
      ctx->GetInputShape(static_cast<uint32_t>(Input::QL_NOPE))
          ->GetStorageShape();
  const auto& kv =
      ctx->GetInputShape(static_cast<uint32_t>(Input::KV))->GetStorageShape();
  const auto& bt =
      ctx->GetInputShape(static_cast<uint32_t>(Input::BLOCK_TABLE))
          ->GetStorageShape();
  if (q.GetDimNum() != 3 || kv.GetDimNum() != 4 || bt.GetDimNum() != 2) {
    return ge::GRAPH_FAILED;
  }

  const int64_t t = q.GetDim(0);
  const int64_t h_local = q.GetDim(1);
  const int64_t h_total = dcp_size * h_local;
  const int64_t pages = kv.GetDim(0);
  const int64_t blocks = bt.GetDim(1);

  if (t <= 0 || t > mega_sfa_dcp_tiling::kMaxRows || h_local < 4 ||
      h_local > mega_sfa_dcp_tiling::kMaxHLocal || (h_local & (h_local - 1)) != 0 ||
      !mega_sfa_dcp_tiling::IsValidTotalHeads(h_total) || pages <= 0 || blocks <= 0 ||
      blocks > INT32_MAX / t || bt.GetDim(0) != t ||
      !ShapeMatches(ctx->GetInputShape(static_cast<uint32_t>(Input::CONTEXT)),
                    {4}) ||
      !ShapeMatches(ctx->GetInputShape(static_cast<uint32_t>(Input::QL_NOPE)),
                    {t, h_local, mega_sfa_dcp_tiling::kDimNope}) ||
      !ShapeMatches(ctx->GetInputShape(static_cast<uint32_t>(Input::Q_PE)),
                    {t, h_local, mega_sfa_dcp_tiling::kDimRope}) ||
      !ShapeMatches(
          ctx->GetInputShape(static_cast<uint32_t>(Input::TOPK_INDICES)),
          {t, 1, mega_sfa_dcp_tiling::kTopK}) ||
      !ShapeMatches(ctx->GetInputShape(static_cast<uint32_t>(Input::KV)),
                    {pages, mega_sfa_dcp_tiling::kPageSize, 1,
                     mega_sfa_dcp_tiling::kDimNope}) ||
      !ShapeMatches(ctx->GetInputShape(static_cast<uint32_t>(Input::KEY_ROPE)),
                    {pages, mega_sfa_dcp_tiling::kPageSize, 1,
                     mega_sfa_dcp_tiling::kDimRope}) ||
      !ShapeMatches(
          ctx->GetInputShape(static_cast<uint32_t>(Input::ACTUAL_SEQ_Q)),
          {t}) ||
      !ShapeMatches(
          ctx->GetInputShape(static_cast<uint32_t>(Input::ACTUAL_SEQ_KV)),
          {t}) ||
      !ShapeMatches(ctx->GetOutputShape(0),
                    {t, h_local, mega_sfa_dcp_tiling::kDimNope})) {
    return ge::GRAPH_FAILED;
  }

  const uint32_t splits =
      (splits_in == 0)
          ? mega_sfa_dcp_tiling::ChooseDefaultSplits(static_cast<uint32_t>(dcp_size),
                                              static_cast<uint32_t>(t))
          : static_cast<uint32_t>(splits_in);
  if (!mega_sfa_dcp_tiling::IsValidSplits(splits)) {
    return ge::GRAPH_FAILED;
  }

  auto plat = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
  const uint32_t groups = plat.GetCoreNumAic();
  auto* d = ctx->GetTilingData<MegaSfaDcpTilingData>();
  auto* ws = ctx->GetWorkspaceSizes(1);
  if (!d || !ws || groups != mega_sfa_dcp_tiling::kMaxGroups ||
      plat.GetCoreNumAiv() != 2u * groups ||
      (splits > 1u && static_cast<uint32_t>(t) * splits > groups) ||
      ctx->SetScheduleMode(1U) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  *d = {static_cast<uint32_t>(t),
        static_cast<uint32_t>(blocks),
        static_cast<uint32_t>(dcp_size),
        static_cast<uint32_t>(*rank_ptr),
        static_cast<uint32_t>(h_local),
        splits,
        *scale_ptr,
        0u};

  ws[0] = plat.GetLibApiWorkSpaceSize() + mega_sfa_dcp_tiling::kTotalWorkspaceBytes;
  ctx->SetBlockDim(plat.CalcTschBlockDim(2u * groups, groups, 2u * groups));
  ctx->SetTilingKey(0);
  return ge::GRAPH_SUCCESS;
}

struct CompileInfo {};
ge::graphStatus ParseMegaSfaDcp(gert::TilingParseContext*) {
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(MegaSfaDcp)
    .Tiling(TilingMegaSfaDcp)
    .TilingParse<CompileInfo>(ParseMegaSfaDcp);

}  // namespace optiling
