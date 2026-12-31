// Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstring>
#ifdef XLLM_GATE_NORM_MIXED_SOC
#include "group_size.h"
#endif
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "../../op_kernel/arch35/alltoall_gate_matmul_rmsnorm_gate_add_tiling_data.h"
#include "../../op_kernel/arch35/alltoall_gate_matmul_rmsnorm_gate_add_tiling_key.h"

namespace XLLM {
namespace {
using Data = AlltoallGateMatmulRmsnormGateAddTilingDataA5;

bool CheckInputs(gert::TilingContext* ctx, Data& data, bool transpose) {
  const auto* attrs = ctx->GetAttrs();
  const auto* world = attrs->GetAttrPointer<int64_t>(1);
  int64_t ranks = world ? *world : 0;
#ifdef XLLM_GATE_NORM_MIXED_SOC
  // The shared ACLNN entry delegates world size resolution to tiling.
  if (ranks == -1) {
    uint32_t size = 0;
    if (!GroupSize(attrs->GetAttrPointer<char>(0), size)) {
      return false;
    }
    ranks = size;
  }
#endif
  const auto* heads = attrs->GetAttrPointer<int64_t>(14);
  const auto* dim = attrs->GetAttrPointer<int64_t>(15);
  const auto* eps = attrs->GetAttrPointer<float>(16);
  const auto* x = ctx->GetInputShape(0);
  const auto* w = ctx->GetInputShape(1);
  const auto* table = ctx->GetInputShape(11);
  if (ranks < 2 || ranks > UINT32_MAX || !heads || *heads <= 0 ||
      !dim || *dim != kHead || !eps || !std::isfinite(*eps) || *eps < 0 ||
      !x || !w || !table || x->GetStorageShape().GetDimNum() != 2 ||
      w->GetStorageShape().GetDimNum() != 2 ||
      table->GetStorageShape().GetDimNum() != 2) {
    return false;
  }
  const int64_t m = x->GetStorageShape().GetDim(0);
  const int64_t shard = x->GetStorageShape().GetDim(1);
  const int64_t n = w->GetStorageShape().GetDim(transpose ? 0 : 1);
  const int64_t s = table->GetStorageShape().GetDim(0);
  if (m <= 0 || m % ranks || m / ranks > UINT32_MAX ||
      shard <= 0 || shard > UINT32_MAX / ranks ||
      shard % kHead || shard / kHead != *heads ||
      n <= 0 || n > 8192 || n % 64 || s <= 0 || s > UINT32_MAX) {
    return false;
  }
  const int64_t rows = m / ranks;
  const int64_t k = shard * ranks;
  auto check = [ctx](size_t i, int64_t a, int64_t b,
                     ge::DataType type = ge::DT_BF16) {
    const auto* desc = ctx->GetOptionalInputDesc(i);
    const auto* shape = ctx->GetOptionalInputShape(i);
    if (!shape || !desc || desc->GetDataType() != type) {
      return false;
    }
    const auto& dims = shape->GetStorageShape();
    return dims.GetDimNum() == (b ? 2U : 1U) && dims.GetDim(0) == a &&
           (!b || dims.GetDim(1) == b);
  };
  for (auto i : {0, 2, 3}) {
    const auto* out = ctx->GetOutputShape(i);
    const auto* desc = ctx->GetOutputDesc(i);
    if (!out || !desc || desc->GetDataType() != ge::DT_BF16 ||
        out->GetStorageShape().GetDimNum() != 2 ||
        out->GetStorageShape().GetDim(0) != rows ||
        out->GetStorageShape().GetDim(1) != n) {
      return false;
    }
  }
  data.rows = rows;
  data.ranks = ranks;
  data.shard = shard;
  data.width = n;
  data.tableRows = s;
  data.epsilon = *eps;
  return check(0, m, shard) && check(1, transpose ? n : k, transpose ? k : n) &&
         check(8, rows, k / kHead) && check(9, rows, n) && check(10, n, 0) &&
         check(11, s, n) && check(12, n, 0) && check(13, s, n) &&
         check(14, s, n) && check(15, rows, 0, ge::DT_INT64);
}

void SplitRows(Data& data) {
  const uint64_t rows = data.rows;
  constexpr uint32_t minEdge = 512;
  if (data.ranks == 8 && data.shard == kShard && data.width == kWidth &&
      rows >= kPackedRows + 2 * minEdge && rows % 2 == 0 &&
      rows <= (kMaxTasks - 1) * kPackedRows) {
    const auto body = (rows - 2 * minEdge) / kPackedRows;
    data.tasks = body + 2;
    data.bodyRows = kPackedRows;
    data.edgeRows = (rows - body * kPackedRows) / 2;
  } else {
    data.bodyRows = std::max<uint64_t>(kPackedRows, (rows + kMaxTasks - 1) / kMaxTasks);
    data.tasks = (rows + data.bodyRows - 1) / data.bodyRows;
    data.edgeRows = 0;
  }
}
}  // namespace

ge::graphStatus GateNormTiling(gert::TilingContext* ctx) {
  const auto* attrs = ctx->GetAttrs();
  auto* raw = ctx->GetRawTilingData();
  auto* workspace = ctx->GetWorkspaceSizes(1);
  if (!attrs || attrs->GetAttrNum() < 17 || !raw || !workspace ||
      raw->GetCapacity() < sizeof(Data) || !ctx->GetPlatformInfo()) {
    return ge::GRAPH_FAILED;
  }
  const auto* group = attrs->GetAttrPointer<char>(0);
  const auto* mode = attrs->GetAttrPointer<char>(12);
  const auto* trans = attrs->GetAttrPointer<bool>(10);
  auto* data = ctx->GetTilingData<Data>();
  if (!group || !*group || !mode || !trans || !data ||
      !CheckInputs(ctx, *data, *trans)) {
    return ge::GRAPH_FAILED;
  }
  SplitRows(*data);
  const bool ccu = std::strcmp(mode, "ccu") == 0;
  constexpr uint32_t allToAll = 10;
  constexpr uint8_t ccuSched = 6, aiCpuTs = 2;
  constexpr uint32_t bf16 = 11;
  AscendC::Mc2CcTilingConfig config(group, allToAll,
                                   "AlltoAll=level0:fullmesh;level1:pairwise");
  if ((!ccu && std::strcmp(mode, "ai_cpu") != 0) ||
      config.SetCommEngine(ccu ? ccuSched : aiCpuTs) != 0 ||
      config.SetReduceType(0, bf16, bf16) != 0 ||
      config.GetTiling(data->init) != 0 || config.GetTiling(data->comm) != 0) {
    return ge::GRAPH_FAILED;
  }
  platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
  const uint64_t reserve = platform.GetLibApiWorkSpaceSize();
  const uint64_t k = static_cast<uint64_t>(data->shard) * data->ranks;
  if (data->rows > (UINT64_MAX - reserve) / (4 * k) ||
      platform.GetCoreNumAic() == 0) {
    return ge::GRAPH_FAILED;
  }
  data->commBytes = 2 * k * data->rows;
  workspace[0] = reserve + 2 * data->commBytes;
  ctx->SetBlockDim(platform.GetCoreNumAic());
  ctx->SetTilingKey(GET_TPL_TILING_KEY(*trans, ccu));
  raw->SetDataSize(sizeof(Data));
  return ge::GRAPH_SUCCESS;
}

#ifndef XLLM_GATE_NORM_MIXED_SOC
struct GateNormCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) {
  return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(AlltoallGateMatmulRmsnormGateAdd)
    .Tiling(GateNormTiling)
    .TilingParse<GateNormCompileInfo>(Parse);
#endif
}  // namespace XLLM
