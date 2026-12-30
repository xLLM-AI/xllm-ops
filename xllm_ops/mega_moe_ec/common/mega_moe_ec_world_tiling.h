/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
// Validate the ACLNN descriptors before launching any collective.
#pragma once
#include "mega_moe_ec_world.h"
#include "mega_moe_ec_route_workspace.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <initializer_list>
namespace optiling::ec_world {
using namespace ::mega_moe_ec;
template <class Shape, class Desc>
inline bool Matches(const Shape* s,
                    const Desc* d,
                    ge::DataType type,
                    std::initializer_list<int64_t> dims) {
  if (!s || !d || d->GetDataType() != type ||
      d->GetStorageFormat() != ge::FORMAT_ND ||
      s->GetOriginShape() != s->GetStorageShape() ||
      s->GetStorageShape().GetDimNum() != dims.size())
    return false;
  size_t i = 0;
  for (int64_t v : dims)
    if (v <= 0 || s->GetStorageShape().GetDim(i++) != v) return false;
  return true;
}
inline int64_t Dim(gert::TilingContext* c, size_t i, size_t d) {
  const auto* s = c->GetInputShape(i);
  return s && s->GetStorageShape().GetDimNum() > d
             ? s->GetStorageShape().GetDim(d)
             : -1;
}
template <class Data>
ge::graphStatus Finish(gert::TilingContext* c,
                       Data& data,
                       uint64_t bytes,
                       uint64_t nz) {
  platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
  uint32_t cores = platform.GetCoreNumAic();
  auto* raw = c->GetRawTilingData();
  auto* ws = c->GetWorkspaceSizes(1);
  if (!cores || platform.GetCoreNumAiv() < cores * 2 || !raw ||
      !raw->GetData() || raw->GetCapacity() < data.GetDataSize() || !ws)
    return ge::GRAPH_FAILED;
  data.set_workers(cores * 2);
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  ws[0] = platform.GetLibApiWorkSpaceSize() + bytes;
  c->SetBlockDim(cores);
  c->SetTilingKey(nz);
  return c->SetScheduleMode(1);
}
}  // namespace optiling::ec_world
