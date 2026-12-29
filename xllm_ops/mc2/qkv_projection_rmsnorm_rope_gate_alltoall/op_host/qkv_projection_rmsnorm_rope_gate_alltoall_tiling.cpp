/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#include "qkv_projection_rmsnorm_rope_gate_alltoall_tiling.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "../../../qkv_projection_rmsnorm_rope_gate/op_host/qkv_projection_rmsnorm_rope_gate_contract.h"
#include "../op_kernel/qkv_projection_rmsnorm_rope_gate_stream.h"
#include "kernel_tiling/kernel_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace optiling {
namespace {
using namespace qkvrg;

// Attribute order of the prototype: group, world_size, k_shift, call_tag.
constexpr int32_t ATTR_GROUP_INDEX = 0;
constexpr int32_t ATTR_WORLD_SIZE_INDEX = 1;
constexpr int32_t ATTR_K_SHIFT_INDEX = 2;
constexpr int32_t ATTR_CALL_TAG_INDEX = 3;

// Fill the communication task description from the group (same as mc2/dispatch_ffn_combine).
bool SetCommTiling(const char* group,
                   bool isA5,
                   QkvProjectionRmsnormRopeGateAlltoallTilingData& data) {
  constexpr uint32_t kOpTypeAlltoAll = 8U;
  static_assert(sizeof(::Mc2InitTiling) == 64 && sizeof(::Mc2CcTiling) == 512);
  // GetTiling records the offset of cc relative to init. Match the two
  // consecutive fields in the serialized payload regardless of stack layout.
  struct CommTiling {
    ::Mc2InitTiling init;
    ::Mc2CcTiling cc;
  };
  static_assert(offsetof(CommTiling, cc) == sizeof(::Mc2InitTiling));
  CommTiling comm{};
  AscendC::Mc2CcTilingConfig config(
      group, kOpTypeAlltoAll, "AlltoAll=level0:fullmesh;level1:pairwise");
  // Ascend 950 requires the AIV engine for direct UB-memory window stores.
  constexpr uint8_t kAivEngine = 3;
  if (isA5 && config.SetCommEngine(kAivEngine) != 0) {
    return false;
  }
  if (config.GetTiling(comm.init) != 0 || config.GetTiling(comm.cc) != 0) {
    return false;
  }
  data.set_mc2InitTiling(reinterpret_cast<uint8_t*>(&comm.init));
  data.set_mc2CcTiling(reinterpret_cast<uint8_t*>(&comm.cc));
  return true;
}

// Row count of the post-all-to-all outputs, for one head count that may still be dynamic (-1).
int64_t RowsAfterAlltoAll(int64_t rows, int64_t worldSize)
{
    return rows < 0 ? rows : rows * worldSize;
}

int64_t HeadsPerRank(int64_t heads, int64_t worldSize)
{
    return heads < 0 ? heads : heads / worldSize;
}

bool SameShape(const gert::Shape& a, const gert::Shape& b)
{
    if (a.GetDimNum() != b.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < a.GetDimNum(); ++i) {
        if (a.GetDim(i) != b.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool CheckOutputShapes(const gert::TilingContext* context, int64_t rows, const HeadGeometry& heads,
                       int64_t worldSize)
{
    const int64_t totalRows = RowsAfterAlltoAll(rows, worldSize);
    const gert::Shape expected[4] = {
        gert::Shape{totalRows, HeadsPerRank(heads.qHeads, worldSize), kHeadDim},
        gert::Shape{totalRows, HeadsPerRank(heads.kvHeads, worldSize), kHeadDim},
        gert::Shape{totalRows, HeadsPerRank(heads.kvHeads, worldSize), kHeadDim},
        gert::Shape{1, rows, heads.qHeads},
    };
    for (int index = 0; index < 4; ++index) {
        const auto* shape = context->GetOutputShape(index);
        if (shape == nullptr || !SameShape(shape->GetStorageShape(), expected[index])) {
            return false;
        }
    }
    return true;
}

ge::graphStatus Tiling(gert::TilingContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    const auto* qGamma = context->GetInputShape(2);
    const auto* kGamma = context->GetInputShape(3);
    const auto* rope = context->GetInputShape(4);
    if (weight == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // The weight is row-major or fractal NZ (as the built-in matmul takes it). In both, its origin
    // shape is the logical [columns, hidden]: an NZ weight is handed over with that shape and its
    // padded storage shape [hidden / 16, ceil(columns / 16), 16, 16] on the side, as torch_npu
    // hands it to the built-in matmul. A caller that announces the storage shape alone is
    // understood as well, as long as the column count is a multiple of 16.
    const auto* weightDesc = context->GetInputDesc(1);
    const auto weightFormat = weightDesc == nullptr
                                  ? ge::FORMAT_RESERVED
                                  : static_cast<ge::Format>(ge::GetPrimaryFormat(weightDesc->GetStorageFormat()));
    gert::Shape weightShape = weight->GetOriginShape();
    if (weightFormat == ge::FORMAT_FRACTAL_NZ && weightShape.GetDimNum() == 4) {
        weightShape = gert::Shape{weightShape.GetDim(1) * 16, weightShape.GetDim(0) * 16};
    }
    HeadGeometry heads{};
    if (x == nullptr || qGamma == nullptr || kGamma == nullptr || rope == nullptr
        || (weightFormat != ge::FORMAT_ND && weightFormat != ge::FORMAT_FRACTAL_NZ)
        || !CheckShapes(x->GetStorageShape(), weightShape, qGamma->GetStorageShape(),
                        kGamma->GetStorageShape(), rope->GetStorageShape(), false, heads)) {
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    const auto* group = attrs == nullptr ? nullptr : attrs->GetAttrPointer<char>(ATTR_GROUP_INDEX);
    const auto* shift = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(ATTR_K_SHIFT_INDEX);
    const auto* world = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(ATTR_WORLD_SIZE_INDEX);
    const auto* callTag = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(ATTR_CALL_TAG_INDEX);
    const int64_t kShift = shift == nullptr ? 1 : *shift;
    if (group == nullptr || kShift < 0 || kShift > 2 || world == nullptr || callTag == nullptr
        || *callTag < 1 || *callTag > std::numeric_limits<int32_t>::max() || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // Same rank counts as AlltoallGateMatmul; both head counts must split evenly over the ranks,
    // and the query heads must form whole groups per kv head (the kernel routes the query heads
    // of one kv group together and divides by the group size).
    const int64_t worldSize = *world;
    if ((worldSize != 2 && worldSize != 4 && worldSize != 8 && worldSize != 16)
        || heads.qHeads % worldSize != 0 || heads.kvHeads % worldSize != 0
        || heads.kvHeads <= 0 || heads.qHeads % heads.kvHeads != 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rows = x->GetStorageShape().GetDim(1);
    if (rows > std::numeric_limits<int32_t>::max() / worldSize
        || !CheckOutputShapes(context, rows, heads, worldSize)) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const bool isA5 =
        platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950;
    // The A5 projection kernel reads row-major weights only.
    if (isA5 && weightFormat != ge::FORMAT_ND) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t blocks =
        isA5 ? std::min<uint32_t>(platform.GetCoreNumAic(), kMaxA5Blocks)
             : kBlocks;
    if (blocks == 0 || platform.GetCoreNumAic() < blocks ||
        platform.GetCoreNumAiv() < 2 * blocks) {
      return ge::GRAPH_FAILED;
    }

    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    QkvProjectionRmsnormRopeGateAlltoallTilingData data;
    if (!SetCommTiling(group, isA5, data)) {
      return ge::GRAPH_FAILED;
    }
    data.set_rows(static_cast<int32_t>(rows));
    const auto columns = static_cast<int32_t>(weightShape.GetDim(0));
    data.set_kShift(columns == kReferenceColumns ? static_cast<int32_t>(kShift) : 0);
    data.set_qHeads(heads.qHeads);
    data.set_kvHeads(heads.kvHeads);
    data.set_columns(columns);
    data.set_worldSize(static_cast<int32_t>(worldSize));
    data.set_call_tag(static_cast<int32_t>(*callTag));
    const char* debug = getenv("XLLM_QKV_A2A_DBG");
    data.set_dbgFlags(debug != nullptr ? atoi(debug) : 0);
    data.set_weightNz(weightFormat == ge::FORMAT_FRACTAL_NZ ? 1 : 0);
    if (data.GetDataSize() > raw->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    // The A3 stream writes two adjacent 128-column accumulators per slot.
    const uint64_t workspacePerBlock =
        isA5 ? WorkspacePerBlock(true) : 2ULL * kA3TileM * kStreamN * sizeof(uint16_t);
    workspace[0] = platform.GetLibApiWorkSpaceSize() + blocks * workspacePerBlock;
    context->SetBlockDim(blocks);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(QkvProjectionRmsnormRopeGateAlltoall).Tiling(Tiling);
}  // namespace optiling
