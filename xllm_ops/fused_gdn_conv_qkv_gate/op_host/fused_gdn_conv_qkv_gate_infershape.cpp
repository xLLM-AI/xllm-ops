/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#include "register/op_def_registry.h"

namespace ops {

namespace {
constexpr int64_t kMaxGateChunkElems = 1024;
}  // namespace

static ge::graphStatus InferShapeFusedGdnConvQkvGate(
    gert::InferShapeContext* context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const gert::Shape* qkvS = context->GetInputShape(0);
  const gert::Shape* wS = context->GetInputShape(1);
  const gert::Shape* cacheS = context->GetInputShape(2);
  const gert::Shape* cuS = context->GetInputShape(3);
  const gert::Shape* readS = context->GetInputShape(4);
  const gert::Shape* writeS = context->GetInputShape(5);
  const gert::Shape* initS = context->GetInputShape(6);
  const gert::Shape* aS = context->GetInputShape(7);
  const gert::Shape* bS = context->GetInputShape(8);
  const gert::Shape* aLogS = context->GetInputShape(9);
  const gert::Shape* dtBiasS = context->GetInputShape(10);
  if (qkvS == nullptr || wS == nullptr || cacheS == nullptr || cuS == nullptr ||
      readS == nullptr || writeS == nullptr || initS == nullptr ||
      aS == nullptr || bS == nullptr || aLogS == nullptr ||
      dtBiasS == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (qkvS->GetDimNum() != 2 || wS->GetDimNum() != 2 ||
      cacheS->GetDimNum() != 3 || cuS->GetDimNum() != 1 ||
      readS->GetDimNum() != 1 || writeS->GetDimNum() != 1 ||
      initS->GetDimNum() != 1 || aS->GetDimNum() != 2 ||
      bS->GetDimNum() != 2 || aLogS->GetDimNum() != 1 ||
      dtBiasS->GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }
  const gert::RuntimeAttrs* attrs = context->GetAttrs();
  if (attrs == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const int64_t* keyDimP = attrs->GetAttrPointer<int64_t>(0);
  const int64_t* valDimP = attrs->GetAttrPointer<int64_t>(1);
  if (keyDimP == nullptr || valDimP == nullptr || *keyDimP <= 0 ||
      *valDimP <= 0) {
    return ge::GRAPH_FAILED;
  }
  int64_t cacheColOffset = 0;
  if (const int64_t* p = attrs->GetAttrPointer<int64_t>(3); p != nullptr) {
    cacheColOffset = *p;
  }

  const int64_t T = qkvS->GetDim(0);
  const int64_t D = qkvS->GetDim(1);
  const int64_t K = wS->GetDim(0);
  const int64_t numCacheSlots = cacheS->GetDim(0);
  const int64_t cacheHist = cacheS->GetDim(1);
  const int64_t cacheStride = cacheS->GetDim(2);
  const int64_t numSeqs = cuS->GetDim(0) - 1;
  const int64_t Hv = aS->GetDim(1);

  const bool badCacheHist =
      (T > 0 || numSeqs > 0) ? (cacheHist < K - 1) : (cacheHist < 0);
  if (T < 0 || numSeqs < 0 || numCacheSlots < 0 ||
      2 * (*keyDimP) + (*valDimP) != D || wS->GetDim(1) != D ||
      cacheColOffset < 0 || cacheColOffset + D > cacheStride || K <= 0 ||
      K > 8 || badCacheHist || readS->GetDim(0) != numSeqs ||
      writeS->GetDim(0) != numSeqs || initS->GetDim(0) != numSeqs ||
      aS->GetDim(0) != T || bS->GetDim(0) != T || bS->GetDim(1) != Hv ||
      aLogS->GetDim(0) != Hv || dtBiasS->GetDim(0) != Hv || Hv < 0 ||
      Hv > kMaxGateChunkElems) {
    return ge::GRAPH_FAILED;
  }

  for (int i = 0; i < 6; ++i) {
    if (context->GetOutputShape(i) == nullptr) {
      return ge::GRAPH_FAILED;
    }
  }
  auto set2D = [](gert::Shape* s, int64_t d0, int64_t d1) {
    s->SetDimNum(2);
    s->SetDim(0, d0);
    s->SetDim(1, d1);
  };
  set2D(context->GetOutputShape(0), T, *keyDimP);
  set2D(context->GetOutputShape(1), T, *keyDimP);
  set2D(context->GetOutputShape(2), T, *valDimP);
  set2D(context->GetOutputShape(3), T, Hv);
  set2D(context->GetOutputShape(4), T, Hv);
  *context->GetOutputShape(5) = *cacheS;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFusedGdnConvQkvGate(
    gert::InferDataTypeContext* context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const ge::DataType dt = context->GetInputDataType(0);
  if (dt != ge::DT_FLOAT16 && dt != ge::DT_BF16 && dt != ge::DT_FLOAT) {
    return ge::GRAPH_FAILED;
  }
  if (context->GetInputDataType(1) != dt ||
      context->GetInputDataType(2) != dt ||
      context->GetInputDataType(3) != ge::DT_INT32 ||
      context->GetInputDataType(4) != ge::DT_INT32 ||
      context->GetInputDataType(5) != ge::DT_INT32 ||
      context->GetInputDataType(6) != ge::DT_BOOL ||
      context->GetInputDataType(7) != dt ||
      context->GetInputDataType(8) != dt ||
      context->GetInputDataType(9) != ge::DT_FLOAT ||
      context->GetInputDataType(10) != ge::DT_FLOAT) {
    return ge::GRAPH_FAILED;
  }
  for (int i = 0; i < 6; ++i) {
    context->SetOutputDataType(i, dt);
  }
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedGdnConvQkvGate)
    .InferShape(InferShapeFusedGdnConvQkvGate)
    .InferDataType(InferDataTypeFusedGdnConvQkvGate);

}  // namespace ops
