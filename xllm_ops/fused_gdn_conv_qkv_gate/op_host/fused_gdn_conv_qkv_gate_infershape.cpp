#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeFusedGdnConvQkvGate(gert::InferShapeContext* context)
{
    const gert::Shape* qkvShape = context->GetInputShape(0);
    const gert::Shape* cacheShape = context->GetInputShape(2);
    const gert::Shape* aShape = context->GetInputShape(7);
    OP_CHECK_NULL_WITH_CONTEXT(context, qkvShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* keyDimPtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* valueDimPtr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, keyDimPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueDimPtr);
    const int64_t keyDim = *keyDimPtr;
    const int64_t valueDim = *valueDimPtr;

    gert::Shape* qShape = context->GetOutputShape(0);
    gert::Shape* kShape = context->GetOutputShape(1);
    gert::Shape* vShape = context->GetOutputShape(2);
    gert::Shape* gShape = context->GetOutputShape(3);
    gert::Shape* betaShape = context->GetOutputShape(4);
    gert::Shape* cacheOutShape = context->GetOutputShape(5);
    OP_CHECK_NULL_WITH_CONTEXT(context, qShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, kShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, vShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, betaShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheOutShape);

    const int64_t numTokens = qkvShape->GetDim(0);
    const int64_t numHeads = aShape->GetDim(1);

    qShape->SetDimNum(2);
    qShape->SetDim(0, numTokens);
    qShape->SetDim(1, keyDim);
    kShape->SetDimNum(2);
    kShape->SetDim(0, numTokens);
    kShape->SetDim(1, keyDim);
    vShape->SetDimNum(2);
    vShape->SetDim(0, numTokens);
    vShape->SetDim(1, valueDim);
    gShape->SetDimNum(2);
    gShape->SetDim(0, numTokens);
    gShape->SetDim(1, numHeads);
    betaShape->SetDimNum(2);
    betaShape->SetDim(0, numTokens);
    betaShape->SetDim(1, numHeads);
    *cacheOutShape = *cacheShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFusedGdnConvQkvGate(gert::InferDataTypeContext* context)
{
    const ge::DataType xType = context->GetInputDataType(0);
    for (int32_t i = 0; i < 6; ++i) {
        context->SetOutputDataType(i, xType);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedGdnConvQkvGate)
    .InferShape(InferShapeFusedGdnConvQkvGate)
    .InferDataType(InferDataTypeFusedGdnConvQkvGate);

}  // namespace ops
