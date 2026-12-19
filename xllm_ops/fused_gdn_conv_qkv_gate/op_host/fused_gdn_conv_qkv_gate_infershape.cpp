#include "register/op_impl_registry.h"
#include "tiling_base/error_log.h"

namespace ops {

static ge::graphStatus InferShapeFusedGdnConvQkvGate(gert::InferShapeContext* context)
{
    const gert::Shape* qkvShape = context->GetInputShape(0);
    const gert::Shape* cacheShape = context->GetInputShape(2);
    const gert::Shape* aShape = context->GetInputShape(7);
    if (qkvShape == nullptr || cacheShape == nullptr || aShape == nullptr) {
        OP_LOGE(context, "FusedGdnConvQkvGate: qkv/conv_cache/a shape is null");
        return ge::GRAPH_FAILED;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE(context, "FusedGdnConvQkvGate: attrs is null");
        return ge::GRAPH_FAILED;
    }
    const int64_t* keyDim = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* valueDim = attrs->GetAttrPointer<int64_t>(1);
    if (keyDim == nullptr || valueDim == nullptr || *keyDim <= 0 || *valueDim <= 0) {
        OP_LOGE(context, "FusedGdnConvQkvGate: key_dim/value_dim invalid");
        return ge::GRAPH_FAILED;
    }

    const int64_t numTokens = qkvShape->GetDim(0);
    const int64_t convDim = qkvShape->GetDim(1);
    if (convDim > 0 && (2 * (*keyDim) + (*valueDim) != convDim)) {
        OP_LOGE(context, "FusedGdnConvQkvGate: 2*key_dim+value_dim != conv_dim");
        return ge::GRAPH_FAILED;
    }
    const int64_t numValueHeads = aShape->GetDim(1);

    gert::Shape* qOutShape = context->GetOutputShape(0);
    gert::Shape* kOutShape = context->GetOutputShape(1);
    gert::Shape* vOutShape = context->GetOutputShape(2);
    gert::Shape* gOutShape = context->GetOutputShape(3);
    gert::Shape* betaOutShape = context->GetOutputShape(4);
    gert::Shape* cacheOutShape = context->GetOutputShape(5);
    if (qOutShape == nullptr || kOutShape == nullptr || vOutShape == nullptr || gOutShape == nullptr ||
        betaOutShape == nullptr || cacheOutShape == nullptr) {
        OP_LOGE(context, "FusedGdnConvQkvGate: output shape is null");
        return ge::GRAPH_FAILED;
    }

    qOutShape->SetDimNum(2);
    qOutShape->SetDim(0, numTokens);
    qOutShape->SetDim(1, *keyDim);
    kOutShape->SetDimNum(2);
    kOutShape->SetDim(0, numTokens);
    kOutShape->SetDim(1, *keyDim);
    vOutShape->SetDimNum(2);
    vOutShape->SetDim(0, numTokens);
    vOutShape->SetDim(1, *valueDim);
    gOutShape->SetDimNum(2);
    gOutShape->SetDim(0, numTokens);
    gOutShape->SetDim(1, numValueHeads);
    betaOutShape->SetDimNum(2);
    betaOutShape->SetDim(0, numTokens);
    betaOutShape->SetDim(1, numValueHeads);
    *cacheOutShape = *cacheShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedGdnConvQkvGate).InferShape(InferShapeFusedGdnConvQkvGate);

} // namespace ops
