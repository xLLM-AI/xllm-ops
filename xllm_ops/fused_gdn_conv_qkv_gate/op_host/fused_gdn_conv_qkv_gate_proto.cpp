/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "register/op_impl_registry.h"
#include "tiling_base/error_log.h"

namespace ops {

static ge::graphStatus InferShapeFusedGdnConvQkvGate(gert::InferShapeContext* context)
{
    const gert::Shape* qkvShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, qkvShape);
    const gert::Shape* aShape = context->GetInputShape(7);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);
    const gert::Shape* cacheShape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheShape);

    if (qkvShape->GetDimNum() != 2 || aShape->GetDimNum() != 2 || cacheShape->GetDimNum() != 3) {
        OP_LOGE(context, "FusedGdnConvQkvGate: invalid input ranks for infer shape");
        return ge::GRAPH_FAILED;
    }
    const int64_t numTokens = qkvShape->GetDim(0);
    const int64_t numValueHeads = aShape->GetDim(1);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* keyDimPtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* valueDimPtr = attrs->GetAttrPointer<int64_t>(1);
    if (keyDimPtr == nullptr || valueDimPtr == nullptr) {
        OP_LOGE(context, "FusedGdnConvQkvGate: missing key_dim/value_dim attr");
        return ge::GRAPH_FAILED;
    }
    const int64_t keyDim = *keyDimPtr;
    const int64_t valueDim = *valueDimPtr;
    if (keyDim <= 0 || valueDim <= 0 || numTokens < 0 || numValueHeads <= 0) {
        OP_LOGE(context, "FusedGdnConvQkvGate: invalid key/value dim or token/head count");
        return ge::GRAPH_FAILED;
    }
    if (qkvShape->GetDim(1) != 2 * keyDim + valueDim) {
        OP_LOGE(context, "FusedGdnConvQkvGate: conv_dim must be 2 * key_dim + value_dim");
        return ge::GRAPH_FAILED;
    }

    gert::Shape* qShape = context->GetOutputShape(0);
    gert::Shape* kShape = context->GetOutputShape(1);
    gert::Shape* vShape = context->GetOutputShape(2);
    gert::Shape* gShape = context->GetOutputShape(3);
    gert::Shape* betaShape = context->GetOutputShape(4);
    gert::Shape* cacheOutShape = context->GetOutputShape(5);
    if (qShape == nullptr || kShape == nullptr || vShape == nullptr || gShape == nullptr ||
        betaShape == nullptr || cacheOutShape == nullptr) {
        OP_LOGE(context, "FusedGdnConvQkvGate: output shape pointer is null");
        return ge::GRAPH_FAILED;
    }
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
    gShape->SetDim(1, numValueHeads);
    betaShape->SetDimNum(2);
    betaShape->SetDim(0, numTokens);
    betaShape->SetDim(1, numValueHeads);
    *cacheOutShape = *cacheShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedGdnConvQkvGate).InferShape(InferShapeFusedGdnConvQkvGate);

} // namespace ops
