/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file alltoall_gate_matmul_rmsnorm_gate_add_tiling.cpp
 * \brief
 */
#include "alltoall_gate_matmul_rmsnorm_gate_add_tiling.h"

#include <string>
#include <vector>

#include "common/utils/op_mc2.h"
#include "hccl/hccl_types.h"
#include "mc2_log.h"
#include "op_host/op_tiling/mc2_tiling_utils.h"
#include "platform/platform_infos_def.h"

using namespace Mc2Log;
using namespace AscendC;
using namespace Mc2Tiling;

namespace MC2Tiling {

/**
 * @brief AlltoallGateMatmulRmsnormGateAdd（非量化）的准入条件，当前仅实现非量化，所以直接return true
 * 后续支持更多量化再进行修改
 *
 * @return true
 */
bool AlltoallGateMatmulRmsnormGateAddTilingA3::IsCapable()
{
    fe::PlatFormInfos* platformInfoPtr = context_->GetPlatformInfo();
    OP_TILING_CHECK(platformInfoPtr == nullptr, OP_LOGE(opName_, "fail to get platform info"), return false);
    fe::PlatFormInfos& platformInfo = *platformInfoPtr;
    (void)platformInfo.GetPlatformResWithLock("version", "Short_SoC_version", socVersionStr_);
    OP_LOGD(opName_, "Current SocVersion_2201 is : %s", socVersionStr_.c_str());
    if (socVersionStr_ == "Ascend910_93") {
        OP_LOGI(opName_, "Start with A3 FpMatmulAllToAll tiling.");
        return true;
    }
    OP_LOGI(opName_, "Skip FpMatmulAllToAll tiling when it is not NON_QUANT or the SocVersion_2201 is unsupported.");
    return false;
}

/**
 * @brief 校验输入Dtype信息是否合规
 *
 * @param context 框架根据input，output，attrs等信息生成tiling需要的context
 * @param opName  算子名称
 * @return ge::graphStatus
 */
ge::graphStatus AlltoallGateMatmulRmsnormGateAddTilingA3::CheckA3NonQuantTensorDataType(const gert::TilingContext* context,
                                                                            const char* opName)
{
    // 获取并校验输入张量描述符
    auto x1TensorDesc = context->GetInputDesc(INPUT_X1_INDEX);
    OP_TILING_CHECK((x1TensorDesc == nullptr), OP_LOGE_WITH_INVALID_INPUT(opName, "x1"), return ge::GRAPH_FAILED);
    auto x2TensorDesc = context->GetInputDesc(INPUT_X2_INDEX);
    OP_TILING_CHECK((x2TensorDesc == nullptr), OP_LOGE_WITH_INVALID_INPUT(opName, "x2"), return ge::GRAPH_FAILED);
    // 获取数据类型并校验一致性与范围
    ge::DataType x1Dtype = x1TensorDesc->GetDataType();
    ge::DataType x2Dtype = x2TensorDesc->GetDataType();
    OP_TILING_CHECK(
        (x1Dtype != x2Dtype),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            opName, "x1 and x2", (Ops::Base::ToString(x1Dtype) + " and " + Ops::Base::ToString(x2Dtype)).c_str(),
            "The dtypes of x1 and x2 must be the same"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        !mc2tiling::IsContains(NON_QUANT_X_DTYPE_LIST, x1Dtype),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, "x1 and x2", Ops::Base::ToString(x1Dtype).c_str(),
                                              "The dtype of x1 and x2 must be float16 or bf16 in non-quant range"),
        return ge::GRAPH_FAILED);

    // 校验 bias 数据类型（如果存在）
    auto biasTensorDesc = context->GetOptionalInputDesc(INPUT_BIAS_INDEX);
    if (mc2tiling::CheckNonQuantBiasDataType(biasTensorDesc, x1Dtype, opName) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // 校验 scale 张量为空（非量化场景）
    auto x1ScaleTensorDesc = context->GetOptionalInputDesc(INPUT_X1_SCALE_INDEX);
    auto x2ScaleTensorDesc = context->GetOptionalInputDesc(INPUT_X2_SCALE_INDEX);
    OP_TILING_CHECK(
        (x1ScaleTensorDesc != nullptr || x2ScaleTensorDesc != nullptr),
        OP_LOGE_FOR_INVALID_VALUE(opName, "x1Scale and x2Scale", "non-null", "should be null in non-quant mode"),
        return ge::GRAPH_FAILED);

    // 校验输出张量数据类型
    auto yDesc = context->GetOutputDesc(OUTPUT_Y_INDEX);
    OP_TILING_CHECK((yDesc == nullptr), OP_LOGE_WITH_INVALID_INPUT(opName, "y"), return ge::GRAPH_FAILED);
    ge::DataType yDtype = yDesc->GetDataType();
    OP_TILING_CHECK((yDtype != x1Dtype),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, "y", Ops::Base::ToString(yDtype).c_str(),
                                                          "The dtype of y must be same as input x"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 校验输入信息是否合规:attr,Dtype,shape等，使用通用校验util中的check方法
 *
 * @return ge::graphStatus
 */
ge::graphStatus AlltoallGateMatmulRmsnormGateAddTilingA3::CheckOpInputInfo()
{
    OP_TILING_CHECK(
        MatmulAlltoAllTilingUtil::CheckAttrsInfo(context_, opName_, ALLTOALL_MATMUL_INDEX_SCHEMA) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(opName_, "Tiling check Attrs failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(MatmulAlltoAllTilingUtil::CheckTensorFormat(context_, opName_) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(opName_, "Tiling check format failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckA3NonQuantTensorDataType(context_, opName_) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(opName_, "Tiling check Dtype failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        MatmulAlltoAllTilingUtil::CheckShapeInfo(context_, opName_, ALLTOALL_MATMUL_INDEX_SCHEMA) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(opName_, "Tiling check shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckMatrixMulShapes(context_, opName_) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(opName_, "Tiling check shape input and output shape failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckAlltoAllOut(context_, opName_) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(opName_, "Tiling check allToAllOut failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 根据输入设置tiling参数
 *
 * @return ge::graphStatus
 */
ge::graphStatus AlltoallGateMatmulRmsnormGateAddTilingA3::InitTilingContextParameters()
{
    MC2_CHECK_LOG_RET(
        opName_, MatmulAlltoAllTilingUtil::SetAttrsInfo(context_, opName_, contextInfo_, ALLTOALL_MATMUL_INDEX_SCHEMA));
    MC2_CHECK_LOG_RET(opName_, MatmulAlltoAllTilingUtil::SetDataTypeInfo(context_, opName_, contextInfo_));
    MC2_CHECK_LOG_RET(opName_, SetAlltoallGateMatmulRmsnormGateAddShapeInfo(context_, contextInfo_));
    // xllm-ops 扩展：gate 的形状校验依赖 rankDim / x1 的 M、K，必须在 SetAttrsInfo 与 shape 信息就绪之后
    MC2_CHECK_LOG_RET(opName_, CheckGateInfo());
    MC2_CHECK_LOG_RET(opName_, CheckNormInputs());
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief xllm-ops 扩展（gate 功能）：校验可选输入 gate 与属性 heads_per_rank / head_dim。
 *
 * gate 语义：y = (alltoall(x1) 转置后逐列乘 gate) @ x2 [+ bias]，gate 形状 [ceil(M / rankDim), rankDim * heads_per_rank]，
 * 每个系数沿 head_dim 重复（repeat_interleave），即转置输出的第 (t, r * heads_per_rank * head_dim + h * head_dim + d)
 * 个元素乘以 gate[t][r * heads_per_rank + h]。
 *
 * 内核在转置阶段的 UB 内完成乘法，对切分有如下要求（见 mc2_vec_transpose_gate.h）：
 *   - head_dim 是 8 的倍数（fp32 一个 32B block 的元素数）；
 *   - head_dim 整除 256（转置阶段列向块宽），保证每个列块内的列与 head 对齐；
 *   - 256 / head_dim <= 8，即 head_dim >= 32（一批 8 个系数经 Brcb 展开）。
 * 不满足时直接报错，而不是静默忽略 gate。
 */
ge::graphStatus AlltoallGateMatmulRmsnormGateAddTilingA3::CheckGateInfo()
{
    hasGate_ = false;
    const gert::RuntimeAttrs* attrs = context_->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE(opName_, "Failed to get attrs."), return ge::GRAPH_FAILED);

    // 属性数量不足（例如旧调用方只传了 14 个属性）时视为未使用 gate
    if (attrs->GetAttrNum() <= ALLTOALLMATMUL_ATTR_HEAD_DIM_INDEX) {
        return ge::GRAPH_SUCCESS;
    }
    const int64_t* headsPerRankPtr = attrs->GetAttrPointer<int64_t>(ALLTOALLMATMUL_ATTR_HEADS_PER_RANK_INDEX);
    const int64_t* headDimPtr = attrs->GetAttrPointer<int64_t>(ALLTOALLMATMUL_ATTR_HEAD_DIM_INDEX);
    OP_TILING_CHECK(headsPerRankPtr == nullptr || headDimPtr == nullptr,
                    OP_LOGE(opName_, "Failed to get attrs heads_per_rank / head_dim."), return ge::GRAPH_FAILED);
    const int64_t headsPerRank = *headsPerRankPtr;
    const int64_t headDim = *headDimPtr;

    auto gateDesc = context_->GetOptionalInputDesc(INPUT_GATE_INDEX);
    const bool gatePresent = (gateDesc != nullptr);
    OP_TILING_CHECK(!gatePresent, OP_LOGE_WITH_INVALID_INPUT(opName_, "gate"),
                    return ge::GRAPH_FAILED); // 本算子的 gate 是必选输入
    hasGate_ = true;

    OP_TILING_CHECK(headsPerRank <= 0 || headDim <= 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "heads_per_rank / head_dim",
                                                          (std::to_string(headsPerRank) + " / " +
                                                           std::to_string(headDim)).c_str(),
                                                          "should both be positive when gate is provided"),
                    return ge::GRAPH_FAILED);

    // x1 为 [M, K]，K = heads_per_rank * head_dim
    const uint64_t rankK = contextInfo_.args_.orgKValue;
    OP_TILING_CHECK(static_cast<uint64_t>(headsPerRank) * static_cast<uint64_t>(headDim) != rankK,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        opName_, "heads_per_rank * head_dim", std::to_string(headsPerRank * headDim).c_str(),
                        (std::string("should equal to x1's second dim K = ") + std::to_string(rankK)).c_str()),
                    return ge::GRAPH_FAILED);

    // 内核切分约束
    constexpr int64_t transInnerSplit = 256; // MC2VecTranspose::MAIN_INNER_AXIS_SPLIT_SIZE
    constexpr int64_t fp32PerBlock = 8;      // 32B / sizeof(float)
    OP_TILING_CHECK(headDim % fp32PerBlock != 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "head_dim", std::to_string(headDim).c_str(),
                                                          "should be a multiple of 8"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(transInnerSplit % headDim != 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "head_dim", std::to_string(headDim).c_str(),
                                                          "should divide 256"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(transInnerSplit / headDim > fp32PerBlock,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "head_dim", std::to_string(headDim).c_str(),
                                                          "should be no less than 32"),
                    return ge::GRAPH_FAILED);

    // dtype 与维度
    auto x1Desc = context_->GetInputDesc(INPUT_X1_INDEX);
    OP_TILING_CHECK(x1Desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, "x1"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(gateDesc->GetDataType() != x1Desc->GetDataType(),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, "gate", Ops::Base::ToString(gateDesc->GetDataType()).c_str(),
                                                          "The dtype of gate must be same as x1"),
                    return ge::GRAPH_FAILED);
    const gert::StorageShape* gateShapePtr = context_->GetOptionalInputShape(INPUT_GATE_INDEX);
    OP_TILING_CHECK(gateShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, "gate shape"), return ge::GRAPH_FAILED);
    const gert::Shape gateShape = gateShapePtr->GetStorageShape();
    const size_t gateDimNum = gateShape.GetDimNum();
    OP_TILING_CHECK(gateDimNum != 2,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, "gate", std::to_string(gateDimNum).c_str(),
                                                          "The dim num of gate must be 2"),
                    return ge::GRAPH_FAILED);

    const uint32_t rankDim = contextInfo_.args_.rankDim;
    const int64_t expectedCols = static_cast<int64_t>(rankDim) * headsPerRank;
    OP_TILING_CHECK(gateShape.GetDim(1) != expectedCols,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, "gate", std::to_string(gateShape.GetDim(1)).c_str(),
                                                          (std::string("should be rankDim * heads_per_rank = ") +
                                                           std::to_string(expectedCols)).c_str()),
                    return ge::GRAPH_FAILED);
    // 动态 shape（x1 的 M 未知，gate 行数为 -1）时不校验行数
    if (gateShape.GetDim(0) == -1) {
        return ge::GRAPH_SUCCESS;
    }
    const uint64_t rankM = contextInfo_.args_.orgMValue;
    const int64_t expectedRows = static_cast<int64_t>((rankM + rankDim - 1) / rankDim);
    OP_TILING_CHECK(gateShape.GetDim(0) != expectedRows,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, "gate", std::to_string(gateShape.GetDim(0)).c_str(),
                                                          (std::string("should be ceil(x1's M / rankDim) = ") +
                                                           std::to_string(expectedRows)).c_str()),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief xllm-ops 扩展：校验归一化收尾用到的输入、输出与 epsilon。
 *
 * rows = ceil(x1 的 M / rankDim)，N = x2 的 N：
 *   residual、h、ffn_in 为 [rows, N]；norm_weight、next_weight 为 [N]；
 *   gate_table、scale、shift 为 [S, N]（S 相同且大于 0）；ids 为 [rows]，int64。
 * 数据类型与 x1 相同。N 不超过 8192 且是 64 的倍数（见 mc2_rmsnorm_gate_add_epilogue.h）。
 * 动态 shape（维为 -1）时跳过该项的数值比较。
 *
 * @return ge::graphStatus
 */
ge::graphStatus AlltoallGateMatmulRmsnormGateAddTilingA3::CheckNormInputs()
{
    const uint64_t rankM = contextInfo_.args_.orgMValue;
    const uint64_t rankDim = contextInfo_.args_.rankDim;
    const int64_t nValue = static_cast<int64_t>(contextInfo_.args_.nValue);
    const int64_t rows = static_cast<int64_t>((rankM + rankDim - 1) / rankDim);
    const int64_t dynamic = -1;
    OP_TILING_CHECK(nValue > static_cast<int64_t>(NORM_EPILOGUE_MAX_N) ||
                        nValue % static_cast<int64_t>(NORM_EPILOGUE_N_ALIGN) != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, "x2",
                                                          std::to_string(nValue).c_str(),
                                                          "N must be at most 8192 and a multiple of 64"),
                    return ge::GRAPH_FAILED);

    auto x1Desc = context_->GetInputDesc(INPUT_X1_INDEX);
    OP_TILING_CHECK(x1Desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, "x1"), return ge::GRAPH_FAILED);
    const ge::DataType x1Dtype = x1Desc->GetDataType();
    auto yDesc = context_->GetOutputDesc(OUTPUT_Y_INDEX);
    OP_TILING_CHECK(yDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, "y"), return ge::GRAPH_FAILED);
    const ge::DataType yDtype = yDesc->GetDataType();

    // 与 y 同形状的张量：residual（输入）、h 与 ffn_in（输出）
    struct RowTensor {
        size_t index;
        const char* name;
        bool isInput;
    };
    const RowTensor rowTensors[] = {{INPUT_RESIDUAL_INDEX, "residual", true}, {OUTPUT_H_INDEX, "h", false},
                                    {OUTPUT_FFN_IN_INDEX, "ffn_in", false}};
    for (const auto& item : rowTensors) {
        const char* name = item.name;
        auto desc = item.isInput ? context_->GetInputDesc(item.index) : context_->GetOutputDesc(item.index);
        OP_TILING_CHECK(desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, name), return ge::GRAPH_FAILED);
        OP_TILING_CHECK(desc->GetDataType() != (item.isInput ? x1Dtype : yDtype),
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, name,
                                                              Ops::Base::ToString(desc->GetDataType()).c_str(),
                                                              item.isInput ? "same as x1" : "same as y"),
                        return ge::GRAPH_FAILED);
        auto shape = item.isInput ? context_->GetInputShape(item.index) : context_->GetOutputShape(item.index);
        OP_TILING_CHECK(shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, name), return ge::GRAPH_FAILED);
        const gert::Shape& dims = shape->GetStorageShape();
        OP_TILING_CHECK(dims.GetDimNum() != 2, OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, name,
                          std::to_string(dims.GetDimNum()).c_str(), "must be 2"), return ge::GRAPH_FAILED);
        const bool dynamicShape = dims.GetDim(0) == dynamic || dims.GetDim(1) == dynamic;
        OP_TILING_CHECK(!dynamicShape && (dims.GetDim(0) != rows || dims.GetDim(1) != nValue),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, name,
                              (std::to_string(dims.GetDim(0)) + ", " + std::to_string(dims.GetDim(1))).c_str(),
                              (std::string("should be [rows, N] = [") + std::to_string(rows) + ", " +
                               std::to_string(nValue) + "]").c_str()),
                        return ge::GRAPH_FAILED);
    }

    // 逐列的权重 [N]
    for (size_t idx : {INPUT_NORM_WEIGHT_INDEX, INPUT_NEXT_WEIGHT_INDEX}) {
        const char* name = (idx == INPUT_NORM_WEIGHT_INDEX) ? "norm_weight" : "next_weight";
        auto desc = context_->GetInputDesc(idx);
        auto shape = context_->GetInputShape(idx);
        OP_TILING_CHECK(desc == nullptr || shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, name),
                        return ge::GRAPH_FAILED);
        OP_TILING_CHECK(desc->GetDataType() != x1Dtype,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, name,
                                                              Ops::Base::ToString(desc->GetDataType()).c_str(),
                                                              "same as x1"),
                        return ge::GRAPH_FAILED);
        const gert::Shape& dims = shape->GetStorageShape();
        OP_TILING_CHECK(dims.GetDimNum() != 1 || (dims.GetDim(0) != dynamic && dims.GetDim(0) != nValue),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, name,
                                                              std::to_string(dims.GetDimNum() == 1 ? dims.GetDim(0) : -1).c_str(),
                                                              (std::string("should be [N], N = ") + std::to_string(nValue)).c_str()),
                        return ge::GRAPH_FAILED);
    }

    // 按 ids 索引的表 [S, N]
    int64_t tableRows = dynamic;
    for (size_t idx : {INPUT_GATE_TABLE_INDEX, INPUT_SCALE_INDEX, INPUT_SHIFT_INDEX}) {
        const char* name = (idx == INPUT_GATE_TABLE_INDEX) ? "gate_table" : (idx == INPUT_SCALE_INDEX) ? "scale" : "shift";
        auto desc = context_->GetInputDesc(idx);
        auto shape = context_->GetInputShape(idx);
        OP_TILING_CHECK(desc == nullptr || shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, name),
                        return ge::GRAPH_FAILED);
        OP_TILING_CHECK(desc->GetDataType() != x1Dtype,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, name,
                                                              Ops::Base::ToString(desc->GetDataType()).c_str(),
                                                              "same as x1"),
                        return ge::GRAPH_FAILED);
        const gert::Shape& dims = shape->GetStorageShape();
        OP_TILING_CHECK(dims.GetDimNum() != 2, OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, name,
                          std::to_string(dims.GetDimNum()).c_str(), "must be 2"), return ge::GRAPH_FAILED);
        OP_TILING_CHECK(dims.GetDim(0) != dynamic && dims.GetDim(0) <= 0,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, name,
                                                              std::to_string(dims.GetDim(0)).c_str(),
                                                              "the number of table rows must be positive"),
                        return ge::GRAPH_FAILED);
        OP_TILING_CHECK(dims.GetDim(1) != dynamic && dims.GetDim(1) != nValue,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, name,
                                                              std::to_string(dims.GetDim(1)).c_str(),
                                                              (std::string("the second dim must be N = ") +
                                                               std::to_string(nValue)).c_str()),
                        return ge::GRAPH_FAILED);
        OP_TILING_CHECK(dims.GetDim(0) != dynamic && tableRows != dynamic && dims.GetDim(0) != tableRows,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, name,
                                                              std::to_string(dims.GetDim(0)).c_str(),
                                                              "gate_table, scale and shift must have the same number of rows"),
                        return ge::GRAPH_FAILED);
        if (dims.GetDim(0) != dynamic) {
            tableRows = dims.GetDim(0);
        }
    }

    // ids [rows]，int64
    auto idsDesc = context_->GetInputDesc(INPUT_IDS_INDEX);
    auto idsShape = context_->GetInputShape(INPUT_IDS_INDEX);
    OP_TILING_CHECK(idsDesc == nullptr || idsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, "ids"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(idsDesc->GetDataType() != ge::DT_INT64,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, "ids",
                                                          Ops::Base::ToString(idsDesc->GetDataType()).c_str(),
                                                          "int64"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(idsShape->GetStorageShape().GetDimNum() != 1 ||
                        (idsShape->GetStorageShape().GetDim(0) != dynamic &&
                         idsShape->GetStorageShape().GetDim(0) != rows),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, "ids",
                                                          std::to_string(idsShape->GetStorageShape().GetDimNum() == 1
                                                                             ? idsShape->GetStorageShape().GetDim(0)
                                                                             : -1)
                                                              .c_str(),
                                                          (std::string("should be [rows], rows = ") +
                                                           std::to_string(rows)).c_str()),
                    return ge::GRAPH_FAILED);

    const float* epsilonPtr = context_->GetAttrs()->GetAttrPointer<float>(ATTR_EPSILON_INDEX);
    OP_TILING_CHECK(epsilonPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, "epsilon"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!(*epsilonPtr >= 0.0f), OP_LOGE_FOR_INVALID_VALUE(opName_, "epsilon", std::to_string(*epsilonPtr).c_str(),
                                                                       "should be non-negative"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 主要处理逻辑，设置hccl参数；进行通算切分, 获取mm tiling等
 *
 * @return ge::graphStatus
 */
ge::graphStatus AlltoallGateMatmulRmsnormGateAddTilingA3::DoOpTiling()
{
    // 输入参数的校验:Attrs,Dtype,Shape等
    const ge::graphStatus inputCheckStatus = CheckOpInputInfo();
    OP_TILING_CHECK(
        inputCheckStatus != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(opName_, "input validation failed, status=%d", static_cast<int>(inputCheckStatus)),
        return ge::FAILED);
    // 参数校验通过后赋值给全局上下文变量
    MC2_CHECK_LOG_RET(opName_, InitTilingContextParameters());
    // 进行通算切分
    MC2_CHECK_LOG_RET(opName_, TileCommAndCompute());
    // 调用非量化Matmul的tiling方法进行切分
    MC2_CHECK_LOG_RET(opName_, DoMMTiling());
    // hccl的tiling参数赋值处理
    MC2_CHECK_LOG_RET(opName_, SetHcclTiling());
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 非量化MatmulTiling进行通算切分之后执行MM Tiling
 *
 * @return ge::graphStatus
 */
ge::graphStatus AlltoallGateMatmulRmsnormGateAddTilingA3::DoMMTiling()
{
    if (taskLayout_ != 0) {
        // 分级任务：每个尺寸类（一种任务行数）一份 matmul tiling，依次放在头块、尾块和分级任务的三个槽位里
        Mc2MatmulV3TilingData* slots[A2AMM_GRADED_MAX_CLASSES] = {
            &localTilingData_.mc2MmV3TileTilingData, &localTilingData_.mc2MmV3TailTilingData,
            &localTilingData_.mc2MmV3GradedTilingData[0], &localTilingData_.mc2MmV3GradedTilingData[1],
            &localTilingData_.mc2MmV3GradedTilingData[2]};
        for (uint32_t c = 0; c < classNum_; ++c) {
            contextInfo_.args_.mValue = classRows_[c];
            AlltoallGateMatmulRmsnormGateAddMmHelper mmTile(*this, *(slots[c]));
            MC2_CHECK_LOG_RET(opName_, mmTile.DoTiling());
        }
        return ge::GRAPH_SUCCESS;
    }
    contextInfo_.args_.mValue = inferredInfo_.tileM;
    AlltoallGateMatmulRmsnormGateAddMmHelper mmTile(*this, localTilingData_.mc2MmV3TileTilingData);
    MC2_CHECK_LOG_RET(opName_, mmTile.DoTiling());
    if (inferredInfo_.tailCnt == 0) {
        return ge::GRAPH_SUCCESS;
    }
    contextInfo_.args_.mValue = inferredInfo_.tailM;
    AlltoallGateMatmulRmsnormGateAddMmHelper mmTail(*this, localTilingData_.mc2MmV3TailTilingData);
    auto res = mmTail.DoTiling();
    return res;
}

// xllm-ops routeB 开关（与 op_api 侧 XllmWindowCommEnabled 同一判定）：XLLM_A2AMM_WINCOMM=1 启用窗口直写通信，
// XLLM_A2AMM_AIVPLAN=0 仅供调试退回。
static bool XllmWindowCommOn()
{
    const char* winCommEnv = getenv("XLLM_A2AMM_WINCOMM");
    const char* aivPlanEnv = getenv("XLLM_A2AMM_AIVPLAN");
    const bool on = (winCommEnv != nullptr && winCommEnv[0] != '0' && winCommEnv[0] != '\0');
    const bool planOff = (aivPlanEnv != nullptr && aivPlanEnv[0] == '0');
    return on && !planOff;
}

/**
 * @brief 设置hccl的config,进行hccl对应的通信任务设置
 *
 * @return ge::graphStatus
 */
ge::graphStatus AlltoallGateMatmulRmsnormGateAddTilingA3::SetHcclTiling()
{
    OP_TILING_CHECK(mc2tiling::ConvertGeTypeToHcclType(opName_, contextInfo_.args_.geCType) ==
                        mc2tiling::HcclDataType::HCCL_DATA_TYPE_RESERVED,
                    OP_LOGE(opName_, "Cannot find HcclDataType according to ge datatype = %d.",
                            static_cast<int32_t>(contextInfo_.args_.geCType)),
                    return ge::GRAPH_FAILED;);
    auto commMode = context_->GetAttrs()->GetAttrPointer<char>(ALLTOALLMATMUL_ATTR_COMM_MODE_INDEX);
    OP_TILING_CHECK(commMode == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "comm_mode"),
                    return ge::GRAPH_FAILED);
    const size_t maxLength = 7UL;
    // xllm-ops routeB：窗口直写通信时 L2 侧把 comm_mode 覆写为 "aiv"（无 AICPU server 任务配对，kernel 侧
    // WindowCommunicator 直写窗口），此处放行；mc2InitTiling/mc2CcTiling 仍作占位填充（窗口分支不消费）。
    const bool commModeOk = (strncmp(commMode, "ai_cpu", maxLength) == 0) ||
                            (XllmWindowCommOn() && (strncmp(commMode, "aiv", maxLength) == 0));
    OP_TILING_CHECK(!commModeOk,
                    OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "comm_mode", commMode, "ai_cpu"),
                    return ge::GRAPH_FAILED);
    Mc2CcTilingConfigBuilder allToAllBuilder =
        Mc2CcTilingConfigBuilder::create(contextInfo_.group, mc2tiling::AicpuComType::HCCL_CMD_ALLTOALL,
                                         Mc2CcTilingConfigBuilder::AlgConfigType::ALL_TO_ALL);

    // reducetype接口附带的数据类型优先于调用通信接口传入的数据类型，因此这里需要设置
    AscendC::Mc2CcTilingConfig allToAllTilingConfig =
        allToAllBuilder
            .withReduceType(opName_, mc2tiling::HcclReduceOp::HCCL_REDUCE_SUM, contextInfo_.args_.geAType,
                            contextInfo_.args_.geAType)
            .build();
    if (!allToAllBuilder.isSuccess()) {
        return ge::GRAPH_FAILED;
    }
    allToAllTilingConfig.GetTiling(localTilingData_.mc2InitTiling);
    allToAllTilingConfig.GetTiling(localTilingData_.mc2CcTiling);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 获取对应的tilingKey
 * 使用QUANT_MODE来区分tilingKey,此处的QUANT_MODE指的也是量化组合，对于非量化的场景，QUANT_MODE=0
 *
 * @return uint64_t tilingKey结果
 */
uint64_t AlltoallGateMatmulRmsnormGateAddTilingA3::GetTilingKey() const
{
    // 按照量化组合模式，是否转置，bias数据类型进行展开
    // 0代表数据类型为FP16，2代表FP32
    uint32_t biasDType = TILINGKEY_TPL_FP16;
    if (contextInfo_.args_.geBiasType != contextInfo_.args_.geAType) {
        biasDType = TILINGKEY_TPL_FP32;
    }
    bool x2TransposeFlag = contextInfo_.args_.isBTrans ? true : false;
    // xllm-ops 扩展：第 6 个模板参数 ALLTO_ALL_MM_HAS_GATE 追加在最高位（bit8）。
    // gate 不存在时仍按原来的 5 个参数编码，tiling key 与修改前完全一致；gate 存在时键值 = 原值 + 256。
    uint64_t tilingKey = GET_TPL_TILING_KEY(false, x2TransposeFlag, TILINGKEY_TPL_NOQUANT, biasDType,
                                            SOC_ASCEND910_93, 1);
    OP_LOGD(opName_, "x2TransposeFlag,biasDtype is: [%d,%u], and tilingKey is [%lu].",
            x2TransposeFlag, biasDType, tilingKey);
    return tilingKey;
}

/**
 * @brief 保存tiling数据到context,并打印相关信息
 *
 * @return ge::graphStatus
 */
ge::graphStatus AlltoallGateMatmulRmsnormGateAddTilingA3::PostTiling()
{
    SetTilingInfo(localTilingData_.alltoallGateMatmulTilingInfo);
    AlltoallGateMatmulRmsnormGateAddTilingDataA3* outTilingData = context_->GetTilingData<AlltoallGateMatmulRmsnormGateAddTilingDataA3>();
    size_t tilingBufCap = context_->GetRawTilingData()->GetCapacity();
    OP_TILING_CHECK((outTilingData == nullptr), OP_LOGE(opName_, "Failed to get tiling data from context"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK((tilingBufCap < sizeof(localTilingData_)),
                    OP_LOGE(opName_, "TilingBuffer capacity too small, capacity = %zu, need = %zu.", tilingBufCap,
                            sizeof(localTilingData_)),
                    return ge::GRAPH_FAILED);

    errno_t ret = memcpy_s(outTilingData, tilingBufCap, &localTilingData_, sizeof(localTilingData_));
    if (ret != EOK) {
        OP_LOGE(opName_, "PostTiling: memcpy_s tiling data failed, ret=%d.", ret);
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(opName_, "Final tiling data size=%zu and context capacity size=%zu.", sizeof(AlltoallGateMatmulRmsnormGateAddTilingDataA3),
            context_->GetRawTilingData()->GetCapacity());

    context_->GetRawTilingData()->SetDataSize(sizeof(AlltoallGateMatmulRmsnormGateAddTilingDataA3));
    context_->SetBlockDim(contextInfo_.args_.aicCoreNum);
    PrintAlltoallGateMatmulRmsnormGateAddTilingData(*outTilingData);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 将runInfo的信息拷贝到tilingInfo结构体
 * @param tilingInfo 目标结构体
 */
void AlltoallGateMatmulRmsnormGateAddTilingA3::SetTilingInfo(AlltoallGateMatmulRmsnormGateAddTilingInfoA3& tilingInfo) const
{
    // 基本字段拷贝
    tilingInfo.tileM = inferredInfo_.tileM;
    tilingInfo.tileCnt = inferredInfo_.tileCnt;
    tilingInfo.tailM = inferredInfo_.tailM;
    tilingInfo.tailCnt = inferredInfo_.tailCnt;
    tilingInfo.rankM = contextInfo_.args_.orgMValue;
    tilingInfo.rankN = contextInfo_.args_.nValue;
    tilingInfo.rankK = contextInfo_.args_.orgKValue;
    tilingInfo.commLen = inferredInfo_.commLen;
    tilingInfo.permuteLen = inferredInfo_.permuteLen;
    tilingInfo.biasLen = inferredInfo_.biasLen;
    tilingInfo.rankDim = contextInfo_.args_.rankDim;
    tilingInfo.hcclDataType = (static_cast<uint64_t>(
        mc2tiling::ConvertGeTypeToHcclType(opName_, contextInfo_.args_.geAType))); // hccl数据类型
    // xllm-ops 扩展（gate 功能）：仅在 gate 存在时有效，否则保持 0。数值已在 CheckGateInfo 中校验。
    tilingInfo.headsPerRank = 0;
    tilingInfo.headDim = 0;
    if (hasGate_) {
        const gert::RuntimeAttrs* attrs = context_->GetAttrs();
        const int64_t* headsPerRankPtr = attrs->GetAttrPointer<int64_t>(ALLTOALLMATMUL_ATTR_HEADS_PER_RANK_INDEX);
        const int64_t* headDimPtr = attrs->GetAttrPointer<int64_t>(ALLTOALLMATMUL_ATTR_HEAD_DIM_INDEX);
        tilingInfo.headsPerRank = static_cast<uint32_t>(*headsPerRankPtr);
        tilingInfo.headDim = static_cast<uint32_t>(*headDimPtr);
    }
    // xllm-ops routeB：窗口直写通信开关与调试位。winAivPlan = L0 aiv 计划（无 AICPU server 任务，配对 MTE
    // server 类型），kernel 据此跳过 MC2 生命周期（InitV2/SetCcTilingV2/Finalize）。
    tilingInfo.useWindowComm = XllmWindowCommOn() ? 1U : 0U;
    tilingInfo.winAivPlan = tilingInfo.useWindowComm;
    const char* winDbgEnv = getenv("XLLM_WINCOMM_DBG");
    tilingInfo.winDbgFlags = (winDbgEnv != nullptr) ? static_cast<uint8_t>(atoi(winDbgEnv)) : 0U;
    // xllm-ops 扩展：归一化收尾的参数
    tilingInfo.normRows = static_cast<uint32_t>((contextInfo_.args_.orgMValue + contextInfo_.args_.rankDim - 1) /
                                                contextInfo_.args_.rankDim);
    const auto gateTableShape = context_->GetInputShape(INPUT_GATE_TABLE_INDEX);
    tilingInfo.tableRows = static_cast<uint32_t>(gateTableShape->GetStorageShape().GetDim(0));
    const float* epsilonPtr = context_->GetAttrs()->GetAttrPointer<float>(ATTR_EPSILON_INDEX);
    tilingInfo.epsilon = (epsilonPtr != nullptr) ? *epsilonPtr : 1e-6f;
    // 分阶段计时用的跳过位（仅调试）：bit0 跳过转置，bit1 跳过矩阵乘，bit2 跳过归一化收尾（这三项使输出无效），
    // bit3 关闭"转置直读窗口"（回到窗口 -> commOut 的暂存拷贝，输出不变）
    const char* stageDbgEnv = getenv("XLLM_A2AMM_STAGEDBG");
    tilingInfo.stageDbgFlags = (stageDbgEnv != nullptr) ? static_cast<uint32_t>(atoi(stageDbgEnv)) : 0U;
    const char* stageDbgAuxEnv = getenv("XLLM_A2AMM_STAGEAUX");
    tilingInfo.stageDbgAux = (stageDbgAuxEnv != nullptr) ? static_cast<uint32_t>(atoi(stageDbgAuxEnv)) : 0U;
    // 分级任务表（taskLayout == 0 时各字段为 0，内核沿用"头块组 + 尾块组"两条流水）
    tilingInfo.taskLayout = taskLayout_;
    tilingInfo.taskNum = taskNum_;
    tilingInfo.classNum = classNum_;
    uint32_t firstRow = 0;
    for (uint32_t i = 0; i < A2AMM_GRADED_MAX_TASKS; ++i) {
        const bool valid = taskLayout_ != 0 && i < taskNum_;
        tilingInfo.taskRows[i] = valid ? taskRows_[i] : 0U;
        tilingInfo.taskClass[i] = valid ? taskClass_[i] : 0U;
        tilingInfo.taskFirstRow[i] = valid ? firstRow : 0U;
        if (valid) {
            firstRow += taskRows_[i];
        }
    }
}

/**
 * @brief 打印传递给kernel的tilingData
 *
 * @param outTilingData tilingData参数
 */
void AlltoallGateMatmulRmsnormGateAddTilingA3::PrintAlltoallGateMatmulRmsnormGateAddTilingData(AlltoallGateMatmulRmsnormGateAddTilingDataA3& alltoallGateMatmulTilingDataA3)
{
    PrintAlltoallGateMatmulRmsnormGateAddTilingInfo(opName_, alltoallGateMatmulTilingDataA3.alltoallGateMatmulTilingInfo);
    PrintMc2MatmulV3TilingData(opName_, alltoallGateMatmulTilingDataA3.mc2MmV3TileTilingData);
    if (alltoallGateMatmulTilingDataA3.alltoallGateMatmulTilingInfo.taskLayout != 0) {
        // 分级任务：每种任务行数一份 matmul tiling
        for (uint32_t c = 1; c < alltoallGateMatmulTilingDataA3.alltoallGateMatmulTilingInfo.classNum; ++c) {
            Mc2MatmulV3TilingData& t = (c == 1) ? alltoallGateMatmulTilingDataA3.mc2MmV3TailTilingData
                                                : alltoallGateMatmulTilingDataA3.mc2MmV3GradedTilingData[c - 2];
            OP_LOGD(opName_, "Graded task class %u", c);
            PrintMc2MatmulV3TilingData(opName_, t);
        }
        return;
    }
    if (alltoallGateMatmulTilingDataA3.alltoallGateMatmulTilingInfo.tailCnt == 0) {
        return;
    }
    OP_LOGD(opName_, "Matmulalltoall has tail");
    PrintMc2MatmulV3TilingData(opName_, alltoallGateMatmulTilingDataA3.mc2MmV3TailTilingData);
}

/**
 * @brief 打印tilingInfo信息
 *
 * @param opName
 * @param tilingInfo
 */
void AlltoallGateMatmulRmsnormGateAddTilingA3::PrintAlltoallGateMatmulRmsnormGateAddTilingInfo(const std::string& opName,
                                                                 AlltoallGateMatmulRmsnormGateAddTilingInfoA3& tilingInfo)
{
    OP_LOGD(opName, "TilingInfo.rankDim: %u", tilingInfo.rankDim);
    OP_LOGD(opName, "TilingInfo.tileM: %u", tilingInfo.tileM);
    OP_LOGD(opName, "TilingInfo.tileCnt: %u", tilingInfo.tileCnt);
    OP_LOGD(opName, "TilingInfo.tailM: %u", tilingInfo.tailM);
    OP_LOGD(opName, "TilingInfo.tailCnt: %u", tilingInfo.tailCnt);
    OP_LOGD(opName, "TilingInfo.biasLen: %u", tilingInfo.biasLen);
    OP_LOGD(opName, "TilingInfo.rankM: %u", tilingInfo.rankM);
    OP_LOGD(opName, "TilingInfo.rankN: %u", tilingInfo.rankN);
    OP_LOGD(opName, "TilingInfo.rankK: %u", tilingInfo.rankK);
    OP_LOGD(opName, "TilingInfo.commLen: %llu", static_cast<unsigned long long>(tilingInfo.commLen));
    OP_LOGD(opName, "TilingInfo.permuteLen: %llu", static_cast<unsigned long long>(tilingInfo.permuteLen));
    OP_LOGD(opName, "TilingInfo.biasLen: %u", tilingInfo.biasLen);
    OP_LOGD(opName, "TilingInfo.hcclDataType: %llu", static_cast<unsigned long long>(tilingInfo.hcclDataType));
    OP_LOGD(opName, "TilingInfo.headsPerRank: %u, headDim: %u", tilingInfo.headsPerRank, tilingInfo.headDim);
}

AlltoallGateMatmulRmsnormGateAddTilingA3::AlltoallGateMatmulRmsnormGateAddTilingA3(gert::TilingContext* context)
    : AlltoallGateMatmulRmsnormGateAddTilingBase(context)
{}

ge::graphStatus AlltoallGateMatmulRmsnormGateAddMmHelper::GetShapeAttrsInfo()
{
    auto&& tilingArgs = tilingProcesser_.contextInfo_.args_;
    args_.opName = tilingProcesser_.opName_;
    args_.isATrans = tilingArgs.isATrans;
    args_.isBTrans = tilingArgs.isBTrans;
    args_.hasBias = tilingArgs.isBias;
    args_.aType = tilingArgs.geAType;
    args_.bType = tilingArgs.geBType;
    args_.cType = tilingArgs.geCType;
    args_.biasType = tilingArgs.isBias ? tilingArgs.geBiasType : ge::DT_INT32;

    args_.aFormat = ge::FORMAT_ND;
    args_.bFormat = ge::FORMAT_ND;
    args_.outFormat = ge::FORMAT_ND;

    args_.mValue = tilingArgs.mValue;
    args_.kValue = tilingArgs.kValue;
    args_.nValue = tilingArgs.nValue;
    return ge::GRAPH_SUCCESS;
}

AlltoallGateMatmulRmsnormGateAddMmHelper::AlltoallGateMatmulRmsnormGateAddMmHelper(AlltoallGateMatmulRmsnormGateAddTilingA3& alltoAllMatmulTilingA3,
                                               Mc2MatmulV3TilingData& data)
    : Mc2MatmulV3BaseTiling(alltoAllMatmulTilingA3.context_, &data),
      tilingProcesser_(alltoAllMatmulTilingA3)
{}

// 注册tiling类
REGISTER_TILING_TEMPLATE_WITH_SOCVERSION(AlltoallGateMatmulRmsnormGateAdd, AlltoallGateMatmulRmsnormGateAddTilingA3,
                                         static_cast<int32_t>(platform_ascendc::SocVersion::ASCEND910B), 1);
} // namespace MC2Tiling
