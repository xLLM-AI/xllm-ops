/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * xllm-ops build shim: definition of
 *     Ops::Transformer::IsTransposeLastTwoDims(const aclTensor*)
 * needed when mc2/common/op_api/mc2_aclnn_util.cpp is linked into libcust_opapi.so.
 *
 * mc2_aclnn_util.cpp (verbatim upstream) calls this function from IsNeedScaleTrans(). Upstream its
 * only definition lives in mc2/3rd/common/op_host/op_api/mc2_3rd_matmul_util.cpp, which cannot be
 * compiled in xllm-ops because it includes repository-internal CANN development headers
 * (op_api/op_api_def.h, level0/*.h, ...) that are not shipped with the CANN toolkit. Without the
 * definition the shared library keeps an undefined symbol, dlopen() of the whole library fails and
 * torch_npu silently falls back to the CANN built-in aclnn entry of AlltoAllMatmul, whose
 * attribute layout differs from this package's tiling.
 *
 * The function body below is copied verbatim from
 *     mc2/3rd/common/op_host/op_api/mc2_3rd_matmul_util.cpp (IsTransposeLastTwoDims)
 * so that behaviour is identical to upstream.
 */

// aclnn/aclnn_base.h only forward-declares aclTensor; opdev/platform.h (included the same way as
// upstream mc2/3rd/common/op_host/op_api/mc2_3rd_matmul_util.h) brings in the full definition.
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/platform.h"

namespace Ops {
namespace Transformer {

bool IsTransposeLastTwoDims(const aclTensor* tensor)
{
    // 当输入tensor的shape小于2或者大于6的时候，返回错误
    if (tensor->GetViewShape().GetDimNum() < 2 || tensor->GetViewShape().GetDimNum() > 6) {
        return false;
    }
    int64_t dim1 = tensor->GetViewShape().GetDimNum() - 1;
    int64_t dim2 = tensor->GetViewShape().GetDimNum() - 2;
    // BMM 场景下，Batch维度的stride需要等于 N, D 的乘积
    if (tensor->GetViewStrides()[dim2] == 1 && tensor->GetViewStrides()[dim1] == tensor->GetViewShape().GetDim(dim2)) {
        int64_t tmpNxD = tensor->GetViewShape().GetDim(dim1) * tensor->GetViewShape().GetDim(dim2);
        // 多batch连续，3是batch索引
        for (int64_t batchDim = tensor->GetViewShape().GetDimNum() - 3; batchDim >= 0; batchDim--) {
            if (tensor->GetViewStrides()[batchDim] != tmpNxD) {
                return false;
            }
            tmpNxD *= tensor->GetViewShape().GetDim(batchDim);
        }
        if (tensor->GetViewShape().GetDim(dim1) == 1 && tensor->GetViewShape().GetDim(dim2) == 1) {
            return false;
        }
        return true;
    }
    return false;
}

} // namespace Transformer
} // namespace Ops
