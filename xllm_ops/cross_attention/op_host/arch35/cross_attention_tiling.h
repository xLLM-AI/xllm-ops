// The POD tiling layout below (op_kernel/arch35/cross_attention_tiling.h) is the part shared
// with the OPC kernel-only source tree. This host header needs the CANN ge types and the
// op_common logger (log/log.h), available in the op_host tiling build.
#ifndef CROSS_ATTENTION_ARCH35_HOST_TILING_H
#define CROSS_ATTENTION_ARCH35_HOST_TILING_H

#include "../../op_kernel/arch35/cross_attention_tiling.h"
#include "log/log.h"

namespace Xllm {
// Host side tiling. Returns ge::GRAPH_SUCCESS, or ge::GRAPH_FAILED with the reason logged
// through OP_LOGE when the shape is out of range.
ge::graphStatus ComputeCrossAttentionTiling(const CrossAttentionShape& shape, float scaleValue, uint32_t aicCoreNum,
                                            CrossAttentionTilingData& out);

} // namespace Xllm

#endif // CROSS_ATTENTION_ARCH35_HOST_TILING_H
