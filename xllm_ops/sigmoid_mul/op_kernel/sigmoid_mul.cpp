/*!
 * \file sigmoid_mul_arch22.cpp
 * \brief SigmoidMul operator kernel entry (arch22).
 */
#include "sigmoid_mul.h"

template <typename D_T_X, int MODE>
__global__ __aicore__ void sigmoid_mul(GM_ADDR x, GM_ADDR gate, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)) || (defined(__CCE_AICORE__) && (__CCE_AICORE__ == 310))
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    REGISTER_TILING_DEFAULT(SigmoidMulTilingData);
    GET_TILING_DATA_WITH_STRUCT(SigmoidMulTilingData, tilingData, tiling);
    NsSigmoidMul::SigmoidMul<D_T_X, MODE> op;
    op.Init(x, gate, y, &tilingData);
    op.Process();
}
