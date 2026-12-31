// Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0

#ifndef XLLM_ALLTOALL_GATE_MATMUL_NORM_A5_TILING_KEY_H
#define XLLM_ALLTOALL_GATE_MATMUL_NORM_A5_TILING_KEY_H

#include <ascendc/host_api/tiling/template_argument.h>

ASCENDC_TPL_ARGS_DECL(AlltoallGateMatmulRmsnormGateAdd,
                      ASCENDC_TPL_BOOL_DECL(X2TRANSPOSE, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(USE_CCU, 0, 1));
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_BOOL_SEL(X2TRANSPOSE, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(USE_CCU, 0, 1)));

#endif
