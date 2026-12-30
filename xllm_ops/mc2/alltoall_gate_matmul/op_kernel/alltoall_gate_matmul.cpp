/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * xllm-ops kernel entry shim for AlltoallGateMatmul.
 *
 * xllm-ops' AscendC build (cmake/scripts/util/ascendc_impl_build.py :: get_kernel_source) always
 * compiles the kernel from `<op_dir>/op_kernel/<op_name>.cpp`. The kernel of this operator lives in
 * the per-architecture directory for Ascend 910_93 (A3), op_kernel/arch32 (xllm-ops names the A3
 * sources arch32; ops-transformer, where the operator comes from, keeps them under arch22). This
 * file forwards to it.
 */
#include "arch32/alltoall_gate_matmul.cpp"
