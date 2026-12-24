/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * xllm-ops kernel entry shim for AlltoallGateMatmulRmsnormGateAdd.
 *
 * Same as alltoall_gate_matmul.cpp next door: xllm-ops' AscendC build (cmake/scripts/util/
 * ascendc_impl_build.py :: get_kernel_source) always compiles the kernel from
 * `<op_dir>/op_kernel/<op_name>.cpp`. This operator only has the A3 (Ascend 910_93) entry, so
 * this file forwards to arch32/.
 */
#include "arch32/alltoall_gate_matmul_rmsnorm_gate_add.cpp"
