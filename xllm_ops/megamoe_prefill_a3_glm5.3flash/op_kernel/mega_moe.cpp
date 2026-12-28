// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
//
// Kernel entry wrapper for the xllm-ops build system: it resolves the kernel
// source at op_kernel/mega_moe.cpp, while the arch22 implementation stays next
// to its headers under arch22/.
#include "arch22/mega_moe.cpp"
