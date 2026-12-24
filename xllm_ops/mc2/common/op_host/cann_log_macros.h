/**
 * Copyright (c) 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
 */

/*!
 * \file cann_log_macros.h
 * \brief Fix for a broken logging macro of the CANN 9.0.0 toolkit, force-included by the operators
 *        that compile the mc2 host sources of ops-transformer.
 *
 * CANN 9.0.0 ships an OP_LOGE_WITH_INVALID_INPUT macro whose body references an undeclared
 * identifier (op_common/log/log.h declares the parameter `paramName`, the body uses `param_name`),
 * so every use fails to compile. The mc2 tiling sources of ops-transformer use the macro, and
 * their own mc2_log_compat.h includes log.h without correcting it. This header is included before
 * every translation unit of those targets (see mc2_common.cmake) and restores the documented semantics
 * (EZ0004: "OP[opName] get [paramName] failed."). Other toolkit releases are left alone.
 */

#ifndef XLLM_OPS_CANN_LOG_MACROS_H
#define XLLM_OPS_CANN_LOG_MACROS_H

#include <string>
#include <vector>

#include "log/log.h"

#if defined(__has_include)
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#endif

#if defined(ASC_DEVKIT_MAJOR) && (ASC_DEVKIT_MAJOR == 9) && defined(ASC_DEVKIT_MINOR) && (ASC_DEVKIT_MINOR == 0)
#undef OP_LOGE_WITH_INVALID_INPUT
#define OP_LOGE_WITH_INVALID_INPUT(opName, paramName)                                      \
    do {                                                                                   \
        std::string _ez4_opName_(opName);                                                  \
        std::string _ez4_paramName_(paramName);                                            \
        OP_LOGE_WITHOUT_REPORT(_ez4_opName_.c_str(), "OP[%s] get [%s] failed.",            \
                               _ez4_opName_.c_str(), _ez4_paramName_.c_str());            \
        const std::vector<const char*> msgKey = {"op_name", "param_name"};                 \
        const std::vector<const char*> msgvalue = {_ez4_opName_.c_str(), _ez4_paramName_.c_str()}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0004", msgKey, msgvalue);                             \
    } while (0)
#endif

#endif /* XLLM_OPS_CANN_LOG_MACROS_H */
