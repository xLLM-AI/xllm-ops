# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of the
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with
# the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS
# OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
# PURPOSE. See the CANN Open Software License Agreement Version 2.0 for more details.
# -----------------------------------------------------------------------------------------------------------

# Build support shared by the operators under xllm_ops/mc2 that run on the mc2 pipeline of
# ops-transformer: alltoall_gate_matmul and alltoall_gate_matmul_rmsnorm_gate_add.
#
# Their tiling and aclnn code calls into the host sources of the third_party/ops-transformer submodule
# (mc2/common, mc2/3rd, mc2/matmul_allto_all) and their kernels include its templates, so those host
# sources are compiled into the shared host targets of the build. The sources of xllm-ops that the
# operators share are in this directory.
#
# Called at the end of the op_host/CMakeLists.txt of each operator, after add_modules_sources():
#     include(${OPS_XLLM_DIR}/mc2/common/mc2_common.cmake)
#     add_mc2_common_support(<OpName>)     # adds the include directories of that operator's kernel

function(add_mc2_common_support op_name)
    set(common_dir ${OPS_XLLM_DIR}/mc2/common)
    set(ops_transformer ${OPS_XLLM_DIR}/../third_party/ops-transformer)
    set(mc2_dir ${ops_transformer}/mc2)

    # Kernel: the mc2 templates are included by their paths below the mc2 directory of ops-transformer
    # (`common/op_kernel/...`, `3rd/...`), the headers of this directory by their names
    # (window_communicator.h, mc2_vec_transpose_gate.h).
    add_ops_compile_options(OP_NAME ${op_name} OPTIONS -I${mc2_dir} -I${common_dir}/op_kernel)

    # Everything below is added to the host targets that all operators of a build share, so it is done
    # once per build.
    get_property(_mc2_common_added GLOBAL PROPERTY MC2_COMMON_SUPPORT_ADDED)
    if(_mc2_common_added)
        return()
    endif()
    set_property(GLOBAL PROPERTY MC2_COMMON_SUPPORT_ADDED TRUE)

    # ---- op_const_def.h ----
    # The mc2 host sources include op_host/util/op_const_def.h of opbase, which is neither part of the
    # ops-transformer tree nor shipped with the CANN toolkit. The build of ops-transformer itself gets it
    # at configure time with this script, which checks out the commit pinned there into third_party/opbase
    # of its checkout, or reuses the checkout that is already there. The script looks for and puts the
    # checkout below CANN_3RD_LIB_PATH, which is ops-transformer's third_party directory for this call only.
    set(_mc2_cann_3rd_lib_path "${CANN_3RD_LIB_PATH}")
    set(CANN_3RD_LIB_PATH ${ops_transformer}/third_party)
    include(${ops_transformer}/cmake/third_party/opbase.cmake)
    set(CANN_3RD_LIB_PATH "${_mc2_cann_3rd_lib_path}")
    unset(_mc2_cann_3rd_lib_path)

    # ---- include directories ----
    # Roots of the mc2 sources for every host target that compiles them. The versions of this directory
    # come first: utils/mc2_comm_algo_selector.h replaces the ops-transformer file of the same name
    # (see README.md).
    set(mc2_host_incs
        ${common_dir}/utils
        ${ops_transformer}/common/include
        ${ops_transformer}
        ${mc2_dir}
        ${mc2_dir}/common
        ${mc2_dir}/common/utils
        ${mc2_dir}/common/op_host
        ${mc2_dir}/common/op_host/op_tiling
        ${mc2_dir}/common/op_host/op_api
        ${mc2_dir}/common/op_kernel
        ${mc2_dir}/3rd
        ${mc2_dir}/matmul_allto_all/op_api
        ${mc2_dir}/matmul_allto_all/op_host/op_tiling/common
        ${OPBASE_SOURCE_PATH}/include/op_common
    )
    # The mc2 host sources use OP_LOGE_WITH_INVALID_INPUT, whose body in the CANN 9.0.0 toolkit does not
    # compile. cann_log_macros.h corrects the macro and is included before every translation unit that
    # compiles those sources.
    set(mc2_log_fix -include ${common_dir}/op_host/cann_log_macros.h)

    # ---- op_api: mc2 aclnn helpers used by the *_base.cpp of the operators ----
    # mc2_aclnn_util.cpp calls Ops::Transformer::IsTransposeLastTwoDims(aclTensor const*), whose only
    # definition in ops-transformer lives in a file that needs CANN development headers which the toolkit
    # does not ship. alltoall_gate_matmul/op_host/op_api/is_transpose_last_two_dims.cpp supplies the
    # definition with the same function body. Without it libcust_opapi.so keeps an undefined symbol,
    # dlopen() of the library fails and torch_npu falls back to the aclnn entry of the CANN built-in
    # operator, which does not know comm_mode ("index 13 out of range 13").
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE
        ${OPS_XLLM_DIR}/mc2/alltoall_gate_matmul/op_host/op_api/is_transpose_last_two_dims.cpp
        ${mc2_dir}/common/op_api/mc2_aclnn_util.cpp
        ${mc2_dir}/common/op_api/mc2_context.cpp
        ${mc2_dir}/matmul_allto_all/op_api/matmul_allto_all_util.cpp
    )
    # Same as ops-transformer (cmake/obj_func.cmake): the opapi objects are compiled with
    # OP_LOG_LIBOPAPI_ONLY, so that mc2_log_compat.h routes OP_LOGE_LIBOPAPI_REPORT to opdev's DOplogSub.
    target_compile_options(${OPHOST_NAME}_opapi_obj PRIVATE -DOP_LOG_LIBOPAPI_ONLY ${mc2_log_fix})
    target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE
        ${mc2_host_incs}
        # op_api/*_base.cpp includes the opbuild-generated aclnnInner_<op>.h
        ${ASCEND_AUTOGEN_DIR}/inner
    )

    # ---- tiling: the mc2 tiling sources the operators use (upstream: mc2/common/CMakeLists.txt,
    # mc2/3rd/CMakeLists.txt and mc2/matmul_allto_all) ----
    # The "*_arch35.cpp" files are host-side tiling code shared by every SoC. The tiling registration of
    # the 3rd-party matmul libraries instantiates classes defined in 3rd/.../arch35/, so leaving those
    # out builds fine but leaves undefined symbols in the tiling library ("The tiling function does not
    # exist"). Only the libraries the tiling of the operators uses are compiled: mat_mul_v3, 3rd/common
    # and grouped_matmul.
    set(mc2_tiling_srcs
        ${common_dir}/utils/mc2_comm_algo_selector.cpp
        ${mc2_dir}/common/utils/context_transfer.cpp
        ${mc2_dir}/common/op_host/op_tiling/hccl_formulaic_tiling.cpp
        ${mc2_dir}/common/op_host/op_tiling/hccl_performance.cpp
        ${mc2_dir}/common/op_host/op_tiling/hccl_performance_arch35.cpp
        ${mc2_dir}/common/op_host/op_tiling/matmul_formulaic_tiling.cpp
        ${mc2_dir}/common/op_host/op_tiling/matmul_performance.cpp
        ${mc2_dir}/common/op_host/op_tiling/mc2_matmul_aiv_mode_common.cpp
        ${mc2_dir}/common/op_host/op_tiling/mc2_fit_based_balance_tiling.cpp
        ${mc2_dir}/common/utils/mc2_hcom_topo_info.cpp
        ${mc2_dir}/common/utils/mc2_log.cpp
        ${mc2_dir}/common/op_host/op_tiling/mc2_matmul_tiling_cfg.cpp
        ${mc2_dir}/common/utils/mc2_moe_utils.cpp
        ${mc2_dir}/common/op_host/op_tiling/mc2_tiling_utils.cpp
        ${mc2_dir}/common/op_host/op_tiling/moe_ep_window_layout.cpp
        ${mc2_dir}/common/op_host/op_tiling/moe_tiling_base.cpp
        ${mc2_dir}/common/op_host/op_tiling/one_calc_two_comm_tiling.cpp
        ${mc2_dir}/common/op_host/op_tiling/new_mc2_matmul_tiling_cfg.cpp
        ${mc2_dir}/common/op_host/op_tiling/new_mc2_tiling_utils.cpp
        ${mc2_dir}/common/op_host/mc2_common_infershape.cpp
    )
    file(GLOB mc2_tiling_srcs_3rd
        ${mc2_dir}/3rd/mat_mul_v3/op_host/op_tiling/*.cpp
        ${mc2_dir}/3rd/mat_mul_v3/op_host/op_tiling/arch35/*.cpp
        ${mc2_dir}/3rd/common/op_host/op_tiling/*.cpp
        ${mc2_dir}/3rd/grouped_matmul/op_host/op_tiling/*.cpp
        ${mc2_dir}/matmul_allto_all/op_host/op_tiling/common/*.cpp
    )
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE ${mc2_tiling_srcs} ${mc2_tiling_srcs_3rd})
    target_compile_options(${OPHOST_NAME}_tiling_obj PRIVATE ${mc2_log_fix})
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${mc2_host_incs})

    # The shape and dtype inference of the operators uses the same headers and macros.
    target_compile_options(${OPHOST_NAME}_infer_obj PRIVATE ${mc2_log_fix})
    target_include_directories(${OPHOST_NAME}_infer_obj PRIVATE ${mc2_host_incs})

    if(BUILD_OPEN_PROJECT)
        # The *_def.cpp of the operators includes common/include/op_host/op_const_def_transformer.h,
        # relative to the root of ops-transformer.
        target_include_directories(op_host_aclnnInner PRIVATE ${ops_transformer})
    endif()
endfunction()
