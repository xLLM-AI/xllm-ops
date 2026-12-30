if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        mega_gdn_inproj_nd_mtp_decode_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME MegaGdnInprojNdMtpDecode
    COMPUTE_UNIT ascend910b1
    OPTIONS --cce-auto-sync=off
            -O2
            -Wno-deprecated-declarations
            -Wno-error
            -I${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
            -I${CMAKE_CURRENT_SOURCE_DIR}/../../mega_gdn_mtp_decode/op_kernel
)

add_ops_compile_options(
    OP_NAME MegaGdnInprojNdMtpDecode
    COMPUTE_UNIT ascend910_9391
    OPTIONS --cce-auto-sync=off
            -O2
            -Wno-deprecated-declarations
            -Wno-error
            -I${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
            -I${CMAKE_CURRENT_SOURCE_DIR}/../../mega_gdn_mtp_decode/op_kernel
)

add_ops_compile_options(
    OP_NAME MegaGdnInprojNdMtpDecode
    COMPUTE_UNIT ascend950
    OPTIONS --cce-auto-sync=off
            -O2
            -Wno-deprecated-declarations
            -Wno-error
            -I${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
            -I${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/arch35
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE mega_gdn_inproj_nd_mtp_decode ACLNNTYPE aclnn)
endif()
