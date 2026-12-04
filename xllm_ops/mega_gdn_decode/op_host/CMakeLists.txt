if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        mega_gdn_decode_def.cpp
    )
endif()

# opdesc_parser maps ascend910b1 -> ascend910b and ascend910_9391 -> ascend910_93.
add_ops_compile_options(
    OP_NAME MegaGdnDecode
    COMPUTE_UNIT ascend910b1
    OPTIONS --cce-auto-sync=off
            -O2
            -Wno-deprecated-declarations
            -Wno-error
            -I${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
)

add_ops_compile_options(
    OP_NAME MegaGdnDecode
    COMPUTE_UNIT ascend910_9391
    OPTIONS --cce-auto-sync=off
            -O2
            -Wno-deprecated-declarations
            -Wno-error
            -I${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
)

add_ops_compile_options(
    OP_NAME MegaGdnDecode
    COMPUTE_UNIT ascend950
    OPTIONS --cce-auto-sync=on
            -Wno-deprecated-declarations
            -Wno-error
            -I${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
            -I${CMAKE_CURRENT_SOURCE_DIR}/../../mega_gdn_mtp_decode/op_kernel
            -I${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/pto-isa/include
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE mega_gdn_decode ACLNNTYPE aclnn)
endif()
