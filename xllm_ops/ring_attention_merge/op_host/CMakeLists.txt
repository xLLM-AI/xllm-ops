add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        ring_attention_merge_def.cpp
    )
endif()

add_ops_compile_options(
        OP_NAME RingAttentionMerge
        OPTIONS --cce-auto-sync=on
                -Wno-deprecated-declarations
                -Wno-error
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE ring_attention_merge ACLNNTYPE aclnn)
endif()
