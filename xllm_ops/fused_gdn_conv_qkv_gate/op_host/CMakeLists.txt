add_op_to_compiled_list()
set(fused_gdn_conv_qkv_gate_depends causal_conv1d PARENT_SCOPE)

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        fused_gdn_conv_qkv_gate_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME FusedGdnConvQkvGate
    OPTIONS --cce-auto-sync=on
            -Wno-deprecated-declarations
            -Werror
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE fused_gdn_conv_qkv_gate ACLNNTYPE aclnn)
endif()
