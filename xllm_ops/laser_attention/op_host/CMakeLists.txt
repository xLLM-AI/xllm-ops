add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
   target_sources(op_host_aclnn PRIVATE
        laser_attention_def.cpp
   )
endif()

add_ops_compile_options(
        OP_NAME LaserAttention
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
                -fpermissive
)

# Ascend950 (arch35 / DAV_3510): the native CV kernel talks UB->L1 through the
# SSBUF channel and uses the dedicated tiling key 3510 (the _3510 tiling class
# is registered per unit). Same pattern as cross_attention.
if("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    add_ops_compile_options(
        OP_NAME LaserAttention
        COMPUTE_UNIT ascend950
        OPTIONS -DENABLE_CV_COMM_VIA_SSBUF=true
    )
    if(ADD_OPS_COMPILE_OPTION_V2)
        add_ops_compile_options(
            OP_NAME LaserAttention
            COMPUTE_UNIT ascend950
            OPTIONS --tiling_key=3510
        )
    else()
        add_ops_tiling_keys(
            OP_NAME LaserAttention
            COMPUTE_UNIT ascend950
            TILING_KEYS 3510
        )
    endif()
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE laser_attention ACLNNTYPE aclnn)
    # The arch35 host tiling source is not covered by the add_modules_sources
    # GLOB (same as cross_attention). It is collected for every unit because
    # laser_attention_tiling.cpp references the Ascend950 routing entry at
    # runtime; excluding it on A2/A3 would break the tiling library link.
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/arch35/laser_attention_tiling_arch35.cpp)
endif()
