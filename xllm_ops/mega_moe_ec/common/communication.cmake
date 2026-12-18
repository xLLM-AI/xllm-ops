# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Route, Scores, Slots and Experts are discovered through separate op_host
# directories. They share one checkout, one native SHMEM build and one SDK.
get_filename_component(_ec_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(CATCCOS_PATH "$ENV{CATCCOS_PATH}")
if(NOT CATCCOS_PATH)
    if(CANN_3RD_LIB_PATH)
        get_filename_component(CATCCOS_PATH "${CANN_3RD_LIB_PATH}/catccos" ABSOLUTE)
    else()
        set(CATCCOS_PATH "${_ec_root}/third_party/catccos")
    endif()
endif()
set(SHMEM_DIR "${CATCCOS_PATH}/3rdparty/shmem/install/shmem")
if(NOT "$ENV{SHMEM_HOME_PATH}" STREQUAL "")
    set(SHMEM_DIR "$ENV{SHMEM_HOME_PATH}/shmem")
endif()
set(MEGA_MOE_EC_SHMEM_LIBS libshmem.so libshmem_utils.so
    aclshmem_bootstrap_uid.so aclshmem_bootstrap_config_store.so)

get_property(_ec_prepared GLOBAL PROPERTY MEGA_MOE_EC_COMM_PREPARED)
if(_ec_prepared)
    return()
endif()

# Fetch only the two pinned submodules. CATCCOS is header-only and the EC
# kernels use xllm-ops' CATLASS, not the CATCCOS DSL toolchain.
function(_ec_init_submodule parent path marker)
    if(EXISTS "${parent}/${path}/${marker}")
        # Source archives have no Git metadata. In a Git checkout also
        # handle a clean, detached dependency left by a previous revision.
        if(NOT EXISTS "${parent}/.git" OR NOT EXISTS "${parent}/${path}/.git")
            return()
        endif()
        execute_process(COMMAND git submodule status -- "${path}" WORKING_DIRECTORY "${parent}"
                        OUTPUT_VARIABLE state RESULT_VARIABLE status)
        if(status EQUAL 0 AND state MATCHES "^ ")
            return()
        endif()
        execute_process(COMMAND git status --porcelain --ignore-submodules=all
                        WORKING_DIRECTORY "${parent}/${path}" OUTPUT_VARIABLE changes RESULT_VARIABLE status)
        execute_process(COMMAND git symbolic-ref --quiet HEAD WORKING_DIRECTORY "${parent}/${path}"
                        OUTPUT_QUIET RESULT_VARIABLE detached)
        if(NOT status EQUAL 0 OR changes OR NOT detached EQUAL 1)
            message(FATAL_ERROR "Incompatible local checkout in ${parent}/${path}. Align the submodule first.")
        endif()
    endif()
    message(STATUS "Initializing ${path} in ${parent}")
    execute_process(COMMAND git submodule update --init -- "${path}"
                    WORKING_DIRECTORY "${parent}" RESULT_VARIABLE status)
    if(NOT status EQUAL 0 OR NOT EXISTS "${parent}/${path}/${marker}")
        message(FATAL_ERROR "Failed to initialize ${parent}/${path} (git status ${status})")
    endif()
endfunction()

function(_ec_prepare_shmem)
    # User-provided checkouts and installations are always read-only.
    if(NOT "$ENV{CATCCOS_PATH}" STREQUAL "" OR
       NOT "${CATCCOS_PATH}" STREQUAL "${_ec_root}/third_party/catccos")
        return()
    endif()
    file(LOCK "${_ec_root}/build/mega_moe_ec.lock" GUARD FUNCTION TIMEOUT 900)
    _ec_init_submodule("${_ec_root}" third_party/catccos include/catccos/catccos.hpp)
    if(NOT "$ENV{SHMEM_HOME_PATH}" STREQUAL "")
        return()
    endif()
    _ec_init_submodule("${CATCCOS_PATH}" 3rdparty/shmem CMakeLists.txt)
    set(source "${CATCCOS_PATH}/3rdparty/shmem")
    set(build "${source}/build/mega_moe_ec")
    # OPP consumes device headers during configuration. Run the upstream
    # native install target before generating any kernel compile commands.
    # Unlike scripts/build.sh this can repair a partial SDK without removing
    # install/ and without building a second, standalone .run package.
    message(STATUS "Preparing SHMEM in ${SHMEM_DIR}")
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${source}" -B "${build}"
                        -DCMAKE_BUILD_TYPE=Release -DUSE_CXX11_ABI=ON
                    RESULT_VARIABLE status OUTPUT_VARIABLE log)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "SHMEM configuration failed (${status})\n${log}")
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" --build "${build}" --target install
                    RESULT_VARIABLE status OUTPUT_VARIABLE log)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "SHMEM build failed (${status})\n${log}")
    endif()
    configure_file("${source}/scripts/set_env.sh" "${source}/install/set_env.sh" COPYONLY)
endfunction()

_ec_prepare_shmem()
if(NOT EXISTS "${CATCCOS_PATH}/include/catccos/catccos.hpp")
    message(FATAL_ERROR "CATCCOS headers missing from ${CATCCOS_PATH}. Check CATCCOS_PATH.")
endif()
foreach(file IN LISTS MEGA_MOE_EC_SHMEM_LIBS)
    if(NOT EXISTS "${SHMEM_DIR}/lib/${file}")
        message(FATAL_ERROR "Missing ${SHMEM_DIR}/lib/${file}. Check SHMEM_HOME_PATH.")
    endif()
endforeach()
if(NOT EXISTS "${SHMEM_DIR}/include/shmem.h" OR NOT IS_DIRECTORY "${SHMEM_DIR}/src/device"
   OR NOT IS_DIRECTORY "${SHMEM_DIR}/src/host_device")
    message(FATAL_ERROR "Incomplete SHMEM host/device headers in ${SHMEM_DIR}. Check SHMEM_HOME_PATH.")
endif()
# A matching OPP may be reused by a separate xLLM checkout. Carry the host
# headers and bootstrap plugins with the vendor alongside libcust_opapi.
if(BUILD_OPEN_PROJECT AND NOT BUILD_OPS_RTY_KERNEL)
    install(DIRECTORY "${SHMEM_DIR}/include/" DESTINATION "${ACLNN_INC_INSTALL_DIR}/shmem")
    if("$ENV{SHMEM_HOME_PATH}" STREQUAL "")
        install(FILES "${CATCCOS_PATH}/3rdparty/shmem/LICENSE"
                      "${CATCCOS_PATH}/3rdparty/shmem/Third_Party_Open_Source_Software_Notice"
                DESTINATION "${ACLNN_INC_INSTALL_DIR}/shmem" OPTIONAL)
    endif()
    foreach(file IN LISTS MEGA_MOE_EC_SHMEM_LIBS)
        install(FILES "${SHMEM_DIR}/lib/${file}"
                DESTINATION "packages/vendors/${VENDOR_NAME}_xllm_math/op_api/lib")
    endforeach()
endif()
set_property(GLOBAL PROPERTY MEGA_MOE_EC_COMM_PREPARED TRUE)
