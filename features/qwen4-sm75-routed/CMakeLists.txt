if(NOT STRATA_ENABLE_CUDA OR NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "75"
   OR NOT STRATA_GEOMETRY STREQUAL "q4_lite" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$"
   OR NOT TARGET strata OR STRATA_BUILD_POLY OR NOT HERD_ATTACH_SEAMS)
    herd_declare_unavailable_feature(qwen4-sm75-routed "this build" "requires attached x86-64 CUDA sm_75 Q4-lite strata without strata-poly")
    return()
endif()

herd_declare_feature(qwen4-sm75-routed
    OPTION HERD_FEATURE_QWEN4_SM75_ROUTED
    DEFAULT OFF
    SUMMARY "Fused routed expert decode for SM75 Qwen4 Q4-lite"
    PRIVATE_IMAGE
    OBJECTS src/seams.cpp
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/include
    HOOK_UPSTREAM_TUS src/kernels/cuda/iq_kernels.cu)

if(HERD_FEATURE_QWEN4_SM75_ROUTED_ENABLED)
    foreach(_pin IN ITEMS
            "include/strata/kernels/iq_kernels.hpp;9867504f0fa4865feccf71f968fdd3db8b287df67b01d7b034e862e40bc9168f"
            "src/kernels/cuda/iq_kernels.cu;e6e2654abb602de3b03303a3fb57350e9ff618ba2f6dfb0db7344d90a8650b19")
        list(GET _pin 0 _source)
        list(GET _pin 1 _expected)
        set(_file "${HERD_UPSTREAM_ENGINE_DIR}/${_source}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_file}")
        file(SHA256 "${_file}" _actual)
        if(NOT _actual STREQUAL _expected)
            message(FATAL_ERROR "qwen4-sm75-routed: upstream ${_source} changed; re-audit the routed launch ABI")
        endif()
    endforeach()
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(herd_feature_qwen4-sm75-routed PRIVATE CUDA::cudart)
endif()
