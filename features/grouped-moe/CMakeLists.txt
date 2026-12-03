# native_mmvq.cu is registered in the same engine-root source scope as engine.cpp.
herd_declare_feature(grouped-moe
    OPTION HERD_FEATURE_GROUPED_MOE
    DEFAULT OFF
    SUMMARY "HIP grouped expert and multi-row Q8_0 decode"
    OBJECTS src/seams.cpp src/grouped.hip
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
        ${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda
    LINK_PRIVATE strata_kernels strata_hip_runtime
    HOOK_UPSTREAM_TUS src/poly/../kernels/cuda/native_mmvq.cu src/poly/engine.cpp)

if(HERD_FEATURE_GROUPED_MOE_ENABLED)
    if(NOT STRATA_ENABLE_HIP OR NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1030" OR
       NOT TARGET strata-poly OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$")
        message(FATAL_ERROR "grouped-moe requires the canonical gfx1030 strata-poly image")
    endif()
    # The locked host entry needs its own patch pad. Do not apply GCC's
    # IPA flags or -fno-inline to the HIP device phase of native_mmvq.
    function(_herd_grouped_moe_hip_hook_file)
        set_property(SOURCE "${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda/native_mmvq.cu"
            DIRECTORY "${HERD_UPSTREAM_ENGINE_DIR}" PROPERTY COMPILE_OPTIONS
            "-Xarch_host;-fpatchable-function-entry=16;-Xarch_host;-fno-inline-functions;-Xarch_host;-fcf-protection=none")
    endfunction()
    cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _herd_grouped_moe_hip_hook_file)
    foreach(_pin IN ITEMS
            "src/poly/engine.cpp;9461c9bdb96c9447983f46fc00448e012e03769e99313e787f9e61c12fa86a9d"
            "src/poly/engine.hpp;c2d75b33c90bd8f81b0bc693e3702a1a86202fd2be0663ce27d1b6b839f9ba3a"
            "include/strata/kernels/native_mmvq.hpp;db3d86f2703f3bd67f195c04bce9e614d2510902cbbd53dfc7c91ded554cd4a7"
            "src/kernels/cuda/native_mmvq.cu;c606e036851b9ad141a0f7f42f8a5578f44b3ac9399fc98eaf4262d4bcf7b47e"
            "src/kernels/cuda/iq_kernels.cu;64d45dbc4e08ec7c919ded8753255a4bae7aec8ff0ce1ae5a44aa4ccbaf032e8")
        list(GET _pin 0 _source)
        list(GET _pin 1 _expected)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${HERD_UPSTREAM_ENGINE_DIR}/${_source}")
        file(SHA256 "${HERD_UPSTREAM_ENGINE_DIR}/${_source}" _actual)
        if(NOT _actual STREQUAL _expected)
            message(FATAL_ERROR "grouped-moe: upstream ${_source} changed; re-audit the dispatch and reduction order")
        endif()
    endforeach()
    target_compile_options(herd_feature_grouped-moe PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-fno-access-control> -Wall -Wextra -Werror)
    if(HERD_BUILD_TESTS)
        add_executable(herd-grouped-moe-test tests/parity.hip src/grouped.hip)
        target_include_directories(herd-grouped-moe-test PRIVATE src ${HERD_UPSTREAM_ENGINE_DIR}/include
            ${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda)
        target_link_libraries(herd-grouped-moe-test PRIVATE strata_kernels strata_hip_runtime)
        add_test(NAME herd.grouped_moe COMMAND herd-grouped-moe-test)
        add_test(NAME herd.grouped_moe_lm_head COMMAND herd-grouped-moe-test --head)
        set_tests_properties(herd.grouped_moe herd.grouped_moe_lm_head
            PROPERTIES LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 20)
    endif()
endif()
