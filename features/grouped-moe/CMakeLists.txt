# native_mmvq.cu and i8_mma.cu use the same engine-root source scope as engine.cpp.
herd_declare_feature(grouped-moe
    OPTION HERD_FEATURE_GROUPED_MOE
    DEFAULT OFF
    SUMMARY "Grouped experts, multi-row FP32/Q8_0, and HIP fused MoE decode"
    OBJECTS src/seams.cpp
    HIP_SOURCES src/grouped.hip src/decode.hip src/prefill.hip
    CUDA_SOURCES src/grouped.cu src/decode.cu src/inkling_prefill.cu src/inkling_prefill_i8.cu
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
        ${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda
    LINK_PRIVATE strata_kernels $<$<BOOL:${STRATA_ENABLE_HIP}>:strata_hip_runtime>
    HOOK_UPSTREAM_TUS src/poly/../kernels/cuda/native_mmvq.cu src/poly/../kernels/cuda/i8_mma.cu
        src/poly/engine.cpp src/poly/qwen35.cpp src/poly/kernels.cu)

if(HERD_FEATURE_GROUPED_MOE_ENABLED)
    if((NOT STRATA_ENABLE_HIP AND NOT STRATA_ENABLE_CUDA) OR
       (STRATA_ENABLE_HIP AND NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1030") OR
       NOT TARGET strata-poly OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$")
        message(FATAL_ERROR "grouped-moe requires x86-64 strata-poly on HIP gfx1030 or CUDA")
    endif()
    # Dobby needs a host-only patch pad; keep the HIP device flags intact.
    function(_herd_grouped_moe_hip_hook_file)
        set(_host_pad -Xarch_host -fpatchable-function-entry=16 -Xarch_host -fno-inline-functions
                      -Xarch_host -fcf-protection=none)
        set_property(SOURCE "${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda/native_mmvq.cu"
                            "${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda/i8_mma.cu"
                            "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu"
            DIRECTORY "${HERD_UPSTREAM_ENGINE_DIR}" PROPERTY COMPILE_OPTIONS
            ${_host_pad})
        # The quality driver builds its own copy of this translation unit.
        if(TARGET herd-sage-logits)
            set_property(SOURCE "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu"
                TARGET_DIRECTORY herd-sage-logits APPEND PROPERTY COMPILE_OPTIONS ${_host_pad})
        endif()
    endfunction()
    if(STRATA_ENABLE_HIP)
        set_source_files_properties(src/grouped.hip src/decode.hip src/prefill.hip
            tests/parity.hip tests/decode.hip tests/prefill.hip PROPERTIES LANGUAGE HIP)
        cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _herd_grouped_moe_hip_hook_file)
        target_compile_definitions(herd_feature_grouped-moe PRIVATE STRATA_USE_HIP)
    else()
        function(_herd_grouped_moe_cuda_hook_file)
            set_property(SOURCE "${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda/native_mmvq.cu"
                                "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu"
                                "${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda/iq_kernels.cu"
                                "${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda/i8_mma.cu"
                DIRECTORY "${HERD_UPSTREAM_ENGINE_DIR}" APPEND PROPERTY COMPILE_OPTIONS
                "-Xcompiler=-fpatchable-function-entry=16,-fno-inline,-fcf-protection=none")
        endfunction()
        cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _herd_grouped_moe_cuda_hook_file)
    endif()
    foreach(_pin IN ITEMS
            "src/poly/engine.cpp;9461c9bdb96c9447983f46fc00448e012e03769e99313e787f9e61c12fa86a9d"
            "src/poly/engine.hpp;c2d75b33c90bd8f81b0bc693e3702a1a86202fd2be0663ce27d1b6b839f9ba3a"
            "src/poly/qwen35.cpp;259320781479d27e4e2f0ca7106d5c636381ada92abc99263f4443db6a07d7b4"
            "src/poly/qwen35.hpp;7e2c6557175ee76dc1eb6fa1f7db5fead95da422656aa923332b0b78eac0ba98"
            "src/poly/mmq.hpp;dc99dcd950ece412c8df9e839803bb7fbf84af8951a0c1d0946b109898590bab"
            "src/poly/mmq_own.cu;989e85494745d1eaef054908504bc00b2633d554090cce4dbe0408a76e1851dc"
            "src/poly/kernels.cu;b0eb1e83b14dddcb28a1a0d38a26bafb472b058f285fdd76babb4f65d92e41df"
            "include/strata/kernels/native_mmvq.hpp;db3d86f2703f3bd67f195c04bce9e614d2510902cbbd53dfc7c91ded554cd4a7"
            "src/kernels/cuda/native_mmvq.cu;c606e036851b9ad141a0f7f42f8a5578f44b3ac9399fc98eaf4262d4bcf7b47e"
            "include/strata/kernels/iq_kernels.hpp;dad279ae81e513611cf49492729ea294bca9e65e794f805e5781c1f8fd0d2af6"
            "src/kernels/cuda/i8_mma.cu;ec155645e9eb3c45d106c1ddc42eb07471ca48dcaa2ee3ba161396dd8d06d8c9"
            "src/kernels/cuda/i8_mma.cuh;59629e18105cc97ddf1732d2a9e5ade7aaf0f1405bcf5c6054c0e0920826b5fb"
            "src/kernels/cuda/i8_expert.cuh;872e2a9239d6b16215f0f9172142115fd9c3da577515675e4ea70a7705cb0ec1"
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
        $<$<COMPILE_LANGUAGE:CXX>:-fno-access-control;-Wall;-Wextra;-Werror>)
    if(HERD_BUILD_TESTS)
        if(STRATA_ENABLE_CUDA)
            add_executable(herd-grouped-moe-test tests/parity.cu src/grouped.cu src/inkling_prefill.cu src/inkling_prefill_i8.cu)
            set_target_properties(herd-grouped-moe-test PROPERTIES CUDA_STANDARD 20)
        else()
            add_executable(herd-grouped-moe-test tests/parity.hip src/grouped.hip)
        endif()
        target_include_directories(herd-grouped-moe-test PRIVATE src ${HERD_UPSTREAM_ENGINE_DIR}/include
            ${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda)
        target_link_libraries(herd-grouped-moe-test PRIVATE strata_kernels
            $<$<BOOL:${STRATA_ENABLE_HIP}>:strata_hip_runtime>
            $<$<BOOL:${STRATA_ENABLE_CUDA}>:strata_pf_fp4>)
        add_test(NAME herd.grouped_moe COMMAND herd-grouped-moe-test)
        add_test(NAME herd.grouped_moe_lm_head COMMAND herd-grouped-moe-test --head)

        add_executable(herd-grouped-moe-lin-pair-test tests/lin_pair.cpp)
        target_include_directories(herd-grouped-moe-lin-pair-test PRIVATE src)
        target_link_libraries(herd-grouped-moe-lin-pair-test PRIVATE dobby_static)
        add_test(NAME herd.grouped_moe_lin_pair COMMAND herd-grouped-moe-lin-pair-test)

        set(_grouped_gpu_tests herd.grouped_moe herd.grouped_moe_lm_head)
        if(STRATA_ENABLE_HIP)
        set(_poly_kernels "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu")
        set_source_files_properties("${_poly_kernels}" PROPERTIES LANGUAGE HIP)
        add_executable(herd-grouped-moe-decode-test tests/decode.hip src/decode.hip src/grouped.hip "${_poly_kernels}")
        target_include_directories(herd-grouped-moe-decode-test PRIVATE src
            "${HERD_UPSTREAM_ENGINE_DIR}/include" "${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda")
        target_link_libraries(herd-grouped-moe-decode-test PRIVATE strata_kernels strata_hip_runtime roc::hipblas)
        add_test(NAME herd.grouped_moe_decode COMMAND herd-grouped-moe-decode-test)
        add_executable(herd-grouped-moe-prefill-test tests/prefill.hip src/prefill.hip)
        target_include_directories(herd-grouped-moe-prefill-test PRIVATE src ${HERD_UPSTREAM_ENGINE_DIR}/include)
        target_link_libraries(herd-grouped-moe-prefill-test PRIVATE strata_kernels strata_hip_runtime dobby_static)
        add_test(NAME herd.grouped_moe_prefill COMMAND herd-grouped-moe-prefill-test)
        list(APPEND _grouped_gpu_tests herd.grouped_moe_decode herd.grouped_moe_prefill)
        endif()
        set_tests_properties(${_grouped_gpu_tests}
            PROPERTIES LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 20)
    endif()
endif()
