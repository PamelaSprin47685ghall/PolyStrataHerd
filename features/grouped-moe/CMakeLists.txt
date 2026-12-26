# native_mmvq.cu and i8_mma.cu use the same engine-root source scope as engine.cpp.
herd_declare_feature(grouped-moe
    OPTION HERD_FEATURE_GROUPED_MOE
    DEFAULT OFF
    SUMMARY "Grouped experts, fused routing and batched products on HIP and CUDA"
    OBJECTS src/seams.cpp
    HIP_SOURCES src/grouped.hip src/decode.hip src/prefill.hip
        src/rocm_qsa_topk.hip src/rocm_qsa_attend.hip src/rocm_tp3_qsa_pair.hip
        src/rocm_gdn_r4.hip src/rocm_gdn_r4_front.hip src/rocm_gdn_r4_pack.hip
        src/imma_repack.hip src/imma_u4_experts.hip src/imma_gr_u4_asym.hip src/musa_sym_tp2.hip src/musa_sym_pp.hip src/musa_sym_tp3.hip
    CUDA_SOURCES src/grouped.cu src/decode.cu src/inkling_prefill.cu src/inkling_prefill_i8.cu
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
        ${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda
        ${CMAKE_SOURCE_DIR}/features/batch-copy-draft/src
    LINK_PRIVATE strata_kernels $<$<BOOL:${STRATA_ENABLE_HIP}>:strata_hip_runtime>
    HOOK_UPSTREAM_TUS src/poly/../kernels/cuda/native_mmvq.cu src/poly/../kernels/cuda/i8_mma.cu
        src/poly/engine.cpp src/poly/qwen35.cpp src/poly/qwen4.cpp src/poly/qwen4.cu src/poly/inkling2.cpp src/poly/kernels.cu)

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
                            "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/qwen4.cu"
            DIRECTORY "${HERD_UPSTREAM_ENGINE_DIR}" PROPERTY COMPILE_OPTIONS
            ${_host_pad})
        # The quality driver builds its own copy of this translation unit.
        if(TARGET herd-sage-logits)
            set_property(SOURCE "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu"
                                "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/qwen4.cu"
                TARGET_DIRECTORY herd-sage-logits APPEND PROPERTY COMPILE_OPTIONS ${_host_pad})
        endif()
    endfunction()
    if(STRATA_ENABLE_HIP)
        set_source_files_properties(src/grouped.hip src/decode.hip src/prefill.hip
            src/rocm_qsa_topk.hip src/rocm_qsa_attend.hip src/rocm_tp3_qsa_pair.hip
            src/rocm_gdn_r4.hip src/rocm_gdn_r4_front.hip src/rocm_gdn_r4_pack.hip
            src/imma_repack.hip src/imma_u4_experts.hip src/imma_gr_u4_asym.hip src/musa_sym_tp2.hip src/musa_sym_pp.hip src/musa_sym_tp3.hip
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
            "src/poly/engine.cpp;bfc71ec35f895b90acbbe5edef4feba1fca10c80622c01db4fc3ebe797933071"
            "src/poly/engine.hpp;0e2d5c4a75306e66eae51c20c29536cbd6768db2caadf5c94b93056c5a56e099"
            "src/poly/qwen35.cpp;7bf755ca17e1bb3c7cbb6920acd471a58aee75c6ce9b3e1c4ca291c1e6060cef"
            "src/poly/qwen35.hpp;fa78b2388c9a475cb0cde2eeed5598e18070f9d1a590ddbf65bca5f136cb15b7"
            "src/poly/qwen4.cpp;0932fa69c6e700c442a021a60bd06d22188d24c7af18798461a651942fd2e323"
            "src/poly/qwen4.hpp;d762d1753e119589b553979cb761e88bb2c3d8ba3ac4ec42e6677768c80850a6"
            "src/poly/qwen4.cu;ca0837d3f0c479141c02a76e5dd371a62ef98431d6b49697610122ba7433f7d9"
            "src/poly/qwen4_kernels.hpp;a8afa7c31690370425a8e932e1454d63ee06b75f059511d50fd912be9dd001a4"
            "src/poly/inkling2.cpp;813ca6b65fe372aa81f5c0bb25eeb2d29d1be074d2632720a6db8077c1cbe239"
            "src/poly/inkling2.hpp;b19c53dd3588627f9fdf0f63d836cb558fb1111cee82bfe3ed36f8cea8f080fd"
            "src/poly/mmq.hpp;dc99dcd950ece412c8df9e839803bb7fbf84af8951a0c1d0946b109898590bab"
            "src/poly/mmq_own.cu;d4890b9ca43425b7073964f0c03d08ef878140f21235c9995ce7635463d5574f"
            "src/poly/kernels.cu;0e911bf0cd949a94d45e3b442234676691ddb3caae1b64e4005d8d1ed2b7aaaf"
            "include/strata/kernels/native_mmvq.hpp;db3d86f2703f3bd67f195c04bce9e614d2510902cbbd53dfc7c91ded554cd4a7"
            "src/kernels/cuda/native_mmvq.cu;c8d657600af31ae53207eb46c07f235aea7cefe56b668088aca4e5376e4e99c4"
            "include/strata/kernels/iq_kernels.hpp;9867504f0fa4865feccf71f968fdd3db8b287df67b01d7b034e862e40bc9168f"
            "src/kernels/cuda/i8_mma.cu;cf119e0efd289507e22309d834beddbd0439f4c16279585405c3b51f228f6a1a"
            "src/kernels/cuda/i8_mma.cuh;b56b0475461e11903cc6d314eb7d41af9777c82c45e298d1998964cc5b179982"
            "src/kernels/cuda/i8_expert.cuh;872e2a9239d6b16215f0f9172142115fd9c3da577515675e4ea70a7705cb0ec1"
            "src/kernels/cuda/iq_kernels.cu;e6e2654abb602de3b03303a3fb57350e9ff618ba2f6dfb0db7344d90a8650b19")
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
            add_executable(herd-grouped-moe-test tests/parity.cu src/grouped.cu src/decode.cu src/inkling_prefill.cu src/inkling_prefill_i8.cu)
            set_target_properties(herd-grouped-moe-test PROPERTIES CUDA_STANDARD 20)
            add_executable(herd-grouped-moe-lm-head-test tests/lm_head.cu src/grouped.cu
                "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/inkling2.cu" "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu")
            set_target_properties(herd-grouped-moe-lm-head-test PROPERTIES CUDA_STANDARD 20)
            target_include_directories(herd-grouped-moe-lm-head-test PRIVATE src
                "${HERD_UPSTREAM_ENGINE_DIR}/include" "${HERD_UPSTREAM_ENGINE_DIR}/src/poly"
                "${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda")
            target_link_libraries(herd-grouped-moe-lm-head-test PRIVATE strata_kernels strata_poly_mmq strata_quant CUDA::cublas)
        else()
            add_executable(herd-grouped-moe-test tests/parity.hip src/grouped.hip src/decode.hip)
        endif()
        target_include_directories(herd-grouped-moe-test PRIVATE src ${HERD_UPSTREAM_ENGINE_DIR}/include
            ${HERD_UPSTREAM_ENGINE_DIR}/src/kernels/cuda)
        target_link_libraries(herd-grouped-moe-test PRIVATE strata_kernels
            $<$<BOOL:${STRATA_ENABLE_HIP}>:strata_hip_runtime>
            $<$<BOOL:${STRATA_ENABLE_CUDA}>:strata_pf_fp4>)
        add_test(NAME herd.grouped_moe COMMAND herd-grouped-moe-test)
        if(STRATA_ENABLE_CUDA)
            add_test(NAME herd.grouped_moe_lm_head COMMAND herd-grouped-moe-lm-head-test)
        else()
            add_test(NAME herd.grouped_moe_lm_head COMMAND herd-grouped-moe-test --head)
        endif()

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
        if(TARGET strata-poly)
            find_package(Python3 REQUIRED COMPONENTS Interpreter)
            add_test(NAME herd.grouped_direct_bench_audit_self COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/direct_bench_audit.py --self-test)
            if(STRATA_ENABLE_CUDA)
                add_test(NAME herd.cross_model_matrix COMMAND ${Python3_EXECUTABLE} -B
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/cross_model_matrix_test.py
                    $<TARGET_FILE:strata-poly> --suite all)
                set_tests_properties(herd.cross_model_matrix PROPERTIES
                    LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 900)
            endif()
        endif()
    endif()
endif()

if(HERD_BUILD_TESTS)
    add_executable(herd-rocm-tp3-draft-commit-test tests/rocm_tp3_draft_commit_test.cpp)
    target_include_directories(herd-rocm-tp3-draft-commit-test PRIVATE src)
    target_compile_features(herd-rocm-tp3-draft-commit-test PRIVATE cxx_std_17)
    target_compile_options(herd-rocm-tp3-draft-commit-test PRIVATE -Wall -Wextra -Werror)
    add_test(NAME herd.rocm_tp3_draft_commit COMMAND herd-rocm-tp3-draft-commit-test)

    add_executable(herd-rocm-tp3-r8-slice-test tests/rocm_tp3_r8_slice_test.cpp)
    target_include_directories(herd-rocm-tp3-r8-slice-test PRIVATE src)
    target_compile_features(herd-rocm-tp3-r8-slice-test PRIVATE cxx_std_17)
    target_compile_options(herd-rocm-tp3-r8-slice-test PRIVATE -Wall -Wextra -Werror)
    add_test(NAME herd.rocm_tp3_r8_slice COMMAND herd-rocm-tp3-r8-slice-test)
endif()
