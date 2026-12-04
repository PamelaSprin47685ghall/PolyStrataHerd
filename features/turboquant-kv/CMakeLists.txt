set(_tq_kernels src/turbo3.hip src/turbo4.hip src/attention.hip
    src/attention_overhaul.hip src/saw4.hip src/vmm_kv_plane.hip)
set(_tq_hooks src/poly/qwen35.cpp src/poly/engine.cpp)
if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
    set(_tq_runtime CUDA::cudart CUDA::cuda_driver)
    list(APPEND _tq_hooks src/poly/inkling2.cpp src/poly/inkling2.cu)
else()
    set(_tq_runtime strata_hip_runtime)
endif()
herd_declare_feature(turboquant-kv
    OPTION HERD_FEATURE_TURBOQUANT_KV
    DEFAULT OFF
    SUMMARY "Compressed KV cache and long-context attention"
    HIP_SOURCES src/seams.cpp ${_tq_kernels} src/bfla_prefill.hip src/hachi_attention.hip
    CUDA_SOURCES src/seams_cuda.cpp src/ink_kv_attention.cu
                 src/bfla_prefill.cu src/hachi_attention.cu src/bfla_ink.cu src/hachi_ink.cu ${_tq_kernels}
    PRIVATE_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
                         ${CMAKE_SOURCE_DIR}/features/kv-runtime/include
                         ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
                         ${HERD_UPSTREAM_ENGINE_DIR}/include
    LINK_PRIVATE ${_tq_runtime}
    HOOK_UPSTREAM_TUS ${_tq_hooks})

if(HERD_FEATURE_TURBOQUANT_KV_ENABLED AND STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
    set_source_files_properties(${_tq_kernels} PROPERTIES LANGUAGE CUDA)
    target_compile_options(herd_feature_turboquant-kv PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-access-control>)
    set_target_properties(herd_feature_turboquant-kv PROPERTIES CXX_STANDARD 20 CUDA_STANDARD 20)
    if(HERD_BUILD_TESTS)
        add_executable(herd-ink-kv-attention-test tests/ink_kv_attention_test.cu
            src/ink_kv_attention.cu src/bfla_ink.cu src/hachi_ink.cu src/vmm_kv_plane.hip
            src/turbo3.hip src/turbo4.hip src/saw4.hip)
        target_include_directories(herd-ink-kv-attention-test PRIVATE include
            ${CMAKE_SOURCE_DIR}/features/kv-runtime/include
            ${HERD_UPSTREAM_ENGINE_DIR}/src/poly ${HERD_UPSTREAM_ENGINE_DIR}/include)
        target_link_libraries(herd-ink-kv-attention-test PRIVATE CUDA::cudart CUDA::cuda_driver)
        set_target_properties(herd-ink-kv-attention-test PROPERTIES CUDA_STANDARD 20)
        add_test(NAME herd.ink_kv_attention COMMAND herd-ink-kv-attention-test)
    endif()
elseif(HERD_FEATURE_TURBOQUANT_KV_ENABLED)
    if(NOT STRATA_ENABLE_HIP OR NOT TARGET strata-poly)
        message(FATAL_ERROR "turboquant-kv requires the HIP strata-poly target")
    endif()
    target_compile_options(herd_feature_turboquant-kv PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-access-control>)
    set_target_properties(herd_feature_turboquant-kv PROPERTIES CXX_STANDARD 20 HIP_STANDARD 17)
    set_source_files_properties(src/turbo3.hip src/turbo4.hip src/attention.hip
    src/attention_overhaul.hip src/saw4.hip src/bfla_prefill.hip src/hachi_attention.hip
    src/vmm_kv_plane.hip PROPERTIES LANGUAGE HIP)
    if(HERD_BUILD_TESTS)
        # Diagnostic hooks are absent from production feature builds.
        target_compile_definitions(herd_feature_turboquant-kv PRIVATE HERD_TURBOQUANT_TEST_DIAGNOSTICS=1)
        add_executable(herd-turbo3-codec-test tests/turbo3_codec_test.cpp src/turbo3.hip)
        target_include_directories(herd-turbo3-codec-test PRIVATE include tests ${CMAKE_SOURCE_DIR}/features/kv-runtime/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly)
        target_link_libraries(herd-turbo3-codec-test PRIVATE hip::host)
        target_compile_definitions(herd-turbo3-codec-test PRIVATE HERD_TURBOQUANT_TEST_DIAGNOSTICS=1)
        add_test(NAME herd.turbo3_codec COMMAND herd-turbo3-codec-test)
        # Turbo4 K codec: 66-byte blocks, low nibble first, and the analysis operator's
        # inner-product invariance.  Expectations come from the CPU oracle only.
        add_executable(herd-turbo4-codec-test tests/turbo4_codec_test.cpp src/turbo4.hip)
        target_include_directories(herd-turbo4-codec-test PRIVATE include tests ${CMAKE_SOURCE_DIR}/features/kv-runtime/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly)
        target_link_libraries(herd-turbo4-codec-test PRIVATE hip::host)
        target_compile_definitions(herd-turbo4-codec-test PRIVATE HERD_TURBOQUANT_TEST_DIAGNOSTICS=1)
        add_test(NAME herd.turbo4_codec COMMAND herd-turbo4-codec-test)
        # SAW-K4V4: 132 bytes per physical head per plane, H128/G128 rotation and
        # scaling, and reserved nibble 0x8 rejection against a CPU oracle.
        add_executable(herd-saw4-codec-test tests/saw4_codec_test.cpp src/saw4.hip)
        target_include_directories(herd-saw4-codec-test PRIVATE include tests ${CMAKE_SOURCE_DIR}/features/kv-runtime/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly)
        target_link_libraries(herd-saw4-codec-test PRIVATE hip::host)
        target_compile_definitions(herd-saw4-codec-test PRIVATE HERD_TURBOQUANT_TEST_DIAGNOSTICS=1)
        add_test(NAME herd.saw4_codec COMMAND herd-saw4-codec-test)
        # BFLA compact index: causal and mandatory support, partial updates, and
        # non-finite fallback. No model file or engine state.
        add_executable(herd-bfla-prefill-test tests/bfla_prefill_test.cpp src/bfla_prefill.hip)
        target_include_directories(herd-bfla-prefill-test PRIVATE include tests ${CMAKE_SOURCE_DIR}/features/kv-runtime/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly)
        target_link_libraries(herd-bfla-prefill-test PRIVATE hip::host)
        add_test(NAME herd.bfla_prefill COMMAND herd-bfla-prefill-test)
        # HachiWare: sparse-retained decode must equal dense over kept blocks + sink + recent,
        # for SAW and Turbo4 caches. CPU-oracle expectations only; carries the full attention
        # overhaul so it can reuse attend_prefill_turbo3's KeySpan path.
        add_executable(herd-hachi-attention-test tests/hachi_attention_test.cpp src/hachi_attention.hip
    src/attention_overhaul.hip src/turbo3.hip src/turbo4.hip src/saw4.hip src/vmm_kv_plane.hip)
        target_include_directories(herd-hachi-attention-test PRIVATE include tests ${CMAKE_SOURCE_DIR}/features/kv-runtime/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly)
        target_link_libraries(herd-hachi-attention-test PRIVATE hip::host)
        add_test(NAME herd.hachi_attention COMMAND herd-hachi-attention-test)
        # L2 HIP VMM sparse KV plane: 64 KiB hole-punching, survivor bit-exactness,
        # mapped-only copy, remap after punch, and zero-leak cleanup.
        add_executable(herd-vmm-kv-plane-test tests/vmm_kv_plane_test.cpp src/vmm_kv_plane.hip)
        target_include_directories(herd-vmm-kv-plane-test PRIVATE include tests ${CMAKE_SOURCE_DIR}/features/kv-runtime/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly)
        target_link_libraries(herd-vmm-kv-plane-test PRIVATE hip::host)
        add_test(NAME herd.vmm_kv_plane COMMAND herd-vmm-kv-plane-test)
        # attention_overhaul.hip now calls herd::turbo4::rotate_query and the herd::saw4
        # store/rotate/attention, so every target that compiles it must also compile
        # src/turbo4.hip and src/saw4.hip.
        add_executable(herd-turbo3-attention-test tests/turbo3_attention_test.cpp src/attention.hip
    src/attention_overhaul.hip src/turbo3.hip src/turbo4.hip src/saw4.hip)
        target_include_directories(herd-turbo3-attention-test PRIVATE include tests ${CMAKE_SOURCE_DIR}/features/kv-runtime/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly)
        target_link_libraries(herd-turbo3-attention-test PRIVATE hip::host)
        target_compile_definitions(herd-turbo3-attention-test PRIVATE HERD_TURBOQUANT_TEST_DIAGNOSTICS=1)
        add_test(NAME herd.turbo3_attention COMMAND herd-turbo3-attention-test)
        # Overhaul contract: split Q8_0 K + Turbo3 V, GEMM prefill with one
        # deferred inverse rotation, batched multi-sequence decode, and the
        # single-launch multi-sequence V store. Expectations come from the
        # CPU float64 oracle only; no model file and no engine state.
        add_executable(herd-turbo3-overhaul-test tests/turbo3_overhaul_test.cpp src/attention.hip
    src/attention_overhaul.hip src/turbo3.hip src/turbo4.hip src/saw4.hip)
        target_include_directories(herd-turbo3-overhaul-test PRIVATE include tests ${CMAKE_SOURCE_DIR}/features/kv-runtime/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly)
        target_link_libraries(herd-turbo3-overhaul-test PRIVATE hip::host)
        target_compile_definitions(herd-turbo3-overhaul-test PRIVATE HERD_TURBOQUANT_TEST_DIAGNOSTICS=1)
        add_test(NAME herd.turbo3_overhaul COMMAND herd-turbo3-overhaul-test)
        target_sources(herd-hachi-attention-test PRIVATE tests/multislot_test.cpp)
        add_test(NAME herd.tq_multislot COMMAND herd-hachi-attention-test --check-multislot)
        add_test(NAME herd.hachi_pair COMMAND herd-hachi-attention-test --pair-check)
        set_tests_properties(
            herd.hachi_pair herd.tq_multislot herd.turbo3_codec herd.turbo4_codec herd.saw4_codec herd.bfla_prefill
            herd.hachi_attention herd.vmm_kv_plane herd.turbo3_attention herd.turbo3_overhaul
            PROPERTIES LABELS gpu RESOURCE_LOCK gpu)

        # Model-dependent numerical diagnostic; kept out of ctest because it
        # needs an external GGUF and several minutes of GPU model loading.
        get_target_property(_poly_sources strata-poly SOURCES)
        set(_quality_engine_sources)
        foreach(_source IN LISTS _poly_sources)
            if(NOT _source STREQUAL "src/poly/main.cpp")
                list(APPEND _quality_engine_sources "${HERD_UPSTREAM_ENGINE_DIR}/${_source}")
            endif()
        endforeach()
        set_source_files_properties(
            ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu
            ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels_dsv4.cu
            ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/inkling2.cu
            PROPERTIES LANGUAGE HIP)
        add_executable(herd-sage-logits tests/sage_logits.cpp ${_quality_engine_sources})
        # The private C++ engine objects need the same Dobby entry layout as
        # the service. In particular, CET must not precede the lin_pair pad.
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$" AND NOT MSVC)
            target_compile_options(herd-sage-logits PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fcf-protection=none>)
        endif()
        set_source_files_properties(
            ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/engine.cpp
            ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/qwen35.cpp
            PROPERTIES COMPILE_OPTIONS "-fno-inline;-fpatchable-function-entry=16")
        target_include_directories(herd-sage-logits PRIVATE ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
                                                          ${HERD_UPSTREAM_ENGINE_DIR}/include)
        target_link_libraries(herd-sage-logits PRIVATE strata_poly_mmq strata_kernels strata_spec strata_quant
                                                      roc::hipblas strata_hip_runtime Threads::Threads)
        if(hipblas_VERSION VERSION_LESS "1.0")
            find_package(rocblas CONFIG REQUIRED)
            target_link_libraries(herd-sage-logits PRIVATE roc::rocblas)
        endif()

        # Explicit model-dependent diagnostic: not registered with ctest and
        # never linked into the production binary. It needs a free GPU.
        add_executable(herd-dflash2-capture-test
            ${CMAKE_SOURCE_DIR}/features/dflash2/taps/tests/engine_capture_test.cpp
            ${CMAKE_SOURCE_DIR}/features/dflash2/taps/src/engine_capture.cpp
            ${CMAKE_SOURCE_DIR}/features/dflash2/taps/src/taps.hip
            ${_quality_engine_sources})
        target_compile_options(herd-dflash2-capture-test PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-access-control>)
        target_include_directories(herd-dflash2-capture-test PRIVATE
            ${CMAKE_SOURCE_DIR}/features/dflash2/taps/include
            ${HERD_UPSTREAM_ENGINE_DIR}/src/poly ${HERD_UPSTREAM_ENGINE_DIR}/include)
        target_link_libraries(herd-dflash2-capture-test PRIVATE
            strata_poly_mmq strata_kernels strata_spec strata_quant
            roc::hipblas strata_hip_runtime Threads::Threads)
        if(hipblas_VERSION VERSION_LESS "1.0")
            target_link_libraries(herd-dflash2-capture-test PRIVATE roc::rocblas)
        endif()

        # Isolated one-window DFlash2 diagnostic; never linked to the service.
        set(_df ${CMAKE_SOURCE_DIR}/features/dflash2)
        add_executable(herd-dflash2-integrated-test
            ${_df}/taps/tests/integrated_test.cpp
            ${_df}/taps/src/engine_capture.cpp ${_df}/taps/src/taps.hip
            ${_df}/loader/src/loader.cpp ${_df}/selector/src/selector.cpp
            ${_df}/driver/src/window_driver.cpp ${_df}/driver/src/engine_window.cpp
            ${_df}/forward/model/src/model.cpp ${_df}/forward/model/src/gguf_weights.cpp
            ${_df}/forward/model/src/gguf_provider.cpp ${_df}/forward/model/src/context_gpu.cpp
            ${_df}/forward/model/src/forward_gpu.cpp ${_df}/forward/model/src/draft_output.cpp
            ${_df}/forward/model/src/proposal.cpp ${_df}/forward/model/src/proposal_gpu.cpp
            ${_df}/forward/projection/src/projection.cpp
            ${_df}/forward/conv/src/dynamic_conv.cpp ${_df}/forward/conv/src/dynamic_conv_gpu.hip
            ${_df}/forward/attention/src/attention.cpp ${_df}/forward/attention/src/attention_gpu.hip
            ${_df}/forward/elementwise/src/elementwise.hip ${_quality_engine_sources})
        set_source_files_properties(${_df}/forward/projection/src/projection.cpp PROPERTIES LANGUAGE HIP)
        target_compile_options(herd-dflash2-integrated-test PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-access-control>)
        target_compile_features(herd-dflash2-integrated-test PRIVATE cxx_std_20)
        target_include_directories(herd-dflash2-integrated-test PRIVATE
            ${_df}/taps/include ${_df}/loader/include ${_df}/selector/include ${_df}/driver/include
            ${_df}/forward/model/include ${_df}/forward/projection/include ${_df}/forward/conv/include
            ${_df}/forward/attention/include ${_df}/forward/elementwise/include
            ${HERD_UPSTREAM_ENGINE_DIR}/src/poly ${HERD_UPSTREAM_ENGINE_DIR}/include)
        target_link_libraries(herd-dflash2-integrated-test PRIVATE
            strata_poly_mmq strata_kernels strata_spec strata_quant
            roc::hipblas strata_hip_runtime Threads::Threads)
        if(hipblas_VERSION VERSION_LESS "1.0")
            target_link_libraries(herd-dflash2-integrated-test PRIVATE roc::rocblas)
        endif()
    endif()
endif()
