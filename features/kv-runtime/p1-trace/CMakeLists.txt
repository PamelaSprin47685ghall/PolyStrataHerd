# Private diagnostic image only. No cache provider.
herd_declare_feature(kv-p1-trace
    OPTION HERD_FEATURE_KV_P1_TRACE DEFAULT OFF
    SUMMARY "Private native attention call and packed-cache diagnostics"
    OBJECTS trace.cpp
    PRIVATE_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/../include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly ${HERD_UPSTREAM_ENGINE_DIR}/include
    LINK_PRIVATE strata_hip_runtime
    HOOK_UPSTREAM_TUS src/poly/qwen35.cpp src/poly/engine.cpp)
if(HERD_FEATURE_KV_P1_TRACE_ENABLED)
    target_compile_options(herd_feature_kv-p1-trace PRIVATE -fno-access-control)
    target_link_options(strata-poly PRIVATE LINKER:--wrap=main)
endif()

if(HERD_FEATURE_KV_P1_TRACE_ENABLED)
    # Shadow code is reachable only through the private image, not the product's
    # default build or service selectors.
    set(saw_root "${CMAKE_CURRENT_SOURCE_DIR}/../../saw-int4")
    target_sources(herd_feature_kv-p1-trace PRIVATE
        "${saw_root}/src/codec.cpp" "${saw_root}/src/attention.cpp"
        "${saw_root}/src/gpu.hip" "${saw_root}/src/fine_key_gpu.hip" dense_q8_key.hip)
    set_source_files_properties("${saw_root}/src/gpu.hip" "${saw_root}/src/fine_key_gpu.hip" dense_q8_key.hip
        PROPERTIES LANGUAGE HIP)
    target_include_directories(herd_feature_kv-p1-trace PRIVATE "${saw_root}/include")
    set_target_properties(herd_feature_kv-p1-trace PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED YES)

    if(BUILD_TESTING OR HERD_BUILD_TESTS)
        set_source_files_properties(dense_q8_key_gpu_test.hip PROPERTIES LANGUAGE HIP)
        add_executable(herd-p1-dense-q8-hip-test dense_q8_key_gpu_test.hip dense_q8_key.hip)
        target_include_directories(herd-p1-dense-q8-hip-test PRIVATE "${saw_root}/include")
        set_target_properties(herd-p1-dense-q8-hip-test PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED YES)
        add_test(NAME herd.p1_dense_q8_hip COMMAND herd-p1-dense-q8-hip-test)
        set_tests_properties(herd.p1_dense_q8_hip PROPERTIES LABELS gpu)
    endif()
endif()

if(HERD_FEATURE_KV_P1_TRACE_ENABLED)
    get_target_property(_p1_sources strata-poly SOURCES)
    set(_p1_engine)
    foreach(_source IN LISTS _p1_sources)
        if(NOT _source STREQUAL "src/poly/main.cpp")
            list(APPEND _p1_engine "${HERD_UPSTREAM_ENGINE_DIR}/${_source}")
        endif()
    endforeach()
    set_source_files_properties(
        ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu
        ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels_dsv4.cu
        ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/inkling2.cu PROPERTIES LANGUAGE HIP)
    set_source_files_properties(
        ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/engine.cpp
        ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/qwen35.cpp
        PROPERTIES COMPILE_OPTIONS "-fno-inline;-fpatchable-function-entry=16")
    add_executable(herd-p1-sage-logits EXCLUDE_FROM_ALL logits_main.cpp ${_p1_engine})
    target_include_directories(herd-p1-sage-logits PRIVATE "../include"
        "${HERD_UPSTREAM_ENGINE_DIR}/src/poly" "${HERD_UPSTREAM_ENGINE_DIR}/include")
    target_link_libraries(herd-p1-sage-logits PRIVATE strata_poly_mmq strata_kernels strata_spec strata_quant
        roc::hipblas strata_hip_runtime Threads::Threads)
    if(hipblas_VERSION VERSION_LESS "1.0")
        find_package(rocblas CONFIG REQUIRED)
        target_link_libraries(herd-p1-sage-logits PRIVATE roc::rocblas)
    endif()
    target_link_options(herd-p1-sage-logits PRIVATE LINKER:--wrap=main)
    herd_attach_features(herd-p1-sage-logits MODULES kv-p1-trace)

    # Native-only offline baseline. Deliberately no module objects, Dobby
    # attach, main wrapper, owner or serving path. Excluded from normal builds.
    add_executable(herd-p1-native-q8-logits EXCLUDE_FROM_ALL native_long_main.cpp ${_p1_engine})
    set_source_files_properties(native_long_main.cpp PROPERTIES COMPILE_OPTIONS "-fno-access-control")
    target_include_directories(herd-p1-native-q8-logits PRIVATE "../include"
        "${HERD_UPSTREAM_ENGINE_DIR}/src/poly" "${HERD_UPSTREAM_ENGINE_DIR}/include")
    target_link_libraries(herd-p1-native-q8-logits PRIVATE strata_poly_mmq strata_kernels strata_spec strata_quant
        roc::hipblas strata_hip_runtime Threads::Threads)
    if(hipblas_VERSION VERSION_LESS "1.0")
        target_link_libraries(herd-p1-native-q8-logits PRIVATE roc::rocblas)
    endif()
endif()
