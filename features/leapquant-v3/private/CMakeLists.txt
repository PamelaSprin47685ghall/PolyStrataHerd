# Explicit private non-serving target. No core registrar or feature objects.
get_target_property(_leap_sources strata-poly SOURCES)
set(_leap_engine)
foreach(_src IN LISTS _leap_sources)
    if(NOT _src STREQUAL "src/poly/main.cpp")
        list(APPEND _leap_engine "${HERD_UPSTREAM_ENGINE_DIR}/${_src}")
    endif()
endforeach()
set_source_files_properties(
    "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu"
    "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels_dsv4.cu"
    "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/inkling2.cu" PROPERTIES LANGUAGE HIP)
set(_leap_hook_flags -fno-inline -fpatchable-function-entry=16 -fcf-protection=none)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND _leap_hook_flags -fno-ipa-cp -fno-ipa-sra -fno-ipa-icf)
endif()
set_source_files_properties("${HERD_UPSTREAM_ENGINE_DIR}/src/poly/qwen35.cpp"
    PROPERTIES COMPILE_OPTIONS "${_leap_hook_flags}")
set_source_files_properties(gdn_pair_replay_main.cpp qwen35_gdn_pair_tracepoint.cpp
    PROPERTIES COMPILE_OPTIONS "-fno-access-control")
add_executable(herd-leap-gdn-pair-replay EXCLUDE_FROM_ALL
    gdn_pair_replay_main.cpp qwen35_gdn_pair_tracepoint.cpp ${_leap_engine})
target_compile_features(herd-leap-gdn-pair-replay PRIVATE cxx_std_20)
target_include_directories(herd-leap-gdn-pair-replay PRIVATE "../include" "../../kv-runtime/p1-trace"
    "${HERD_UPSTREAM_ENGINE_DIR}/src/poly" "${HERD_UPSTREAM_ENGINE_DIR}/include")
target_link_libraries(herd-leap-gdn-pair-replay PRIVATE strata_poly_mmq strata_kernels
    strata_spec strata_quant roc::hipblas strata_hip_runtime Threads::Threads dobby_static ${CMAKE_DL_LIBS})
if(hipblas_VERSION VERSION_LESS "1.0")
    find_package(rocblas CONFIG REQUIRED)
    target_link_libraries(herd-leap-gdn-pair-replay PRIVATE roc::rocblas)
endif()
