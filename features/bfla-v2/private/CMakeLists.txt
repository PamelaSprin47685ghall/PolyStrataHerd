# Isolated research executable. No core registrar, module objects or server.
get_target_property(_bfla_sources strata-poly SOURCES)
set(_bfla_engine)
foreach(_source IN LISTS _bfla_sources)
    if(NOT _source STREQUAL "src/poly/main.cpp")
        list(APPEND _bfla_engine "${HERD_UPSTREAM_ENGINE_DIR}/${_source}")
    endif()
endforeach()
set_source_files_properties(
    ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu
    ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels_dsv4.cu
    ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/inkling2.cu PROPERTIES LANGUAGE HIP)
set(_bfla_hook_flags -fno-inline -fpatchable-function-entry=16 -fcf-protection=none)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND _bfla_hook_flags -fno-ipa-cp -fno-ipa-sra -fno-ipa-icf)
endif()
set_source_files_properties("${HERD_UPSTREAM_ENGINE_DIR}/src/poly/qwen35.cpp"
    PROPERTIES COMPILE_OPTIONS "${_bfla_hook_flags}")
add_executable(herd-bfla-stage1-replay EXCLUDE_FROM_ALL
    stage1_replay_main.cpp qwen35_stage1_tracepoint.cpp ${_bfla_engine})
target_include_directories(herd-bfla-stage1-replay PRIVATE "../include"
    "../../kv-runtime/p1-trace" "${HERD_UPSTREAM_ENGINE_DIR}/src/poly" "${HERD_UPSTREAM_ENGINE_DIR}/include")
set_source_files_properties(stage1_replay_main.cpp qwen35_stage1_tracepoint.cpp
    PROPERTIES COMPILE_OPTIONS "-fno-access-control")
target_link_libraries(herd-bfla-stage1-replay PRIVATE strata_poly_mmq strata_kernels strata_spec strata_quant
    roc::hipblas strata_hip_runtime Threads::Threads dobby_static ${CMAKE_DL_LIBS})
if(hipblas_VERSION VERSION_LESS "1.0")
    find_package(rocblas CONFIG REQUIRED)
    target_link_libraries(herd-bfla-stage1-replay PRIVATE roc::rocblas)
endif()
add_subdirectory(stage3-hip)
add_subdirectory(stage3-sparse-hip)
