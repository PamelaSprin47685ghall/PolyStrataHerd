# Isolated private replay. Only include from an explicit default-OFF root
# scope; no core/module registrar or product link.
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "Hachi untouched-entry admission requires GNU x86-64 patch bytes")
endif()
get_target_property(_hachi_sources strata-poly SOURCES)
set(_hachi_engine)
foreach(_src IN LISTS _hachi_sources)
    if(NOT _src STREQUAL "src/poly/main.cpp")
        list(APPEND _hachi_engine "${HERD_UPSTREAM_ENGINE_DIR}/${_src}")
    endif()
endforeach()
set_source_files_properties(
    "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu"
    "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels_dsv4.cu"
    "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/inkling2.cu" PROPERTIES LANGUAGE HIP)
set_source_files_properties("${HERD_UPSTREAM_ENGINE_DIR}/src/poly/qwen35.cpp"
    PROPERTIES COMPILE_OPTIONS "-fno-inline;-fpatchable-function-entry=16;-fcf-protection=none;-fno-ipa-cp;-fno-ipa-sra;-fno-ipa-icf")
set_source_files_properties(hachi_capture_replay_main.cpp qwen35_capture_observer.cpp
    PROPERTIES COMPILE_OPTIONS "-fno-access-control")
add_executable(herd-hachi-capture-replay EXCLUDE_FROM_ALL
    hachi_capture_replay_main.cpp qwen35_capture_observer.cpp ../src/reference.cpp ${_hachi_engine})
target_compile_features(herd-hachi-capture-replay PRIVATE cxx_std_20)
target_include_directories(herd-hachi-capture-replay PRIVATE "../include" "../../kv-runtime/include"
    "../../kv-runtime/p1-trace" "${HERD_UPSTREAM_ENGINE_DIR}/src/poly" "${HERD_UPSTREAM_ENGINE_DIR}/include")
target_link_libraries(herd-hachi-capture-replay PRIVATE strata_poly_mmq strata_kernels strata_spec strata_quant
    roc::hipblas strata_hip_runtime Threads::Threads dobby_static ${CMAKE_DL_LIBS})
if(hipblas_VERSION VERSION_LESS "1.0")
    find_package(rocblas CONFIG REQUIRED)
    target_link_libraries(herd-hachi-capture-replay PRIVATE roc::rocblas)
endif()
