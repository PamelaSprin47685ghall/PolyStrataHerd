herd_declare_feature(dspark-q4km
    OPTION HERD_FEATURE_DSPARK_Q4KM
    DEFAULT OFF
    SUMMARY "Compact K-quantized DSpark weights"
    OBJECTS src/seams.cpp
    CUDA_SOURCES src/markov.cu
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
    HOOK_UPSTREAM_TUS src/poly/inkling2.cpp src/poly/inkling2.cu)

if(HERD_FEATURE_DSPARK_Q4KM_ENABLED)
    foreach(_pin IN ITEMS
            "src/poly/inkling2.cpp;4c11f1c31c6d33ff926259c6a37c0e13ccadf26d7c97f1b1f4bb34ecfb86a738"
            "src/poly/inkling2.cu;6d78f4e17abe96b51e3f2f89a9d799adcc9b53df25e30c31e1137c299226d9ab"
            "src/poly/inkling2.hpp;02d3563b0f942ce9acf8547a674d8d4173e4bc612ea147e022dd6c94332b37bd"
            "src/poly/engine.hpp;c2d75b33c90bd8f81b0bc693e3702a1a86202fd2be0663ce27d1b6b839f9ba3a"
            "src/poly/runtime.hpp;e05c39e71ae04229ce2f1e36975db6b13e579722829acbbde2eac5df43c17c2a")
        list(GET _pin 0 _source)
        list(GET _pin 1 _expected)
        set(_dspark_upstream "${HERD_UPSTREAM_ENGINE_DIR}/${_source}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_dspark_upstream}")
        file(SHA256 "${_dspark_upstream}" _dspark_hash)
        if(NOT _dspark_hash STREQUAL _expected)
            message(FATAL_ERROR "dspark-q4km: upstream ${_source} changed; re-audit the loader and dispatch")
        endif()
    endforeach()
    target_compile_options(herd_feature_dspark-q4km PRIVATE -fno-access-control)
    if(STRATA_ENABLE_CUDA)
        target_link_libraries(herd_feature_dspark-q4km PRIVATE CUDA::cudart)
    elseif(STRATA_ENABLE_HIP)
        target_compile_definitions(herd_feature_dspark-q4km PRIVATE STRATA_USE_HIP)
        target_link_libraries(herd_feature_dspark-q4km PRIVATE strata_hip_runtime)
    endif()
    if(NOT TARGET ggml-base)
        add_subdirectory(${HERD_UPSTREAM_ENGINE_DIR}/third_party/strata-ggml/ggml
                         ${CMAKE_CURRENT_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
    endif()
    add_executable(herd-quantize-q4km-gguf ${CMAKE_SOURCE_DIR}/tools/quantize_q4km_gguf.cpp)
    target_link_libraries(herd-quantize-q4km-gguf PRIVATE ggml-base)
    if(HERD_BUILD_TESTS)
        add_executable(herd-dspark-q4km-quant-test tests/quant_roundtrip.cpp
            ${HERD_UPSTREAM_ENGINE_DIR}/src/quant/dequant.cpp)
        target_include_directories(herd-dspark-q4km-quant-test PRIVATE ${HERD_UPSTREAM_ENGINE_DIR}/include)
        target_link_libraries(herd-dspark-q4km-quant-test PRIVATE ggml-base)
        add_test(NAME herd.dspark_q4km_quant COMMAND herd-dspark-q4km-quant-test)
        if(STRATA_ENABLE_CUDA)
            add_executable(herd-dspark-q4km-markov-test tests/markov_test.cpp src/markov.cu)
            target_link_libraries(herd-dspark-q4km-markov-test PRIVATE ggml-base CUDA::cudart)
            add_test(NAME herd.dspark_q4km_markov COMMAND herd-dspark-q4km-markov-test)
        endif()
    endif()
endif()
