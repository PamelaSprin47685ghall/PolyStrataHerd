herd_declare_feature(dspark-q4km
    OPTION HERD_FEATURE_DSPARK_Q4KM
    DEFAULT OFF
    SUMMARY "Compact K-quantized DSpark weights"
    OBJECTS src/seams.cpp src/partial.cpp
    CUDA_SOURCES src/markov.cu
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
    HOOK_UPSTREAM_TUS src/poly/inkling2.cpp src/poly/inkling2.cu src/poly/engine.cpp src/poly/main.cpp)

if(HERD_FEATURE_DSPARK_Q4KM_ENABLED)
    foreach(_pin IN ITEMS
            "src/poly/inkling2.cpp;813ca6b65fe372aa81f5c0bb25eeb2d29d1be074d2632720a6db8077c1cbe239"
            "src/poly/inkling2.cu;d68698796a0b3516e26c73cf2cde79b4e55e7b458b1bb849778e68dbee8f5405"
            "src/poly/inkling2.hpp;b19c53dd3588627f9fdf0f63d836cb558fb1111cee82bfe3ed36f8cea8f080fd"
            "src/poly/engine.cpp;bfc71ec35f895b90acbbe5edef4feba1fca10c80622c01db4fc3ebe797933071"
            "src/poly/main.cpp;95aa56b169c6261cb28b4e2f5edeb8689c60bcfc277c5892520a19bd2c7c15bc"
            "src/poly/engine.hpp;0e2d5c4a75306e66eae51c20c29536cbd6768db2caadf5c94b93056c5a56e099"
            "src/poly/runtime.hpp;0ce6744e04fa673251260c011c374d97b71489328a43138fcd474bdcc3e04ca6")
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
            if(TARGET herd_feature_batch-copy-draft)
                find_package(Python3 REQUIRED COMPONENTS Interpreter)
                add_test(NAME herd.dspark_q4km_inkling COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/inkling_draft_test.py $<TARGET_FILE:strata-poly>)
                set_tests_properties(herd.dspark_q4km_inkling PROPERTIES
                    LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 90)
            endif()
            add_executable(herd-dspark-q4km-markov-test tests/markov_test.cpp src/markov.cu)
            target_link_libraries(herd-dspark-q4km-markov-test PRIVATE ggml-base CUDA::cudart)
            add_test(NAME herd.dspark_q4km_markov COMMAND herd-dspark-q4km-markov-test)
            set_tests_properties(herd.dspark_q4km_markov PROPERTIES LABELS gpu RESOURCE_LOCK gpu)
        endif()
    endif()
endif()
