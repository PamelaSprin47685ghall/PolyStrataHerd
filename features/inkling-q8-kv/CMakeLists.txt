herd_declare_feature(inkling-q8-kv
    OPTION HERD_FEATURE_INKLING_Q8_KV
    DEFAULT OFF
    SUMMARY "Hybrid FP16/Q8_0 KV for concurrent Inkling CUDA sequences"
    OBJECTS src/seams.cpp
    CUDA_SOURCES src/rows.cu
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
                         ${CMAKE_SOURCE_DIR}/features/kv-runtime/include
    LINK_PRIVATE CUDA::cudart
    HOOK_UPSTREAM_TUS src/poly/inkling2.cpp src/poly/inkling2.cu src/poly/main.cpp)

if(HERD_FEATURE_INKLING_Q8_KV_ENABLED)
    foreach(_pin IN ITEMS
            "src/poly/main.cpp;95aa56b169c6261cb28b4e2f5edeb8689c60bcfc277c5892520a19bd2c7c15bc"
            "src/poly/engine.cpp;bfc71ec35f895b90acbbe5edef4feba1fca10c80622c01db4fc3ebe797933071"
            "src/poly/engine.hpp;0e2d5c4a75306e66eae51c20c29536cbd6768db2caadf5c94b93056c5a56e099"
            "src/poly/inkling2.cpp;813ca6b65fe372aa81f5c0bb25eeb2d29d1be074d2632720a6db8077c1cbe239"
            "src/poly/inkling2.cu;d68698796a0b3516e26c73cf2cde79b4e55e7b458b1bb849778e68dbee8f5405"
            "src/poly/inkling2.hpp;b19c53dd3588627f9fdf0f63d836cb558fb1111cee82bfe3ed36f8cea8f080fd"
            "src/poly/inkling2_kernels.hpp;7c1d082933e778c5f9bd830617840cc3cd9a9ce19abdcda2441fefa995f72498")
        list(GET _pin 0 _name)
        list(GET _pin 1 _want)
        set(_source "${HERD_UPSTREAM_ENGINE_DIR}/${_name}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_source}")
        file(SHA256 "${_source}" _actual)
        if(NOT _actual STREQUAL _want)
            message(FATAL_ERROR "inkling-q8-kv: re-audit ${_name} before moving the upstream pin")
        endif()
    endforeach()
    set_target_properties(herd_feature_inkling-q8-kv PROPERTIES CXX_STANDARD 20 CUDA_STANDARD 20)
    target_compile_options(herd_feature_inkling-q8-kv PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-access-control>)
    if(HERD_BUILD_TESTS)
        add_executable(herd-inkling-q8-rows-test tests/rows.cu src/rows.cu)
        set_target_properties(herd-inkling-q8-rows-test PROPERTIES CUDA_STANDARD 20)
        target_include_directories(herd-inkling-q8-rows-test PRIVATE src
            ${HERD_UPSTREAM_ENGINE_DIR}/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly)
        target_link_libraries(herd-inkling-q8-rows-test PRIVATE strata_kernels CUDA::cudart)
        add_test(NAME herd.inkling_q8_rows COMMAND herd-inkling-q8-rows-test)
        set_tests_properties(herd.inkling_q8_rows PROPERTIES LABELS gpu RESOURCE_LOCK gpu)
        get_property(_turboquant_enabled GLOBAL PROPERTY HERD_FEATURE_ENABLED_turboquant-kv)
        if(_turboquant_enabled)
            find_package(Python3 REQUIRED COMPONENTS Interpreter)
            add_test(NAME herd.inkling_q8_provider_conflict COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/provider_conflict.py $<TARGET_FILE:strata-poly>)
        endif()
    endif()
endif()
