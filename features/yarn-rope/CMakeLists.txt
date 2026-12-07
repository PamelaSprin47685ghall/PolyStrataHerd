# YaRN for Qwen35 and Qwen4 dense-attention RoPE on HIP/CUDA strata-poly.
herd_declare_feature(yarn-rope
    OPTION HERD_FEATURE_YARN_ROPE
    DEFAULT OFF
    SUMMARY "YaRN for Qwen35 and Qwen4 full-attention rotary positions"
    OBJECTS src/yarn.cpp
    HIP_SOURCES src/yarn_rows.hip
    CUDA_SOURCES src/yarn_rows.cu
    LINK_PRIVATE $<IF:$<BOOL:${STRATA_ENABLE_HIP}>,strata_hip_runtime,CUDA::cudart>
    PRIVATE_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
                         ${CMAKE_SOURCE_DIR}/features/kv-runtime/include
                         ${HERD_UPSTREAM_ENGINE_DIR}/src/poly ${HERD_UPSTREAM_ENGINE_DIR}/include
    COMPILE_DEFINITIONS HERD_YARN_UPSTREAM_TYPES
    HOOK_UPSTREAM_TUS src/poly/engine.cpp src/poly/main.cpp src/poly/kernels.cu)

if(HERD_FEATURE_YARN_ROPE_ENABLED)
    if((NOT STRATA_ENABLE_HIP AND NOT STRATA_ENABLE_CUDA) OR NOT TARGET strata-poly)
        message(FATAL_ERROR "yarn-rope requires the HIP or CUDA strata-poly target")
    endif()
    set_target_properties(herd_feature_yarn-rope PROPERTIES CXX_STANDARD 20)
    target_compile_options(herd_feature_yarn-rope PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-access-control>)
    if(STRATA_ENABLE_CUDA)
        target_compile_definitions(herd_feature_yarn-rope PRIVATE HERD_YARN_CUDA=1)
    endif()
    if(STRATA_ENABLE_HIP)
        set_source_files_properties(src/yarn_rows.hip tests/yarn_gpu_test.hip PROPERTIES LANGUAGE HIP)
    endif()
    if(HERD_BUILD_TESTS AND STRATA_ENABLE_HIP)
        add_executable(herd-yarn-rope-gpu-test tests/yarn_gpu_test.hip src/yarn_rows.hip
            ${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu)
        set_source_files_properties(${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu PROPERTIES LANGUAGE HIP)
        target_include_directories(herd-yarn-rope-gpu-test PRIVATE include
            ${HERD_UPSTREAM_ENGINE_DIR}/include ${HERD_UPSTREAM_ENGINE_DIR}/include/strata/hip_compat)
        target_compile_definitions(herd-yarn-rope-gpu-test PRIVATE STRATA_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_compile_options(herd-yarn-rope-gpu-test PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-include> $<$<COMPILE_LANGUAGE:HIP>:${HERD_UPSTREAM_ENGINE_DIR}/include/strata/hip_compat/cuda_runtime.h>)
        target_link_libraries(herd-yarn-rope-gpu-test PRIVATE hip::host strata_hip_runtime hipblas)
        add_test(NAME herd.yarn_rope_gpu COMMAND herd-yarn-rope-gpu-test)
        set_tests_properties(herd.yarn_rope_gpu PROPERTIES LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 30)
    endif()
endif()

# Header-only arithmetic: the test links no engine, no HIP and no seam runtime, so it builds
# whenever the test suite is on -- the feature target above decides whether the seams ship.
if(HERD_BUILD_TESTS)
    add_executable(herd-yarn-rope-test tests/yarn_config_test.cpp)
    target_include_directories(herd-yarn-rope-test PRIVATE include)
    set_target_properties(herd-yarn-rope-test PROPERTIES CXX_STANDARD 20)
    add_test(NAME herd.yarn_rope_config COMMAND herd-yarn-rope-test)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME herd.yarn_cuda_release_gate_self COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_release_gate_test.py --self-test)
endif()
