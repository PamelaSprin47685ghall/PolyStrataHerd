# YaRN rope scaling for the pinned PolyStrata Qwen35 engine (HIP only).
#
# Two symbol seams into kernels.cu, which is why HOOK_UPSTREAM_TUS is empty: the targets are
# ordinary exported functions, replaced by name, not patched at their prologue entries.  A run
# with HERD_YARN_FACTOR unset installs nothing and the binary behaves as if this module were absent.
herd_declare_feature(yarn-rope
    OPTION HERD_FEATURE_YARN_ROPE
    DEFAULT OFF
    SUMMARY "YaRN rope scaling for Qwen35 beyond the trained context"
    OBJECTS src/yarn.cpp
    HIP_SOURCES src/yarn_rows.hip
    CUDA_SOURCES src/yarn_rows.cu
    LINK_PRIVATE $<$<BOOL:${STRATA_ENABLE_HIP}>:strata_hip_runtime>
    PRIVATE_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
                         ${HERD_UPSTREAM_ENGINE_DIR}/include)

if(HERD_FEATURE_YARN_ROPE_ENABLED)
    if((NOT STRATA_ENABLE_HIP AND NOT STRATA_ENABLE_CUDA) OR NOT TARGET strata-poly)
        message(FATAL_ERROR "yarn-rope requires the HIP or CUDA strata-poly target")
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
endif()
