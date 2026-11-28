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
    PRIVATE_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
                         ${HERD_UPSTREAM_ENGINE_DIR}/include)

# Header-only arithmetic: the test links no engine, no HIP and no seam runtime, so it builds
# whenever the test suite is on -- the feature target above decides whether the seams ship.
if(HERD_BUILD_TESTS)
    add_executable(herd-yarn-rope-test tests/yarn_config_test.cpp)
    target_include_directories(herd-yarn-rope-test PRIVATE include)
    set_target_properties(herd-yarn-rope-test PROPERTIES CXX_STANDARD 20)
    add_test(NAME herd.yarn_rope_config COMMAND herd-yarn-rope-test)
endif()
