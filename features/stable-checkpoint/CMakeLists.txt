# Reusable host memory for conversation-state checkpoints (PolyStrata's Spill).
#
# A 63 MiB state block is allocated and destroyed once per request that touches a
# checkpoint.  Above glibc's mmap threshold that is an anonymous mapping, and the
# AMD GPU driver's mmap invalidation notifier makes its munmap cost up to two
# seconds of the calling thread.  This module keeps the bytes and reuses them.
#
# The redirection is per translation unit: tools/herd-redirect-spill-alloc.sh runs
# as the target's compile launcher and rewrites only spill.cpp's object, so the
# rest of the process keeps the ordinary allocator.  Off by default: with the
# module not compiled there is no launcher and no adapter, and the binary is the
# upstream engine.
herd_declare_feature(stable-checkpoint
    OPTION HERD_FEATURE_STABLE_CHECKPOINT
    DEFAULT OFF
    SUMMARY "Reusable host memory for conversation-state checkpoints"
    OBJECTS src/pool.cpp src/module.cpp)

if(HERD_FEATURE_STABLE_CHECKPOINT_ENABLED)
    target_include_directories(herd_feature_stable-checkpoint PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(herd_feature_stable-checkpoint PROPERTIES CXX_STANDARD 17)

    if(NOT TARGET strata-poly)
        message(FATAL_ERROR "stable-checkpoint requires the strata-poly target")
    endif()

    # Chain, never overwrite: a launcher already configured for this target (or
    # globally, e.g. ccache) keeps running after the redirect step.
    get_property(_sc_launcher TARGET strata-poly PROPERTY CXX_COMPILER_LAUNCHER)
    if(NOT _sc_launcher)
        set(_sc_launcher ${CMAKE_CXX_COMPILER_LAUNCHER})
    endif()
    if(NOT CMAKE_OBJCOPY)
        message(FATAL_ERROR "stable-checkpoint needs CMAKE_OBJCOPY")
    endif()
    set(_sc_chain
        "${CMAKE_SOURCE_DIR}/tools/herd-redirect-spill-alloc.sh"
        "--objcopy=${CMAKE_OBJCOPY}")
    if(_sc_launcher)
        list(APPEND _sc_chain ${_sc_launcher})
    endif()
    set_property(TARGET strata-poly PROPERTY CXX_COMPILER_LAUNCHER "${_sc_chain}")

    if(HERD_BUILD_TESTS)
        herd_add_test(
            NAME herd.stable_checkpoint_pool
            TARGET herd-stable-checkpoint-pool-test
            SOURCES tests/pool_test.cpp src/pool.cpp
            INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
            PROPERTIES TIMEOUT 120)

        # The integration test drives the real upstream Spill through both arms of
        # the switch.  It is registered only once its source exists, so a partial
        # checkout still configures; the redirect applies to the same single TU.
        set(_sc_integration ${CMAKE_CURRENT_SOURCE_DIR}/tests/spill_integration_test.cpp)
        if(EXISTS "${_sc_integration}")
            set(_sc_engine ${CMAKE_SOURCE_DIR}/third_party/upstream/engine)
            # Both arms of the switch run the same executable: the redirect is a
            # build-time property of the object, the pool is selected at run time.
            herd_add_test(
                NAME herd.stable_checkpoint_spill_plain
                TARGET herd-stable-checkpoint-spill-test
                SOURCES ${_sc_integration} src/pool.cpp
                    ${_sc_engine}/src/poly/spill.cpp
                INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${_sc_engine}/src/poly
                ARGS --none
                PROPERTIES TIMEOUT 300)
            add_test(NAME herd.stable_checkpoint_spill_pooled
                COMMAND herd-stable-checkpoint-spill-test --pooled)
            set_tests_properties(herd.stable_checkpoint_spill_pooled PROPERTIES TIMEOUT 300)
            set_property(TARGET herd-stable-checkpoint-spill-test PROPERTY
                CXX_COMPILER_LAUNCHER
                "${CMAKE_SOURCE_DIR}/tools/herd-redirect-spill-alloc.sh;--objcopy=${CMAKE_OBJCOPY};")
        endif()
    endif()
endif()
