# Keep the host pages of resident experts.
#
# Engine::trim() advises MADV_DONTNEED on the experts it just answered with, and on
# this card the page-table invalidation that follows makes the next answer's first
# prefill wait 1.5-1.9 s when requests arrive back to back.  Two seams on engine.cpp:
# trim() marks its own call, drop_pages() skips only the drops made inside that call,
# while every expert is resident and the host has memory to spare. For static
# partial residency, trim additionally releases pages owned only by the GPU.
# When the module is disabled, both calls keep their upstream behavior.
herd_declare_feature(resident-trim
    OPTION HERD_FEATURE_RESIDENT_TRIM
    DEFAULT OFF
    SUMMARY "Keep resident experts' host pages instead of dropping them after each answer"
    OBJECTS src/resident_trim.cpp
    PRIVATE_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
                         ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
                         ${HERD_UPSTREAM_ENGINE_DIR}/include
    HOOK_UPSTREAM_TUS src/poly/engine.cpp)

if(HERD_FEATURE_RESIDENT_TRIM_ENABLED)
    # Engine::pool_on_ is private; the same opt-in the turboquant-kv hooks take.
    target_compile_options(herd_feature_resident-trim PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-access-control>)
    set_target_properties(herd_feature_resident-trim PROPERTIES CXX_STANDARD 17)
    if(HERD_BUILD_TESTS)
        herd_add_test(
            NAME herd.resident_trim_policy
            TARGET herd-resident-trim-policy-test
            SOURCES tests/policy_test.cpp
            INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include)
    endif()
endif()
