herd_declare_feature(batch-copy-draft
    OPTION HERD_FEATURE_BATCH_COPY_DRAFT
    DEFAULT OFF
    SUMMARY "Per-slot suffix drafting in greedy strata-poly BGEN"
    OBJECTS src/seams.cpp src/decode.cpp
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/src/poly ${HERD_UPSTREAM_ENGINE_DIR}/include
        ../leapquant-v3/include
    LINK_PRIVATE $<$<BOOL:${STRATA_ENABLE_HIP}>:strata_hip_runtime> $<$<BOOL:${STRATA_ENABLE_CUDA}>:CUDA::cudart>
    HOOK_UPSTREAM_TUS src/poly/main.cpp src/poly/engine.cpp src/poly/lfm2moe.cpp)

if(HERD_FEATURE_BATCH_COPY_DRAFT_ENABLED)
    if((NOT STRATA_ENABLE_HIP AND NOT STRATA_ENABLE_CUDA) OR NOT TARGET strata-poly OR
       NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$")
        message(FATAL_ERROR "batch-copy-draft requires the pinned GCC x86-64 HIP or CUDA strata-poly image")
    endif()
    # BGEN's scheduler has no public slot-facing ABI. Keep that bridge tied to
    # the audited closure layout and Engine::step/alloc contracts.
    foreach(_pin IN ITEMS
            "src/poly/main.cpp;95aa56b169c6261cb28b4e2f5edeb8689c60bcfc277c5892520a19bd2c7c15bc"
            "src/poly/engine.cpp;bfc71ec35f895b90acbbe5edef4feba1fca10c80622c01db4fc3ebe797933071"
            "src/poly/engine.hpp;0e2d5c4a75306e66eae51c20c29536cbd6768db2caadf5c94b93056c5a56e099"
            "src/spec/suffix_drafter.cpp;aeee3eb16627642e9e07c9765fd4946938b5c764f51304500403908d75e67325"
            "include/strata/spec/suffix_drafter.hpp;ab154719dd72b23b9e4e540bc2f923be2bbbbad343b21fcf40116966720f963f")
        list(GET _pin 0 _source)
        list(GET _pin 1 _expected)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${HERD_UPSTREAM_ENGINE_DIR}/${_source}")
        file(SHA256 "${HERD_UPSTREAM_ENGINE_DIR}/${_source}" _actual)
        if(NOT _actual STREQUAL _expected)
            message(FATAL_ERROR "batch-copy-draft: upstream ${_source} changed; re-audit the BGEN seam ABI")
        endif()
    endforeach()
    target_compile_options(herd_feature_batch-copy-draft PRIVATE -fno-access-control -Wall -Wextra -Werror)
    set_target_properties(herd_feature_batch-copy-draft PROPERTIES CXX_STANDARD 20)
    if(HERD_BUILD_TESTS)
        herd_add_test(NAME herd.batch_copy_draft_policy TARGET herd-batch-copy-draft-policy-test
            SOURCES tests/policy_test.cpp WERROR)
        herd_add_test(NAME herd.batch_copy_draft_history TARGET herd-batch-copy-draft-history-test
            SOURCES tests/history_test.cpp ${HERD_UPSTREAM_ENGINE_DIR}/src/spec/suffix_drafter.cpp
            INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/include WERROR)
        add_executable(herd-batch-copy-draft-corpus-sim tests/corpus_sim.cpp ${HERD_UPSTREAM_ENGINE_DIR}/src/spec/suffix_drafter.cpp)
        target_include_directories(herd-batch-copy-draft-corpus-sim PRIVATE ${HERD_UPSTREAM_ENGINE_DIR}/include)
        set_target_properties(herd-batch-copy-draft-corpus-sim PROPERTIES CXX_STANDARD 20)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_test(NAME herd.batch_copy_draft_protocol COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/protocol_test.py $<TARGET_FILE:strata-poly>)
        add_test(NAME herd.batch_copy_draft_prefill_over_decode_self COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/prefill_over_decode_test.py --self-test)
        add_test(NAME herd.batch_copy_draft_qwen4_pod_vision_self COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_pod_vision_test.py --self-test)
        add_test(NAME herd.batch_copy_draft_bgen COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/bgen_test.py $<TARGET_FILE:strata-poly>)
        add_test(NAME herd.batch_copy_draft_prefill_over_decode COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/prefill_over_decode_test.py $<TARGET_FILE:strata-poly>)
        add_test(NAME herd.batch_copy_draft_qwen4_pod_vision COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_pod_vision_test.py $<TARGET_FILE:strata-poly>)
        add_test(NAME herd.batch_copy_draft_qwen4_bgen COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/inkling_bgen_test.py $<TARGET_FILE:strata-poly> qwen4)
        set(_bcopy_gpu_tests herd.batch_copy_draft_qwen4_bgen herd.batch_copy_draft_bgen
            herd.batch_copy_draft_prefill_over_decode herd.batch_copy_draft_qwen4_pod_vision)
        if(STRATA_ENABLE_CUDA)
            add_test(NAME herd.batch_copy_draft_inkling_bgen COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/inkling_bgen_test.py $<TARGET_FILE:strata-poly>)
            list(APPEND _bcopy_gpu_tests herd.batch_copy_draft_inkling_bgen)
        endif()
        set_tests_properties(${_bcopy_gpu_tests} PROPERTIES
            LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 2320)
    endif()
endif()
