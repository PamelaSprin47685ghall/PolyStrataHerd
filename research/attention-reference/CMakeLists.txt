# Reference providers are ordinary targets in the root build, but never
# registry modules or dependencies of the product executable.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    message(FATAL_ERROR "Configure this checkout from its root with cmake --preset wip-sage")
endif()
set(herd_features "${CMAKE_CURRENT_SOURCE_DIR}/../../features")
foreach(name IN ITEMS kv-runtime saw-int4 bfla-v2 hachiware)
    add_subdirectory("${herd_features}/${name}" "${CMAKE_CURRENT_BINARY_DIR}/${name}")
endforeach()
# leapquant-v3 is a formal feature under features/CMakeLists.txt; only add its
# plain reference targets here when the feature tree has not defined them yet,
# so the reference library and host tests are never configured twice.
if(NOT TARGET herd_leapquant_reference)
    add_subdirectory("${herd_features}/leapquant-v3" "${CMAKE_CURRENT_BINARY_DIR}/leapquant-v3")
endif()

if(BUILD_TESTING)
    add_executable(herd-attention-providers-test providers_test.cpp)
    target_link_libraries(herd-attention-providers-test PRIVATE herd_saw_reference herd-block-sparse-reference)
    add_test(NAME herd.attention_providers COMMAND herd-attention-providers-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-attention-transaction-test transaction_test.cpp)
    target_link_libraries(herd-attention-transaction-test PRIVATE
        herd_kv_contract herd_hachiware_reference herd_leapquant_reference)
    add_test(NAME herd.attention_transaction COMMAND herd-attention-transaction-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-bfla-index-reference-test ../../features/bfla-v2/tests/index_reference_test.cpp)
    target_link_libraries(herd-bfla-index-reference-test PRIVATE herd-block-sparse-reference)
    add_test(NAME herd.bfla_index_reference COMMAND herd-bfla-index-reference-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-bfla-runtime-prefill-oracle-test
        ../../features/bfla-v2/tests/runtime_prefill_oracle_test.cpp)
    target_link_libraries(herd-bfla-runtime-prefill-oracle-test PRIVATE herd-block-sparse-reference)
    add_test(NAME herd.bfla_runtime_prefill_oracle COMMAND herd-bfla-runtime-prefill-oracle-test)

    add_executable(herd-hachiware-sage-capture-bridge-test
        ../../features/hachiware/tests/sage_capture_bridge_test.cpp)
    target_link_libraries(herd-hachiware-sage-capture-bridge-test PRIVATE
        herd_hachiware_reference herd_kv_contract)
    add_test(NAME herd.hachiware_sage_capture_bridge COMMAND herd-hachiware-sage-capture-bridge-test)

    add_executable(herd-leapquant-sage-gdn-bridge-test
        ../../features/leapquant-v3/tests/sage_gdn_bridge_test.cpp)
    target_link_libraries(herd-leapquant-sage-gdn-bridge-test PRIVATE herd_leapquant_reference)
    add_test(NAME herd.leapquant_sage_gdn_bridge COMMAND herd-leapquant-sage-gdn-bridge-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-hachiware-publication-ticket-test
        ../../features/hachiware/tests/publication_ticket_test.cpp)
    target_link_libraries(herd-hachiware-publication-ticket-test PRIVATE
        herd_hachiware_reference herd_kv_contract)
    add_test(NAME herd.hachiware_publication_ticket COMMAND herd-hachiware-publication-ticket-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-private-seam-plan-test private_seam_plan_test.cpp)
    target_compile_features(herd-private-seam-plan-test PRIVATE cxx_std_17)
    add_test(NAME herd.private_seam_plan COMMAND herd-private-seam-plan-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-bfla-stage1-native-shadow-test
        ../../features/bfla-v2/tests/stage1_native_shadow_test.cpp)
    target_link_libraries(herd-bfla-stage1-native-shadow-test PRIVATE herd-block-sparse-reference)
    add_test(NAME herd.bfla_stage1_native_shadow COMMAND herd-bfla-stage1-native-shadow-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-hachiware-publication-event-slot-test
        ../../features/hachiware/tests/publication_event_slot_test.cpp)
    target_link_libraries(herd-hachiware-publication-event-slot-test PRIVATE
        herd_hachiware_reference herd_kv_contract)
    add_test(NAME herd.hachiware_publication_event_slot COMMAND herd-hachiware-publication-event-slot-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-hachiware-native-observer-boundary-test
        ../../features/hachiware/tests/native_observer_boundary_test.cpp)
    target_link_libraries(herd-hachiware-native-observer-boundary-test PRIVATE
        herd_hachiware_reference herd_kv_contract)
    add_test(NAME herd.hachiware_native_observer_boundary COMMAND herd-hachiware-native-observer-boundary-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-bfla-stage2-prefix-test
        ../../features/bfla-v2/tests/stage2_prefix_test.cpp)
    target_link_libraries(herd-bfla-stage2-prefix-test PRIVATE herd-block-sparse-reference)
    add_test(NAME herd.bfla_stage2_prefix COMMAND herd-bfla-stage2-prefix-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-bfla-stage1-live-prefix-test
        ../../features/bfla-v2/tests/stage1_live_prefix_test.cpp)
    target_link_libraries(herd-bfla-stage1-live-prefix-test PRIVATE herd-block-sparse-reference)
    add_test(NAME herd.bfla_stage1_live_prefix COMMAND herd-bfla-stage1-live-prefix-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-bfla-stage3-q8-full-test
        ../../features/bfla-v2/tests/stage3_q8_full_test.cpp)
    target_link_libraries(herd-bfla-stage3-q8-full-test PRIVATE herd-block-sparse-reference)
    add_test(NAME herd.bfla_stage3_q8_full COMMAND herd-bfla-stage3-q8-full-test)

    add_executable(herd-hachiware-committed-eviction-oracle-test
        ../../features/hachiware/tests/committed_eviction_oracle_test.cpp)
    target_link_libraries(herd-hachiware-committed-eviction-oracle-test PRIVATE
        herd_hachiware_reference herd_kv_contract)
    add_test(NAME herd.hachiware_committed_eviction_oracle COMMAND herd-hachiware-committed-eviction-oracle-test)

    add_executable(herd-hachiware-native-text-rope-check-test
        ../../features/hachiware/tests/native_text_rope_check_test.cpp)
    target_link_libraries(herd-hachiware-native-text-rope-check-test PRIVATE
        herd_hachiware_reference herd_kv_contract)
    add_test(NAME herd.hachiware_native_text_rope_check COMMAND herd-hachiware-native-text-rope-check-test)
endif()
if(BUILD_TESTING)
    add_executable(herd-bfla-omitted-mass-test ../../features/bfla-v2/tests/omitted_mass_test.cpp)
    target_link_libraries(herd-bfla-omitted-mass-test PRIVATE herd-block-sparse-reference)
    add_test(NAME herd.bfla_omitted_mass COMMAND herd-bfla-omitted-mass-test)

    add_executable(herd-leap-fixed-input-recurrence-test
        ../../features/leapquant-v3/private/fixed_input_recurrence_test.cpp)
    target_compile_features(herd-leap-fixed-input-recurrence-test PRIVATE cxx_std_17)
    add_test(NAME herd.leapquant_fixed_input_recurrence COMMAND herd-leap-fixed-input-recurrence-test)

    add_executable(herd-saw-long-g64-merge-contract-test
        ../../features/kv-runtime/p1-trace/long_g64_merge_contract_test.cpp)
    target_link_libraries(herd-saw-long-g64-merge-contract-test PRIVATE herd_kv_contract)
    add_test(NAME herd.saw_long_g64_merge_contract COMMAND herd-saw-long-g64-merge-contract-test)
endif()
if(BUILD_TESTING)
    function(herd_add_private_cpu_check suite name source)
        set(target "herd-${suite}-${name}-test")
        add_executable("${target}" "../../features/${source}")
        target_compile_features("${target}" PRIVATE cxx_std_17)
        if(ARGN)
            target_link_libraries("${target}" PRIVATE ${ARGN})
        endif()
        add_test(NAME "herd.${suite}_${name}" COMMAND "${target}")
    endfunction()

    herd_add_private_cpu_check(leapquant restore_admission
        leapquant-v3/private/restore_admission_test.cpp)
    herd_add_private_cpu_check(bfla stage3_pregate_boundary
        bfla-v2/private/stage3_pregate_boundary_test.cpp herd-block-sparse-reference)
    herd_add_private_cpu_check(saw native_capture
        kv-runtime/p1-trace/native_saw_capture_test.cpp herd_kv_contract)
    herd_add_private_cpu_check(saw native_replay_scope
        kv-runtime/p1-trace/native_saw_replay_scope_test.cpp herd_kv_contract)
    herd_add_private_cpu_check(bfla omitted_mass_box
        bfla-v2/tests/omitted_mass_box_test.cpp herd-block-sparse-reference)
    herd_add_private_cpu_check(bfla sparse_stage3_dry_run
        bfla-v2/tests/stage3_sparse_dry_run_test.cpp herd-block-sparse-reference)
    herd_add_private_cpu_check(saw native_resident_gate
        kv-runtime/p1-trace/native_saw_resident_gate_test.cpp herd_kv_contract)
    herd_add_private_cpu_check(saw native_device_merge_contract
        kv-runtime/p1-trace/native_saw_device_merge_contract_test.cpp herd_kv_contract)
    herd_add_private_cpu_check(saw native_detached_lifetime
        kv-runtime/p1-trace/native_saw_detached_lifetime_test.cpp herd_kv_contract)
    # This witness deliberately uses assert, including for state transitions.
    if(MSVC)
        target_compile_options(herd-saw-native_detached_lifetime-test PRIVATE /UNDEBUG)
    else()
        target_compile_options(herd-saw-native_detached_lifetime-test PRIVATE -UNDEBUG)
    endif()
    herd_add_private_cpu_check(leapquant projected_input_capture
        leapquant-v3/private/projected_input_capture_test.cpp herd_leapquant_reference)
    herd_add_private_cpu_check(leapquant detached_codec_matrix
        leapquant-v3/private/detached_codec_matrix_test.cpp herd_leapquant_reference)
    herd_add_private_cpu_check(bfla actual_sparse_shadow
        bfla-v2/tests/stage3_actual_sparse_shadow_test.cpp herd-block-sparse-reference)
    herd_add_private_cpu_check(bfla sparse_stage3_diagnostic
        bfla-v2/tests/sparse_stage3_diagnostic_test.cpp herd-block-sparse-reference)
    herd_add_private_cpu_check(bfla sparse_handoff_host
        bfla-v2/tests/stage3_sparse_handoff_host_test.cpp herd-block-sparse-reference)
    herd_add_private_cpu_check(bfla q400_heads_v2
        bfla-v2/tests/stage3_q400_heads_v2_test.cpp herd-block-sparse-reference)
    foreach(case IN ITEMS capture_bound_factors factorized_bank_provenance_counterexample
                          full_head_dual_gram_proof full_head_row_gram softmax_tv_bound
                          full_head_attention_diagnostic full_head_mixed_output first_lease_full_head_v2
                          producer_milestone_gate
                          publication_producer_order_counterexample)
        herd_add_private_cpu_check(hachiware "${case}"
            "hachiware/tests/${case}_test.cpp" herd_hachiware_reference herd_kv_contract)
    endforeach()
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME herd.private_gpu_idle_admission
            COMMAND "${Python3_EXECUTABLE}" -B "${herd_features}/kv-runtime/p1-trace/private_gpu_idle_admission_test.py")
        add_test(NAME herd.bfla_staged_arithmetic
            COMMAND "${Python3_EXECUTABLE}" -B "${herd_features}/bfla-v2/tests/stage3_staged_arithmetic_test.py")
        add_test(NAME herd.bfla_q400_support_audit
            COMMAND "${Python3_EXECUTABLE}" -B "${herd_features}/bfla-v2/tests/stage3_q400_support_audit_test.py")
        add_test(NAME herd.bfla_q400_heads_v2_roundtrip
            COMMAND "${Python3_EXECUTABLE}" -B "${herd_features}/bfla-v2/tests/stage3_q400_heads_v2_test.py"
                "$<TARGET_FILE:herd-bfla-q400_heads_v2-test>")
        # The exporter is built on demand by the opt-in test build preset; a
        # product-only build must record this as skipped, not as a crash.
        set_tests_properties(herd.bfla_q400_heads_v2_roundtrip PROPERTIES SKIP_RETURN_CODE 77)
        add_test(NAME herd.hachiware_first_lease_v1_receipt
            COMMAND "${Python3_EXECUTABLE}" -B "${herd_features}/hachiware/private/check_first_lease_test.py")
        add_test(NAME herd.leapquant_split_input_contract
            COMMAND "${Python3_EXECUTABLE}" -B "${herd_features}/leapquant-v3/private/split_input_contract_test.py")
        add_test(NAME herd.leapquant_native_frozen_gdn_bytes
            COMMAND "${Python3_EXECUTABLE}" -B "${herd_features}/leapquant-v3/private/native_frozen_gdn_bytes_test.py")
        add_test(NAME herd.leapquant_native_frozen_gdn_transplant
            COMMAND "${Python3_EXECUTABLE}" -B "${herd_features}/leapquant-v3/private/native_frozen_gdn_transplant_test.py")
        add_test(NAME herd.leapquant_fixed_gate_rms_bound
            COMMAND "${Python3_EXECUTABLE}" -B "${herd_features}/leapquant-v3/private/fixed_gate_rms_bound_test.py")
        add_test(NAME herd.leapquant_projected_invocation_preflight
            COMMAND "${Python3_EXECUTABLE}" -B "${herd_features}/leapquant-v3/private/projected_invocation_preflight_test.py")
    endif()
endif()
if(BUILD_TESTING)
    add_executable(herd-leapquant-native-capture-endpoint-test
        ../../features/leapquant-v3/private/native_capture_endpoint_test.cpp)
    target_link_libraries(herd-leapquant-native-capture-endpoint-test PRIVATE herd_leapquant_reference)
    add_test(NAME herd.leapquant_native_capture_endpoint COMMAND herd-leapquant-native-capture-endpoint-test)
endif()
