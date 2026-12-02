# LeapQuant V3: formal L2 feature. The OBJECT library declares the in-place
# compressed GDN seam and materialises only when its seam sources exist AND the
# feature is enabled, so a checkout that has not yet landed them still configures
# (the feature then simply contributes no seam). DEFAULT OFF: no behaviour change.
set(_leapquant_seam_args "")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/seams.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/gdn_leap.hip")
  set(_leapquant_seam_args
      OBJECTS src/seams.cpp src/gdn_leap.hip
      PRIVATE_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
                          ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
                          ${HERD_UPSTREAM_ENGINE_DIR}/include
      LINK_PRIVATE strata_hip_runtime
      HOOK_UPSTREAM_TUS src/poly/qwen35.cpp)
endif()
herd_declare_feature(leapquant-v3
    OPTION HERD_FEATURE_LEAPQUANT_V3
    DEFAULT OFF
    SUMMARY "LeapQuant V3 in-place compressed GDN recurrence seam"
    ${_leapquant_seam_args})
if(HERD_FEATURE_LEAPQUANT_V3_ENABLED AND TARGET herd_feature_leapquant-v3)
  target_compile_options(herd_feature_leapquant-v3 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-access-control>)
  set_target_properties(herd_feature_leapquant-v3 PROPERTIES CXX_STANDARD 20 HIP_STANDARD 17)
  set_source_files_properties(src/gdn_leap.hip PROPERTIES LANGUAGE HIP)
  if(HERD_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gdn_leap_gpu_test.cpp")
    add_executable(herd-leapquant-gdn-gpu-test tests/gdn_leap_gpu_test.cpp src/gdn_leap.hip)
    target_include_directories(herd-leapquant-gdn-gpu-test PRIVATE include
        ${HERD_UPSTREAM_ENGINE_DIR}/src/poly ${HERD_UPSTREAM_ENGINE_DIR}/include)
    target_link_libraries(herd-leapquant-gdn-gpu-test PRIVATE hip::host)
    add_test(NAME herd.leapquant_gdn_gpu COMMAND herd-leapquant-gdn-gpu-test)
    set_tests_properties(herd.leapquant_gdn_gpu PROPERTIES LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77)
  endif()
endif()

add_library(herd_leapquant_reference STATIC src/window.cpp)
target_include_directories(herd_leapquant_reference PUBLIC include)
target_compile_features(herd_leapquant_reference PUBLIC cxx_std_17)
if(HERD_BUILD_TESTS)
  add_executable(herd-leapquant-window-test tests/window_test.cpp)
  target_link_libraries(herd-leapquant-window-test PRIVATE herd_leapquant_reference)
  add_test(NAME herd.leapquant_window COMMAND herd-leapquant-window-test)
  add_executable(herd-leapquant-sage-native-pair-test tests/sage_native_pair_test.cpp)
  target_link_libraries(herd-leapquant-sage-native-pair-test PRIVATE herd_leapquant_reference)
  add_test(NAME herd.leapquant_sage_native_pair COMMAND herd-leapquant-sage-native-pair-test)
  add_executable(herd-leapquant-p19-handoff-test private/p19_restore_handoff_test.cpp)
  target_compile_features(herd-leapquant-p19-handoff-test PRIVATE cxx_std_17)
  add_test(NAME herd.leapquant_p19_handoff COMMAND herd-leapquant-p19-handoff-test)
  find_package(Threads REQUIRED)
  add_executable(herd-leapquant-p19-owning-dispatch-test private/p19_owning_dispatch_test.cpp)
  target_compile_features(herd-leapquant-p19-owning-dispatch-test PRIVATE cxx_std_20)
  target_link_libraries(herd-leapquant-p19-owning-dispatch-test PRIVATE Threads::Threads)
  add_test(NAME herd.leapquant_p19_owning_dispatch COMMAND herd-leapquant-p19-owning-dispatch-test)
  add_executable(herd-leapquant-p19-canonical-finish-test private/p19_canonical_finish_test.cpp)
  target_compile_features(herd-leapquant-p19-canonical-finish-test PRIVATE cxx_std_20)
  add_test(NAME herd.leapquant_p19_canonical_finish COMMAND herd-leapquant-p19-canonical-finish-test)
  add_executable(herd-leapquant-two-window-drift-test private/two_window_drift_test.cpp)
  target_link_libraries(herd-leapquant-two-window-drift-test PRIVATE herd_leapquant_reference)
  add_test(NAME herd.leapquant_two_window_drift COMMAND herd-leapquant-two-window-drift-test)
  add_executable(herd-leapquant-cold-retention-gate-test private/cold_retention_gate_test.cpp)
  target_compile_features(herd-leapquant-cold-retention-gate-test PRIVATE cxx_std_20)
  add_test(NAME herd.leapquant_cold_retention_gate COMMAND herd-leapquant-cold-retention-gate-test)
  add_executable(herd-leapquant-cold-stock-splice-plan-test private/cold_stock_splice_plan_test.cpp)
  target_compile_features(herd-leapquant-cold-stock-splice-plan-test PRIVATE cxx_std_20)
  target_link_libraries(herd-leapquant-cold-stock-splice-plan-test PRIVATE herd_leapquant_reference)
  add_test(NAME herd.leapquant_cold_stock_splice_plan COMMAND herd-leapquant-cold-stock-splice-plan-test)
  add_executable(herd-leapquant-layer-set-archive-test tests/layer_set_archive_test.cpp)
  target_compile_features(herd-leapquant-layer-set-archive-test PRIVATE cxx_std_20)
  target_include_directories(herd-leapquant-layer-set-archive-test PRIVATE private)
  target_link_libraries(herd-leapquant-layer-set-archive-test PRIVATE herd_leapquant_reference)
  add_test(NAME herd.leapquant_layer_set_archive COMMAND herd-leapquant-layer-set-archive-test)
  add_executable(herd-leapquant-layer-set-owner-test tests/layer_set_owner_test.cpp)
  target_compile_features(herd-leapquant-layer-set-owner-test PRIVATE cxx_std_20)
  target_include_directories(herd-leapquant-layer-set-owner-test PRIVATE private)
  target_link_libraries(herd-leapquant-layer-set-owner-test PRIVATE herd_leapquant_reference)
  add_test(NAME herd.leapquant_layer_set_owner COMMAND herd-leapquant-layer-set-owner-test)
endif()

option(HERD_LEAPQUANT_HIP_REFERENCE "Compile the standalone LeapQuant HIP primitives" OFF)
if(HERD_LEAPQUANT_HIP_REFERENCE)
  if(NOT STRATA_ENABLE_HIP)
    message(FATAL_ERROR "HERD_LEAPQUANT_HIP_REFERENCE requires STRATA_ENABLE_HIP")
  endif()
  add_library(herd_leapquant_hip STATIC src/readout.hip)
  set_source_files_properties(src/readout.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(herd_leapquant_hip PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  target_include_directories(herd_leapquant_hip PUBLIC include)
  target_link_libraries(herd_leapquant_hip PUBLIC hip::host)
  if(HERD_BUILD_TESTS)
    add_executable(herd-leapquant-device-test tests/device_test.cpp)
    target_link_libraries(herd-leapquant-device-test PRIVATE herd_leapquant_reference herd_leapquant_hip)
    add_test(NAME herd.leapquant_device COMMAND herd-leapquant-device-test)
    set_tests_properties(herd.leapquant_device PROPERTIES LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77)
  endif()
endif()
