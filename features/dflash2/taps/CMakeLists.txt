# This file is a standalone project and is NOT part of the product build: no
# CMakeLists in this tree adds this directory, so nothing here takes effect. The
# authoritative wiring - the `herd_dflash2_taps` sources, the capture-engine
# adapters and every dflash2 test - lives in features/dflash2/CMakeLists.txt.
# Adding a source or a target here changes only a build nobody runs.
cmake_minimum_required(VERSION 3.24)
project(herd_dflash2_taps LANGUAGES CXX HIP)
include(CTest)
find_package(hip CONFIG REQUIRED)

set_source_files_properties(src/taps.hip PROPERTIES LANGUAGE HIP)
add_library(herd_dflash2_taps STATIC src/taps.hip src/passive_capture.cpp src/graph_binding.cpp)
target_include_directories(herd_dflash2_taps PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(herd_dflash2_taps PUBLIC cxx_std_17)
target_link_libraries(herd_dflash2_taps PUBLIC hip::host)
option(HERD_DFLASH2_CAPTURE_ENGINE "Build pinned Qwen35 single-window capture adapter" OFF)
if(HERD_DFLASH2_CAPTURE_ENGINE)
    get_filename_component(HERD_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/upstream/engine" ABSOLUTE)
    add_library(herd_dflash2_engine_capture STATIC src/engine_capture.cpp)
    target_compile_features(herd_dflash2_engine_capture PUBLIC cxx_std_20)
    target_compile_options(herd_dflash2_engine_capture PRIVATE -fno-access-control)
    target_include_directories(herd_dflash2_engine_capture PRIVATE
        "${HERD_ENGINE_DIR}/src/poly" "${HERD_ENGINE_DIR}/include")
    target_link_libraries(herd_dflash2_engine_capture PUBLIC herd_dflash2_taps hip::host)

    # The graph-safe tail: capture inside a recorded layer, where the position and
    # the ring slot come from the engine's device buffer (at_) and a device epoch,
    # so a replay at any later position writes the slot it actually runs at.
    add_library(herd_dflash2_graph_capture STATIC src/graph_capture.hip)
    target_compile_features(herd_dflash2_graph_capture PUBLIC cxx_std_20)
    target_compile_options(herd_dflash2_graph_capture PRIVATE -fno-access-control)
    target_include_directories(herd_dflash2_graph_capture PRIVATE
        "${HERD_ENGINE_DIR}/src/poly" "${HERD_ENGINE_DIR}/include")
    target_link_libraries(herd_dflash2_graph_capture PUBLIC herd_dflash2_taps hip::host)
endif()
if(BUILD_TESTING)
    add_executable(herd-dflash2-taps-test tests/tap_test.cpp)
    target_link_libraries(herd-dflash2-taps-test PRIVATE herd_dflash2_taps hip::host)
    add_test(NAME herd.dflash2_taps COMMAND herd-dflash2-taps-test)
    set_tests_properties(herd.dflash2_taps PROPERTIES SKIP_RETURN_CODE 77)

    # Host-only: the position rule the capture kernel replicates in every block.
    # Runs without a device, so it also guards CUDA-free CI images.
    add_executable(herd-dflash2-tap-validate-test tests/tap_validate_test.cpp)
    target_include_directories(herd-dflash2-tap-validate-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_features(herd-dflash2-tap-validate-test PRIVATE cxx_std_17)
    target_link_libraries(herd-dflash2-tap-validate-test PRIVATE hip::host)
    add_test(NAME herd.dflash2_tap_validate COMMAND herd-dflash2-tap-validate-test)

    # Host-only: the live tail's arming and slot decisions. Every refusal rule
    # here guards a row the drafter would otherwise trust under a wrong tag.
    add_executable(herd-dflash2-passive-capture-test tests/passive_capture_test.cpp)
    target_compile_features(herd-dflash2-passive-capture-test PRIVATE cxx_std_17)
    target_link_libraries(herd-dflash2-passive-capture-test PRIVATE herd_dflash2_taps hip::host)
    add_test(NAME herd.dflash2_passive_capture COMMAND herd-dflash2-passive-capture-test)

    # Host-only: the binding rules behind a graph-safe capture. A binding that
    # passes these and fails on the card is a fault; one that passes here wrongly
    # is a stale draft nobody can diagnose.
    add_executable(herd-dflash2-graph-binding-test tests/graph_binding_test.cpp)
    target_compile_features(herd-dflash2-graph-binding-test PRIVATE cxx_std_17)
    target_link_libraries(herd-dflash2-graph-binding-test PRIVATE herd_dflash2_taps hip::host)
    add_test(NAME herd.dflash2_graph_binding COMMAND herd-dflash2-graph-binding-test)
endif()
