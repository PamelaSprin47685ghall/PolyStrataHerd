# DFlash2 draft model (Qwen3.6-35B-A3B-DFlash2) for the pinned PolyStrata engine.
#
# L2 library + diagnostic layer, not an installed seam feature. It does pad one
# upstream entry (strata_spec's spec/suffix_drafter.cpp) for the lookup seam, but
# nothing attaches the module to strata-poly, so the shipped binary is unchanged.
# Refuse to be a feature module. herd_declare_feature() would make this name
# selectable from HERD_FEATURES and attachable to strata-poly, but the seam it
# declares cannot be serviced yet: the eight target-layer taps are unwired, the
# poly round is not connected, and no A/B has run (see VERIFICATION.md). A
# selectable module that installs and never drafts is the fail-open shape the
# constitution forbids, so the name is refused by name instead.
if(DEFINED HERD_FEATURE_DFLASH2 AND HERD_FEATURE_DFLASH2)
    message(FATAL_ERROR
        "herd: dflash2 is not a production feature module (taps and poly round are unwired). "
        "Refusing to enable it. Build the diagnostic libraries with -DHERD_BUILD_DFLASH2=ON; "
        "do not select or attach it.")
endif()
if(DEFINED HERD_FEATURES AND HERD_FEATURES MATCHES "(^|[;, ])dflash2([;,]|$)")
    message(FATAL_ERROR
        "herd: dflash2 appears in HERD_FEATURES but declares no serviced seam. "
        "Remove it from HERD_FEATURES and build diagnostics with -DHERD_BUILD_DFLASH2=ON.")
endif()

option(HERD_DFLASH2_TRACE "Build the diagnostic DFlash2 engine call trace" OFF)
if(HERD_DFLASH2_TRACE)
    herd_declare_feature(dflash2-callmap
        OPTION HERD_FEATURE_DFLASH2_CALLMAP DEFAULT ON
        SUMMARY "Diagnostic engine call trace"
        OBJECTS taps/src/callmap_trace.cpp
        PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/src/poly ${HERD_UPSTREAM_ENGINE_DIR}/include
        HOOK_UPSTREAM_TUS src/poly/engine.cpp src/poly/qwen35.cpp)
    if(HERD_FEATURE_DFLASH2_CALLMAP_ENABLED)
        target_compile_options(herd_feature_dflash2-callmap PRIVATE -fno-access-control)
    endif()
endif()

# Gated by its own option, in the same spirit as features/probes.
option(HERD_BUILD_DFLASH2 "Build the DFlash2 draft-model libraries" OFF)
if(NOT HERD_BUILD_DFLASH2)
    message(STATUS "herd: dflash2 disabled (HERD_BUILD_DFLASH2=OFF)")
    return()
endif()

if(STRATA_ENABLE_CUDA)
    message(FATAL_ERROR "dflash2: CUDA forward/taps and experiment hooks are unavailable; native Inkling2 DSpark remains independent")
endif()

get_filename_component(DFLASH2_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(DFLASH2_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(DFLASH2_UPSTREAM_INCLUDE "${DFLASH2_ROOT}/third_party/upstream/engine/include")
set(DFLASH2_HIP_MIN_OPT -O1)

# Dobby patches an entry by overwriting its first bytes, so the TU that owns a
# hooked entry must reserve room for that and must not inline its way out of a
# symbol. Two details decide whether the property lands:
#   * it belongs to the directory that expands the add_library(), not to the
#     source's path;
#   * strata_spec is expanded from cmake/backends/*.cmake, which include() into
#     the engine root, so the owner is the engine root - not src/spec, and not
#     what herd_apply_upstream_hook_flags would compute for a source outside
#     src/poly.
# The target's own source list is read instead of assuming either: a build where
# the file is compiled somewhere else is told apart from one where it is not
# compiled at all, and neither leaves a seam that patches a prologue it cannot
# relocate.
set(DFLASH2_LOOKUP_SRC "")
if(TARGET strata_spec)
    get_target_property(_dflash2_spec_srcs strata_spec SOURCES)
    foreach(_dflash2_src IN LISTS _dflash2_spec_srcs)
        if(_dflash2_src MATCHES "spec/suffix_drafter\\.cpp$")
            # set_property(SOURCE) resolves a relative path against the *current*
            # source directory, not against the DIRECTORY given below, so the
            # path is made absolute first. Without that the property is stored
            # for a file this build never compiles and the entry stays unpadded
            # while the configure log still says the seam is padded.
            if(IS_ABSOLUTE "${_dflash2_src}")
                set(DFLASH2_LOOKUP_SRC "${_dflash2_src}")
            else()
                set(DFLASH2_LOOKUP_SRC "${HERD_UPSTREAM_ENGINE_DIR}/${_dflash2_src}")
            endif()
        endif()
    endforeach()
endif()
if(DFLASH2_LOOKUP_SRC AND NOT MSVC)
    set_property(SOURCE "${DFLASH2_LOOKUP_SRC}" DIRECTORY "${HERD_UPSTREAM_ENGINE_DIR}"
        APPEND PROPERTY COMPILE_OPTIONS
        -fno-inline -fpatchable-function-entry=16 -fcf-protection=none)
    message(STATUS "herd: dflash2 lookup seam pads ${DFLASH2_LOOKUP_SRC}")
elseif(NOT MSVC)
    message(WARNING
        "herd: dflash2 lookup seam: strata_spec does not list spec/suffix_drafter.cpp, "
        "so its entry was not made patchable; install_lookup_seam() must not be called "
        "in this build")
endif()

if(NOT TARGET hip::host)
    find_package(hip CONFIG REQUIRED)
endif()

# --- host-only components --------------------------------------------------
add_library(herd_dflash2_loader STATIC "${DFLASH2_DIR}/loader/src/loader.cpp")
target_include_directories(herd_dflash2_loader PUBLIC "${DFLASH2_DIR}/loader/include"
    PRIVATE "${DFLASH2_UPSTREAM_INCLUDE}")

add_library(herd_dflash2_attention STATIC "${DFLASH2_DIR}/forward/attention/src/attention.cpp")
target_include_directories(herd_dflash2_attention PUBLIC "${DFLASH2_DIR}/forward/attention/include")

if(HERD_BUILD_TESTS)
    # CPU measurement of the HIP kernel's per-key float value accumulation. It
    # reproduces that rounding rule without a GPU and reports its drift from the
    # double-accumulating reference, so the size of the mechanism is measured.
    add_executable(herd-dflash2-attention-rounding-test
        "${DFLASH2_DIR}/forward/attention/tests/attention_rounding_test.cpp")
    target_link_libraries(herd-dflash2-attention-rounding-test PRIVATE herd_dflash2_attention)
    add_test(NAME herd.dflash2_attention_rounding COMMAND herd-dflash2-attention-rounding-test)
endif()

add_library(herd_dflash2_conv STATIC "${DFLASH2_DIR}/forward/conv/src/dynamic_conv.cpp")
target_include_directories(herd_dflash2_conv PUBLIC "${DFLASH2_DIR}/forward/conv/include")

add_library(herd_dflash2_model STATIC "${DFLASH2_DIR}/forward/model/src/model.cpp")
target_include_directories(herd_dflash2_model PUBLIC "${DFLASH2_DIR}/forward/model/include"
    PRIVATE "${DFLASH2_DIR}/forward/attention/include" "${DFLASH2_DIR}/forward/conv/include")
target_link_libraries(herd_dflash2_model PRIVATE herd_dflash2_attention herd_dflash2_conv)

add_library(herd_dflash2_selector_gpu STATIC "${DFLASH2_DIR}/selector/src/selector_gpu.hip")
target_include_directories(herd_dflash2_selector_gpu PUBLIC "${DFLASH2_DIR}/selector/include")
target_link_libraries(herd_dflash2_selector_gpu PUBLIC hip::host)
target_compile_options(herd_dflash2_selector_gpu PRIVATE $<$<COMPILE_LANGUAGE:HIP>:${DFLASH2_HIP_MIN_OPT}>)

add_library(herd_dflash2_selector STATIC "${DFLASH2_DIR}/selector/src/selector.cpp")
target_include_directories(herd_dflash2_selector PUBLIC "${DFLASH2_DIR}/selector/include"
    "${DFLASH2_DIR}/loader/include" PRIVATE "${DFLASH2_UPSTREAM_INCLUDE}")
if(HERD_BUILD_TESTS)
    add_executable(herd-dflash2-selector-test "${DFLASH2_DIR}/selector/tests/selector_test.cpp")
    target_link_libraries(herd-dflash2-selector-test PRIVATE herd_dflash2_selector strata_artifact)
    add_test(NAME herd.dflash2_selector COMMAND herd-dflash2-selector-test)
    add_executable(herd-dflash2-selector-gpu-test "${DFLASH2_DIR}/selector/tests/selector_gpu_test.cpp")
    target_link_libraries(herd-dflash2-selector-gpu-test PRIVATE herd_dflash2_selector_gpu herd_dflash2_selector herd_dflash2_loader strata_artifact)
endif()

add_library(herd_dflash2_sampling STATIC "${DFLASH2_DIR}/sampling/src/sampling_rows.cpp")
target_include_directories(herd_dflash2_sampling PUBLIC "${DFLASH2_DIR}/sampling/include")

add_library(herd_dflash2_state STATIC "${DFLASH2_DIR}/state/src/state.cpp")
target_include_directories(herd_dflash2_state PUBLIC "${DFLASH2_DIR}/state/include")
if(NOT MSVC)
    target_compile_options(herd_dflash2_state PRIVATE -Wall -Wextra -Werror)
endif()

# The arithmetic of upstream keep() on a recurrent model. It links nothing from
# this tree: the property belongs to the engine, and a test that shared code with
# a reimplementation would only prove the two spellings agree.
if(HERD_BUILD_TESTS)
    add_executable(herd-dflash2-recurrent-rollback-test
        "${DFLASH2_DIR}/state/tests/recurrent_rollback_test.cpp")
    if(NOT MSVC)
        target_compile_options(herd-dflash2-recurrent-rollback-test PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME herd.dflash2_recurrent_rollback COMMAND herd-dflash2-recurrent-rollback-test)
endif()

# Host-only view of the captured tap ring. It owns no device memory, so it links
# without HIP and its test needs no GPU: the drafter's prefix is a pure function
# of the ring the capture wrote.
#
# The provider is the same kind of host code: it takes an injected device copy,
# so the row decision is testable without a card and the HIP call site stays in
# the TU that owns the stream.
add_library(herd_dflash2_tap_prefix STATIC "${DFLASH2_DIR}/taps/src/tap_prefix.cpp"
    "${DFLASH2_DIR}/taps/src/tap_provider.cpp")
target_include_directories(herd_dflash2_tap_prefix PUBLIC
    "${DFLASH2_DIR}/taps/include" "${DFLASH2_DIR}/driver/include")
if(HERD_BUILD_TESTS)
    add_executable(herd-dflash2-tap-prefix-test "${DFLASH2_DIR}/taps/tests/tap_prefix_test.cpp")
    target_link_libraries(herd-dflash2-tap-prefix-test PRIVATE herd_dflash2_tap_prefix)
    add_test(NAME herd.dflash2_tap_prefix COMMAND herd-dflash2-tap-prefix-test)

    # The last hop before the drafter: which captured rows count as history, and
    # the copy order that keeps a half-landed row out of a proposal.
    add_executable(herd-dflash2-tap-provider-test "${DFLASH2_DIR}/taps/tests/tap_provider_test.cpp")
    target_link_libraries(herd-dflash2-tap-provider-test PRIVATE herd_dflash2_tap_prefix)
    add_test(NAME herd.dflash2_tap_provider COMMAND herd-dflash2-tap-provider-test)
endif()

add_library(herd_dflash2_driver STATIC "${DFLASH2_DIR}/driver/src/window_driver.cpp"
    "${DFLASH2_DIR}/driver/src/draft_session.cpp"
    "${DFLASH2_DIR}/driver/src/prefix_context.cpp")
target_include_directories(herd_dflash2_driver PUBLIC "${DFLASH2_DIR}/driver/include")
if(HERD_BUILD_TESTS)
    add_executable(herd-dflash2-draft-session-test "${DFLASH2_DIR}/driver/tests/draft_session_test.cpp")
    target_link_libraries(herd-dflash2-draft-session-test PRIVATE herd_dflash2_driver)
    add_test(NAME herd.dflash2_draft_session COMMAND herd-dflash2-draft-session-test)
    add_executable(herd-dflash2-prefix-test "${DFLASH2_DIR}/driver/tests/prefix_context_test.cpp")
    target_link_libraries(herd-dflash2-prefix-test PRIVATE herd_dflash2_driver)
    add_test(NAME herd.dflash2_prefix COMMAND herd-dflash2-prefix-test)
endif()

# --- HIP components --------------------------------------------------------
add_library(herd_dflash2_attention_gpu STATIC "${DFLASH2_DIR}/forward/attention/src/attention_gpu.hip")
target_include_directories(herd_dflash2_attention_gpu PUBLIC "${DFLASH2_DIR}/forward/attention/include")
target_link_libraries(herd_dflash2_attention_gpu PUBLIC hip::host herd_dflash2_attention)
target_compile_options(herd_dflash2_attention_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${DFLASH2_HIP_MIN_OPT}>)

add_library(herd_dflash2_conv_gpu STATIC "${DFLASH2_DIR}/forward/conv/src/dynamic_conv_gpu.hip")
target_include_directories(herd_dflash2_conv_gpu PUBLIC "${DFLASH2_DIR}/forward/conv/include")
target_link_libraries(herd_dflash2_conv_gpu PUBLIC hip::host)
target_compile_options(herd_dflash2_conv_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${DFLASH2_HIP_MIN_OPT}>)

add_library(herd_dflash2_elementwise STATIC "${DFLASH2_DIR}/forward/elementwise/src/elementwise.hip")
target_include_directories(herd_dflash2_elementwise PUBLIC "${DFLASH2_DIR}/forward/elementwise/include")
target_link_libraries(herd_dflash2_elementwise PUBLIC hip::host)
target_compile_options(herd_dflash2_elementwise PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${DFLASH2_HIP_MIN_OPT}>)

add_library(herd_dflash2_taps STATIC "${DFLASH2_DIR}/taps/src/taps.hip"
    "${DFLASH2_DIR}/taps/src/ring_drain.hip"
    "${DFLASH2_DIR}/taps/src/passive_capture.cpp"
    "${DFLASH2_DIR}/taps/src/graph_binding.cpp")
target_include_directories(herd_dflash2_taps PUBLIC "${DFLASH2_DIR}/taps/include")
target_link_libraries(herd_dflash2_taps PUBLIC hip::host)
if(HERD_BUILD_TESTS)
    # Host-only, and links no HIP runtime: the live tail's arming and slot
    # decisions must be testable on a machine with no device, so this compiles
    # its own copy of the source instead of the device library. Every refusal
    # rule here guards a row the drafter would otherwise trust under a wrong tag.
    add_executable(herd-dflash2-passive-capture-test
        "${DFLASH2_DIR}/taps/tests/passive_capture_test.cpp"
        "${DFLASH2_DIR}/taps/src/passive_capture.cpp")
    target_include_directories(herd-dflash2-passive-capture-test PRIVATE
        "${DFLASH2_DIR}/taps/include")
    add_test(NAME herd.dflash2_passive_capture COMMAND herd-dflash2-passive-capture-test)

    # Host-only, and links no HIP runtime: the graph binding's rules decide
    # whether a recorded layer may write a row at all, so they must be testable
    # without a card.
    add_executable(herd-dflash2-graph-binding-test
        "${DFLASH2_DIR}/taps/tests/graph_binding_test.cpp"
        "${DFLASH2_DIR}/taps/src/graph_binding.cpp")
    target_include_directories(herd-dflash2-graph-binding-test PRIVATE
        "${DFLASH2_DIR}/taps/include")
    add_test(NAME herd.dflash2_graph_binding COMMAND herd-dflash2-graph-binding-test)

    # The wrap arithmetic runs everywhere; the round trip needs a card and
    # returns 77 without one, which CTest records as skipped. Both halves guard
    # reads no device symptom points at: a slot one past the wrap, or a slot a
    # later arm has already reused.
    add_executable(herd-dflash2-ring-drain-test
        "${DFLASH2_DIR}/taps/tests/ring_drain_test.cpp")
    target_compile_features(herd-dflash2-ring-drain-test PRIVATE cxx_std_17)
    target_include_directories(herd-dflash2-ring-drain-test PRIVATE
        "${DFLASH2_DIR}/taps/include")
    target_link_libraries(herd-dflash2-ring-drain-test PRIVATE herd_dflash2_taps hip::host)
    add_test(NAME herd.dflash2_ring_drain COMMAND herd-dflash2-ring-drain-test)
    set_tests_properties(herd.dflash2_ring_drain PROPERTIES LABELS gpu RESOURCE_LOCK gpu
        SKIP_RETURN_CODE 77 ENVIRONMENT "LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib")
endif()

# Explicit diagnostic adapters only: neither installs a seam or changes the
# product. Their engine headers are private to the pinned upstream version.
add_library(herd_dflash2_engine_capture STATIC "${DFLASH2_DIR}/taps/src/engine_capture.cpp")
target_compile_features(herd_dflash2_engine_capture PUBLIC cxx_std_20)
target_compile_options(herd_dflash2_engine_capture PRIVATE -fno-access-control)
target_include_directories(herd_dflash2_engine_capture PRIVATE
    "${DFLASH2_ROOT}/third_party/upstream/engine/src/poly" "${DFLASH2_UPSTREAM_INCLUDE}")
target_link_libraries(herd_dflash2_engine_capture PUBLIC herd_dflash2_taps hip::host)

# The serving half of the capture is experimental and not installed. A final
# image must explicitly select one capture adapter: static archive resolution
# alone does not guarantee a duplicate-symbol error when both are linked.
add_library(herd_dflash2_tail_seam STATIC "${DFLASH2_DIR}/taps/src/tail_seam.hip")
target_compile_features(herd_dflash2_tail_seam PUBLIC cxx_std_20)
target_compile_options(herd_dflash2_tail_seam PRIVATE -fno-access-control
    $<$<COMPILE_LANGUAGE:HIP>:${DFLASH2_HIP_MIN_OPT}>)
target_include_directories(herd_dflash2_tail_seam PRIVATE
    "${DFLASH2_ROOT}/third_party/upstream/engine/src/poly" "${DFLASH2_UPSTREAM_INCLUDE}")
target_link_libraries(herd_dflash2_tail_seam PUBLIC herd_dflash2_taps hip::host)

# The graph-safe tail: the one capture that may run inside a recorded layer. Its
# launch reads positions from the engine's device buffer (at_, stride 2) and the
# epoch from a device word, so a replay at a later position writes the slot that
# position owns instead of the slot the recording was made at.
add_library(herd_dflash2_graph_capture STATIC "${DFLASH2_DIR}/taps/src/graph_capture.hip")
target_compile_features(herd_dflash2_graph_capture PUBLIC cxx_std_20)
target_compile_options(herd_dflash2_graph_capture PRIVATE -fno-access-control
    $<$<COMPILE_LANGUAGE:HIP>:${DFLASH2_HIP_MIN_OPT}>)
target_include_directories(herd_dflash2_graph_capture PRIVATE
    "${DFLASH2_ROOT}/third_party/upstream/engine/src/poly" "${DFLASH2_UPSTREAM_INCLUDE}")
target_link_libraries(herd_dflash2_graph_capture PUBLIC herd_dflash2_taps hip::host)

add_library(herd_dflash2_engine_window STATIC "${DFLASH2_DIR}/driver/src/engine_window.cpp")
target_include_directories(herd_dflash2_engine_window PRIVATE
    "${DFLASH2_ROOT}/third_party/upstream/engine/src/poly" "${DFLASH2_UPSTREAM_INCLUDE}")
target_link_libraries(herd_dflash2_engine_window PUBLIC herd_dflash2_driver)

# The run-time binding between the engine and the draft source. Host-only: it
# holds an atomic word and the lazy construction rule, so it is testable on a
# machine whose card is busy, and the seam's translation unit is the only place
# that needs the engine's type.
# The committed target rows the drafter attends to. Host-only: the device-to-host
# copy belongs to whoever owns the stream, so the contiguity rules - the ones a
# wrong view would hide - stay testable on a machine with no card.
add_library(herd_dflash2_committed_rows STATIC
    "${DFLASH2_DIR}/integration/src/committed_rows.cpp")
target_compile_features(herd_dflash2_committed_rows PUBLIC cxx_std_20)
target_include_directories(herd_dflash2_committed_rows PUBLIC
    "${DFLASH2_DIR}/integration/include" "${DFLASH2_DIR}/driver/include"
    "${DFLASH2_DIR}/taps/include")
if(NOT MSVC)
    target_compile_options(herd_dflash2_committed_rows PRIVATE -Wall -Wextra -Werror)
endif()

if(HERD_BUILD_TESTS)
    add_executable(herd-dflash2-committed-rows-test
        "${DFLASH2_DIR}/integration/tests/committed_rows_test.cpp")
    target_link_libraries(herd-dflash2-committed-rows-test PRIVATE herd_dflash2_committed_rows)
    if(NOT MSVC)
        target_compile_options(herd-dflash2-committed-rows-test PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME herd.dflash2_committed_rows COMMAND herd-dflash2-committed-rows-test)
endif()

# The hop between a drained ring window and that store: it reduces one tag per
# tap into the one position `adopt` takes, and refuses a row whose taps disagree.
# Host-only, because the copy that produced the window belongs to `drain_ring`.
add_library(herd_dflash2_drained_adopt STATIC
    "${DFLASH2_DIR}/integration/src/drained_adopt.cpp")
target_compile_features(herd_dflash2_drained_adopt PUBLIC cxx_std_20)
target_include_directories(herd_dflash2_drained_adopt PUBLIC
    "${DFLASH2_DIR}/integration/include" "${DFLASH2_DIR}/driver/include"
    "${DFLASH2_DIR}/taps/include")
target_link_libraries(herd_dflash2_drained_adopt PUBLIC herd_dflash2_committed_rows)
if(NOT MSVC)
    target_compile_options(herd_dflash2_drained_adopt PRIVATE -Wall -Wextra -Werror)
endif()

if(HERD_BUILD_TESTS)
    add_executable(herd-dflash2-drained-adopt-test
        "${DFLASH2_DIR}/integration/tests/drained_adopt_test.cpp")
    target_link_libraries(herd-dflash2-drained-adopt-test PRIVATE herd_dflash2_drained_adopt)
    if(NOT MSVC)
        target_compile_options(herd-dflash2-drained-adopt-test PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME herd.dflash2_drained_adopt COMMAND herd-dflash2-drained-adopt-test)
endif()

# One round's capture, start to finish: arm the window the engine is about to
# verify, then drain it and adopt only the rows `keep` accepted. Host code; the
# device copy arrives through the supplied drain, so production passes
# `drain_ring` and a test passes the same fill.
add_library(herd_dflash2_window_capture STATIC
    "${DFLASH2_DIR}/integration/src/window_capture.cpp")
target_compile_features(herd_dflash2_window_capture PUBLIC cxx_std_20)
target_include_directories(herd_dflash2_window_capture PUBLIC
    "${DFLASH2_DIR}/integration/include" "${DFLASH2_DIR}/driver/include"
    "${DFLASH2_DIR}/taps/include")
target_link_libraries(herd_dflash2_window_capture PUBLIC
    herd_dflash2_drained_adopt herd_dflash2_committed_rows herd_dflash2_taps)
if(NOT MSVC)
    target_compile_options(herd_dflash2_window_capture PRIVATE -Wall -Wextra -Werror)
endif()

# Device control for graph window epochs and status, deliberately not installed.
add_library(herd_dflash2_graph_window_device STATIC
    "${DFLASH2_DIR}/integration/src/graph_window_device.cpp")
target_compile_features(herd_dflash2_graph_window_device PUBLIC cxx_std_20)
target_link_libraries(herd_dflash2_graph_window_device PUBLIC
    herd_dflash2_window_capture herd_dflash2_taps hip::host)

if(HERD_BUILD_TESTS)
    add_executable(herd-dflash2-window-capture-test
        "${DFLASH2_DIR}/integration/tests/window_capture_test.cpp")
    target_link_libraries(herd-dflash2-window-capture-test PRIVATE herd_dflash2_window_capture herd_dflash2_driver)
    if(NOT MSVC)
        target_compile_options(herd-dflash2-window-capture-test PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME herd.dflash2_window_capture COMMAND herd-dflash2-window-capture-test)
    set_tests_properties(herd.dflash2_window_capture PROPERTIES
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib")

    # Exercise graph replay, device epoch/status, drain and accepted-row adoption
    # together on a HIP device; no engine hook or model is required.
    add_executable(herd-dflash2-taps-test "${DFLASH2_DIR}/taps/tests/tap_test.cpp")
    target_compile_features(herd-dflash2-taps-test PRIVATE cxx_std_20)
    target_compile_definitions(herd-dflash2-taps-test PRIVATE DFLASH2_GRAPH_WINDOW_TEST)
    target_link_libraries(herd-dflash2-taps-test PRIVATE
        herd_dflash2_graph_window_device herd_dflash2_taps hip::host)
    add_test(NAME herd.dflash2_taps COMMAND herd-dflash2-taps-test)
    set_tests_properties(herd.dflash2_taps PROPERTIES LABELS gpu RESOURCE_LOCK gpu
        SKIP_RETURN_CODE 77 ENVIRONMENT "LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib")
endif()

# The two halves the drafter borrows from the target, owned in one place so the
# factory cannot hand out a `TargetTokenIO` that has already died. It reads the
# engine's private members to size the port, so it carries the same access flag
# as the translation unit that implements the IO.
add_library(herd_dflash2_ports STATIC "${DFLASH2_DIR}/integration/src/ports_assembly.cpp")
target_compile_features(herd_dflash2_ports PUBLIC cxx_std_20)
target_include_directories(herd_dflash2_ports PUBLIC
    "${DFLASH2_DIR}/integration/include" "${DFLASH2_DIR}/driver/include"
    "${DFLASH2_DIR}/forward/model/include" "${DFLASH2_DIR}/taps/include")
# `engine.hpp` is the pinned engine's own header: the port needs the type to size
# itself, exactly as the IO's translation unit does.
target_include_directories(herd_dflash2_ports PRIVATE
    "${DFLASH2_ROOT}/third_party/upstream/engine/src/poly" "${DFLASH2_UPSTREAM_INCLUDE}")
target_link_libraries(herd_dflash2_ports PUBLIC herd_dflash2_committed_rows herd_dflash2_target_io)
if(NOT MSVC)
    target_compile_options(herd_dflash2_ports PRIVATE -fno-access-control -Wall -Wextra -Werror)
endif()

add_library(herd_dflash2_live STATIC "${DFLASH2_DIR}/integration/src/live_source.cpp")
target_compile_features(herd_dflash2_live PUBLIC cxx_std_20)
target_include_directories(herd_dflash2_live PUBLIC "${DFLASH2_DIR}/integration/include"
    "${DFLASH2_DIR}/driver/include")
if(NOT MSVC)
    target_compile_options(herd_dflash2_live PRIVATE -Wall -Wextra -Werror)
endif()
if(HERD_BUILD_TESTS)
    add_executable(herd-dflash2-live-source-test
        "${DFLASH2_DIR}/integration/tests/live_source_test.cpp")
    target_link_libraries(herd-dflash2-live-source-test PRIVATE herd_dflash2_live)
    if(NOT MSVC)
        target_compile_options(herd-dflash2-live-source-test PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME herd.dflash2_live_source COMMAND herd-dflash2-live-source-test)
endif()

set_source_files_properties("${DFLASH2_DIR}/forward/projection/src/projection.cpp" PROPERTIES LANGUAGE HIP)
add_library(herd_dflash2_projection STATIC "${DFLASH2_DIR}/forward/projection/src/projection.cpp")
target_include_directories(herd_dflash2_projection PUBLIC
    "${DFLASH2_DIR}/forward/projection/include" "${DFLASH2_DIR}/loader/include")
target_include_directories(herd_dflash2_projection SYSTEM PRIVATE "${DFLASH2_UPSTREAM_INCLUDE}")
target_link_libraries(herd_dflash2_projection PUBLIC hip::host)

add_library(herd_dflash2_proposal STATIC
    "${DFLASH2_DIR}/forward/model/src/proposal.cpp"
    "${DFLASH2_DIR}/forward/model/src/proposal_gpu.cpp")
target_include_directories(herd_dflash2_proposal PUBLIC "${DFLASH2_DIR}/forward/model/include"
    PRIVATE "${DFLASH2_DIR}/forward/projection/include")
target_link_libraries(herd_dflash2_proposal PUBLIC herd_dflash2_selector herd_dflash2_loader)

add_library(herd_dflash2_target_io STATIC "${DFLASH2_DIR}/forward/model/src/draft_output.cpp")
set_target_properties(herd_dflash2_target_io PROPERTIES CXX_STANDARD 20)
target_compile_options(herd_dflash2_target_io PRIVATE -fno-access-control)
target_include_directories(herd_dflash2_target_io PRIVATE
    "${DFLASH2_DIR}/forward/model/include" "${DFLASH2_DIR}/forward/projection/include"
    "${DFLASH2_DIR}/loader/include" "${DFLASH2_ROOT}/third_party/upstream/engine/src/poly"
    "${DFLASH2_UPSTREAM_INCLUDE}")
target_link_libraries(herd_dflash2_target_io PRIVATE hip::host)

# The forward implementation is reusable independently of the diagnostic
# executable. The final consumer supplies the upstream engine libraries.
add_library(herd_dflash2_forward_gpu STATIC
    "${DFLASH2_DIR}/forward/model/src/gguf_provider.cpp"
    "${DFLASH2_DIR}/forward/model/src/context_gpu.cpp"
    "${DFLASH2_DIR}/forward/model/src/forward_gpu.cpp"
    "${DFLASH2_DIR}/forward/model/src/gguf_weights.cpp")
target_include_directories(herd_dflash2_forward_gpu PUBLIC
    "${DFLASH2_DIR}/forward/model/include"
    PRIVATE "${DFLASH2_UPSTREAM_INCLUDE}" "${DFLASH2_DIR}/forward/conv/include")
target_link_libraries(herd_dflash2_forward_gpu PUBLIC
    herd_dflash2_model herd_dflash2_loader herd_dflash2_projection
    herd_dflash2_elementwise herd_dflash2_attention_gpu herd_dflash2_conv_gpu hip::host)
target_link_libraries(herd_dflash2_proposal PUBLIC herd_dflash2_forward_gpu herd_dflash2_target_io)

# The real Q4_K_M drafter: a DraftSource over the checkpoint, the target's own
# embeddings and output matrix, and the GPU forward. It reads the engine through
# TargetTokenIO only, so no upstream translation unit is hooked.
add_library(herd_dflash2_draft_source STATIC "${DFLASH2_DIR}/driver/src/gguf_draft_source.cpp")
target_include_directories(herd_dflash2_draft_source PUBLIC
    "${DFLASH2_DIR}/driver/include" "${DFLASH2_DIR}/forward/model/include")
target_link_libraries(herd_dflash2_draft_source PUBLIC
    herd_dflash2_driver herd_dflash2_proposal herd_dflash2_selector herd_dflash2_selector_gpu
    herd_dflash2_loader hip::host)

# The plan a service states and the reasons it is refused. Host-only on purpose:
# whether a service drafts at all is decided by its environment, and a machine
# that cannot run the drafter must still be able to check that it would refuse
# for the stated reason rather than fail later inside a round.
add_library(herd_dflash2_source_plan STATIC "${DFLASH2_DIR}/integration/src/source_plan.cpp")
target_compile_features(herd_dflash2_source_plan PUBLIC cxx_std_20)
target_include_directories(herd_dflash2_source_plan PUBLIC
    "${DFLASH2_DIR}/integration/include" "${DFLASH2_DIR}/driver/include")
target_link_libraries(herd_dflash2_source_plan PUBLIC herd_dflash2_live herd_dflash2_driver)
if(NOT MSVC)
    target_compile_options(herd_dflash2_source_plan PRIVATE -Wall -Wextra -Werror)
endif()

# The factory proper. Its whole logic is resolving ports and handing them to
# build_source(), so the part that needs a device stays in the TU that owns the
# GgufDraftSource construction and this wrapper holds no second copy of the
# drafter's geometry rules.
add_library(herd_dflash2_source_factory STATIC "${DFLASH2_DIR}/integration/src/source_factory.cpp")
target_compile_features(herd_dflash2_source_factory PUBLIC cxx_std_20)
target_include_directories(herd_dflash2_source_factory PRIVATE
    "${DFLASH2_DIR}/forward/model/include")
target_link_libraries(herd_dflash2_source_factory PUBLIC
    herd_dflash2_source_plan herd_dflash2_draft_source herd_dflash2_ports)
if(NOT MSVC)
    target_compile_options(herd_dflash2_source_factory PRIVATE -Wall -Wextra -Werror)
endif()

if(HERD_BUILD_TESTS)
    add_executable(herd-dflash2-source-plan-test
        "${DFLASH2_DIR}/integration/tests/source_plan_test.cpp")
    target_link_libraries(herd-dflash2-source-plan-test PRIVATE herd_dflash2_source_plan)
    if(NOT MSVC)
        target_compile_options(herd-dflash2-source-plan-test PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME herd.dflash2_source_plan COMMAND herd-dflash2-source-plan-test)
endif()

herd_declare_feature(dflash2-experiment
    PRIVATE_IMAGE
    OPTION HERD_FEATURE_DFLASH2_EXPERIMENT DEFAULT OFF
    SUMMARY "Experimental single-sequence DFlash2 integration"
    OBJECTS startup/src/product_install.cpp
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/src/poly ${HERD_UPSTREAM_ENGINE_DIR}/include
                         ${DFLASH2_DIR}/seam/include ${DFLASH2_DIR}/startup/include
    LINK_PRIVATE herd_dflash2_engine_capture herd_dflash2_source_factory herd_dflash2_drained_adopt
    HOOK_UPSTREAM_TUS src/poly/engine.cpp src/poly/qwen35.cpp)
if(HERD_FEATURE_DFLASH2_EXPERIMENT_ENABLED)
    target_compile_options(herd_feature_dflash2-experiment PRIVATE -fno-access-control)
    set_target_properties(herd_feature_dflash2-experiment PROPERTIES CXX_STANDARD 20)
endif()

# --- the lookup seam ---------------------------------------------------------
# Generation already carries a verify window for lookup guesses: with --lookup
# on, a round calls strata::spec::SuffixDrafter::propose(int,int32_t*) once and
# verifies w[0..t-1] against the target. That entry is out-of-line and
# non-virtual in the pinned image, so replacing it is enough to have the engine
# verify DFlash2's rows: the window width, the acceptance check, the rollback
# and the policy all stay upstream. Nothing is copied, and an image that never
# installs the seam runs the official function.
if(NOT TARGET dobby_static)
    message(FATAL_ERROR "herd: dflash2 lookup seam needs dobby_static (FetchContent dobby)")
endif()
add_library(herd_dflash2_lookup_seam STATIC "${DFLASH2_DIR}/seam/src/lookup_seam.cpp")
target_compile_features(herd_dflash2_lookup_seam PRIVATE cxx_std_20)
target_include_directories(herd_dflash2_lookup_seam PRIVATE
    "${DFLASH2_DIR}/seam/include" "${DFLASH2_DIR}/driver/include"
    "${DFLASH2_UPSTREAM_INCLUDE}" "${DFLASH2_ROOT}/features/core/include")
target_link_libraries(herd_dflash2_lookup_seam PRIVATE herd_dflash2_driver dobby_static)
if(COMMAND _herd_apply_cet_flag)
    _herd_apply_cet_flag(herd_dflash2_lookup_seam)
elseif(NOT MSVC)
    target_compile_options(herd_dflash2_lookup_seam PRIVATE -fcf-protection=none)
endif()
if(HERD_BUILD_TESTS)
    # Pure mapping: no device, no Dobby, no checkpoint. It holds the arithmetic
    # a round depends on, so it links only the header and cannot go green while
    # the seam's own copy is wrong.
    add_executable(herd-dflash2-lookup-mapping-test
        "${DFLASH2_DIR}/seam/tests/lookup_mapping_test.cpp")
    target_include_directories(herd-dflash2-lookup-mapping-test PRIVATE
        "${DFLASH2_DIR}/seam/include")
    add_test(NAME herd.dflash2_lookup_mapping COMMAND herd-dflash2-lookup-mapping-test)
endif()

# --- the batch (slot) decision layer -----------------------------------------
# Generation serves `--batch N` through a slot loop whose only drafter is the
# target's own MTP block, which Sage's conversion stripped. The loop's contract is
# four symbols in engine.cpp; the one that produces guesses takes the array this
# library fills. It is host-only: no device, no upstream header, no Dobby, and it
# writes no guess outside the vocabulary, because the step reads a guess as a
# token and would commit a row the model has no embedding for.
#
# The round the engine states is now translated here too, not in the hook that
# will one day call it: `plan_engine_round()`/`draft_many_engine()` take the slot
# space (`opt_.batch + 1`), per-sequence positions, and `opt_.max_context`.
# Sequence-local installations select independent sources by upstream sequence ID;
# the caller must provide independent histories and replace them on slot reuse.
# Single-source installations still refuse multi-sequence engine rounds.
# A slot whose second row would start past the context is declined. Upstream declines that slot
# the same way, but `step()` throws when one slips through, which would end the
# round for every other slot as well. What is still missing is the other half:
# nothing installs a replacement for `steps_guesses()` or `draft_many()`, and a
# service started without `--batch-mtp` never asks either one.
add_library(herd_dflash2_batch_seam STATIC "${DFLASH2_DIR}/seam/src/batch_seam.cpp")
target_compile_features(herd_dflash2_batch_seam PUBLIC cxx_std_20)
target_include_directories(herd_dflash2_batch_seam PUBLIC "${DFLASH2_DIR}/seam/include"
    "${DFLASH2_DIR}/driver/include")
if(NOT MSVC)
    target_compile_options(herd_dflash2_batch_seam PRIVATE -Wall -Wextra -Werror)
endif()
if(HERD_BUILD_TESTS)
    add_executable(herd-dflash2-batch-seam-test "${DFLASH2_DIR}/seam/tests/batch_seam_test.cpp")
    target_link_libraries(herd-dflash2-batch-seam-test PRIVATE herd_dflash2_batch_seam)
    if(NOT MSVC)
        target_compile_options(herd-dflash2-batch-seam-test PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME herd.dflash2_batch_seam COMMAND herd-dflash2-batch-seam-test)

    # The translation from an upstream round: tokens, one shared position, and the
    # context limit a second row must fit under. Host-only, for the same reason.
    add_executable(herd-dflash2-batch-round-test "${DFLASH2_DIR}/seam/tests/batch_round_test.cpp")
    target_link_libraries(herd-dflash2-batch-round-test PRIVATE herd_dflash2_batch_seam)
    if(NOT MSVC)
        target_compile_options(herd-dflash2-batch-round-test PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME herd.dflash2_batch_round COMMAND herd-dflash2-batch-round-test)
endif()

# --- startup decision -------------------------------------------------------
# The seam cannot tell a working install from an inert one: DobbyHook succeeds
# on any patchable entry, and an unpadded translation unit still gets patched -
# just not at a point a round can survive. The build knows which of the two it
# produced, so it states that as a macro and this unit refuses to plan an
# install without it. The rest of the decision is the environment: the
# checkpoint has no safe default, and a row count is never clamped.
add_library(herd_dflash2_startup STATIC "${DFLASH2_DIR}/startup/src/startup.cpp")
target_compile_features(herd_dflash2_startup PRIVATE cxx_std_20)
target_include_directories(herd_dflash2_startup PUBLIC "${DFLASH2_DIR}/startup/include"
    "${DFLASH2_DIR}/seam/include" "${DFLASH2_DIR}/driver/include")
if(DFLASH2_LOOKUP_SRC)
    # Public, not private: the test asserts the same decision the library makes,
    # so the two must read one macro rather than two builds of one file.
    target_compile_definitions(herd_dflash2_startup PUBLIC HERD_DFLASH2_LOOKUP_PATCHABLE=1)
endif()
if(NOT MSVC)
    target_compile_options(herd_dflash2_startup PRIVATE -Wall -Wextra -Werror)
endif()

# The act of installing names the engine's own entry, so it is its own library:
# linking it resolves strata::spec::SuffixDrafter::propose from the pinned
# engine and fails the link when that symbol is absent, while the decision above
# stays linkable in a host test that has no engine at all.
add_library(herd_dflash2_startup_install STATIC "${DFLASH2_DIR}/startup/src/startup_install.cpp")
target_compile_features(herd_dflash2_startup_install PRIVATE cxx_std_20)
target_link_libraries(herd_dflash2_startup_install PRIVATE herd_dflash2_startup
    herd_dflash2_lookup_seam)
if(TARGET strata_spec)
    target_link_libraries(herd_dflash2_startup_install PRIVATE strata_spec)
else()
    message(WARNING
        "herd: dflash2 startup install: strata_spec is not a target, so the hooked entry "
        "cannot be resolved; install_planned() must not be linked in this build")
endif()
if(NOT MSVC)
    target_compile_options(herd_dflash2_startup_install PRIVATE -Wall -Wextra -Werror)
endif()

if(HERD_BUILD_TESTS)
    add_executable(herd-dflash2-startup-test "${DFLASH2_DIR}/startup/tests/startup_test.cpp")
    target_include_directories(herd-dflash2-startup-test PRIVATE
        "${DFLASH2_DIR}/startup/include" "${DFLASH2_DIR}/seam/include"
        "${DFLASH2_DIR}/driver/include")
    target_link_libraries(herd-dflash2-startup-test PRIVATE herd_dflash2_startup)
    add_test(NAME herd.dflash2_startup COMMAND herd-dflash2-startup-test)
endif()

# --- real-checkpoint diagnostic --------------------------------------------
# Not a ctest entry: it needs an external Q4_K_M checkpoint and a GPU.
option(HERD_BUILD_DFLASH2_SMOKE "Build the real-checkpoint DFlash2 forward smoke binary" ON)
if(HERD_BUILD_DFLASH2_SMOKE)
    # Optional CPU diagnostic; the external checkpoint is supplied at runtime.
    add_executable(herd-dflash2-gguf-cpu-smoke
        "${DFLASH2_DIR}/forward/model/tests/gguf_cpu_smoke.cpp"
        "${DFLASH2_DIR}/forward/model/src/gguf_weights.cpp")
    target_include_directories(herd-dflash2-gguf-cpu-smoke PRIVATE "${DFLASH2_UPSTREAM_INCLUDE}")
    target_link_libraries(herd-dflash2-gguf-cpu-smoke PRIVATE herd_dflash2_model herd_dflash2_loader)

    # Only libraries built by the root profile may back this diagnostic.
    set(DFLASH2_UPSTREAM_LIBS strata_core strata_kernels)

    if(DFLASH2_UPSTREAM_LIBS)
        add_executable(herd-dflash2-gguf-smoke
            "${DFLASH2_DIR}/forward/model/tests/gguf_forward_smoke.cpp")
        target_include_directories(herd-dflash2-gguf-smoke PRIVATE
            "${DFLASH2_UPSTREAM_INCLUDE}" "${DFLASH2_DIR}/forward/conv/include")
        target_link_libraries(herd-dflash2-gguf-smoke PRIVATE
            herd_dflash2_forward_gpu ${DFLASH2_UPSTREAM_LIBS})

        # Per-operator CPU/GPU parity probe: the whole-model smoke reports one
        # number and cannot say which operator leaves the rounding band. This
        # names the operator. It needs a device, so it is a diagnostic target and
        # is never registered as a test.
        add_executable(herd-dflash2-operator-parity
            "${DFLASH2_DIR}/forward/gguf-smoke/operator_parity_smoke.cpp")
        target_include_directories(herd-dflash2-operator-parity PRIVATE
            "${DFLASH2_UPSTREAM_INCLUDE}" "${DFLASH2_DIR}/forward/conv/include")
        target_link_libraries(herd-dflash2-operator-parity PRIVATE
            herd_dflash2_forward_gpu ${DFLASH2_UPSTREAM_LIBS})

        # No default path: the checkpoint lives outside the repository. Point the
        # cache entry at it, or the acceptance target simply does not exist.
        set(HERD_DFLASH2_CHECKPOINT "" CACHE FILEPATH
            "Real DFlash2 Q4_K_M checkpoint for herd-dflash2-real-accept")
        if(HERD_DFLASH2_CHECKPOINT)
            if(NOT EXISTS "${HERD_DFLASH2_CHECKPOINT}")
                message(FATAL_ERROR
                    "HERD_DFLASH2_CHECKPOINT does not exist: ${HERD_DFLASH2_CHECKPOINT}")
            endif()
            add_custom_target(herd-dflash2-real-accept
                COMMAND herd-dflash2-gguf-smoke "${HERD_DFLASH2_CHECKPOINT}"
                DEPENDS herd-dflash2-gguf-smoke
                COMMENT "DFlash2 real checkpoint forward smoke"
                VERBATIM)
        else()
            message(STATUS "herd: herd-dflash2-real-accept disabled; set -DHERD_DFLASH2_CHECKPOINT=<gguf>")
        endif()
    endif()
endif()

# No production module here.
#
# DFlash2 has no safe way into strata-poly today, and a wiring that is present
# but wrong is worse than one that is absent:
#
#   * `Options::graphs` is on in production, so host-only taps cannot capture
#     graph replay. The experimental device-side tap exists, but its ring
#     lifecycle, accepted-row commit, and device validation are not wired.
#   * `--batch N` decodes through the slot loop, which keeps no `SuffixDrafter`
#     and never calls `propose`; dropping to `--batch 1` to reach the lookup round
#     is not a wiring change, it is a different production configuration.
#
# So this feature stays a library and a diagnostic. The modules above are linked
# into tests only; nothing here reaches the shipped binary.


# Component checks formerly had their own configure projects. Keep the
# tests, but link the same libraries the root graph supplies to the driver.
if(HERD_BUILD_TESTS)
    function(_herd_dflash2_component_test name source)
        string(REPLACE "_" "-" target "herd-dflash2-${name}-test")
        add_executable(${target} "${DFLASH2_DIR}/${source}")
        target_link_libraries(${target} PRIVATE ${ARGN})
        add_test(NAME herd.dflash2_${name} COMMAND ${target})
    endfunction()
    _herd_dflash2_component_test(loader loader/tests/loader_test.cpp herd_dflash2_loader strata_artifact)
    _herd_dflash2_component_test(attention forward/attention/tests/attention_test.cpp herd_dflash2_attention)
    _herd_dflash2_component_test(attention_zero_weight forward/attention/tests/attention_zero_weight_test.cpp herd_dflash2_attention)
    _herd_dflash2_component_test(conv forward/conv/tests/dynamic_conv_test.cpp herd_dflash2_conv)
    _herd_dflash2_component_test(model forward/model/tests/model_test.cpp herd_dflash2_model)
    _herd_dflash2_component_test(sampling sampling/tests/sampling_rows_test.cpp herd_dflash2_sampling)
    _herd_dflash2_component_test(state state/tests/state_test.cpp herd_dflash2_state)
    _herd_dflash2_component_test(window driver/tests/window_driver_test.cpp herd_dflash2_driver)
    _herd_dflash2_component_test(proposal forward/model/tests/proposal_test.cpp herd_dflash2_proposal)
    _herd_dflash2_component_test(selector_quant selector/tests/selector_quant_test.cpp herd_dflash2_selector strata_artifact)
    target_include_directories(herd-dflash2-selector-quant-test PRIVATE "${DFLASH2_UPSTREAM_INCLUDE}")
    _herd_dflash2_component_test(tap_validate taps/tests/tap_validate_test.cpp hip::host)
    target_include_directories(herd-dflash2-tap-validate-test PRIVATE "${DFLASH2_DIR}/taps/src" "${DFLASH2_DIR}/taps/include")

    _herd_dflash2_component_test(attention_gpu forward/attention/tests/attention_gpu_test.cpp herd_dflash2_attention_gpu)
    _herd_dflash2_component_test(conv_gpu forward/conv/tests/dynamic_conv_gpu_test.cpp herd_dflash2_conv herd_dflash2_conv_gpu)
    _herd_dflash2_component_test(elementwise forward/elementwise/tests/elementwise_gpu_test.cpp herd_dflash2_elementwise)
    _herd_dflash2_component_test(projection forward/projection/tests/projection_test.cpp herd_dflash2_projection strata_kernels)
    target_include_directories(herd-dflash2-projection-test PRIVATE "${DFLASH2_UPSTREAM_INCLUDE}")
    foreach(source forward/attention/tests/attention_gpu_test.cpp forward/conv/tests/dynamic_conv_gpu_test.cpp
                   forward/elementwise/tests/elementwise_gpu_test.cpp forward/projection/tests/projection_test.cpp)
        set_source_files_properties("${DFLASH2_DIR}/${source}" PROPERTIES LANGUAGE HIP)
    endforeach()
    foreach(name attention_gpu conv_gpu elementwise projection)
        set_tests_properties(herd.dflash2_${name} PROPERTIES LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77)
    endforeach()
endif()
