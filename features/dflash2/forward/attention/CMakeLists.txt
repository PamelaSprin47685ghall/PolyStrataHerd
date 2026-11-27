cmake_minimum_required(VERSION 3.24)
project(herd_dflash2_attention LANGUAGES CXX)
include(CTest)

add_library(herd_dflash2_attention STATIC src/attention.cpp)
target_compile_features(herd_dflash2_attention PUBLIC cxx_std_17)
target_include_directories(herd_dflash2_attention PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

if(BUILD_TESTING)
    add_executable(herd-dflash2-attention-test tests/attention_test.cpp)
    target_link_libraries(herd-dflash2-attention-test PRIVATE herd_dflash2_attention)
    add_test(NAME herd.dflash2_attention COMMAND herd-dflash2-attention-test)

    # CPU-only diagnostic for the attention kernel's rounding rule: it emulates
    # the GPU accumulation and bounds the difference from the reference, so it
    # belongs to the HIP-free target set.
    add_executable(herd-dflash2-attention-rounding-test tests/attention_rounding_test.cpp)
    target_link_libraries(herd-dflash2-attention-rounding-test PRIVATE herd_dflash2_attention)
    add_test(NAME herd.dflash2_attention_rounding COMMAND herd-dflash2-attention-rounding-test)

    # Pins the zero-weight rule the kernel and the reference share: a key whose
    # weight underflowed to zero must contribute nothing, so a non-finite value
    # there cannot poison the row. Host mirror of the kernel loop, no device.
    add_executable(herd-dflash2-attention-zero-weight-test tests/attention_zero_weight_test.cpp)
    target_link_libraries(herd-dflash2-attention-zero-weight-test PRIVATE herd_dflash2_attention)
    add_test(NAME herd.dflash2_attention_zero_weight COMMAND herd-dflash2-attention-zero-weight-test)
endif()

# The HIP attention kernel is a correctness reference, not a production kernel:
# it spends one thread per query head and recomputes normalization and
# trigonometry per key, so it is orders of magnitude slower than a fused
# kernel and must not be used to judge production throughput.
option(HERD_DFLASH2_ATTENTION_HIP "Build the HIP DFlash2 attention reference" OFF)
if(HERD_DFLASH2_ATTENTION_HIP)
    enable_language(HIP)
    find_package(hip CONFIG REQUIRED)
    # ROCm clang at -O0 emits kernel host stubs that cannot launch their own
    # device code on gfx1030 (first launch fails with
    # hipErrorInvalidDeviceFunction). Pin a floor so a Debug or unoptimized
    # configure cannot silently produce a binary that always fails.
    set(HERD_DFLASH2_HIP_MIN_OPT -O1)
    add_library(herd_dflash2_attention_gpu STATIC src/attention_gpu.hip)
    target_compile_features(herd_dflash2_attention_gpu PUBLIC cxx_std_17)
    target_include_directories(herd_dflash2_attention_gpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(herd_dflash2_attention_gpu PUBLIC hip::host herd_dflash2_attention)
    target_compile_options(herd_dflash2_attention_gpu PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:${HERD_DFLASH2_HIP_MIN_OPT}>)

    if(BUILD_TESTING)
        add_executable(herd-dflash2-attention-gpu-test tests/attention_gpu_test.cpp)
        set_source_files_properties(tests/attention_gpu_test.cpp PROPERTIES LANGUAGE HIP)
        target_link_libraries(herd-dflash2-attention-gpu-test PRIVATE herd_dflash2_attention_gpu)
        target_compile_options(herd-dflash2-attention-gpu-test PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:${HERD_DFLASH2_HIP_MIN_OPT}>)
        add_test(NAME herd.dflash2_attention_gpu COMMAND herd-dflash2-attention-gpu-test)
    endif()
endif()
