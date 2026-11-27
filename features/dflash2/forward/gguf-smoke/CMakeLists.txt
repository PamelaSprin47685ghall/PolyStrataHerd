cmake_minimum_required(VERSION 3.24)
project(herd_dflash2_gguf_smoke LANGUAGES CXX HIP)
find_package(hip CONFIG REQUIRED)
set(BUILD_TESTING OFF CACHE BOOL "Skip nested component tests" FORCE)
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
set(DFLASH2_STRATA_KERNELS "${ROOT}/build-turbo/upstream/libstrata_kernels.a" CACHE FILEPATH "Pinned HIP kernels archive")
if(NOT EXISTS "${DFLASH2_STRATA_KERNELS}")
    message(FATAL_ERROR "Missing DFLASH2_STRATA_KERNELS: ${DFLASH2_STRATA_KERNELS}")
endif()
add_subdirectory("${ROOT}/features/dflash2/loader" loader)
add_subdirectory("${ROOT}/features/dflash2/forward/model" model)
add_subdirectory("${ROOT}/features/dflash2/forward/projection" projection)
add_subdirectory("${ROOT}/features/dflash2/forward/elementwise" elementwise)
add_subdirectory("${ROOT}/features/dflash2/selector" selector)
add_library(herd_dflash2_proposal STATIC ../model/src/proposal.cpp ../model/src/proposal_gpu.cpp)
target_compile_features(herd_dflash2_proposal PUBLIC cxx_std_17)
target_include_directories(herd_dflash2_proposal PUBLIC "${ROOT}/features/dflash2/forward/model/include"
    PRIVATE "${ROOT}/features/dflash2/forward/projection/include")
target_link_libraries(herd_dflash2_proposal PUBLIC herd_dflash2_selector herd_dflash2_loader)
add_executable(herd-dflash2-proposal-test ../model/tests/proposal_test.cpp ../model/src/proposal.cpp)
target_include_directories(herd-dflash2-proposal-test PRIVATE "${ROOT}/features/dflash2/forward/model/include")
target_link_libraries(herd-dflash2-proposal-test PRIVATE herd_dflash2_selector)
add_library(herd_dflash2_target_io STATIC ../model/src/draft_output.cpp)
target_compile_features(herd_dflash2_target_io PUBLIC cxx_std_20)
target_compile_options(herd_dflash2_target_io PRIVATE -fno-access-control)
target_include_directories(herd_dflash2_target_io PRIVATE
    "${ROOT}/features/dflash2/forward/model/include"
    "${ROOT}/features/dflash2/forward/projection/include"
    "${ROOT}/features/dflash2/loader/include"
    "${ROOT}/third_party/upstream/engine/src/poly"
    "${ROOT}/third_party/upstream/engine/include")
target_link_libraries(herd_dflash2_target_io PRIVATE hip::host)
add_executable(herd-dflash2-gguf-smoke
    ../model/tests/gguf_forward_smoke.cpp
    ../model/src/gguf_provider.cpp
    ../model/src/context_gpu.cpp
    ../model/src/forward_gpu.cpp
    ../attention/src/attention_gpu.hip
    ../conv/src/dynamic_conv_gpu.hip
    ../model/src/gguf_weights.cpp
    ${ROOT}/third_party/upstream/engine/src/platform/memory.cpp)
target_compile_features(herd-dflash2-gguf-smoke PRIVATE cxx_std_17)
target_include_directories(herd-dflash2-gguf-smoke PRIVATE
    "${ROOT}/third_party/upstream/engine/include"
    "${ROOT}/features/dflash2/forward/conv/include")
target_link_libraries(herd-dflash2-gguf-smoke PRIVATE
    herd_dflash2_model herd_dflash2_attention herd_dflash2_loader herd_dflash2_projection herd_dflash2_elementwise
    "${DFLASH2_STRATA_KERNELS}" hip::host)

# The per-operator CPU/GPU parity probe is defined once, in the main build
# (`features/dflash2/CMakeLists.txt`, behind HERD_BUILD_DFLASH2_SMOKE), because
# that is the build that has the `herd_dflash2_forward_gpu` aggregate and is the
# one whose binary was device-validated. A second definition here would drift
# from it silently: this standalone project links the component libraries
# directly and compiles the two .hip sources again, so "the probe passed" would
# stop naming one artifact.
