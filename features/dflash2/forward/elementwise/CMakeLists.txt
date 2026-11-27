cmake_minimum_required(VERSION 3.24)
project(herd_dflash2_elementwise LANGUAGES CXX HIP)
enable_testing()

find_package(hip CONFIG REQUIRED)

# ROCm clang at -O0 emits a kernel host stub that cannot launch its own device
# code: the first launch fails with hipErrorInvalidDeviceFunction ("the
# operation cannot be performed in the present state") on gfx1030, while -O1 and
# above work. The flag is pinned rather than left to the build type so that an
# unoptimized or Debug configure does not silently produce a binary that fails at
# runtime.
set(HERD_DFLASH2_HIP_MIN_OPT -O1)

add_library(herd_dflash2_elementwise STATIC src/elementwise.hip)
target_compile_features(herd_dflash2_elementwise PUBLIC cxx_std_17)
target_include_directories(herd_dflash2_elementwise PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(herd_dflash2_elementwise PUBLIC hip::host)
target_compile_options(herd_dflash2_elementwise PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${HERD_DFLASH2_HIP_MIN_OPT}>)

add_executable(herd-dflash2-elementwise-test tests/elementwise_gpu_test.cpp)
set_source_files_properties(tests/elementwise_gpu_test.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(herd-dflash2-elementwise-test PRIVATE herd_dflash2_elementwise)
target_compile_options(herd-dflash2-elementwise-test PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${HERD_DFLASH2_HIP_MIN_OPT}>)
add_test(NAME herd.dflash2_elementwise COMMAND herd-dflash2-elementwise-test)
