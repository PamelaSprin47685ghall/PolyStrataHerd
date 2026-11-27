cmake_minimum_required(VERSION 3.24)
project(herd_dflash2_conv LANGUAGES CXX)
include(CTest)

add_library(herd_dflash2_conv STATIC src/dynamic_conv.cpp)
target_compile_features(herd_dflash2_conv PUBLIC cxx_std_17)
target_include_directories(herd_dflash2_conv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
option(HERD_DFLASH2_CONV_HIP "Build HIP dynamic convolution" OFF)
# ROCm clang at -O0 emits a kernel host stub that cannot launch its own device
# code: the first launch fails with hipErrorInvalidDeviceFunction ("the
# operation cannot be performed in the present state") on gfx1030, while -O1 and
# above work. Pin the minimum so an unoptimized or Debug configure does not
# silently produce a binary that fails at runtime.
set(HERD_DFLASH2_HIP_MIN_OPT -O1)
if(HERD_DFLASH2_CONV_HIP)
    enable_language(HIP)
    find_package(hip CONFIG REQUIRED)
    add_library(herd_dflash2_conv_gpu STATIC src/dynamic_conv_gpu.hip)
    target_include_directories(herd_dflash2_conv_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(herd_dflash2_conv_gpu PUBLIC hip::host)
    target_compile_options(herd_dflash2_conv_gpu PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:${HERD_DFLASH2_HIP_MIN_OPT}>)
    if(BUILD_TESTING)
        add_executable(herd-dflash2-conv-gpu-test tests/dynamic_conv_gpu_test.cpp)
        set_source_files_properties(tests/dynamic_conv_gpu_test.cpp PROPERTIES LANGUAGE HIP)
        target_link_libraries(herd-dflash2-conv-gpu-test PRIVATE herd_dflash2_conv herd_dflash2_conv_gpu)
        target_compile_options(herd-dflash2-conv-gpu-test PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:${HERD_DFLASH2_HIP_MIN_OPT}>)
        add_test(NAME herd.dflash2_conv_gpu COMMAND herd-dflash2-conv-gpu-test)
    endif()
endif()

if(BUILD_TESTING)
    add_executable(herd-dflash2-conv-test tests/dynamic_conv_test.cpp)
    target_link_libraries(herd-dflash2-conv-test PRIVATE herd_dflash2_conv)
    add_test(NAME herd.dflash2_conv COMMAND herd-dflash2-conv-test)
endif()
