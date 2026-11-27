cmake_minimum_required(VERSION 3.24)
project(herd_dflash2_projection LANGUAGES CXX HIP)
enable_testing()

find_package(hip CONFIG REQUIRED)
get_filename_component(_herd_root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
set(DFLASH2_STRATA_KERNELS "" CACHE FILEPATH "libstrata_kernels.a from the pinned HIP build")

set_source_files_properties(src/projection.cpp PROPERTIES LANGUAGE HIP)
add_library(herd_dflash2_projection STATIC src/projection.cpp)
target_compile_features(herd_dflash2_projection PUBLIC cxx_std_17)
target_include_directories(herd_dflash2_projection PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${_herd_root}/features/dflash2/loader/include")
target_include_directories(herd_dflash2_projection SYSTEM PRIVATE
    "${_herd_root}/third_party/upstream/engine/include")
target_link_libraries(herd_dflash2_projection PUBLIC hip::host)

add_executable(herd-dflash2-projection-test tests/projection_test.cpp)
set_source_files_properties(tests/projection_test.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(herd-dflash2-projection-test PRIVATE herd_dflash2_projection)
target_include_directories(herd-dflash2-projection-test SYSTEM PRIVATE
    "${_herd_root}/third_party/upstream/engine/include")
if(DFLASH2_STRATA_KERNELS)
    target_link_libraries(herd-dflash2-projection-test PRIVATE "${DFLASH2_STRATA_KERNELS}")
endif()
add_test(NAME herd.dflash2_projection COMMAND herd-dflash2-projection-test)
set_tests_properties(herd.dflash2_projection PROPERTIES SKIP_RETURN_CODE 77)
