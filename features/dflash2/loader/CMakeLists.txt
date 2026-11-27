cmake_minimum_required(VERSION 3.24)
project(herd_dflash2_loader LANGUAGES CXX)
include(CTest)

get_filename_component(_herd_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
add_library(herd_dflash2_loader STATIC src/loader.cpp)
target_compile_features(herd_dflash2_loader PUBLIC cxx_std_17)
target_include_directories(herd_dflash2_loader
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${_herd_root}/third_party/upstream/engine/include")
if(BUILD_TESTING)
    add_executable(herd-dflash2-loader-test tests/loader_test.cpp)
    target_link_libraries(herd-dflash2-loader-test PRIVATE herd_dflash2_loader)
    add_test(NAME herd.dflash2_loader COMMAND herd-dflash2-loader-test)
endif()
