cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(BlockSparseReference LANGUAGES CXX)
  enable_testing()
endif()

add_library(herd-block-sparse-reference STATIC src/reference.cpp)
target_include_directories(herd-block-sparse-reference PUBLIC include)
target_compile_features(herd-block-sparse-reference PUBLIC cxx_std_17)

add_executable(herd-bfla-reference-test tests/reference_test.cpp)
target_link_libraries(herd-bfla-reference-test PRIVATE herd-block-sparse-reference)
add_test(NAME herd.block_sparse_reference COMMAND herd-bfla-reference-test)
