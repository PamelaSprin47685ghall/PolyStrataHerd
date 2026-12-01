# Standalone compile/link witness. No root CMake registration, native hook or serving.
cmake_minimum_required(VERSION 3.24)
project(HerdBflaStage3SparseHip LANGUAGES CXX HIP)
find_package(hip CONFIG REQUIRED)
add_executable(herd-bfla-stage3-sparse-q8-hip-witness EXCLUDE_FROM_ALL witness.hip q8_sparse_device.hip)
target_include_directories(herd-bfla-stage3-sparse-q8-hip-witness PRIVATE "../../include")
set_target_properties(herd-bfla-stage3-sparse-q8-hip-witness PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED YES)
target_link_libraries(herd-bfla-stage3-sparse-q8-hip-witness PRIVATE hip::host)
