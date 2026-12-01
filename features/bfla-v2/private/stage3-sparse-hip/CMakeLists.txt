# Device witness in the root build. No native hook or serving.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    message(FATAL_ERROR "Configure this checkout from its root with cmake --preset wip-sage")
endif()
add_executable(herd-bfla-stage3-sparse-q8-hip-witness EXCLUDE_FROM_ALL witness.hip q8_sparse_device.hip)
target_include_directories(herd-bfla-stage3-sparse-q8-hip-witness PRIVATE "../../include")
set_target_properties(herd-bfla-stage3-sparse-q8-hip-witness PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED YES)
target_link_libraries(herd-bfla-stage3-sparse-q8-hip-witness PRIVATE hip::host)
