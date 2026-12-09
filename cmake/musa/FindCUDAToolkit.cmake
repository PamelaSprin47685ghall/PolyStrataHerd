# MUSA FindCUDAToolkit shim for HERD_MUSA_BUILD (zero upstream changes).
set(CUDAToolkit_FOUND TRUE)
set(CUDAToolkit_VERSION "12.0.0")
set(CUDAToolkit_VERSION_MAJOR 12)
set(CUDAToolkit_VERSION_MINOR 0)
set(CUDAToolkit_VERSION_PATCH 0)

set(_herd_musa_home "/usr/local/musa")
if(DEFINED ENV{MUSA_HOME} AND NOT "$ENV{MUSA_HOME}" STREQUAL "")
    set(_herd_musa_home "$ENV{MUSA_HOME}")
endif()

set(_herd_musa_compat_inc "${CMAKE_SOURCE_DIR}/features/musa-compat/include")
set(_herd_musa_inc "${_herd_musa_home}/include")
set(CUDAToolkit_INCLUDE_DIRS "${_herd_musa_compat_inc}" "${_herd_musa_inc}")
set(CUDAToolkit_LIBRARY_DIR "${_herd_musa_home}/lib")
set(CUDAToolkit_BIN_DIR "${_herd_musa_home}/bin")

find_library(_herd_musart_lib NAMES musart PATHS "${_herd_musa_home}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(_herd_mublas_lib NAMES mublas PATHS "${_herd_musa_home}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(_herd_musa_lib NAMES musa PATHS /usr/lib/musa /usr/lib64 /usr/lib "${_herd_musa_home}/lib" REQUIRED)

if(NOT TARGET CUDA::cudart)
    add_library(CUDA::cudart INTERFACE IMPORTED)
    target_include_directories(CUDA::cudart BEFORE INTERFACE "${_herd_musa_compat_inc}" "${_herd_musa_inc}")
    target_link_libraries(CUDA::cudart INTERFACE
        $<$<TARGET_EXISTS:herd_musa_runtime_shims>:herd_musa_runtime_shims>
        "${_herd_musart_lib}"
        "${_herd_musa_lib}"
        ${CMAKE_DL_LIBS})
endif()

if(NOT TARGET CUDA::cudart_static)
    add_library(CUDA::cudart_static ALIAS CUDA::cudart)
endif()

if(NOT TARGET CUDA::cublas)
    add_library(CUDA::cublas INTERFACE IMPORTED)
    target_include_directories(CUDA::cublas BEFORE INTERFACE "${_herd_musa_compat_inc}" "${_herd_musa_inc}")
    target_link_libraries(CUDA::cublas INTERFACE
        "${_herd_mublas_lib}"
        CUDA::cudart)
endif()

if(NOT TARGET CUDA::cuda_driver)
    add_library(CUDA::cuda_driver INTERFACE IMPORTED)
    target_link_libraries(CUDA::cuda_driver INTERFACE "${_herd_musa_lib}")
endif()
