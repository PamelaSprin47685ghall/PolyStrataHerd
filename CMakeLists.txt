# PolyStrataHerd — clean-room overlay on a pinned upstream.
#
# third_party/upstream is PolyStrata, unmodified and pinned by submodule. CMake
# only adds hook-safe compile options to the translation units named by enabled
# feature modules. Behaviour lives in features/ (on-demand seams); no product
# source is copied here and no upstream line is edited.
#
#   Layer 0  pinned upstream (PolyStrata engine) + Dobby
#   Layer 1  (reserved) pure libraries
#   Layer 2  features/  on-demand modules; hook flags applied here
#   Layer 3  products attach features themselves
#
# Version 1 declares no feature. The binary therefore carries the module and
# seam sections with only their null anchors, and behaves exactly like the
# official engine: zero patches, zero behavioural difference.
cmake_minimum_required(VERSION 3.24)
project(polystrata-herd VERSION 0.1.0 LANGUAGES C CXX)

# The engine is C++20 throughout; the herd runtime is C++17-compatible.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CTest)
enable_testing()
find_package(Threads REQUIRED)

option(HERD_BUILD_UPSTREAM "Configure the pinned upstream engine" ON)
option(HERD_BUILD_TESTS "Build herd unit and contract tests" ON)
option(HERD_BUILD_PROBE "Build herd-probe, the seam smoke test" ON)
option(HERD_BUILD_MODULES "Build the self-developed libraries and drivers" OFF)
option(HERD_SEAMS_WERROR "Treat feature-module warnings as errors" OFF)
option(HERD_ATTACH_SEAMS "Attach enabled feature modules to product binaries" ON)

set(HERD_UPSTREAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/upstream"
    CACHE PATH "Pinned PolyStrata checkout (read-only)")
set(HERD_UPSTREAM_ENGINE_DIR "${HERD_UPSTREAM_DIR}/engine")

# Dobby: pinned by commit, static, near-branch trampoline + symbol resolver.
# A fresh configure clones over the network. Repeat work should reuse a tree:
#   cmake -S . -B <dir> -DFETCHCONTENT_SOURCE_DIR_DOBBY=$PWD/build/_deps/dobby-src
# That bypasses PATCH_COMMAND, so the tree must already carry tools/patch-dobby.sh.
include(FetchContent)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "" FORCE)
FetchContent_Declare(dobby
    GIT_REPOSITORY https://github.com/jmpews/Dobby
    GIT_TAG        5dfc8546954ce3b3198132ab13fddb89ee92cdd7
    GIT_SHALLOW    FALSE
    PATCH_COMMAND  sh "${CMAKE_CURRENT_SOURCE_DIR}/tools/patch-dobby.sh")
set(DOBBY_GENERATE_SHARED OFF CACHE BOOL "" FORCE)
set(DOBBY_DEBUG           OFF CACHE BOOL "" FORCE)
set(NearBranch            ON  CACHE BOOL "" FORCE)
set(Plugin.SymbolResolver ON  CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(dobby)

# Layer 0. PolyStrata's engine is its own project. It reads
# CMAKE_CURRENT_SOURCE_DIR, never CMAKE_SOURCE_DIR, so add_subdirectory is the
# supported embedding; the two facts it cannot discover for itself are set
# before the call.
if(HERD_BUILD_UPSTREAM)
    # The engine defaults HIP to gfx1100 when no architecture is given, which
    # would build code the card cannot run. This machine is gfx1030.
    if(NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES gfx1030 CACHE STRING "HIP GPU architectures" FORCE)
    endif()
    # ROCm installs its package configs under <prefix>/lib/cmake/<pkg>. The
    # engine's find_package(hip CONFIG REQUIRED) has no search hint of its own,
    # so a prefix outside CMake's defaults fails before any compiler work.
    # Extending CMAKE_PREFIX_PATH here keeps that a configure detail of this
    # tree instead of a flag every caller must remember; an explicit
    # -DCMAKE_PREFIX_PATH (or -Dhip_DIR) still takes precedence, because the
    # list is only extended.
    if(STRATA_ENABLE_HIP)
        set(_herd_rocm_candidates "")
        if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
            list(APPEND _herd_rocm_candidates "$ENV{ROCM_PATH}")
        endif()
        file(GLOB _herd_rocm_versioned LIST_DIRECTORIES true /opt/rocm-*)
        list(APPEND _herd_rocm_candidates /opt/rocm ${_herd_rocm_versioned})
        file(GLOB _herd_rocm_nested LIST_DIRECTORIES true /opt/rocm/core-*)
        list(APPEND _herd_rocm_candidates ${_herd_rocm_nested})
        foreach(_herd_rocm IN LISTS _herd_rocm_candidates)
            if(EXISTS "${_herd_rocm}/lib/cmake/hip/hip-config.cmake")
                list(APPEND CMAKE_PREFIX_PATH "${_herd_rocm}")
                message(STATUS "herd: HIP enabled; ROCm CMake prefix ${_herd_rocm}")
            endif()
        endforeach()
        # Overlay targets share HIP with the upstream directory.
        enable_language(HIP)
        find_package(hip CONFIG REQUIRED)
        find_package(hipblas CONFIG REQUIRED)
    endif()
    # Defaults only: a -D on the command line still wins.
    set(STRATA_BUILD_POLY   ON  CACHE BOOL "Build strata-poly" )
    set(STRATA_BUILD_TESTS  OFF CACHE BOOL "Build the upstream test suite")
    add_subdirectory("${HERD_UPSTREAM_ENGINE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/upstream")
endif()

# Layer 2. Each feature declares its own sources and hook TUs. Hook flags are
# applied after every declaration, in the directory that compiles the TU.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/HerdFeatureModule.cmake")
add_subdirectory(features)
herd_apply_upstream_hook_flags(UPSTREAM_DIR "${HERD_UPSTREAM_ENGINE_DIR}")

# Layer 3. An OBJECT feature only reaches a final executable: attaching it to a
# static or object library is refused by herd_attach_features for that reason.
if(HERD_ATTACH_SEAMS AND COMMAND herd_attach_features)
    if(TARGET strata-poly)
        herd_attach_features(strata-poly)
    endif()
    if(TARGET strata)
        # The Qwen35 TurboQuant seam targets strata-poly's private symbols;
        # strata is a different engine and carries only the core registry.
        target_link_libraries(strata PRIVATE herd::core)
    endif()
endif()
