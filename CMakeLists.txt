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
cmake_minimum_required(VERSION 3.25)
if(NOT HERD_CANONICAL_SAGE AND NOT HERD_CUDA_BUILD)
    message(FATAL_ERROR "Use cmake --preset wip-sage or cmake --preset cuda-sm86")
endif()
if(HERD_CANONICAL_SAGE AND NOT CMAKE_BINARY_DIR STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/build/wip-sage")
    message(FATAL_ERROR "Use the wip-sage build directory")
endif()
project(polystrata-herd VERSION 0.1.0 LANGUAGES C CXX)

set(_herd_sage_features "turboquant-kv,yarn-rope,stable-checkpoint,resident-trim,dflash2-experiment,kv-p1-trace,leapquant-v3,batch-copy-draft,grouped-moe")
if(HERD_CANONICAL_SAGE AND (NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1030"
   OR NOT CMAKE_GENERATOR STREQUAL "Ninja"
   OR NOT CMAKE_C_COMPILER STREQUAL "/usr/bin/gcc" OR NOT CMAKE_CXX_COMPILER STREQUAL "/usr/bin/g++"
   OR NOT CMAKE_HIP_COMPILER STREQUAL "/opt/rocm/core-10.2/lib/llvm/bin/clang++"
   OR NOT HERD_FEATURES STREQUAL _herd_sage_features OR NOT STRATA_ENABLE_HIP
   OR NOT HERD_ATTACH_SEAMS OR NOT HERD_BUILD_UPSTREAM OR NOT HERD_BUILD_TESTS OR NOT BUILD_TESTING
   OR NOT HERD_BUILD_DFLASH2
   OR NOT STRATA_BUILD_POLY OR STRATA_BUILD_TESTS
   OR NOT HERD_SAW_ENABLE_HIP OR NOT HERD_LEAPQUANT_HIP_REFERENCE))
    message(FATAL_ERROR "The wip-sage preset's toolchain, feature graph and tests are one configuration")
endif()
unset(_herd_sage_features)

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
if(NOT FETCHCONTENT_SOURCE_DIR_DOBBY AND EXISTS "${CMAKE_SOURCE_DIR}/build/_deps/dobby-src/.git")
    execute_process(COMMAND git -C "${CMAKE_SOURCE_DIR}/build/_deps/dobby-src" rev-parse HEAD
        OUTPUT_VARIABLE _herd_local_dobby OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_herd_local_dobby STREQUAL "5dfc8546954ce3b3198132ab13fddb89ee92cdd7")
        set(FETCHCONTENT_SOURCE_DIR_DOBBY "${CMAKE_SOURCE_DIR}/build/_deps/dobby-src")
    endif()
endif()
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
    if(STRATA_ENABLE_HIP AND NOT CMAKE_HIP_ARCHITECTURES)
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
    # CUDA pinned-memory NUMA placement calls the CPU expert layout; upstream's
    # standalone load utility otherwise omits that static library at link time.
    if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906 AND TARGET strata_core AND TARGET strata_kernels_cpu)
        target_link_libraries(strata_core PUBLIC strata_kernels_cpu)
    endif()
endif()

# Layer 2. Each feature declares its own sources and hook TUs. Hook flags are
# applied after every declaration, in the directory that compiles the TU.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/HerdFeatureModule.cmake")
add_subdirectory(features)
herd_apply_upstream_hook_flags(UPSTREAM_DIR "${HERD_UPSTREAM_ENGINE_DIR}")
add_subdirectory(research/attention-reference)

# Layer 3. An OBJECT feature only reaches a final executable: attaching it to a
# static or object library is refused by herd_attach_features for that reason.
if(HERD_ATTACH_SEAMS AND COMMAND herd_attach_features)
    if(TARGET strata-poly)
        herd_attach_features(strata-poly)
    endif()
    # A leaf target may be declared before another feature. Resolve attachment
    # only once the complete list is known, and keep private features explicit.
    foreach(_image herd-sage-logits herd-dflash2-capture-test)
        if(TARGET ${_image})
            herd_attach_features(${_image})
        endif()
    endforeach()
    if(TARGET herd-p1-sage-logits)
        herd_attach_features(herd-p1-sage-logits MODULES kv-p1-trace)
    endif()
    if(TARGET herd-dflash2-integrated-test)
        herd_attach_features(herd-dflash2-integrated-test MODULES dflash2-experiment)
    endif()
    if(TARGET strata)
        # The Qwen35 TurboQuant seam targets strata-poly's private symbols;
        # strata is a different engine and carries only the core registry.
        target_link_libraries(strata PRIVATE herd::core)
    endif()
endif()
