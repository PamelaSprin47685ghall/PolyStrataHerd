# On-demand feature modules, in dependency order.

add_subdirectory(core)
add_subdirectory(turboquant-kv)
# YaRN rope scaling is independent of the KV layout: it seams the rotation entry points, so it
# works under HERD_MODULES=none as well.  Unset HERD_YARN_FACTOR installs no seam.
add_subdirectory(yarn-rope)
add_subdirectory(dflash2)
# Large host blocks (the 63 MiB conversation checkpoint) are reused instead of munmapped: one such munmap blocks
# the main thread for 1.7-2.0 s on this GPU.  Only spill.cpp's array allocations are redirected; the rest of the
# process keeps the ordinary allocator.
add_subdirectory(stable-checkpoint)
# Resident experts keep their host pages: trim()'s advisory drops made the next answer's first
# prefill wait ~1.8 s when requests arrived back to back on this card.
add_subdirectory(resident-trim)

option(HERD_BUILD_KV_P1_TRACE "Allow a private P1 trace build" OFF)
if(HERD_BUILD_KV_P1_TRACE)
    if(NOT STRATA_ENABLE_HIP OR NOT TARGET strata-poly OR NOT HERD_ATTACH_SEAMS)
        message(FATAL_ERROR "KV P1 trace requires a private HIP strata-poly image with seams attached")
    endif()
    add_subdirectory(kv-runtime/p1-trace)
endif()

option(HERD_BUILD_BFLA_STAGE1_REPLAY "Allow the isolated BFLA Stage1 observer replay" OFF)
if(HERD_BUILD_BFLA_STAGE1_REPLAY)
    if(NOT STRATA_ENABLE_HIP OR NOT TARGET strata-poly OR NOT TARGET dobby_static)
        message(FATAL_ERROR "BFLA Stage1 replay requires a private HIP build and Dobby")
    endif()
    add_subdirectory(bfla-v2/private)
endif()

option(HERD_BUILD_LEAP_GDN_PAIR_REPLAY "Allow isolated Leap GDN pair observation" OFF)
if(HERD_BUILD_LEAP_GDN_PAIR_REPLAY)
    if(NOT STRATA_ENABLE_HIP OR NOT TARGET strata-poly OR NOT TARGET dobby_static)
        message(FATAL_ERROR "Leap GDN pair replay requires a private HIP build and Dobby")
    endif()
    add_subdirectory(leapquant-v3/private)
endif()

option(HERD_BUILD_HACHI_CAPTURE_REPLAY "Allow isolated HachiWare native capture replay" OFF)
if(HERD_BUILD_HACHI_CAPTURE_REPLAY)
    if(NOT STRATA_ENABLE_HIP OR NOT TARGET strata-poly OR NOT TARGET dobby_static)
        message(FATAL_ERROR "HachiWare capture replay requires a private HIP build and Dobby")
    endif()
    add_subdirectory(hachiware/private)
endif()

if(COMMAND herd_finalize_features)
    herd_finalize_features()
endif()
if(COMMAND herd_print_feature_manifest)
    herd_print_feature_manifest()
endif()

add_subdirectory(probes)
