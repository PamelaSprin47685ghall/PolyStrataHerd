# On-demand feature modules, in dependency order.

add_subdirectory(core)
add_subdirectory(qwen4-sm75-routed)
if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    foreach(_herd_hip_only IN ITEMS kv-p1-trace)
        herd_declare_unavailable_feature("${_herd_hip_only}" "CUDA" "HIP-only, CUDA port required")
    endforeach()
    add_subdirectory(turboquant-kv)
    add_subdirectory(stable-checkpoint)
    add_subdirectory(resident-trim)
    add_subdirectory(yarn-rope)
    add_subdirectory(leapquant-v3)
    add_subdirectory(batch-copy-draft)
    add_subdirectory(grouped-moe)
    add_subdirectory(dspark-q4km)
    add_subdirectory(inkling-expert-handoff)
    add_subdirectory(inkling-q8-kv)
    if(HERD_BUILD_TESTS)
        add_subdirectory(turboquant-kv/tests/cuda)
    endif()
    get_property(_herd_cuda_yarn GLOBAL PROPERTY HERD_FEATURE_ENABLED_yarn-rope)
    if(_herd_cuda_yarn)
        set_property(GLOBAL APPEND PROPERTY HERD_COLLECTED_HOOK_TUS src/poly/kernels.cu)
    endif()
    add_subdirectory(probes)
    herd_finalize_features()
    get_property(_herd_unavailable GLOBAL PROPERTY HERD_UNAVAILABLE_FEATURE_NAMES)
    string(JOIN "," _herd_unavailable_csv ${_herd_unavailable})
    target_compile_definitions(herd_core PRIVATE "HERD_UNAVAILABLE_CUDA_MODULES=\"${_herd_unavailable_csv}\"")
    herd_print_feature_manifest()
    return()
endif()
add_subdirectory(turboquant-kv)
# YaRN rope scaling is independent of the KV layout: it seams the rotation entry points, so it
# works under HERD_MODULES=none as well.  Unset HERD_YARN_FACTOR installs no seam.
add_subdirectory(yarn-rope)
# Large host blocks (the 63 MiB conversation checkpoint) are reused instead of munmapped: one such munmap blocks
# the main thread for 1.7-2.0 s on this GPU.  Only spill.cpp's array allocations are redirected; the rest of the
# process keeps the ordinary allocator.
add_subdirectory(stable-checkpoint)
# Resident experts keep their host pages: trim()'s advisory drops made the next answer's first
# prefill wait ~1.8 s when requests arrived back to back on this card.
add_subdirectory(resident-trim)
# LeapQuant V3 is a formal L2 feature (in-place compressed GDN recurrence seam).
# It declares no feature dependency; its OBJECT library materialises only once
# its seam sources land, so a checkout without them still configures.
add_subdirectory(leapquant-v3)
add_subdirectory(batch-copy-draft)
add_subdirectory(grouped-moe)
add_subdirectory(dspark-q4km)
herd_declare_unavailable_feature(inkling-expert-handoff "non-CUDA" "requires NVIDIA CUDA")
herd_declare_unavailable_feature(inkling-q8-kv "non-CUDA" "requires NVIDIA CUDA")

if(STRATA_ENABLE_HIP AND TARGET strata-poly AND TARGET dobby_static)
    # Private executables share the root graph; only their explicit targets
    # link their entry points. No private wrapper reaches normal strata-poly.
    add_subdirectory(kv-runtime/p1-trace)
    add_subdirectory(bfla-v2/private)
    add_subdirectory(leapquant-v3/private)
    add_subdirectory(hachiware/private)
endif()

# Probes are diagnostics: declare them before the feature set is finalized so a
# probe that ever declares a feature (or adds an enabled target) is part of the
# validated graph rather than silently arriving after it.
add_subdirectory(probes)

if(COMMAND herd_finalize_features)
    herd_finalize_features()
endif()
if(COMMAND herd_print_feature_manifest)
    herd_print_feature_manifest()
endif()
