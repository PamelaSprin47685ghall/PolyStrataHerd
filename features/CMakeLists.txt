# On-demand feature modules, in dependency order.

add_subdirectory(core)
add_subdirectory(turboquant-kv)
# YaRN rope scaling is independent of the KV layout: it seams the rotation entry points, so it
# works under HERD_MODULES=none as well.  Unset HERD_YARN_FACTOR installs no seam.
add_subdirectory(yarn-rope)
add_subdirectory(dflash2)

if(COMMAND herd_finalize_features)
    herd_finalize_features()
endif()
if(COMMAND herd_print_feature_manifest)
    herd_print_feature_manifest()
endif()

add_subdirectory(probes)
