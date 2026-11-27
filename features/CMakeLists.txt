# On-demand feature modules, in dependency order.

add_subdirectory(core)
add_subdirectory(turboquant-kv)
add_subdirectory(dflash2)

if(COMMAND herd_finalize_features)
    herd_finalize_features()
endif()
if(COMMAND herd_print_feature_manifest)
    herd_print_feature_manifest()
endif()

add_subdirectory(probes)
