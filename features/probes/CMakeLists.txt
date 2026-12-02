# Diagnostic probes are never shipped and never link a product. The directory
# exists so the CET discipline check has a target to inspect, and so a future
# probe lands beside the features it explains instead of inside them.
#
# One switch: HERD_BUILD_PROBE, declared in the root CMakeLists.txt. This
# directory used to carry a second, separate option, so -DHERD_BUILD_PROBE=OFF
# still built it and turning the second one on did nothing for herd-probe.

if(NOT HERD_BUILD_PROBE)
    return()
endif()

add_library(herd_probes INTERFACE)
if(COMMAND _herd_apply_cet_flag)
    _herd_apply_cet_flag(herd_probes)
elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
    target_compile_options(herd_probes INTERFACE -fcf-protection=none)
endif()
