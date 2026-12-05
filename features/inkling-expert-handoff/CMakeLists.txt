herd_declare_feature(inkling-expert-handoff
    OPTION HERD_FEATURE_INKLING_EXPERT_HANDOFF
    DEFAULT OFF
    SUMMARY "Inkling CUDA immutable expert ownership and host decode"
    OBJECTS src/mirror.cpp src/decode.cpp src/projection.cpp
    CUDA_SOURCES src/dense.cu src/control.cu
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
    LINK_PRIVATE CUDA::cudart strata_quant strata_kernels
    HOOK_UPSTREAM_TUS src/poly/engine.cpp src/poly/cpu_experts.cpp src/poly/inkling2.cpp)

if(HERD_FEATURE_INKLING_EXPERT_HANDOFF_ENABLED)
    if(NOT TARGET strata-poly OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$" OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "inkling-expert-handoff requires Linux x86-64 CUDA strata-poly")
    endif()
    foreach(_pin IN ITEMS
            "src/poly/kernels.cu;0e911bf0cd949a94d45e3b442234676691ddb3caae1b64e4005d8d1ed2b7aaaf"
            "src/kernels/cuda/native_mmvq.cu;c8d657600af31ae53207eb46c07f235aea7cefe56b668088aca4e5376e4e99c4"
            "src/poly/engine.cpp;bfc71ec35f895b90acbbe5edef4feba1fca10c80622c01db4fc3ebe797933071"
            "src/poly/engine.hpp;0e2d5c4a75306e66eae51c20c29536cbd6768db2caadf5c94b93056c5a56e099"
            "src/poly/cpu_experts.cpp;31e2c190a2759e26f2e5125efb2f8576303f74b550b2683f32487df3b230e5a1"
            "src/poly/cpu_experts.hpp;7e42ac752c386b1388e08eb51cc3fb0c07c47593e3428e4e092d6782f47e2ef7"
            "src/poly/inkling2.cpp;813ca6b65fe372aa81f5c0bb25eeb2d29d1be074d2632720a6db8077c1cbe239"
            "src/poly/inkling2.cu;d68698796a0b3516e26c73cf2cde79b4e55e7b458b1bb849778e68dbee8f5405"
            "src/poly/inkling2_kernels.hpp;7c1d082933e778c5f9bd830617840cc3cd9a9ce19abdcda2441fefa995f72498"
            "src/poly/inkling2.hpp;b19c53dd3588627f9fdf0f63d836cb558fb1111cee82bfe3ed36f8cea8f080fd")
        list(GET _pin 0 _name)
        list(GET _pin 1 _want)
        set(_source "${HERD_UPSTREAM_ENGINE_DIR}/${_name}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_source}")
        file(SHA256 "${_source}" _actual)
        if(NOT _actual STREQUAL _want)
            message(FATAL_ERROR "inkling-expert-handoff: re-audit ${_name} before moving the upstream pin")
        endif()
    endforeach()
    set_property(TARGET herd_feature_inkling-expert-handoff PROPERTY CXX_STANDARD 20)
    target_compile_options(herd_feature_inkling-expert-handoff PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-fno-access-control;-ffp-contract=off;-Wall;-Wextra;-Werror>)
endif()
