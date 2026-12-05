# HerdFeatureModule.cmake — configure-time contract for on-demand feature modules.
#
# Gate and source list live in one call (herd_declare_feature), so an option can
# no longer enable a probe while leaving the seam translation unit compiled, or
# the reverse. Selection is HERD_FEATURES:
#   default              each feature's own option() (and its cache override)
#   all / none / off     force every declared feature on or off
#   phase;nkv            explicit semicolon list (commas accepted): those on, rest off
#   all,-reader          base plus +name / -name refinements
#   default,+prefab-split
# A leading +name/-name with no base word starts from default.
#
# Declare dependencies before their dependents. herd_finalize_features() only
# validates the closed set and records the enabled targets; herd_attach_features()
# is the sole entry point and links those OBJECT libraries directly.

if(NOT DEFINED HERD_FEATURES)
    set(HERD_FEATURES "default" CACHE STRING
        "Feature selection: default, all, none, a semicolon/comma list, or base+/-name (e.g. all,-reader)")
endif()

# Disable x86 CET endbr64 emission on targets containing Dobby replacement
# functions or indirect trampoline entry points. CET is x86/x86_64 only;
# passing -fcf-protection=none on ARM64/aarch64 fails compilation.
# An INTERFACE library owns only INTERFACE usage requirements, so it cannot take
# the PRIVATE form that every compiled target needs.
function(_herd_apply_cet_flag target)
    get_target_property(_herd_cet_type ${target} TYPE)
    set(_herd_cet_scope PRIVATE)
    if(_herd_cet_type STREQUAL "INTERFACE_LIBRARY")
        set(_herd_cet_scope INTERFACE)
    endif()
    if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
        target_compile_options(${target} ${_herd_cet_scope}
            $<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:-fcf-protection=none>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fcf-protection=none>)
    endif()
endfunction()

function(_herd_features_ensure_parsed)
    get_property(_done GLOBAL PROPERTY _HERD_FEATURES_PARSED SET)
    if(_done)
        return()
    endif()

    set(_raw "${HERD_FEATURES}")
    string(STRIP "${_raw}" _raw)
    string(REPLACE "," ";" _tokens "${_raw}")

    set(_clean)
    foreach(_tok IN LISTS _tokens)
        string(STRIP "${_tok}" _tok)
        if(NOT _tok STREQUAL "")
            list(APPEND _clean "${_tok}")
        endif()
    endforeach()

    set(_base "default")
    set(_ops)
    set(_ref_names)
    set(_start 0)
    list(LENGTH _clean _n)
    if(_n GREATER 0)
        list(GET _clean 0 _first)
        if(_first STREQUAL "all" OR _first STREQUAL "default" OR _first STREQUAL "none" OR _first STREQUAL "off")
            set(_base "${_first}")
            if(_base STREQUAL "off")
                set(_base "none")
            endif()
            set(_start 1)
        elseif(_first MATCHES "^[+-]")
            set(_base "default")
            set(_start 0)
        else()
            set(_base "explicit")
            set(_start 0)
        endif()
    endif()

    if(_n GREATER 0)
        math(EXPR _last "${_n} - 1")
        # RANGE walks backwards when the start exceeds the stop. A lone base
        # word ("all") has nothing after it; skip rather than re-read token 0.
        if(_last GREATER_EQUAL _start)
        foreach(_i RANGE ${_start} ${_last})
            list(GET _clean ${_i} _tok)
            if(_tok STREQUAL "all" OR _tok STREQUAL "default" OR _tok STREQUAL "none" OR _tok STREQUAL "off")
                message(FATAL_ERROR
                    "HERD_FEATURES: base word '${_tok}' must be the first token, not a later one ('${HERD_FEATURES}')")
            elseif(_tok MATCHES "^\\+(.+)$")
                if(CMAKE_MATCH_1 STREQUAL "")
                    message(FATAL_ERROR "HERD_FEATURES: empty '+' token in '${HERD_FEATURES}'")
                endif()
                list(APPEND _ops "ADD|${CMAKE_MATCH_1}")
                list(APPEND _ref_names "${CMAKE_MATCH_1}")
            elseif(_tok MATCHES "^-(.+)$")
                if(CMAKE_MATCH_1 STREQUAL "")
                    message(FATAL_ERROR "HERD_FEATURES: empty '-' token in '${HERD_FEATURES}'")
                endif()
                list(APPEND _ops "SUB|${CMAKE_MATCH_1}")
                list(APPEND _ref_names "${CMAKE_MATCH_1}")
            else()
                list(APPEND _ops "ADD|${_tok}")
                list(APPEND _ref_names "${_tok}")
            endif()
        endforeach()
        endif()
    endif()

    set_property(GLOBAL PROPERTY _HERD_FEATURES_PARSED TRUE)
    set_property(GLOBAL PROPERTY _HERD_FEATURES_BASE "${_base}")
    set_property(GLOBAL PROPERTY _HERD_FEATURES_OPS "${_ops}")
    set_property(GLOBAL PROPERTY _HERD_FEATURES_REF_NAMES "${_ref_names}")
endfunction()

# Resolve whether feature <name> is enabled.
# Per-feature cache options (HERD_FEATURE_<UPPER>) are kept untouched by
# HERD_FEATURES overrides so reconfiguring back to HERD_FEATURES=default in the
# same build directory never inherits stale FORCE-mutated OFF/ON values.
function(_herd_feature_enabled name opt summary default out_var)
    _herd_features_ensure_parsed()
    get_property(_base GLOBAL PROPERTY _HERD_FEATURES_BASE)
    get_property(_ops GLOBAL PROPERTY _HERD_FEATURES_OPS)

    option(${opt} "${summary}" ${default})

    if(_base STREQUAL "all")
        set(_enabled ON)
    elseif(_base STREQUAL "none")
        set(_enabled OFF)
    elseif(_base STREQUAL "explicit")
        set(_enabled OFF)
    else()
        if(${opt})
            set(_enabled ON)
        else()
            set(_enabled OFF)
        endif()
    endif()

    if(_ops)
        foreach(_op IN LISTS _ops)
            string(REPLACE "|" ";" _parts "${_op}")
            list(GET _parts 0 _kind)
            list(GET _parts 1 _fname)
            if(_fname STREQUAL "${name}")
                if(_kind STREQUAL "ADD")
                    set(_enabled ON)
                else()
                    set(_enabled OFF)
                endif()
            endif()
        endforeach()
    endif()

    set(${out_var} ${_enabled} PARENT_SCOPE)
endfunction()

# Record an unavailable capability without creating a fake module or objects.
# `all` means all supported features; explicit additions must fail closed.
function(herd_declare_unavailable_feature name backend reason)
    _herd_features_ensure_parsed()
    get_property(_ops GLOBAL PROPERTY _HERD_FEATURES_OPS)
    get_property(_base GLOBAL PROPERTY _HERD_FEATURES_BASE)
    string(TOUPPER "${name}" _upper)
    string(REPLACE "-" "_" _upper "${_upper}")
    set(_requested OFF)
    if(_base STREQUAL "default" AND HERD_FEATURE_${_upper})
        set(_requested ON)
    endif()
    foreach(_op IN LISTS _ops)
        string(REPLACE "|" ";" _parts "${_op}")
        list(GET _parts 0 _kind)
        list(GET _parts 1 _feature)
        if(_feature STREQUAL name)
            if(_kind STREQUAL "ADD")
                set(_requested ON)
            else()
                set(_requested OFF)
            endif()
        endif()
    endforeach()
    if(_requested)
        message(FATAL_ERROR "Feature '${name}' is unavailable on ${backend}: ${reason}")
    endif()
    set_property(GLOBAL PROPERTY HERD_FEATURE_DECLARED_${name} TRUE)
    set_property(GLOBAL PROPERTY HERD_FEATURE_UNAVAILABLE_${name} TRUE)
    set_property(GLOBAL PROPERTY HERD_FEATURE_ENABLED_${name} FALSE)
    set_property(GLOBAL APPEND PROPERTY HERD_DECLARED_FEATURE_NAMES "${name}")
    set_property(GLOBAL APPEND PROPERTY HERD_FEATURE_MANIFEST "${name}|OFF||(unavailable on ${backend}: ${reason})")
    set_property(GLOBAL APPEND PROPERTY HERD_UNAVAILABLE_FEATURE_NAMES "${name}")
endfunction()

function(herd_declare_feature name)
    get_property(_unavailable GLOBAL PROPERTY HERD_FEATURE_UNAVAILABLE_${name})
    if(_unavailable)
        return()
    endif()
    cmake_parse_arguments(HF
        "PRIVATE_IMAGE"
        "OPTION;DEFAULT;SUMMARY"
        "DEPENDS;OBJECTS;HIP_SOURCES;CUDA_SOURCES;API_SOURCES;PUBLIC_INCLUDE_DIRS;PRIVATE_INCLUDE_DIRS;LINK_PUBLIC;LINK_PRIVATE;API_LINK_PUBLIC;API_LINK_PRIVATE;COMPILE_DEFINITIONS;HOOK_UPSTREAM_TUS"
        ${ARGN})

    if(HF_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "herd_declare_feature(${name}): unknown arguments: ${HF_UNPARSED_ARGUMENTS}")
    endif()
    if(NOT DEFINED HF_OPTION OR HF_OPTION STREQUAL ""
       OR NOT DEFINED HF_DEFAULT OR HF_DEFAULT STREQUAL ""
       OR NOT DEFINED HF_SUMMARY OR HF_SUMMARY STREQUAL "")
        message(FATAL_ERROR
            "herd_declare_feature(${name}): OPTION, DEFAULT, and SUMMARY are required")
    endif()
    if(NOT HF_DEFAULT STREQUAL "ON" AND NOT HF_DEFAULT STREQUAL "OFF")
        message(FATAL_ERROR
            "herd_declare_feature(${name}): DEFAULT must be ON or OFF, got '${HF_DEFAULT}'")
    endif()

    get_property(_already GLOBAL PROPERTY HERD_FEATURE_DECLARED_${name} SET)
    if(_already)
        message(FATAL_ERROR "herd_declare_feature(${name}): feature declared twice")
    endif()
    set_property(GLOBAL PROPERTY HERD_FEATURE_DECLARED_${name} TRUE)
    set_property(GLOBAL APPEND PROPERTY HERD_DECLARED_FEATURE_NAMES ${name})
    set_property(GLOBAL PROPERTY HERD_FEATURE_DEPENDS_${name} "${HF_DEPENDS}")

    _herd_feature_enabled("${name}" "${HF_OPTION}" "${HF_SUMMARY}" "${HF_DEFAULT}" _enabled)

    string(TOUPPER "${name}" _upper)
    string(REPLACE "-" "_" _upper "${_upper}")
    set(HERD_FEATURE_${_upper}_ENABLED ${_enabled} PARENT_SCOPE)
    set_property(GLOBAL PROPERTY HERD_FEATURE_ENABLED_${name} ${_enabled})

    if(HF_API_LINK_PUBLIC OR HF_API_LINK_PRIVATE OR HF_API_SOURCES OR HF_PUBLIC_INCLUDE_DIRS)
        if(NOT HF_API_SOURCES AND NOT HF_PUBLIC_INCLUDE_DIRS)
            message(FATAL_ERROR
                "herd_declare_feature(${name}): API_LINK_* requires API_SOURCES or PUBLIC_INCLUDE_DIRS")
        endif()
    endif()

    set(_api "")
    if(HF_API_SOURCES)
        set(_api "herd_${name}_api")
        add_library(${_api} STATIC ${HF_API_SOURCES})
        add_library(herd::${name}_api ALIAS ${_api})
        target_include_directories(${_api} PUBLIC ${HF_PUBLIC_INCLUDE_DIRS})
        if(HF_API_LINK_PUBLIC)
            target_link_libraries(${_api} PUBLIC ${HF_API_LINK_PUBLIC})
        endif()
        if(HF_API_LINK_PRIVATE)
            target_link_libraries(${_api} PRIVATE ${HF_API_LINK_PRIVATE})
        endif()
        set_target_properties(${_api} PROPERTIES
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED YES
            CXX_EXTENSIONS NO)
    elseif(HF_PUBLIC_INCLUDE_DIRS)
        if(HF_API_LINK_PRIVATE)
            message(FATAL_ERROR
                "herd_declare_feature(${name}): API_LINK_PRIVATE needs API_SOURCES (INTERFACE api has no private edge)")
        endif()
        set(_api "herd_${name}_api")
        add_library(${_api} INTERFACE)
        add_library(herd::${name}_api ALIAS ${_api})
        target_include_directories(${_api} INTERFACE ${HF_PUBLIC_INCLUDE_DIRS})
        if(HF_API_LINK_PUBLIC)
            target_link_libraries(${_api} INTERFACE ${HF_API_LINK_PUBLIC})
        endif()
    endif()

    if(_enabled)
        # GPU sources are explicitly backend-specific; absence is a refusal,
        # never an empty implementation pretending the feature is supported.
        if(HF_HIP_SOURCES OR HF_CUDA_SOURCES)
            if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
                if(NOT HF_CUDA_SOURCES)
                    message(FATAL_ERROR "Feature '${name}' has no CUDA implementation")
                endif()
                list(APPEND HF_OBJECTS ${HF_CUDA_SOURCES})
            elseif(STRATA_ENABLE_HIP OR STRATA_HIP_GFX906)
                if(NOT HF_HIP_SOURCES)
                    message(FATAL_ERROR "Feature '${name}' has no HIP implementation")
                endif()
                list(APPEND HF_OBJECTS ${HF_HIP_SOURCES})
            else()
                message(FATAL_ERROR "Feature '${name}' requires a GPU backend")
            endif()
        endif()
        foreach(_dep IN LISTS HF_DEPENDS)
            get_property(_dep_declared GLOBAL PROPERTY HERD_FEATURE_DECLARED_${_dep} SET)
            if(NOT _dep_declared)
                message(FATAL_ERROR
                    "Feature '${name}' requires feature '${_dep}', which has not been declared. Declare dependencies first.")
            endif()
            get_property(_dep_on GLOBAL PROPERTY HERD_FEATURE_ENABLED_${_dep})
            if(NOT _dep_on)
                message(FATAL_ERROR
                    "Feature '${name}' requires feature '${_dep}', which is disabled.")
            endif()
        endforeach()

        if(HF_LINK_PUBLIC OR HF_LINK_PRIVATE OR HF_PRIVATE_INCLUDE_DIRS OR HF_COMPILE_DEFINITIONS)
            if(NOT HF_OBJECTS)
                message(FATAL_ERROR
                    "herd_declare_feature(${name}): LINK_*, PRIVATE_INCLUDE_DIRS, and COMPILE_DEFINITIONS require OBJECTS")
            endif()
        endif()

        if(HF_OBJECTS)
            if(NOT TARGET herd::core AND NOT TARGET herd_core)
                message(FATAL_ERROR
                    "herd_declare_feature(${name}): herd::core must exist before declaring an enabled feature")
            endif()
            set(_feat "herd_feature_${name}")
            add_library(${_feat} OBJECT ${HF_OBJECTS})
            add_library(herd::feature_${name} ALIAS ${_feat})
            # PRIVATE: consumers must link herd::core themselves, exactly once.
            # PUBLIC would emit core's objects once per feature attached to a product.
            target_link_libraries(${_feat} PRIVATE herd::core)
            if(_api)
                target_link_libraries(${_feat} PUBLIC ${_api})
            endif()
            if(HF_LINK_PUBLIC)
                target_link_libraries(${_feat} PUBLIC ${HF_LINK_PUBLIC})
            endif()
            if(HF_LINK_PRIVATE)
                target_link_libraries(${_feat} PRIVATE ${HF_LINK_PRIVATE})
            endif()
            if(HF_PRIVATE_INCLUDE_DIRS)
                target_include_directories(${_feat} PRIVATE ${HF_PRIVATE_INCLUDE_DIRS})
            endif()
            if(HF_COMPILE_DEFINITIONS)
                target_compile_definitions(${_feat} PRIVATE ${HF_COMPILE_DEFINITIONS})
            endif()
            if(MSVC)
                target_compile_options(${_feat} PRIVATE /W4)
                if(HERD_SEAMS_WERROR)
                    target_compile_options(${_feat} PRIVATE /WX)
                endif()
            else()
                target_compile_options(${_feat} PRIVATE $<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:-Wall;-Wextra>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
                if(HERD_SEAMS_WERROR)
                    target_compile_options(${_feat} PRIVATE $<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:-Werror>
                        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>)
                endif()
            endif()
            _herd_apply_cet_flag(${_feat})
            set_target_properties(${_feat} PROPERTIES
                CXX_STANDARD 17
                CXX_STANDARD_REQUIRED YES
                CXX_EXTENSIONS NO)
            if(NOT HF_PRIVATE_IMAGE)
                set_property(GLOBAL APPEND PROPERTY HERD_ENABLED_FEATURE_TARGETS ${_feat})
            endif()
        endif()

        set_property(GLOBAL APPEND PROPERTY HERD_ENABLED_FEATURE_NAMES ${name})
        if(HF_HOOK_UPSTREAM_TUS)
            set_property(GLOBAL APPEND PROPERTY HERD_COLLECTED_HOOK_TUS ${HF_HOOK_UPSTREAM_TUS})
        endif()
    endif()

    string(JOIN "," _dep_text ${HF_DEPENDS})
    if(_enabled)
        set(_status ON)
    else()
        set(_status OFF)
    endif()
    set_property(GLOBAL APPEND PROPERTY HERD_FEATURE_MANIFEST "${name}|${_status}|${_dep_text}|${HF_SUMMARY}")
endfunction()

# Validate HERD_FEATURES and publish the enabled feature targets in a global
# property. This function deliberately creates no link target: CMake does not
# propagate OBJECT libraries through an INTERFACE target's link interface, so a
# linkable aggregate produces a binary that builds cleanly but loads no modules.
# herd_attach_features() is the only path from that property into a final image.
function(herd_finalize_features)
    get_property(_done GLOBAL PROPERTY HERD_FEATURES_FINALIZED)
    if(_done)
        return()
    endif()

    _herd_features_ensure_parsed()
    get_property(_ref_names GLOBAL PROPERTY _HERD_FEATURES_REF_NAMES)
    if(_ref_names)
        get_property(_declared_all GLOBAL PROPERTY HERD_DECLARED_FEATURE_NAMES)
        string(JOIN ", " _declared_text ${_declared_all})
        foreach(_rname IN LISTS _ref_names)
            get_property(_is_decl GLOBAL PROPERTY HERD_FEATURE_DECLARED_${_rname} SET)
            if(NOT _is_decl)
                message(FATAL_ERROR
                    "HERD_FEATURES: unknown feature '${_rname}' in '${HERD_FEATURES}'. "
                    "Declared features: ${_declared_text}")
            endif()
        endforeach()
    endif()

    get_property(_names GLOBAL PROPERTY HERD_ENABLED_FEATURE_NAMES)
    if(_names)
        foreach(_name IN LISTS _names)
            get_property(_deps GLOBAL PROPERTY HERD_FEATURE_DEPENDS_${_name})
            foreach(_dep IN LISTS _deps)
                get_property(_dep_on GLOBAL PROPERTY HERD_FEATURE_ENABLED_${_dep})
                if(NOT _dep_on)
                    string(TOUPPER "${_dep}" _dep_upper)
                    string(REPLACE "-" "_" _dep_upper "${_dep_upper}")
                    message(FATAL_ERROR
                        "Feature '${_name}' requires feature '${_dep}', which is disabled. "
                        "HERD_FEATURES is a closed set and does not pull dependencies. "
                        "Add '${_dep}' to HERD_FEATURES, or set -DHERD_FEATURE_${_dep_upper}=ON when the base is default.")
                endif()
            endforeach()
        endforeach()
    endif()

    set_property(GLOBAL PROPERTY HERD_FEATURES_FINALIZED TRUE)
endfunction()

# Pad every upstream TU an enabled feature named. Disabled features contribute
# nothing, so a build that turned a lane off does not pay for its padding either.
#
# Source-file COMPILE_OPTIONS are directory-scoped to the add_library() caller.
# src/llama.cpp is compiled by <upstream>/src; ggml/src/ggml-alloc.c is compiled
# by <upstream>/ggml/src. Applying every path to <upstream>/src (the historical
# root list) silently drops the ggml flags. Group by the file's own directory.
function(herd_apply_upstream_hook_flags)
    cmake_parse_arguments(HAF "" "UPSTREAM_DIR" "" ${ARGN})
    if(NOT HAF_UPSTREAM_DIR)
        message(FATAL_ERROR "herd_apply_upstream_hook_flags requires UPSTREAM_DIR")
    endif()
    if(NOT IS_ABSOLUTE "${HAF_UPSTREAM_DIR}")
        get_filename_component(HAF_UPSTREAM_DIR "${HAF_UPSTREAM_DIR}" ABSOLUTE)
    endif()

    get_property(_tus GLOBAL PROPERTY HERD_COLLECTED_HOOK_TUS)
    if(NOT _tus)
        return()
    endif()

    set(_seen)
    set(_unique)
    foreach(_rel IN LISTS _tus)
        if(NOT _rel IN_LIST _seen)
            list(APPEND _seen "${_rel}")
            list(APPEND _unique "${_rel}")
        endif()
    endforeach()

    if(MSVC)
        set(HERD_HOOK_FLAGS "/Ob0;/hotpatch")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        # CET (-fcf-protection) is x86/x86_64-only; passing it on ARM64 is a compiler error.
        set(HERD_HOOK_FLAGS -fno-inline -fpatchable-function-entry=4)
    else()
        set(HERD_HOOK_FLAGS -fno-inline -fpatchable-function-entry=16)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
            list(APPEND HERD_HOOK_FLAGS -fcf-protection=none)
        endif()
    endif()
    if(NOT MSVC)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            list(APPEND HERD_HOOK_FLAGS -fno-ipa-cp -fno-ipa-sra -fno-ipa-icf)
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            list(APPEND HERD_HOOK_FLAGS -fno-inline-functions -fno-lto)
        endif()
    endif()
    set(HERD_HOOK_FLAGS "${HERD_HOOK_FLAGS}" PARENT_SCOPE)

    set(_dir_keys)
    foreach(_rel IN LISTS _unique)
        if(IS_ABSOLUTE "${_rel}")
            set(_abs "${_rel}")
        else()
            set(_abs "${HAF_UPSTREAM_DIR}/${_rel}")
        endif()
        get_filename_component(_dir "${_abs}" DIRECTORY)
        # strata-poly's sources live in src/poly, but its add_executable is
        # expanded in the engine root by strata_poly.cmake. CMake source
        # properties belong to the target's directory, not the source's path.
        if(_rel MATCHES "^src/poly/")
            set(_dir "${HAF_UPSTREAM_DIR}")
        elseif(_rel STREQUAL "src/kernels/cuda/iq_kernels.cu")
            # strata_kernels owns the routed launcher in strata_gpu_engine.cmake.
            get_target_property(_dir strata_kernels SOURCE_DIR)
        endif()
        string(MAKE_C_IDENTIFIER "${_dir}" _key)
        if(NOT _key IN_LIST _dir_keys)
            list(APPEND _dir_keys "${_key}")
            set(_dir_path_${_key} "${_dir}")
        endif()
        list(APPEND _dir_srcs_${_key} "${_abs}")
    endforeach()

    foreach(_key IN LISTS _dir_keys)
        foreach(_flag IN LISTS HERD_HOOK_FLAGS)
            set_property(SOURCE ${_dir_srcs_${_key}}
                         DIRECTORY ${_dir_path_${_key}}
                         APPEND PROPERTY COMPILE_OPTIONS
                         "$<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:${_flag}>"
                         "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${_flag}>")
        endforeach()
    endforeach()
endfunction()

# Recursively expand transitive feature dependencies in post-order (dependencies
# before dependents), deduplicating names.
function(_herd_expand_feature_deps name out_var)
    set(_result ${${out_var}})
    if("${name}" IN_LIST _result)
        return()
    endif()
    get_property(_deps GLOBAL PROPERTY HERD_FEATURE_DEPENDS_${name})
    foreach(_dep IN LISTS _deps)
        _herd_expand_feature_deps("${_dep}" _result)
    endforeach()
    if(NOT "${name}" IN_LIST _result)
        list(APPEND _result "${name}")
    endif()
    set(${out_var} "${_result}" PARENT_SCOPE)
endfunction()

# MODULES omitted: link the aggregate (every enabled feature).
# MODULES listed: link herd::core plus those feature object libraries and their
# transitive feature dependencies (in dependency order).
# OPTIONAL skips a listed module (and any branch requiring a disabled module)
# instead of failing.
function(herd_attach_features target)
    cmake_parse_arguments(AF "OPTIONAL" "" "MODULES" ${ARGN})
    if(AF_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "herd_attach_features(${target}): unknown arguments: ${AF_UNPARSED_ARGUMENTS}")
    endif()
    if(NOT TARGET ${target})
        message(FATAL_ERROR "herd_attach_features: target '${target}' does not exist")
    endif()

    get_target_property(_attach_type "${target}" TYPE)
    if(_attach_type STREQUAL "STATIC_LIBRARY" OR _attach_type STREQUAL "OBJECT_LIBRARY")
        message(FATAL_ERROR
            "herd_attach_features(${target}): refusing to attach OBJECT feature modules "
            "to a ${_attach_type}. CMake neither archives PRIVATE OBJECT libraries into a "
            "static/object library nor propagates them to consumers, so the seams would "
            "be silently absent at link time. Attach them to the final EXECUTABLE / "
            "SHARED_LIBRARY / MODULE_LIBRARY (e.g. the product binary), or link the needed "
            "herd::<name>_api headers on the library target.")
    endif()

    herd_finalize_features()

    if(NOT AF_MODULES)
        # An empty-MODULES attach asks for every enabled feature. CMake does NOT
        # propagate an OBJECT library through an INTERFACE target's link interface:
        # the aggregate links in the graph, but its objects never reach the final
        # image, leaving no herd_modules descriptors and silently disabling every
        # seam. Link the same core + OBJECT targets directly, exactly once, instead.
        if(NOT TARGET herd::core)
            message(FATAL_ERROR "herd_attach_features(${target}): herd::core does not exist")
        endif()
        target_link_libraries(${target} PRIVATE herd::core)
        get_property(_all_targets GLOBAL PROPERTY HERD_ENABLED_FEATURE_TARGETS)
        if(_all_targets)
            target_link_libraries(${target} PRIVATE ${_all_targets})
        endif()
    else()
        if(NOT TARGET herd::core)
            message(FATAL_ERROR "herd_attach_features(${target}): herd::core does not exist")
        endif()
        # Feature object libraries PRIVATE-link herd::core, so they do not carry
        # its objects. Link the loader once, then each requested feature plus
        # its transitive dependencies.
        target_link_libraries(${target} PRIVATE herd::core)
        set(_expanded)
        foreach(_req IN LISTS AF_MODULES)
            get_property(_decl GLOBAL PROPERTY HERD_FEATURE_DECLARED_${_req} SET)
            if(NOT _decl)
                message(FATAL_ERROR
                    "herd_attach_features(${target}): unknown feature '${_req}'")
            endif()
            get_property(_on GLOBAL PROPERTY HERD_FEATURE_ENABLED_${_req})
            if(NOT _on)
                if(AF_OPTIONAL)
                    continue()
                endif()
                message(FATAL_ERROR
                    "herd_attach_features(${target}): feature '${_req}' is not enabled")
            endif()
            _herd_expand_feature_deps("${_req}" _expanded)
        endforeach()
        foreach(_name IN LISTS _expanded)
            get_property(_on GLOBAL PROPERTY HERD_FEATURE_ENABLED_${_name})
            if(NOT _on)
                if(AF_OPTIONAL)
                    continue()
                endif()
                message(FATAL_ERROR
                    "herd_attach_features(${target}): transitive dependency '${_name}' is not enabled")
            endif()
            if(NOT TARGET herd::feature_${_name})
                message(FATAL_ERROR
                    "herd_attach_features(${target}): feature '${_name}' is enabled but has no object library")
            endif()
            target_link_libraries(${target} PRIVATE herd::feature_${_name})
        endforeach()
    endif()
    set_property(TARGET ${target} PROPERTY HERD_FEATURES_ATTACHED TRUE)
endfunction()

function(herd_add_test)
    cmake_parse_arguments(HT
        "WERROR"
        "NAME;TARGET;WORKING_DIRECTORY"
        "SOURCES;LINK;INCLUDE_DIRS;COMPILE_DEFINITIONS;FIXTURES_REQUIRED;ARGS;PROPERTIES"
        ${ARGN})
    if(HT_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "herd_add_test: unknown arguments: ${HT_UNPARSED_ARGUMENTS}")
    endif()
    if(NOT DEFINED HT_NAME OR HT_NAME STREQUAL ""
       OR NOT DEFINED HT_TARGET OR HT_TARGET STREQUAL ""
       OR NOT DEFINED HT_SOURCES OR HT_SOURCES STREQUAL "")
        message(FATAL_ERROR "herd_add_test: NAME, TARGET, and SOURCES are required")
    endif()

    add_executable(${HT_TARGET} ${HT_SOURCES})
    if(HT_LINK)
        target_link_libraries(${HT_TARGET} PRIVATE ${HT_LINK})
    endif()
    if(HT_INCLUDE_DIRS)
        target_include_directories(${HT_TARGET} PRIVATE ${HT_INCLUDE_DIRS})
    endif()
    if(HT_COMPILE_DEFINITIONS)
        target_compile_definitions(${HT_TARGET} PRIVATE ${HT_COMPILE_DEFINITIONS})
    endif()
    if(MSVC)
        target_compile_options(${HT_TARGET} PRIVATE /W4)
        if(HT_WERROR)
            target_compile_options(${HT_TARGET} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${HT_TARGET} PRIVATE -Wall -Wextra)
        if(HT_WERROR)
            target_compile_options(${HT_TARGET} PRIVATE -Werror)
        endif()
    endif()
    set_target_properties(${HT_TARGET} PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED YES
        CXX_EXTENSIONS NO)

    add_test(NAME ${HT_NAME} COMMAND ${HT_TARGET} ${HT_ARGS})
    if(HT_WORKING_DIRECTORY)
        set_tests_properties(${HT_NAME} PROPERTIES WORKING_DIRECTORY "${HT_WORKING_DIRECTORY}")
    endif()
    if(HT_FIXTURES_REQUIRED)
        set_tests_properties(${HT_NAME} PROPERTIES FIXTURES_REQUIRED "${HT_FIXTURES_REQUIRED}")
    endif()
    if(HT_PROPERTIES)
        set_tests_properties(${HT_NAME} PROPERTIES ${HT_PROPERTIES})
    endif()
endfunction()

function(herd_print_feature_manifest)
    get_property(_rows GLOBAL PROPERTY HERD_FEATURE_MANIFEST)
    message(STATUS "herd feature modules (HERD_FEATURES='${HERD_FEATURES}'):")
    if(NOT _rows)
        message(STATUS "  (none declared)")
    else()
        foreach(_row IN LISTS _rows)
            string(REPLACE "|" ";" _cols "${_row}")
            list(GET _cols 0 _name)
            list(GET _cols 1 _status)
            list(GET _cols 2 _deps)
            list(GET _cols 3 _summary)
            if(_deps STREQUAL "")
                set(_deps "(none)")
            endif()
            message(STATUS "  [${_status}] ${_name}  deps: ${_deps}  ${_summary}")
        endforeach()
    endif()
    get_property(_tus GLOBAL PROPERTY HERD_COLLECTED_HOOK_TUS)
    if(_tus)
        list(REMOVE_DUPLICATES _tus)
        message(STATUS "herd hooked upstream TUs:")
        foreach(_tu IN LISTS _tus)
            message(STATUS "  ${_tu}")
        endforeach()
    endif()
endfunction()
