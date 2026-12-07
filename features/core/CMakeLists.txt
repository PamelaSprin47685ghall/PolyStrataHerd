# features/core — the selector (pure C++17) and the one installer.
#
# herd_module_selector has no upstream, Dobby, or product dependency, so its
# test runs without a checkout. herd_core is OBJECT, not STATIC: a static
# archive that only holds a constructor and a linker section is dropped by the
# linker, and the product then ships unpatched with no error.
#
# herd_core links no product library. That is the point of this tree: the
# runtime knows about seams and modules, never about the engine it rides on.
# The probe TU (probes/herd_smoke_seams.cpp) is the only place that names a
# seam target, and it names its own functions.

include(GNUInstallDirs)
find_package(Threads REQUIRED)

add_library(herd_module_selector STATIC src/herd_module_selector.cpp)
add_library(herd::module_selector ALIAS herd_module_selector)
target_compile_features(herd_module_selector PUBLIC cxx_std_17)
target_include_directories(herd_module_selector PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_options(herd_module_selector PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra>)
if(HERD_SEAMS_WERROR)
    target_compile_options(herd_module_selector PRIVATE
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Werror>)
endif()

add_library(herd_core OBJECT src/herd_patch.cpp)
add_library(herd::core ALIAS herd_core)
target_compile_features(herd_core PUBLIC cxx_std_17 PRIVATE cxx_std_20)
target_include_directories(herd_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(herd_core PUBLIC
    herd::module_selector dobby_static ${CMAKE_DL_LIBS} Threads::Threads)
target_compile_options(herd_core PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra>)
if(HERD_SEAMS_WERROR)
    target_compile_options(herd_core PRIVATE
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Werror>)
endif()
if(COMMAND _herd_apply_cet_flag)
    _herd_apply_cet_flag(herd_core)
elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
    target_compile_options(herd_core PRIVATE -fcf-protection=none)
endif()

if(HERD_BUILD_TESTS)
    add_executable(herd-module-loader-test tests/herd_module_loader_test.cpp)
    target_link_libraries(herd-module-loader-test PRIVATE herd::module_selector)
    target_compile_features(herd-module-loader-test PRIVATE cxx_std_17)
    target_compile_options(herd-module-loader-test PRIVATE
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Werror>)
    add_test(NAME herd.module_loader COMMAND herd-module-loader-test)

    if(HERD_BUILD_PROBE)
        # Installs from its own constructor. The runtime TU and the smoke seams
        # are separate: core stays free of upstream headers, and the probe is
        # still the runtime that ships, not a copy of it.
        add_executable(herd-probe
            src/herd_patch.cpp
            probes/herd_smoke_seams.cpp)
        target_compile_definitions(herd-probe PRIVATE HERD_PROBE_MAIN=1)
        target_compile_features(herd-probe PRIVATE cxx_std_20)
        target_include_directories(herd-probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_options(herd-probe PRIVATE
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra>)
        if(COMMAND _herd_apply_cet_flag)
            _herd_apply_cet_flag(herd-probe)
        elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
            target_compile_options(herd-probe PRIVATE -fcf-protection=none)
        endif()
        target_link_libraries(herd-probe PRIVATE
            herd::module_selector dobby_static ${CMAKE_DL_LIBS} Threads::Threads)
        add_test(NAME herd.seams COMMAND herd-probe)
    endif()

    # The registry and orphan-seam contracts are not probe diagnostics: a
    # configure with -DHERD_BUILD_PROBE=OFF must still register them, or the
    # gate silently loses two of its only tests over the loader's selection.
    # Needs the registry still open when main() starts, so auto-install is off.
    add_executable(herd-registry-test tests/herd_registry_test.cpp)
    target_compile_features(herd-registry-test PRIVATE cxx_std_17)
    target_compile_options(herd-registry-test PRIVATE
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra>)
    if(COMMAND _herd_apply_cet_flag)
        _herd_apply_cet_flag(herd-registry-test)
    elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
        target_compile_options(herd-registry-test PRIVATE -fcf-protection=none)
    endif()
    target_link_libraries(herd-registry-test PRIVATE
        herd::core dobby_static ${CMAKE_DL_LIBS} Threads::Threads)
    add_test(NAME herd.registry COMMAND herd-registry-test)
    set_tests_properties(herd.registry PROPERTIES ENVIRONMENT "HERD_NO_AUTOLOAD=1")

    # Own image: a successful install in the parent would abort on the orphan
    # descriptor before the child could be observed.
    add_executable(herd-orphan-seam-test tests/herd_orphan_seam_test.cpp)
    target_compile_features(herd-orphan-seam-test PRIVATE cxx_std_17)
    target_compile_options(herd-orphan-seam-test PRIVATE
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra>)
    if(COMMAND _herd_apply_cet_flag)
        _herd_apply_cet_flag(herd-orphan-seam-test)
    elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
        target_compile_options(herd-orphan-seam-test PRIVATE -fcf-protection=none)
    endif()
    target_link_libraries(herd-orphan-seam-test PRIVATE
        herd::core dobby_static ${CMAKE_DL_LIBS} Threads::Threads)
    add_test(NAME herd.orphan_seam COMMAND herd-orphan-seam-test)
    set_tests_properties(herd.orphan_seam PROPERTIES ENVIRONMENT "HERD_NO_AUTOLOAD=1")

    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME herd.vision_theoretical_gate_self COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_SOURCE_DIR}/features/vision-q4km/tools/test_vision_theoretical_gate.py --self-test)
    add_test(NAME herd.no_gross_error_audit_self COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_SOURCE_DIR}/features/turboquant-kv/tests/audit_no_gross_error.py --self-test)
    add_test(NAME herd.remote_hip_verify_self COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_SOURCE_DIR}/tools/verify_remote_hip_matrix.py --self-test)
    add_test(NAME herd.remote_sm75_verify_self COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_SOURCE_DIR}/tools/verify_remote_sm75_matrix.py --self-test)
endif()
