# Independent CUDA codec/VMM oracles. These do not register a product feature.
add_executable(herd-kv-extension-v2-test ../kv_extension_v2_test.cpp)
target_compile_features(herd-kv-extension-v2-test PRIVATE cxx_std_17)
target_include_directories(herd-kv-extension-v2-test PRIVATE ${CMAKE_SOURCE_DIR}/features/kv-runtime/include)
add_test(NAME herd.kv_extension_v2 COMMAND herd-kv-extension-v2-test)
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
foreach(codec IN ITEMS turbo3 turbo4 saw4)
    set(kernel "${CMAKE_CURRENT_LIST_DIR}/../../src/${codec}.hip")
    set(test "${CMAKE_CURRENT_LIST_DIR}/../${codec}_codec_test.cpp")
    set_source_files_properties("${kernel}" "${test}" PROPERTIES LANGUAGE CUDA)
    add_executable(herd-cuda-${codec}-codec-test "${kernel}" "${test}")
    target_include_directories(herd-cuda-${codec}-codec-test PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../include" "${CMAKE_CURRENT_LIST_DIR}/.."
        "${CMAKE_SOURCE_DIR}/features/kv-runtime/include")
    target_compile_definitions(herd-cuda-${codec}-codec-test PRIVATE HERD_TURBOQUANT_TEST_DIAGNOSTICS=1)
    set_target_properties(herd-cuda-${codec}-codec-test PROPERTIES CUDA_STANDARD 17)
    add_test(NAME herd.cuda_${codec}_codec COMMAND herd-cuda-${codec}-codec-test)
    set_tests_properties(herd.cuda_${codec}_codec PROPERTIES LABELS gpu RESOURCE_LOCK gpu)
endforeach()
set(attention "${CMAKE_CURRENT_LIST_DIR}/../../src/attention.hip")
set(attention_test "${CMAKE_CURRENT_LIST_DIR}/../turbo3_attention_test.cpp")
set_source_files_properties("${attention}" "${attention_test}" PROPERTIES LANGUAGE CUDA)
add_executable(herd-cuda-turbo3-attention-test "${attention}" "${attention_test}")
target_include_directories(herd-cuda-turbo3-attention-test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../include" "${CMAKE_CURRENT_LIST_DIR}/.."
    "${CMAKE_SOURCE_DIR}/features/kv-runtime/include")
target_compile_definitions(herd-cuda-turbo3-attention-test PRIVATE HERD_TURBOQUANT_TEST_DIAGNOSTICS=1)
set_target_properties(herd-cuda-turbo3-attention-test PROPERTIES CUDA_STANDARD 17)
add_test(NAME herd.cuda_turbo3_attention COMMAND herd-cuda-turbo3-attention-test)
set_tests_properties(herd.cuda_turbo3_attention PROPERTIES LABELS gpu RESOURCE_LOCK gpu)
set(overhaul "${CMAKE_CURRENT_LIST_DIR}/../../src/attention_overhaul.hip")
set_source_files_properties("${overhaul}" PROPERTIES LANGUAGE CUDA)
add_executable(herd-cuda-attention-oracle "${CMAKE_CURRENT_LIST_DIR}/../cuda_attention_oracle.cu"
    "${overhaul}" "${attention}" "${CMAKE_CURRENT_LIST_DIR}/../../src/turbo3.hip"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/turbo4.hip" "${CMAKE_CURRENT_LIST_DIR}/../../src/saw4.hip")
target_include_directories(herd-cuda-attention-oracle PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include"
    "${CMAKE_CURRENT_LIST_DIR}/.." "${CMAKE_SOURCE_DIR}/features/kv-runtime/include"
    "${HERD_UPSTREAM_ENGINE_DIR}/src/poly")
target_compile_definitions(herd-cuda-attention-oracle PRIVATE HERD_TURBOQUANT_TEST_DIAGNOSTICS=1)
target_link_libraries(herd-cuda-attention-oracle PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(herd-cuda-attention-oracle PROPERTIES CUDA_STANDARD 17)
add_test(NAME herd.cuda_attention_oracle COMMAND herd-cuda-attention-oracle)
set_tests_properties(herd.cuda_attention_oracle PROPERTIES LABELS gpu RESOURCE_LOCK gpu)
add_executable(herd-ink-kv-adapter-test "${CMAKE_CURRENT_LIST_DIR}/../ink_kv_adapter_test.cpp")
target_include_directories(herd-ink-kv-adapter-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include"
    "${CMAKE_SOURCE_DIR}/features/kv-runtime/include")
add_test(NAME herd.ink_kv_adapter COMMAND herd-ink-kv-adapter-test)
set(vmm "${CMAKE_CURRENT_LIST_DIR}/../../src/vmm_kv_plane.hip")
set_source_files_properties("${vmm}" PROPERTIES LANGUAGE CUDA)
add_executable(herd-cuda-ink-attention-test "${CMAKE_CURRENT_LIST_DIR}/../ink_kv_attention_test.cu"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/ink_kv_attention.cu"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/bfla_ink.cu"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/hachi_ink.cu"
    "${vmm}"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/turbo3.hip"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/turbo4.hip"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/saw4.hip")
target_include_directories(herd-cuda-ink-attention-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include"
    "${CMAKE_SOURCE_DIR}/features/kv-runtime/include")
target_link_libraries(herd-cuda-ink-attention-test PRIVATE CUDA::cuda_driver)
set_target_properties(herd-cuda-ink-attention-test PROPERTIES CUDA_STANDARD 20)
add_test(NAME herd.cuda_ink_attention COMMAND herd-cuda-ink-attention-test)
set_tests_properties(herd.cuda_ink_attention PROPERTIES LABELS gpu RESOURCE_LOCK gpu)
add_executable(herd-cuda-vmm-test "${CMAKE_CURRENT_LIST_DIR}/../vmm_cuda_test.cu" "${vmm}")
target_include_directories(herd-cuda-vmm-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
target_link_libraries(herd-cuda-vmm-test PRIVATE CUDA::cuda_driver)
set_target_properties(herd-cuda-vmm-test PROPERTIES CUDA_STANDARD 17)
add_test(NAME herd.cuda_vmm COMMAND herd-cuda-vmm-test)
set_tests_properties(herd.cuda_vmm PROPERTIES LABELS gpu RESOURCE_LOCK gpu)

add_executable(herd-cuda-hachi-r32-fastpath-test "${CMAKE_CURRENT_LIST_DIR}/hachi_r32_fastpath_cuda_test.cu"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/hachi_attention.cu"
    "${overhaul}" "${attention}" "${vmm}"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/turbo3.hip"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/turbo4.hip"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/saw4.hip")
target_include_directories(herd-cuda-hachi-r32-fastpath-test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../include"
    "${CMAKE_SOURCE_DIR}/features/core/include"
    "${CMAKE_SOURCE_DIR}/features/kv-runtime/include"
    "${HERD_UPSTREAM_ENGINE_DIR}/src/poly")
target_link_libraries(herd-cuda-hachi-r32-fastpath-test PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS})
set_target_properties(herd-cuda-hachi-r32-fastpath-test PROPERTIES CUDA_STANDARD 20)
add_test(NAME herd.cuda_hachi_r32_fastpath COMMAND herd-cuda-hachi-r32-fastpath-test)
set_tests_properties(herd.cuda_hachi_r32_fastpath PROPERTIES LABELS gpu RESOURCE_LOCK gpu TIMEOUT 60)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME herd.musa_wave_b2_qsa_contract COMMAND ${Python3_EXECUTABLE} -B
    ${CMAKE_CURRENT_SOURCE_DIR}/../musa_wave_b2_qsa_contract_test.py)

set(bfla_dir "${CMAKE_SOURCE_DIR}/features/bfla-v2/cuda")
foreach(provider IN ITEMS bfla hachi)
    if(provider STREQUAL "bfla")
        set(oracle "${bfla_dir}/bfla_ink_cuda_test.cu")
    else()
        set(oracle "${CMAKE_SOURCE_DIR}/features/hachiware/tests/hachi_ink_cuda_test.cu")
    endif()
    set(target herd-cuda-ink-${provider}-test)
    add_executable(${target} "${oracle}" ../../src/bfla_ink.cu)
    target_include_directories(${target} PRIVATE ../../include "${bfla_dir}" "${CMAKE_SOURCE_DIR}/features/kv-runtime/include")
    set_target_properties(${target} PROPERTIES CUDA_STANDARD 20)
    add_test(NAME herd.cuda_ink_${provider} COMMAND ${target})
    set_tests_properties(herd.cuda_ink_${provider} PROPERTIES LABELS gpu RESOURCE_LOCK gpu)
endforeach()
target_sources(herd-cuda-ink-hachi-test PRIVATE ../../src/hachi_ink.cu "${vmm}")
target_link_libraries(herd-cuda-ink-hachi-test PRIVATE CUDA::cuda_driver)

if(TARGET herd-cuda-turboquant-diagnostic)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME herd.cuda_turboquant_model_paths COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/../cuda_model_paths.py
        $<TARGET_FILE:strata-poly> $<TARGET_FILE:herd-cuda-turboquant-diagnostic>)
    set_tests_properties(herd.cuda_turboquant_model_paths PROPERTIES LABELS gpu RESOURCE_LOCK gpu TIMEOUT 30)
    add_test(NAME herd.cuda_qwen4_providers COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/../cuda_model_paths.py
        $<TARGET_FILE:strata-poly> $<TARGET_FILE:herd-cuda-turboquant-diagnostic> --qwen4-providers)
    set_tests_properties(herd.cuda_qwen4_providers PROPERTIES LABELS gpu RESOURCE_LOCK gpu TIMEOUT 12)
    if(TARGET herd_feature_yarn-rope)
        add_test(NAME herd.cuda_yarn_archives COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/../cuda_model_paths.py $<TARGET_FILE:strata-poly>
            $<TARGET_FILE:herd-cuda-turboquant-diagnostic> --yarn)
        set_tests_properties(herd.cuda_yarn_archives PROPERTIES LABELS gpu RESOURCE_LOCK gpu TIMEOUT 12)
    endif()
endif()

if(HERD_ATTACH_SEAMS AND TARGET strata-poly AND TARGET herd_feature_turboquant-kv
   AND TARGET herd_feature_leapquant-v3)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    # Reuse the product's exact hookable engine objects, with a test entry point
    # instead of the service CLI. No second upstream CUDA compilation.
    foreach(model IN ITEMS qwen35 qwen4)
        set(_yarn_arg)
        if(TARGET herd_feature_yarn-rope)
            set(_yarn_arg yarn)
        endif()
        set(target herd-cuda-${model}-state-test)
        add_executable(${target} ${model}_state_test.cpp $<TARGET_OBJECTS:strata-poly>)
        target_include_directories(${target} PRIVATE
            ${HERD_UPSTREAM_ENGINE_DIR}/src/poly ${HERD_UPSTREAM_ENGINE_DIR}/include
            ${CMAKE_SOURCE_DIR}/features/leapquant-v3/include)
        target_compile_options(${target} PRIVATE -fno-access-control)
        target_link_options(${target} PRIVATE LINKER:--wrap=main)
        target_link_libraries(${target} PRIVATE
            strata_poly_mmq strata_kernels strata_spec strata_quant CUDA::cublas CUDA::cudart
            CUDA::cuda_driver Threads::Threads)
        herd_attach_features(${target})
        add_test(NAME herd.cuda_${model}_state COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/${model}_state_test.py $<TARGET_FILE:${target}> ${_yarn_arg})
        set_tests_properties(herd.cuda_${model}_state PROPERTIES LABELS gpu RESOURCE_LOCK gpu TIMEOUT 90)
    endforeach()
    add_test(NAME herd.cuda_qwen4_cold_vmm COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_state_test.py $<TARGET_FILE:herd-cuda-qwen4-state-test> --cold-vmm)
    set_tests_properties(herd.cuda_qwen4_cold_vmm PROPERTIES LABELS gpu RESOURCE_LOCK gpu TIMEOUT 15)
    add_test(NAME herd.cuda_qwen35_cold_vmm COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/qwen35_cold_vmm_test.py
        $<TARGET_FILE:strata-poly> $<TARGET_FILE:herd-cuda-qwen35-state-test>)
    set_tests_properties(herd.cuda_qwen35_cold_vmm PROPERTIES LABELS gpu RESOURCE_LOCK gpu TIMEOUT 30)
    foreach(model IN ITEMS qwen35 qwen4)
        target_sources(herd-cuda-${model}-state-test PRIVATE turboquant_diagnostic.cpp)
    endforeach()
endif()
