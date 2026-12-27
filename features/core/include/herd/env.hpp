// herd/env.hpp — shared fail-closed strict 0/1 environment toggle parser.
//
// Pure C++17. No llama, no ggml, no HIP/CUDA/MUSA dependencies.
// Contract-test wrapper symbols (rocm_parse_defer_mulsig_env_value,
// rocm_parse_wo_perhead128_env_value, sym_tp3_parse_rocm_*_env_value,
// tp3_dc::parse_strict_bool_flag) stay intact and may remain standalone or
// delegate here without changing observable behavior.
#pragma once

#include <cstdio>
#include <cstdlib>

namespace herd {

inline bool parse_strict_01_env(const char * tag, const char * name,
                                const char * value,
                                bool default_on = false) noexcept {
    if (!value || value[0] == '\0') {
        return default_on;
    }
    if (value[0] == '0' && value[1] == '\0') {
        return false;
    }
    if (value[0] == '1' && value[1] == '\0') {
        return true;
    }
    std::fprintf(
        stderr,
        "[%s] FATAL: invalid %s='%s' (expected unset, \"\", '0', or '1')\n",
        tag ? tag : "herd", name ? name : "(null)", value);
    std::fflush(stderr);
    std::abort();
}

inline bool parse_strict_01_getenv(const char * tag, const char * name,
                                   bool default_on = false) noexcept {
    return parse_strict_01_env(tag, name, std::getenv(name), default_on);
}

} // namespace herd
