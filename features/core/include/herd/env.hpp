// herd/env.hpp — shared fail-closed strict 0/1 environment toggle parser.
//
// Pure C++17. No llama, no ggml, no HIP/CUDA/MUSA dependencies.
// Contract-test wrapper symbols (rocm_parse_defer_mulsig_env_value,
// rocm_parse_wo_perhead128_env_value, sym_tp3_parse_rocm_*_env_value,
// tp3_dc::parse_strict_bool_flag) stay intact and may remain standalone or
// delegate here without changing observable behavior.
#pragma once

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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

inline int parse_strict_int_env(const char * tag, const char * name,
                                const char * value, int default_val,
                                int min_val, int max_val) noexcept {
    if (!value || value[0] == '\0') {
        return default_val;
    }
    errno = 0;
    char * end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (errno == ERANGE || end == value || *end != '\0' ||
        parsed < static_cast<long>(min_val) ||
        parsed > static_cast<long>(max_val)) {
        std::fprintf(
            stderr,
            "[%s] FATAL: invalid %s='%s' (expected integer in [%d, %d])\n",
            tag ? tag : "herd", name ? name : "(null)", value,
            min_val, max_val);
        std::fflush(stderr);
        std::abort();
    }
    return static_cast<int>(parsed);
}

inline int parse_strict_int_getenv(const char * tag, const char * name,
                                   int default_val, int min_val,
                                   int max_val) noexcept {
    return parse_strict_int_env(tag, name, std::getenv(name), default_val,
                                min_val, max_val);
}

inline bool env_flag_01(const char * name, bool default_on = false) noexcept {
    if (!name) return default_on;
    const char * v = std::getenv(name);
    if (!v || v[0] == '\0') return default_on;
    if ((v[0] == '0' && v[1] == '\0') ||
        std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 ||
        std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
        std::strcmp(v, "no") == 0 || std::strcmp(v, "NO") == 0 ||
        std::strcmp(v, "none") == 0 || std::strcmp(v, "NONE") == 0) {
        return false;
    }
    if ((v[0] == '1' && v[1] == '\0') ||
        std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
        std::strcmp(v, "yes") == 0 || std::strcmp(v, "YES") == 0) {
        return true;
    }
    return default_on;
}

inline int env_int(const char * name, int default_val, int min_val,
                   int max_val) noexcept {
    if (!name) return default_val;
    const char * v = std::getenv(name);
    if (!v || v[0] == '\0') return default_val;
    errno = 0;
    char * end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (errno == ERANGE || end == v || *end != '\0') return default_val;
    if (parsed < static_cast<long>(min_val)) return min_val;
    if (parsed > static_cast<long>(max_val)) return max_val;
    return static_cast<int>(parsed);
}

inline float env_float(const char * name, float default_val, float min_val,
                       float max_val) noexcept {
    if (!name) return default_val;
    const char * v = std::getenv(name);
    if (!v || v[0] == '\0') return default_val;
    errno = 0;
    char * end = nullptr;
    const float parsed = std::strtof(v, &end);
    if (errno == ERANGE || end == v || *end != '\0' || !std::isfinite(parsed)) {
        return default_val;
    }
    if (parsed < min_val) return min_val;
    if (parsed > max_val) return max_val;
    return parsed;
}

inline const char * env_raw(const char * name) noexcept {
    return name ? std::getenv(name) : nullptr;
}

inline bool env_is_set(const char * name) noexcept {
    return env_raw(name) != nullptr;
}

inline const char * env_str(const char * name,
                            const char * default_val = nullptr) noexcept {
    if (!name) return default_val;
    const char * v = std::getenv(name);
    return (v && v[0] != '\0') ? v : default_val;
}

// Canonical cross-file accessors (single source of truth for multi-file retained vars).
inline bool seam_trace_enabled() noexcept {
    return env_flag_01("HERD_SEAM_TRACE", false);
}

inline bool debug_trace_enabled() noexcept {
    return env_flag_01("HERD_DEBUG", false);
}

inline bool dspark_trace_enabled() noexcept {
    return env_flag_01("HERD_DSPARK_TRACE", false);
}

inline int hachi_min_keys_env(int default_min_keys = 16384) noexcept {
    return env_int("HERD_HACHI_MIN_KEYS", default_min_keys, 128, 1 << 24);
}

inline bool rocm_sym_tp2_enabled_env() noexcept {
    return env_flag_01("HERD_ROCM_SYM_TP2", false);
}

inline bool rocm_sym_tp3_enabled_env() noexcept {
    return env_flag_01("HERD_ROCM_SYM_TP3", false);
}

inline bool rocm_sym_pp_enabled_env() noexcept {
    return env_flag_01("HERD_ROCM_SYM_PP", false);
}


inline bool parse_strict_toggle_env(const char * tag, const char * name,
                                    const char * value,
                                    bool default_on = false) noexcept {
    if (!value || value[0] == '\0') { return default_on; }
    if (std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 ||
        std::strcmp(value, "none") == 0) { return false; }
    if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0) { return true; }
    std::fprintf(stderr, "[%s] FATAL: invalid %s='%s' (expected none|off|0|on|1)\n",
                 tag ? tag : "herd", name ? name : "(null)", value);
    std::fflush(stderr);
    std::abort();
}

inline bool parse_strict_toggle_getenv(const char * tag, const char * name,
                                       bool default_on = false) noexcept {
    return parse_strict_toggle_env(tag, name, name ? std::getenv(name) : nullptr, default_on);
}

inline float parse_strict_float_exclusive_min_env(const char * tag, const char * name,
                                                  const char * value, float default_val,
                                                  float min_exclusive, float max_inclusive) noexcept {
    if (!value || value[0] == '\0') { return default_val; }
    errno = 0;
    char * end = nullptr;
    const float parsed = std::strtof(value, &end);
    if (errno == ERANGE || !end || end == value || *end != '\0' ||
        !std::isfinite(parsed) || !(parsed > min_exclusive) || parsed > max_inclusive) {
        std::fprintf(stderr, "[%s] FATAL: invalid %s='%s' (expected float in (%.4g, %.4g])\n",
                     tag ? tag : "herd", name ? name : "(null)", value, min_exclusive, max_inclusive);
        std::fflush(stderr);
        std::abort();
    }
    return parsed;
}

inline float parse_strict_float_exclusive_min_getenv(const char * tag, const char * name,
                                                     float default_val, float min_exclusive,
                                                     float max_inclusive) noexcept {
    return parse_strict_float_exclusive_min_env(tag, name, name ? std::getenv(name) : nullptr,
                                                default_val, min_exclusive, max_inclusive);
}

inline int env_positive_int_clamped(const char * name, int default_val, int min_val, int max_val) noexcept {
    if (!name) return default_val;
    const char * v = std::getenv(name);
    if (!v || v[0] == '\0') return default_val;
    errno = 0;
    char * end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (errno == ERANGE || end == v || *end != '\0' || parsed <= 0) return default_val;
    if (parsed < static_cast<long>(min_val)) return min_val;
    if (parsed > static_cast<long>(max_val)) return max_val;
    return static_cast<int>(parsed);
}
} // namespace herd
