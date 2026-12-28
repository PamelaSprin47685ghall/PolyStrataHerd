#include <herd/env.hpp>
#include "yarn_config.hpp"
#include "yarn_rows.hpp"

#include "runtime.hpp"
#include <herd_kv/session_binding.hpp>
#include <strata/core/conversation_file.hpp>
#include <dobby.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>

// Standalone kernel/engine witnesses do not contain the service's SAVE/RESTORE.
extern const bool herd_yarn_no_session __attribute__((weak));


namespace {
using namespace strata::poly;
constexpr auto owner = "yarn-rope";
using RopeFn = decltype(&head_norm_rope);
using RowsFn = decltype(&head_norm_rope_rows);
using ShapeFn = void (*)(Engine*);
RopeFn original_rope;
RowsFn original_rows;
ShapeFn original_shape;
decltype(&head_norm_rope_yarn) yarn_rope;

herd::yarn::Params requested;
RopeYarn yarn;
int head_dim = 256;
int rotation_dims = 64;
float theta = 0;
bool configured = false;

[[noreturn]] void bad_config(const char* name, const char* rule) {
    std::fprintf(stderr, "[herd] yarn-rope: %s %s\n", name, rule);
    std::abort();
}

double number(const char* name, const char* raw) {
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    if (end == raw || *end != '\0' || !std::isfinite(v)) bad_config(name, "must be a finite number");
    return v;
}

double env_num(const char* name, double fallback) {
    const char* raw = herd::env_str(name);
    return raw ? number(name, raw) : fallback;
}

void preflight() {
    const char* raw = herd::env_str("HERD_YARN_FACTOR");
    if (!raw || !std::strcmp(raw, "off") || !std::strcmp(raw, "none") || !std::strcmp(raw, "0")) return;
    requested.factor = number("HERD_YARN_FACTOR", raw);
    if (!(requested.factor > 1.0) || float(1.0 / requested.factor) == 0.f)
        bad_config("HERD_YARN_FACTOR", "must be > 1 with a representable reciprocal");
    requested.orig_ctx = env_num("HERD_YARN_ORIG_CTX", 0);
    requested.freq_base = env_num("HERD_YARN_FREQ_BASE", 0);
    requested.ext_factor = env_num("HERD_YARN_EXT_FACTOR", requested.ext_factor);
    requested.beta_fast = env_num("HERD_YARN_BETA_FAST", requested.beta_fast);
    requested.beta_slow = env_num("HERD_YARN_BETA_SLOW", requested.beta_slow);
    const double n_rot = env_num("HERD_YARN_N_ROT", 0);
    if (n_rot && (n_rot < 2.0 || n_rot > std::numeric_limits<int>::max() || std::fmod(n_rot, 2.) != 0.))
        bad_config("HERD_YARN_N_ROT", "must be an even integer >= 2");
    requested.n_rot = static_cast<int>(n_rot);
    if (const char* mscale_raw = herd::env_str("HERD_YARN_MSCALE")) {
        requested.mscale = number("HERD_YARN_MSCALE", mscale_raw);
        requested.mscale_set = true;
    } else {
        requested.mscale = 0;
        requested.mscale_set = false;
    }
    if (requested.orig_ctx < 0 || (requested.freq_base && requested.freq_base <= 1) ||
        requested.ext_factor < 0 || requested.ext_factor > 1 || requested.beta_slow <= 0 ||
        requested.beta_fast < requested.beta_slow ||
        (requested.mscale_set && (!(float(requested.mscale) > 0) || !std::isfinite(float(requested.mscale)))))
        bad_config("YaRN parameters", "are out of range");
}

RopeYarn constants(const herd::yarn::Params& p) {
    const auto c = herd::yarn::compute(p);
    return {c.freq_scale, c.ext_factor, c.corr_low, c.corr_high, c.mscale};
}

// Qwen4's main Q/K are full heads. Its QSA query uses narrower index heads,
// and its pooled index keys use a separate native kernel; never scale only
// one side of that score. The main and index caches remain distinct.
void load_shape(Engine* engine) {
    const auto& arch = engine->gg_->get("general.architecture")->s;
    const bool q4 = arch == "qwen4exp";
    if (!q4 && arch != "qwen35moe") {
        if (arch == "inkling2" || arch == "inkling2_loop")
            throw std::runtime_error("yarn-rope: Inkling2 target uses learned relative position bias, not RoPE; leave HERD_YARN_FACTOR unset");
        throw std::runtime_error("yarn-rope: unsupported model architecture " + arch);
    }
    if (engine->opt_.basinkv || engine->opt_.kv_resident || !engine->opt_.draft_model.empty())
        throw std::runtime_error("yarn-rope: BasinKV, streamed KV and external draft models are not supported");
    original_shape(engine);
    auto p = requested;
    const int dim = engine->shape_i("attention.key_length");
    const auto* rot = engine->meta_in(*engine->gg_, "rope.dimension_count");
    const int n_rot = rot ? int(rot->u) : dim;
    const auto* trained = engine->meta_in(*engine->gg_, "rope.scaling.original_context_length");
    if (!trained) trained = engine->meta_in(*engine->gg_, "context_length");
    const double base = engine->shape_f("rope.freq_base");
    if ((p.n_rot && p.n_rot != n_rot) || (p.freq_base && float(p.freq_base) != float(base)) ||
        n_rot < 2 || n_rot % 2 || n_rot > dim || !std::isfinite(base) || base <= 1)
        throw std::runtime_error("yarn-rope: parameters do not match model rotary geometry");
    if (!p.orig_ctx) p.orig_ctx = trained && trained->is_num() ? trained->num() : 0;
    if (!(p.orig_ctx > 0) || !std::isfinite(p.orig_ctx))
        throw std::runtime_error("yarn-rope: no trained context in GGUF; set HERD_YARN_ORIG_CTX explicitly");
    if (q4) {
        const auto* index_dim = engine->meta_in(*engine->gg_, "attention.indexer.key_length");
        if (index_dim && index_dim->u == uint64_t(dim))
            throw std::runtime_error("yarn-rope: Qwen4 indexer and main RoPE must have different head widths");
    }
    p.n_rot = n_rot;
    p.freq_base = base;
    const auto y = constants(p);
    const float s = std::pow(float(base), -2.f / float(n_rot));
    static std::mutex lock;
    std::lock_guard guard(lock);
    if (configured) {
        if (head_dim != dim || rotation_dims != n_rot || theta != s ||
            yarn.freq_scale != y.freq_scale || yarn.ext_factor != y.ext_factor || yarn.corr_low != y.corr_low ||
            yarn.corr_high != y.corr_high || yarn.mscale != y.mscale)
            throw std::runtime_error("yarn-rope: multiple rotary geometries in the same process are not supported");
        return;
    }
    head_dim = dim;
    rotation_dims = n_rot;
    theta = s;
    yarn = y;
    configured = true;
    std::fprintf(stderr, "[herd] yarn-rope: %s factor=%.4f orig_ctx=%.0f freq_base=%.0f n_rot=%d corr=[%.0f, %.0f]\n",
                 arch.c_str(), p.factor, p.orig_ctx, p.freq_base, p.n_rot, y.corr_low, y.corr_high);
}

bool matches(int dim, int n_rot, float theta_scale) {
    return dim == head_dim && n_rot == rotation_dims && theta_scale == theta;
}

void rotate(const float* x, int stride, const float* w, float* y, int dim, int heads,
            int n_rot, float scale, int64_t pos, int rows, float eps, void* stream,
            const float* freq, const int32_t* axes, int sections, const long long* at) {
    if (freq || !matches(dim, n_rot, scale))
        return original_rope(x, stride, w, y, dim, heads, n_rot, scale, pos, rows, eps, stream,
                             freq, axes, sections, at);
    // Scale each supplied IMRoPE angle independently; never replace a
    // patch's height and width coordinates with its text/cache position.
    if (axes) return herd::yarn::rotate_axes(x, stride, w, y, dim, heads, n_rot, scale, rows, eps,
                                            stream, yarn, axes, sections);
    yarn_rope(x, stride, w, y, dim, heads, n_rot, scale, pos, rows, eps, stream, yarn, at);
}

void rotate_batch(const float* x, int stride, const float* w, float* y, int dim, int heads,
                  int n_rot, float scale, int rows, float eps, void* stream, int sections,
                  const long long* turns) {
    if (!matches(dim, n_rot, scale))
        return original_rows(x, stride, w, y, dim, heads, n_rot, scale, rows, eps, stream, sections, turns);
    herd::yarn::rotate_rows(x, stride, w, y, dim, heads, n_rot, scale, rows, eps, stream, yarn, turns);
}

uint64_t bind_session(const Engine&, uint64_t base) {
    strata::core::SessionIdentityBuilder hash(base);
    hash.f64("yarn-freq-scale", yarn.freq_scale);
    hash.f64("yarn-ext-factor", yarn.ext_factor);
    hash.f64("yarn-corr-low", yarn.corr_low);
    hash.f64("yarn-corr-high", yarn.corr_high);
    hash.f64("yarn-mscale", yarn.mscale);
    return hash.digest();
}

void* resolve(const char* name) {
    if (void* target = herd::resolve(name)) return target;
    bad_config(name, "not found in the pinned engine image");
}

// Clang's multi-byte NOP pads include displacements the pinned Dobby decoder misses.
void normalize_rope_pad(void* target, const char* name) {
    constexpr unsigned char clang_pad[] = {
        0x66, 0x66, 0x66, 0x66, 0x66, 0x2e, 0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x02, 0x00, 0x00, 0x90,
    };
    constexpr unsigned char llvm14_pad[] = {
        0x2e, 0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x02, 0x00, 0x00, 0x66, 0x0f, 0x1f, 0x44, 0x00, 0x08,
    };
    constexpr unsigned char unpadded[] = {0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53};
    unsigned char nops[sizeof(clang_pad)];
    std::memset(nops, 0x90, sizeof(nops));
    if (std::memcmp(target, nops, sizeof(nops)) == 0 || std::memcmp(target, unpadded, sizeof(unpadded)) == 0) return;
    const bool known_pad = std::memcmp(target, clang_pad, sizeof(clang_pad)) == 0 ||
                           std::memcmp(target, llvm14_pad, sizeof(llvm14_pad)) == 0;
    if (!known_pad || DobbyCodePatch(target, nops, sizeof(nops)) != 0)
        bad_config(name, "has an incompatible Dobby hook entry");
}

int register_seams() {
    if (requested.factor == 1) return 0;
    const bool no_session = &herd_yarn_no_session && herd_yarn_no_session;
    if (no_session) {
        // The isolated HIP cohort witness constructs a Qwen35 without a GGUF.
        const herd::yarn::Params sage;
        auto p = requested;
        if (!p.orig_ctx) p.orig_ctx = sage.orig_ctx;
        if (!p.freq_base) p.freq_base = sage.freq_base;
        if (!p.n_rot) p.n_rot = sage.n_rot;
        yarn = constants(p);
        rotation_dims = p.n_rot;
        theta = std::pow(float(p.freq_base), -2.f / float(p.n_rot));
    }
    yarn_rope = reinterpret_cast<decltype(yarn_rope)>(resolve("_ZN6strata4poly19head_norm_rope_yarnEPKfiS2_PfiiiflifPvRKNS0_8RopeYarnEPKx"));
    void* rope = resolve("_ZN6strata4poly14head_norm_ropeEPKfiS2_PfiiiflifPvS2_PKiiPKx");
    void* rows = resolve("_ZN6strata4poly19head_norm_rope_rowsEPKfiS2_PfiiififPviPKx");
    normalize_rope_pad(rope, "head_norm_rope");
    normalize_rope_pad(rows, "head_norm_rope_rows");
    (void)herd::add_for(owner, "head_norm_rope", rope, herd::raw(&rotate), reinterpret_cast<void**>(&original_rope), nullptr);
    (void)herd::add_for(owner, "head_norm_rope_rows", rows, herd::raw(&rotate_batch), reinterpret_cast<void**>(&original_rows), nullptr);
    (void)herd::add_for(owner, "yarn-rope.load_shape", resolve("_ZN6strata4poly6Engine10load_shapeEv"),
                        herd::raw(&load_shape), reinterpret_cast<void**>(&original_shape), nullptr);
    return 3 + (no_session ? 0 : herd::kv::session::register_binding(owner, herd::kv::session::rope, &bind_session));
}
} // namespace

const strata::poly::RopeYarn* herd::yarn::active_rows_config() {
    return original_rows ? &::yarn : nullptr;
}

HERD_MODULE(yarn_rope, "yarn-rope", "YaRN for Qwen35 and Qwen4 full-attention rotary positions",
            nullptr, false, preflight, register_seams, nullptr)
