// YaRN rope scaling for Qwen35, as two symbol seams (HIP only).
//
// WHY THIS IS A SEAM AND NOT A FLAG: strata-poly's option table (main.cpp) has no rope family
// at all -- the RopeScaling/RopeScalingSet machinery belongs to the other binary (strata).  And
// the Sage A1.5 artifact carries no rope.scaling GGUF keys either, so long context is a run-time
// decision.  But kernels.cu already exports head_norm_rope_yarn() (verified: T symbol, 594 bytes,
// and its kernel<true> instance is in the image), so the whole feature is forwarding two existing
// host entry points into it.  Nothing upstream is edited and nothing is recompiled with new flags.
//
// THE TWO SEAMS AND WHY BOTH:
//   head_norm_rope       single-row path: K on store, and Q on the decode and prefill paths.
//   head_norm_rope_rows  the --batch > 0 path, which has no YaRN twin.  It is reproduced as one
//                        yarn call per row, which is exact rather than approximate: the rows
//                        kernel indexes turns[2 * tok] while the single-row kernel reads *at,
//                        so turns + 2 * r is the same position the rows form would have used.
//
// UNSCALED IS UNTOUCHED: HERD_YARN_FACTOR unset (or 0/off/none) installs ZERO seams.  The binary
// then computes exactly what it computed before this module existed.  That is the regression gate,
// not a convenience.  Moreover the K cache is stored POST-rope, so the scaling has to be fixed
// before the first capture -- we read the environment once, inside register_seams(), which the
// constructor(102) installer calls before main() ever opens an engine.
//
// TEXT-ONLY EQUIVALENCE: head_norm_rope_yarn hardcodes freq=nullptr, axes=nullptr, sections=1.
// Qwen35's turns() returns nullptr when no pictures are attached, and the kernel reads
// "axes ? axes-derived position : own", so sections never enters the arithmetic on a text run.
// Sections therefore cost us nothing here; but a multimodal request would lose its per-axis
// positions, which is why the hook falls back to the untouched original when either a frequency
// table or an axis list is actually supplied.

#include "yarn_config.hpp"

#include <herd/module.hpp>
#include <herd/patch.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>

// The kernel's own view of the rotation constants.  Declared here rather than included so this
// translation unit does not have to pull the engine's kernel header (and its HIP includes) in;
// the layout is asserted against the published definition, which is five floats.
namespace strata::poly {
struct RopeYarn {
    float freq_scale{1.0f};
    float ext_factor{0.0f};
    float corr_low{0.0f};
    float corr_high{0.0f};
    float mscale{1.0f};
};
void head_norm_rope_yarn(const float* x, int x_stride, const float* w, float* y, int dim, int heads,
                         int n_rot, float theta_scale, long pos, int rows, float eps, void* stream,
                         const RopeYarn& yarn, const long long* at);
}  // namespace strata::poly

static_assert(sizeof(strata::poly::RopeYarn) == 5 * sizeof(float),
              "RopeYarn is five floats; a different layout would corrupt every angle");

namespace {

using RopeFn = void (*)(const float* x, int x_stride, const float* w, float* y, int dim, int heads,
                        int n_rot, float theta_scale, long pos, int rows, float eps, void* stream,
                        const float* freq, const int* axes, int sections, const long long* at);
using RowsFn = void (*)(const float* x, int x_stride, const float* w, float* y, int dim, int heads,
                        int n_rot, float theta_scale, int rows, float eps, void* stream, int sections,
                        const long long* turns);
using YarnFn = void (*)(const float* x, int x_stride, const float* w, float* y, int dim, int heads,
                        int n_rot, float theta_scale, long pos, int rows, float eps, void* stream,
                        const strata::poly::RopeYarn& yarn, const long long* at);

RopeFn g_original_rope = nullptr;      // the upstream single-row rotation, for the M-RoPE fallback
RowsFn g_original_rows = nullptr;      // the upstream batched rotation, unused when YaRN is live
YarnFn g_yarn_fn = nullptr;            // kernels.cu's head_norm_rope_yarn
strata::poly::RopeYarn g_yarn{};       // what every forwarded call passes
bool g_enabled = false;

double env_num(const char* name, double fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return fallback;
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    if (end == raw || (end != nullptr && *end != '\0')) {
        std::fprintf(stderr, "[herd] yarn-rope: %s='%s' is not a number\n", name, raw);
        std::abort();
    }
    return v;
}

// Unset, empty, and the three words that mean "do not scale" all leave the binary alone.
bool factor_requested(double* out) {
    const char* raw = std::getenv("HERD_YARN_FACTOR");
    if (raw == nullptr || raw[0] == '\0') return false;
    if (std::strcmp(raw, "off") == 0 || std::strcmp(raw, "none") == 0 || std::strcmp(raw, "0") == 0)
        return false;
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    if (end == raw || (end != nullptr && *end != '\0') || !(v > 1.0)) {
        // A factor of exactly 1 is the identity, and anything below it would compress context.
        std::fprintf(stderr, "[herd] yarn-rope: HERD_YARN_FACTOR='%s' must be a number > 1\n", raw);
        std::abort();
    }
    *out = v;
    return true;
}

herd::yarn::Params read_params() {
    herd::yarn::Params p;
    p.orig_ctx = env_num("HERD_YARN_ORIG_CTX", p.orig_ctx);
    p.freq_base = env_num("HERD_YARN_FREQ_BASE", p.freq_base);
    p.ext_factor = env_num("HERD_YARN_EXT_FACTOR", p.ext_factor);
    p.beta_fast = env_num("HERD_YARN_BETA_FAST", p.beta_fast);
    p.beta_slow = env_num("HERD_YARN_BETA_SLOW", p.beta_slow);
    const double n_rot = env_num("HERD_YARN_N_ROT", static_cast<double>(p.n_rot));
    if (!(n_rot >= 2.0) || n_rot != static_cast<double>(static_cast<int>(n_rot))) {
        std::fprintf(stderr, "[herd] yarn-rope: HERD_YARN_N_ROT must be an integer >= 2\n");
        std::abort();
    }
    p.n_rot = static_cast<int>(n_rot);
    if (std::getenv("HERD_YARN_MSCALE") != nullptr) {
        p.mscale = env_num("HERD_YARN_MSCALE", 1.0);
        p.mscale_set = true;
    }
    if (!(p.orig_ctx > 0.0) || !(p.freq_base > 1.0) || !(p.beta_fast > 0.0) || !(p.beta_slow > 0.0)) {
        std::fprintf(stderr,
                     "[herd] yarn-rope: orig_ctx, freq_base and the betas must be positive "
                     "(orig_ctx=%.0f freq_base=%.0f beta_fast=%.1f beta_slow=%.1f)\n",
                     p.orig_ctx, p.freq_base, p.beta_fast, p.beta_slow);
        std::abort();
    }
    return p;
}

// One token's rotation, forwarded into the yarn kernel with the configuration read once.
void hook_head_norm_rope(const float* x, int x_stride, const float* w, float* y, int dim, int heads,
                         int n_rot, float theta_scale, long pos, int rows, float eps, void* stream,
                         const float* freq, const int* axes, int sections, const long long* at) {
    if (freq != nullptr || axes != nullptr) {
        // A frequency table or per-axis positions mean the caller wants something this kernel
        // cannot express (multimodal M-RoPE); leave it exactly as it was.
        g_original_rope(x, x_stride, w, y, dim, heads, n_rot, theta_scale, pos, rows, eps, stream,
                        freq, axes, sections, at);
        return;
    }
    g_yarn_fn(x, x_stride, w, y, dim, heads, n_rot, theta_scale, pos, rows, eps, stream, g_yarn, at);
}

// The batched rotation, one yarn call a row.  The rows kernel turns row r by turns[2 * r] (or by
// r when there is no turn list, since its own pos is 0), and the single-row kernel turns by *at
// (or by pos when at is null) -- so passing turns + 2 * r, or r, reproduces that row exactly.
void hook_head_norm_rope_rows(const float* x, int x_stride, const float* w, float* y, int dim,
                              int heads, int n_rot, float theta_scale, int rows, float eps, void* stream,
                              int sections, const long long* turns) {
    if (turns == nullptr) {
        for (int r = 0; r < rows; ++r)
            g_yarn_fn(x + static_cast<size_t>(r) * static_cast<size_t>(x_stride), x_stride, w,
                      y + static_cast<size_t>(r) * static_cast<size_t>(dim), dim, heads, n_rot, theta_scale,
                      static_cast<long>(r), 1, eps, stream, g_yarn, nullptr);
        return;
    }
    for (int r = 0; r < rows; ++r)
        g_yarn_fn(x + static_cast<size_t>(r) * static_cast<size_t>(x_stride), x_stride, w,
                  y + static_cast<size_t>(r) * static_cast<size_t>(dim), dim, heads, n_rot, theta_scale,
                  0L, 1, eps, stream, g_yarn, turns + 2 * r);
}

void preflight() {
    // Read and validate here so a bad configuration dies before any seam exists, let alone a
    // cache allocation or a graph capture.
    double factor = 0.0;
    if (!factor_requested(&factor)) return;
    herd::yarn::Params p = read_params();
    p.factor = factor;
    (void) herd::yarn::compute(p);
}

int register_seams() {
    double factor = 0.0;
    if (!factor_requested(&factor)) {
        std::fprintf(stderr,
                     "[herd] yarn-rope: HERD_YARN_FACTOR unset; 0 seams live (trained-context rope "
                     "unchanged)\n");
        return 0;
    }

    herd::yarn::Params p = read_params();
    p.factor = factor;
    const herd::yarn::Yarn y = herd::yarn::compute(p);
    g_yarn.freq_scale = y.freq_scale;
    g_yarn.ext_factor = y.ext_factor;
    g_yarn.corr_low = y.corr_low;
    g_yarn.corr_high = y.corr_high;
    g_yarn.mscale = y.mscale;

    // Resolved, not hooked by patch: these live in kernels.cu, which is neither in this module's
    // HOOK_UPSTREAM_TUS nor compiled with -fpatchable-function-entry.  Symbol replacement is the
    // same mechanism the KV seams use on their own non-hook targets.
    void* yarn_target = herd::resolve("_ZN6strata4poly19head_norm_rope_yarnEPKfiS2_PfiiiflifPvRKNS0_8RopeYarnEPKx");
    if (yarn_target == nullptr) {
        std::fprintf(stderr, "[herd] yarn-rope: head_norm_rope_yarn not found in this image\n");
        std::abort();
    }
    g_yarn_fn = reinterpret_cast<YarnFn>(yarn_target);

    void* rope_target = herd::resolve("_ZN6strata4poly14head_norm_ropeEPKfiS2_PfiiiflifPvS2_PKiiPKx");
    void* rows_target = herd::resolve("_ZN6strata4poly19head_norm_rope_rowsEPKfiS2_PfiiififPviPKx");
    if (rope_target == nullptr || rows_target == nullptr) {
        std::fprintf(stderr,
                     "[herd] yarn-rope: head_norm_rope or head_norm_rope_rows not found in this image\n");
        std::abort();
    }

    (void) herd::add_for("yarn-rope", "head_norm_rope", rope_target,
                         reinterpret_cast<void*>(&hook_head_norm_rope),
                         reinterpret_cast<void**>(&g_original_rope), nullptr);
    (void) herd::add_for("yarn-rope", "head_norm_rope_rows", rows_target,
                         reinterpret_cast<void*>(&hook_head_norm_rope_rows),
                         reinterpret_cast<void**>(&g_original_rows), nullptr);
    g_enabled = true;

    // The configuration names itself at startup: a scaled cache cannot be mixed with an unscaled
    // one, so the run's geometry has to be visible in the log rather than inferred from a flag.
    std::fprintf(stderr,
                 "[herd] yarn-rope: factor=%.4f orig_ctx=%.0f freq_base=%.0f n_rot=%d freq_scale=%.6f "
                 "ext=%.2f corr=[%.0f, %.0f] mscale=%.6f (%d seams live)\n",
                 p.factor, p.orig_ctx, p.freq_base, p.n_rot, y.freq_scale, y.ext_factor, y.corr_low,
                 y.corr_high, y.mscale, g_enabled ? 2 : 0);
    return 2;
}

}  // namespace

HERD_MODULE(yarn_rope, "yarn-rope", "YaRN rope scaling for Qwen35 beyond the trained context",
            nullptr, false, preflight, register_seams, nullptr)
