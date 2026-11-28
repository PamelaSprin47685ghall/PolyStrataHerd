// The YaRN constants head_norm_rope_yarn() consumes, derived the way ggml derives them.
//
// Everything here is pure arithmetic on the rope geometry, so a unit test can link this header
// alone: no HIP, no engine, no seam runtime.  The numbers are float64 in and float32 out because
// the kernel they feed is fp32 while the derivations (logs, floors) need the extra digits.
//
// The Sage A1.5 geometry these defaults name, read from the GGUF and verified against the
// published Qwen3.6-35B-A3B config: rope.freq_base 1e7, rope.dimension_count 64 (0.25 of
// head_dim 256), trained context 262144, and an artifact that carries no rope.scaling keys at
// all.  So the scaling is a run-time choice, never a property of the checkpoint.

#pragma once

#include <cmath>

namespace herd::yarn {

inline constexpr double kPi = 3.14159265358979323846;

/// The five constants in strata::poly::RopeYarn, in its order.
struct Yarn {
    float freq_scale = 1.0f;
    float ext_factor = 0.0f;
    float corr_low = 0.0f;
    float corr_high = 0.0f;
    float mscale = 1.0f;
};

/// What the run asks for.  The defaults are Sage A1.5's trained geometry and full YaRN at
/// factor 1, which is the identity.
struct Params {
    double factor = 1.0;        ///< target context / orig_ctx; 2.0 turns 262144 into 524288
    double orig_ctx = 262144.0; ///< the context the model was trained over
    double freq_base = 1e7;     ///< rope.freq_base
    double ext_factor = 1.0;    ///< 0 = plain linear interpolation, 1 = full YaRN
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    int n_rot = 64;             ///< rope.dimension_count, NOT head_dim
    bool mscale_set = false;    ///< an explicit override wins over the temperature formula
    double mscale = 1.0;
};

/// ggml/src/ggml.c: "Apparently solving n_rot = 2pi * x * base^((2 * max_pos_emb) / n_dims) for x,
/// we get corr_dim(n_rot) = n_dims * log(max_pos_emb / (n_rot * 2pi)) / (2 * log(base))".
/// n_rot here is the beta, per ggml_rope_yarn_corr_dims's argument order.
inline double corr_dim(int n_dims, double n_ctx_orig, double n_rot, double base) {
    return static_cast<double>(n_dims) * std::log(n_ctx_orig / (n_rot * 2.0 * kPi)) /
           (2.0 * std::log(base));
}

/// The constants for one configuration.
///
/// freq_scale is ggml's angle shrink: 1 / factor squeezes factor positions into the trained
/// range.  The two corr values are the blended window in PAIR indices — below corr_low a pair
/// keeps its trained angle, above corr_high it is fully interpolated, in between the ramp
/// mixes them.  mscale is the magnitude correction ggml applies to cos and sin: with the
/// default attention factor of 1 and ext_factor non-zero it is 1 + 0.1 * ln(factor), YaRN's
/// temperature term.
inline Yarn compute(const Params& p) {
    Yarn y;
    y.freq_scale = static_cast<float>(1.0 / p.factor);
    y.ext_factor = static_cast<float>(p.ext_factor);
    const double lo = std::floor(corr_dim(p.n_rot, p.orig_ctx, p.beta_fast, p.freq_base));
    const double hi = std::ceil(corr_dim(p.n_rot, p.orig_ctx, p.beta_slow, p.freq_base));
    y.corr_low = static_cast<float>(lo < 0.0 ? 0.0 : lo);
    y.corr_high =
        static_cast<float>(hi > static_cast<double>(p.n_rot - 1) ? static_cast<double>(p.n_rot - 1) : hi);
    if (p.mscale_set) {
        y.mscale = static_cast<float>(p.mscale);
    } else if (p.ext_factor == 0.0) {
        y.mscale = 1.0f;
    } else {
        y.mscale = static_cast<float>(1.0 + 0.1 * std::log(p.factor));
    }
    return y;
}

}  // namespace herd::yarn
