// The YaRN constants, checked against the values ggml's formulas give for Sage A1.5 at 524288.
//
// These numbers are the whole feature's contract: get a corr bound wrong and the ramp blends the
// wrong pairs, so keys near the trained range and keys past it are rotated differently from what
// the reference (transformers / vLLM) does.  Header-only by design -- no GPU, no engine state.

#include "yarn_config.hpp"
#include "yarn_rows.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

void near(double got, double want, double tol, const char* what) {
    if (!(std::fabs(got - want) <= tol)) {
        std::fprintf(stderr, "FAIL: %s (got %.9f, want %.9f +- %.1e)\n", what, got, want, tol);
        std::exit(1);
    }
}

// The measured configuration: 262144 trained, 524288 served, freq_base 1e7, n_rot 64.
void sage_524288() {
    herd::yarn::Params p;
    p.factor = 2.0;
    p.orig_ctx = 262144.0;
    p.freq_base = 1e7;
    p.ext_factor = 1.0;
    p.beta_fast = 32.0;
    p.beta_slow = 1.0;
    p.n_rot = 64;

    const herd::yarn::Yarn y = herd::yarn::compute(p);
    near(y.freq_scale, 0.5, 1e-7, "freq_scale is 1/factor");
    near(y.ext_factor, 1.0, 1e-7, "ext_factor passes through");
    // ggml: floor(64*ln(262144/(32*2pi)) / (2*ln(1e7))) = floor(14.2404)
    near(y.corr_low, 14.0, 1e-6, "corr_low");
    // ggml: ceil(64*ln(262144/(1*2pi)) / (2*ln(1e7))) = ceil(21.1216)
    near(y.corr_high, 22.0, 1e-6, "corr_high");
    // YaRN's temperature term with the default attention factor of 1.
    near(y.mscale, 1.0 + 0.1 * std::log(2.0), 1e-6, "mscale is 1 + 0.1*ln(factor)");

    // The window has to sit inside the rotated pairs or the ramp is meaningless.
    require(y.corr_low <= y.corr_high, "corr_low <= corr_high");
    require(y.corr_high <= static_cast<float>(p.n_rot - 1), "corr_high inside n_rot");
}

// The identity: factor 1 must reproduce the trained rotation exactly, or every unscaled run moves.
void identity() {
    herd::yarn::Params p;
    p.factor = 1.0;
    p.ext_factor = 0.0;
    const herd::yarn::Yarn y = herd::yarn::compute(p);
    near(y.freq_scale, 1.0, 1e-7, "identity freq_scale");
    near(y.mscale, 1.0, 1e-7, "identity mscale");
    near(y.ext_factor, 0.0, 1e-7, "identity ext_factor");
}

// Without the correction term the angle is pure interpolation, so no temperature either.
void interpolation_only() {
    herd::yarn::Params p;
    p.factor = 2.0;
    p.ext_factor = 0.0;
    const herd::yarn::Yarn y = herd::yarn::compute(p);
    near(y.freq_scale, 0.5, 1e-7, "PI freq_scale");
    near(y.mscale, 1.0, 1e-7, "PI leaves the magnitude alone");
}

// A larger factor shrinks the angles more and warms the logits more.
void factor_four() {
    herd::yarn::Params p;
    p.factor = 4.0;
    const herd::yarn::Yarn y = herd::yarn::compute(p);
    near(y.freq_scale, 0.25, 1e-7, "factor 4 freq_scale");
    near(y.mscale, 1.0 + 0.1 * std::log(4.0), 1e-6, "factor 4 mscale");
}

// An explicit override wins over the formula, which is the escape hatch if the reference
// implementation turns out to pass 1.0 (llama.cpp's --yarn-attn-factor default) rather than
// transformers' temperature term.
void mscale_override() {
    herd::yarn::Params p;
    p.factor = 2.0;
    p.mscale = 1.0;
    p.mscale_set = true;
    near(herd::yarn::compute(p).mscale, 1.0, 1e-7, "explicit mscale wins");
}

// A tiny correction window clamps to the pair range instead of going negative.
void clamped_window() {
    herd::yarn::Params p;
    p.factor = 2.0;
    p.orig_ctx = 4096.0;   // far below the trained context: both bounds collapse low
    p.beta_fast = 1.0;
    p.beta_slow = 1.0;
    const herd::yarn::Yarn y = herd::yarn::compute(p);
    require(y.corr_low >= 0.0f, "corr_low clamps at 0");
    require(y.corr_high >= y.corr_low, "clamped window stays ordered");
}

// Distinct values for each head and each token, with the input gate packed
// beside every head. A batched pass must match separate single-token calls.
void batched_rows(const long long* turns) {
    constexpr int rows = 4, heads = 3, dim = 2, stride = 2 * dim;
    float x[rows * heads * stride], got[rows * heads * dim]{}, want[rows * heads * dim]{};
    for (int i = 0; i < rows * heads * stride; ++i) x[i] = static_cast<float>(i + 1);
    const auto position_sensitive_row = [](const float* in, float* out, long pos, const long long* at) {
        const auto turn = at ? *at : pos;
        for (int h = 0; h < heads; ++h)
            for (int d = 0; d < dim; ++d)
                out[h * dim + d] = in[h * stride + d] + static_cast<float>(turn * 10);
    };
    for (int r = 0; r < rows; ++r)
        position_sensitive_row(x + r * heads * stride, want + r * heads * dim, r, turns ? turns + 2 * r : nullptr);
    herd::yarn::rotate_rows(x, got, stride, dim, heads, rows, turns, position_sensitive_row);
    for (int i = 0; i < rows * heads * dim; ++i)
        require(got[i] == want[i], "batched rotation must read and write each token's full head span");
}

}  // namespace

int main() {
    const long long turns[]{8, -1, 21, -1, 144, -1, 309, -1};
    batched_rows(turns);
    batched_rows(nullptr);
    sage_524288();
    identity();
    interpolation_only();
    factor_four();
    mscale_override();
    clamped_window();
    std::printf("yarn config: PASS\n");
    return 0;
}
