// Pin the zero-weight rule that the GPU kernel and the CPU reference must
// share: a key whose softmax weight underflowed to zero contributes nothing.
//
// The kernel used to accumulate every key unconditionally, so one such key
// carrying a non-finite value produced 0 * Inf = NaN and poisoned the whole
// output row, while the CPU reference (which skips zero-weight keys) stayed
// finite. This test builds exactly that case on the host: it mirrors the
// kernel's online accumulation both with and without the skip, requires the
// skip version to agree with the reference, and requires the unconditional
// version to be non-finite — a case that stops reproducing is a broken test,
// not a passing one.
//
// Scope: it checks the accumulation rule, not the kernel. No device, no launch;
// it belongs to the HIP-free target set on purpose.

#include <dflash2/attention.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

// One query row, one key head: the kernel's loop. `skip_zero_weight` selects
// the rule under test; everything else (score, online rescale, final divide)
// is the kernel's.
void accumulate_like_kernel(const std::vector<float>& q, const std::vector<float>& k,
                            const std::vector<float>& v, int keys, int dim,
                            bool skip_zero_weight, std::vector<float>& out) {
    const double scale = 1.0 / std::sqrt(double(dim));
    std::vector<double> acc(static_cast<size_t>(dim), 0.0);
    double mx = -INFINITY;
    double sum = 0.0;
    bool poisoned = false;
    for (int j = 0; j < keys; ++j) {
        const float* kp = k.data() + static_cast<size_t>(j) * dim;
        double dot = 0.0;
        for (int d = 0; d < dim; ++d) dot += double(q[static_cast<size_t>(d)]) * double(kp[d]);
        const double score = dot * scale;
        if (std::isnan(score) || score == -INFINITY) continue;
        if (score == INFINITY) { poisoned = true; continue; }
        const double m = std::fmax(mx, score);
        const double old = std::isfinite(mx) ? std::exp(mx - m) : 0.0;
        const double w = std::exp(score - m);
        sum = sum * old + w;
        const float* vp = v.data() + static_cast<size_t>(j) * dim;
        if (skip_zero_weight && old == 0.0) {
            for (int d = 0; d < dim; ++d) acc[static_cast<size_t>(d)] = 0.0;
        }
        if (skip_zero_weight && w == 0.0) {
            for (int d = 0; d < dim; ++d) acc[static_cast<size_t>(d)] *= old;
        } else {
            for (int d = 0; d < dim; ++d)
                acc[static_cast<size_t>(d)] = (skip_zero_weight && old == 0.0 ? 0.0 : acc[static_cast<size_t>(d)] * old) + w * double(vp[d]);
        }
        mx = m;
    }
    for (int d = 0; d < dim; ++d) {
        const size_t i = static_cast<size_t>(d);
        out[i] = (!poisoned && sum > 0.0) ? float(acc[i] / sum) : 0.0f;
    }
}

bool all_finite(const std::vector<float>& x) {
    for (float v : x)
        if (!std::isfinite(v)) return false;
    return true;
}

// Build one attention call whose second key has an underflowed weight, run the
// reference, and compare both accumulation rules against it.
void check(int dim, bool second_value_nonfinite, bool reverse = false) {
    // The reference normalizes each row to unit RMS before scoring, and the
    // norm weight is applied afterwards, so a single large weight entry is the
    // only way to reach the exponent range where exp() underflows. With
    // weight[0] = 1e6 on an axis-aligned pair the winning score is ~1e12 and
    // exp(score_1 - score_0) is exactly 0 in double, on any conforming host.
    std::vector<float> q(static_cast<size_t>(dim), 0.0f);
    std::vector<float> k(static_cast<size_t>(2) * dim, 0.0f);
    std::vector<float> v(static_cast<size_t>(2) * dim, 0.0f);
    std::vector<float> weight(static_cast<size_t>(dim), 1.0f);
    weight[0] = 1.0e6f;
    q[0] = 1.0f;
    k[0] = 1.0f;                  // score_0 = +sqrt(dim) * 1e12
    k[static_cast<size_t>(dim)] = -1.0f;  // score_1 = -sqrt(dim) * 1e12
    for (int d = 0; d < dim; ++d) v[static_cast<size_t>(d)] = 0.25f * float(d) + 0.5f;
    for (int d = 0; d < dim; ++d) v[static_cast<size_t>(dim + d)] = 0.75f;
    if (second_value_nonfinite) v[static_cast<size_t>(dim) + 1] = INFINITY;
    if (reverse) {
        for (int d = 0; d < dim; ++d) {
            std::swap(k[static_cast<size_t>(d)], k[static_cast<size_t>(dim + d)]);
            std::swap(v[static_cast<size_t>(d)], v[static_cast<size_t>(dim + d)]);
        }
    }

    const int64_t positions[2] = {0, 1};
    std::vector<float> reference(static_cast<size_t>(dim), 0.0f);
    herd::dflash2::attention(q.data(), k.data(), v.data(), 1, 2, 1, 1, dim,
                             weight.data(), weight.data(), positions, positions,
                             0.0f, 0 /*rotary_dim*/, 10000.0f, false, 0, reference.data());
    require(all_finite(reference), "reference output is finite");

    // The reference normalizes private copies; the mirror must see them.
    std::vector<float> qn = q;
    std::vector<float> kn = k;
    herd::dflash2::rms_norm_heads(qn.data(), 1, 1, dim, weight.data(), 0.0f);
    herd::dflash2::rms_norm_heads(kn.data(), 2, 1, dim, weight.data(), 0.0f);

    std::vector<float> fixed(static_cast<size_t>(dim), 0.0f);
    std::vector<float> unconditional(static_cast<size_t>(dim), 0.0f);
    accumulate_like_kernel(qn, kn, v, 2, dim, true, fixed);
    accumulate_like_kernel(qn, kn, v, 2, dim, false, unconditional);

    require(all_finite(fixed), "skip rule keeps the row finite");
    float max_abs = 0.0f;
    for (int d = 0; d < dim; ++d)
        max_abs = std::fmax(max_abs, std::fabs(reference[static_cast<size_t>(d)] - fixed[static_cast<size_t>(d)]));
    require(max_abs <= 1e-6f, "skip rule agrees with the CPU reference");

    if (second_value_nonfinite) {
        // The case must bite: if the unconditional rule stayed finite here the
        // weight did not underflow and the test would prove nothing.
        require(!all_finite(unconditional), "unconditional rule reproduces the NaN poisoning");
        std::printf("dim=%d v=inf: skip max_abs=%.6g unconditional=%s\n", dim, double(max_abs),
                    all_finite(unconditional) ? "finite" : "non-finite");
    } else {
        // With finite values the skip must not move a single bit.
        require(unconditional == fixed, "skip rule is bit-identical for finite values");
        std::printf("dim=%d v=finite: skip max_abs=%.6g bit-identical\n", dim, double(max_abs));
    }
}

} // namespace

int main() {
    for (int dim : {8, 128, 256}) {
        check(dim, true);
        check(dim, false);
        check(dim, true, true);
        check(dim, false, true);
    }
    std::printf("OK: zero-weight attention rule\n");
    return 0;
}
