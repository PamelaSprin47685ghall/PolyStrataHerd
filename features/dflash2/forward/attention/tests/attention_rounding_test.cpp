// Compare CPU emulations of the old and current GPU accumulation rules with
// the CPU attention reference on deterministic normalized Q/K inputs. This is
// a regression diagnostic, not a GPU test or a bound on full-model error.
// Even a small difference can cross a quantization boundary.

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

// Deterministic LCG so the measurement is reproducible without <random>
// engine-dependent output.
struct Rng {
    unsigned long long s;
    float next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return float((s >> 40) & 0xffff) / 32768.0f - 1.0f;
    }
};

// The kernel's accumulation, reproduced exactly for the selected rule. Online
// softmax rescaling and the final division are the kernel's, not the
// reference's two-pass form.
void accumulate_like_kernel(const std::vector<float>& q, const std::vector<float>& k,
                            const std::vector<float>& v, int keys, int heads, int dim,
                            bool round_each_key, std::vector<float>& out) {
    for (int h = 0; h < heads; ++h) {
        const double scale = 1.0 / std::sqrt(double(dim));
        std::vector<double> score(static_cast<size_t>(keys));
        double mx = -INFINITY;
        for (int j = 0; j < keys; ++j) {
            const float* qp = q.data() + static_cast<size_t>(h) * dim;
            const float* kp = k.data() + static_cast<size_t>(j) * heads * dim + static_cast<size_t>(h) * dim;
            double dot = 0.0;
            for (int d = 0; d < dim; ++d) dot += double(qp[d]) * double(kp[d]);
            score[static_cast<size_t>(j)] = dot * scale;
        }
        std::vector<float> y(static_cast<size_t>(dim), 0.0f);
        std::vector<double> yd(static_cast<size_t>(dim), 0.0);
        double sum = 0.0;
        for (int j = 0; j < keys; ++j) {
            const double s = score[static_cast<size_t>(j)];
            const double m = std::fmax(mx, s);
            const double old = std::isfinite(mx) ? std::exp(mx - m) : 0.0;
            const double w = std::exp(s - m);
            sum = sum * old + w;
            const float* vp = v.data() + static_cast<size_t>(j) * heads * dim + static_cast<size_t>(h) * dim;
            for (int d = 0; d < dim; ++d) {
                if (round_each_key)
                    y[static_cast<size_t>(d)] = float(double(y[static_cast<size_t>(d)]) * old + w * double(vp[d]));
                else
                    yd[static_cast<size_t>(d)] = yd[static_cast<size_t>(d)] * old + w * double(vp[d]);
            }
            mx = m;
        }
        for (int d = 0; d < dim; ++d) {
            const size_t i = static_cast<size_t>(h) * dim + static_cast<size_t>(d);
            if (!(sum > 0.0)) out[i] = 0.0f;
            else if (round_each_key) out[i] = float(double(y[static_cast<size_t>(d)]) / sum);
            else out[i] = float(yd[static_cast<size_t>(d)] / sum);
        }
    }
}

struct Diff {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
};

Diff compare(const std::vector<float>& reference, const std::vector<float>& candidate) {
    Diff d;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double r = reference[i];
        const double c = candidate[i];
        const double abs_diff = std::fabs(r - c);
        d.max_abs = std::fmax(d.max_abs, float(abs_diff));
        if (std::fabs(r) > 1e-6) d.max_rel = std::fmax(d.max_rel, float(abs_diff / std::fabs(r)));
    }
    return d;
}

// Shapes of the draft block: four attention heads, head_dim 128/256, short and
// long key counts so the growth with key count is visible.
void measure(int keys, int heads, int dim) {
    Rng rng{0x9e3779b97f4a7c15ull + static_cast<unsigned long long>(keys) * 7919ull + static_cast<unsigned long long>(dim)};
    std::vector<float> q(static_cast<size_t>(heads) * dim);
    std::vector<float> k(static_cast<size_t>(keys) * heads * dim);
    std::vector<float> v(static_cast<size_t>(keys) * heads * dim);
    for (auto& x : q) x = rng.next();
    for (auto& x : k) x = rng.next();
    for (auto& x : v) x = rng.next();

    std::vector<int64_t> positions(static_cast<size_t>(keys));
    for (int j = 0; j < keys; ++j) positions[static_cast<size_t>(j)] = j;
    std::vector<float> weights(static_cast<size_t>(dim), 1.0f);
    std::vector<float> reference(static_cast<size_t>(heads) * dim, 0.0f);
    std::vector<float> legacy(static_cast<size_t>(heads) * dim, 0.0f);
    std::vector<float> current(static_cast<size_t>(heads) * dim, 0.0f);

    herd::dflash2::attention(q.data(), k.data(), v.data(), 1, keys, heads, heads, dim,
                             weights.data(), weights.data(), positions.data(), positions.data(),
                             0.0f, 0 /*rotary_dim*/, 10000.0f, false, 0, reference.data());
    // The reference normalizes private copies; the emulation must use those
    // same normalized values, not the raw projections.
    std::vector<float> qn = q;
    std::vector<float> kn = k;
    herd::dflash2::rms_norm_heads(qn.data(), 1, heads, dim, weights.data(), 0.0f);
    herd::dflash2::rms_norm_heads(kn.data(), keys, heads, dim, weights.data(), 0.0f);
    accumulate_like_kernel(qn, kn, v, keys, heads, dim, true, legacy);
    accumulate_like_kernel(qn, kn, v, keys, heads, dim, false, current);

    const Diff old_diff = compare(reference, legacy);
    const Diff new_diff = compare(reference, current);

    std::printf("keys=%d heads=%d dim=%d legacy max_abs=%.6g current max_abs=%.6g\n",
                keys, heads, dim, double(old_diff.max_abs), double(new_diff.max_abs));

    require(std::isfinite(old_diff.max_abs) && std::isfinite(new_diff.max_abs), "finite difference");
    // Regression tolerance applies only to these deterministic inputs.
    require(new_diff.max_abs <= 1e-6f, "double accumulation differs from CPU reference");
}

} // namespace

int main() {
    const int dims[] = {128, 256};
    const int counts[] = {16, 64, 256, 2048};
    for (int dim : dims)
        for (int count : counts) measure(count, 4, dim);
    std::printf("OK: synthetic attention rounding comparison\n");
    return 0;
}
