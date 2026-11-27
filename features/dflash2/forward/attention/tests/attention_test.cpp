#include <dflash2/attention.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}
void close_to(double actual, double expected, double tolerance, const char* message) {
    if (!std::isfinite(actual) || std::fabs(actual - expected) > tolerance) {
        std::fprintf(stderr, "FAIL: %s (got %.12g expected %.12g)\n", message, actual, expected);
        std::exit(1);
    }
}
template <class F>
void require_throws(F&& f, const char* message) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
}

void test_rms_norm() {
    float x[] = {3, 4, 1, 0};
    const float weight[] = {2, 3};
    herd::dflash2::rms_norm_heads(x, 1, 2, 2, weight, 0.0f);
    close_to(x[0], 2.0 * 3.0 / std::sqrt(12.5), 1e-6, "rms head 0 x0");
    close_to(x[1], 3.0 * 4.0 / std::sqrt(12.5), 1e-6, "rms head 0 x1");
    close_to(x[2], 2.0 / std::sqrt(0.5), 1e-6, "rms head 1 x0");
    close_to(x[3], 0.0, 1e-12, "rms head 1 x1");
}

void test_rope() {
    const int64_t positions[] = {1};
    float x[] = {1, 0, 0, 0};
    herd::dflash2::apply_rope(x, 1, 1, 4, positions, 4, 10000.0f);
    close_to(x[0], std::cos(1.0), 1e-6, "rope first x0");
    close_to(x[1], 0.0, 1e-9, "rope unused dimension");
    close_to(x[2], std::sin(1.0), 1e-6, "rope first x1");
    close_to(x[3], 0.0, 1e-9, "rope unused dimension");
    float identity[] = {1, 0, 1, 0};
    const int64_t zero[] = {0};
    herd::dflash2::apply_rope(identity, 1, 1, 4, zero, 4, 10000.0f);
    for (int i = 0; i < 4; ++i) close_to(identity[i], (i == 0 || i == 2) ? 1.0 : 0.0, 1e-7, "rope position zero");
}

struct Case {
    int q_len;
    int key_len;
    int q_heads;
    int kv_heads;
    int dim;
    bool causal;
    int window;
    std::vector<int64_t> qpos;
    std::vector<int64_t> kpos;
    std::vector<float> v;
    std::vector<double> expected_head0;  // q_len * dim
};

void test_attention(const Case& c, const char* label) {
    const size_t qn = size_t(c.q_len) * c.q_heads * c.dim;
    const size_t kn = size_t(c.key_len) * c.kv_heads * c.dim;
    std::vector<float> q(qn, 0.0f), k(kn, 1.0f), v(c.v), out(qn, -1.0f);
    std::vector<float> qw(c.dim, 0.0f);  // q is zero, so every visible key has one weight
    std::vector<float> kw(c.dim, 1.0f);
    herd::dflash2::attention(q.data(), k.data(), v.data(), c.q_len, c.key_len,
                             c.q_heads, c.kv_heads, c.dim, qw.data(), kw.data(),
                             c.qpos.data(), c.kpos.data(), 1e-6f, 0, 1e7f,
                             c.causal, c.window, out.data());
    for (int r = 0; r < c.q_len; ++r) {
        for (int d = 0; d < c.dim; ++d) {
            const double got = out[size_t(r) * c.q_heads * c.dim + d];
            const double want = c.expected_head0[size_t(r) * c.dim + d];
            if (!std::isfinite(got)) {
                std::fprintf(stderr, "FAIL: %s produced non-finite output\n", label);
                std::exit(1);
            }
            close_to(got, want, 1e-6, label);
        }
    }
    // All query heads in these cases see the same expected value only where
    // explicitly asserted; the GQA case checks the other heads below.
}

void test_masks() {
    // Non-causal context: every supplied key is visible.
    test_attention({2, 4, 1, 1, 2, false, 0, {2, 3}, {0, 1, 2, 3},
                    {1, 0, 2, 0, 3, 0, 4, 0}, {2.5, 0, 2.5, 0}}, "non-causal all keys");
    // Causal window 3 at query position 2 keeps keys 0, 1, 2 only.
    test_attention({1, 5, 1, 1, 2, true, 3, {2}, {0, 1, 2, 3, 4},
                    {1, 0, 2, 0, 3, 0, 4, 0, 5, 0}, {2.0, 0}}, "causal window");
    // Non-causal window 2 at position 2 keeps keys 1, 2, 3: future key 3 is
    // visible under the DFlash2 symmetric block mask.
    test_attention({1, 5, 1, 1, 2, false, 2, {2}, {0, 1, 2, 3, 4},
                    {1, 0, 2, 0, 3, 0, 4, 0, 5, 0}, {3.0, 0}}, "non-causal sliding window");
    // No visible key must produce finite zero, not NaN.
    test_attention({1, 1, 1, 1, 2, true, 4, {10}, {0}, {1, 2}, {0, 0}}, "empty causal window");
}

void test_gqa() {
    // Four query heads, two KV heads. The q projections are zero, so each
    // visible value row has equal weight and each group's V rows average.
    constexpr int q_len = 1, key_len = 4, q_heads = 4, kv_heads = 2, dim = 2;
    std::vector<float> q(q_len * q_heads * dim, 0.0f), k(key_len * kv_heads * dim, 1.0f);
    std::vector<float> v = {1, 0, 10, 0, 2, 0, 20, 0, 3, 0, 30, 0, 4, 0, 40, 0};
    std::vector<float> qw(dim, 0.0f), kw(dim, 1.0f), out(q_heads * dim, -1.0f);
    const int64_t qpos[] = {4};
    const int64_t kpos[] = {0, 1, 2, 3};
    herd::dflash2::attention(q.data(), k.data(), v.data(), q_len, key_len, q_heads, kv_heads,
                             dim, qw.data(), kw.data(), qpos, kpos, 1e-6f, 0, 1e7f,
                             false, 0, out.data());
    for (int head = 0; head < q_heads; ++head) {
        const double want = head < 2 ? 2.5 : 25.0;
        close_to(out[head * dim], want, 1e-6, "GQA group value");
        close_to(out[head * dim + 1], 0.0, 1e-9, "GQA second dimension");
    }
}

void test_empty_and_extreme_positions() {
    const std::vector<float> qw = {1, 1}, kw = {1, 1};
    // Both sides empty: no dereference of null data or positions.
    herd::dflash2::attention(nullptr, nullptr, nullptr, 0, 0, 1, 1, 2,
                             qw.data(), kw.data(), nullptr, nullptr,
                             1e-6f, 0, 1e7f, false, 0, nullptr);

    // No keys: the softmax has no visible value and returns finite zero.
    std::vector<float> q = {0, 0}, out = {-1, -1};
    const int64_t qpos[] = {0};
    herd::dflash2::attention(q.data(), nullptr, nullptr, 1, 0, 1, 1, 2,
                             qw.data(), kw.data(), qpos, nullptr,
                             1e-6f, 0, 1e7f, false, 0, out.data());
    close_to(out[0], 0.0, 1e-12, "empty-key output x0");
    close_to(out[1], 0.0, 1e-12, "empty-key output x1");

    // No queries, one key: still validates and normalizes the key path.
    std::vector<float> k = {1, 0}, v = {7, 8};
    const int64_t kpos[] = {0};
    herd::dflash2::attention(nullptr, k.data(), v.data(), 0, 1, 1, 1, 2,
                             qw.data(), kw.data(), nullptr, kpos,
                             1e-6f, 0, 1e7f, false, 0, nullptr);

    const int64_t negative[] = {-1};
    const int64_t zero[] = {0};
    require_throws([&] {
        herd::dflash2::attention(q.data(), k.data(), v.data(), 1, 1, 1, 1, 2,
                                 qw.data(), kw.data(), negative, zero,
                                 1e-6f, 0, 1e7f, false, 0, out.data());
    }, "negative query position is rejected");

    // INT64 extremes must not overflow signed distance arithmetic. A causal
    // window of four from the largest position cannot see key zero.
    std::fill(out.begin(), out.end(), -1.0f);
    const int64_t far[] = {std::numeric_limits<int64_t>::max()};
    herd::dflash2::attention(q.data(), k.data(), v.data(), 1, 1, 1, 1, 2,
                             qw.data(), kw.data(), far, zero,
                             1e-6f, 0, 1e7f, true, 4, out.data());
    close_to(out[0], 0.0, 1e-12, "far key is outside causal window x0");
    close_to(out[1], 0.0, 1e-12, "far key is outside causal window x1");
}

} // namespace

int main() {
    try {
        test_rms_norm();
        test_rope();
        test_masks();
        test_gqa();
        test_empty_and_extreme_positions();
        std::puts("dflash2 attention reference tests passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
        return 1;
    }
}
