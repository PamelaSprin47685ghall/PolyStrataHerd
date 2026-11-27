#include <dflash2/attention.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace herd::dflash2 {
namespace {

void check_head_matrix(const float* x, int rows, int heads, int dim, const char* what) {
    if (rows < 0 || heads <= 0 || dim <= 0) throw std::invalid_argument(std::string(what) + ": invalid shape");
    if (rows > 0 && x == nullptr) throw std::invalid_argument(std::string(what) + ": null data");
}

} // namespace

void rms_norm_heads(float* x, int rows, int heads, int dim,
                    const float* weight, float eps) {
    check_head_matrix(x, rows, heads, dim, "rms_norm_heads");
    if (!weight) throw std::invalid_argument("rms_norm_heads: null weight");
    if (!(eps >= 0.0f) || !std::isfinite(eps)) throw std::invalid_argument("rms_norm_heads: invalid eps");
    for (int row = 0; row < rows; ++row) {
        for (int head = 0; head < heads; ++head) {
            float* p = x + (static_cast<size_t>(row) * heads + head) * dim;
            double square = 0.0;
            for (int i = 0; i < dim; ++i) square += double(p[i]) * p[i];
            const double variance = square / dim;
            const double scale = variance + eps > 0.0 ? 1.0 / std::sqrt(variance + eps) : 0.0;
            for (int i = 0; i < dim; ++i) p[i] = float(double(p[i]) * scale * weight[i]);
        }
    }
}

void apply_rope(float* x, int rows, int heads, int dim,
                const int64_t* positions, int rotary_dim, float rope_theta) {
    check_head_matrix(x, rows, heads, dim, "apply_rope");
    if (rotary_dim < 0 || rotary_dim > dim || (rotary_dim & 1))
        throw std::invalid_argument("apply_rope: rotary_dim must be even and within dim");
    if (rotary_dim > 0 && rows > 0 && (!positions || !(rope_theta > 0.0f) || !std::isfinite(rope_theta)))
        throw std::invalid_argument("apply_rope: invalid positions or theta");
    if (rotary_dim == 0) return;
    const int half = rotary_dim / 2;
    std::vector<double> cosv(static_cast<size_t>(half)), sinv(static_cast<size_t>(half));
    std::vector<float> copy(static_cast<size_t>(rotary_dim));
    for (int row = 0; row < rows; ++row) {
        const int64_t position = positions[row];
        if (position < 0) throw std::invalid_argument("apply_rope: negative position");
        for (int i = 0; i < half; ++i) {
            const double inv_freq = std::pow(double(rope_theta), -2.0 * i / rotary_dim);
            const double angle = double(position) * inv_freq;
            cosv[static_cast<size_t>(i)] = std::cos(angle);
            sinv[static_cast<size_t>(i)] = std::sin(angle);
        }
        for (int head = 0; head < heads; ++head) {
            float* p = x + (static_cast<size_t>(row) * heads + head) * dim;
            std::copy(p, p + rotary_dim, copy.begin());
            for (int i = 0; i < half; ++i) {
                const double x0 = copy[static_cast<size_t>(i)];
                const double x1 = copy[static_cast<size_t>(i + half)];
                p[i] = float(x0 * cosv[static_cast<size_t>(i)] - x1 * sinv[static_cast<size_t>(i)]);
                p[i + half] = float(x1 * cosv[static_cast<size_t>(i)] + x0 * sinv[static_cast<size_t>(i)]);
            }
        }
    }
}

void attention(const float* q, const float* k, const float* v,
               int q_len, int key_len, int q_heads, int kv_heads, int dim,
               const float* q_norm_weight, const float* k_norm_weight,
               const int64_t* q_positions, const int64_t* k_positions,
               float eps, int rotary_dim, float rope_theta,
               bool is_causal, int sliding_window, float* output) {
    check_head_matrix(q, q_len, q_heads, dim, "attention q");
    check_head_matrix(k, key_len, kv_heads, dim, "attention k");
    check_head_matrix(v, key_len, kv_heads, dim, "attention v");
    check_head_matrix(output, q_len, q_heads, dim, "attention output");
    if ((q_len > 0 && !q_positions) || (key_len > 0 && !k_positions))
        throw std::invalid_argument("attention: positions are required for nonempty rows");
    if (!q_norm_weight || !k_norm_weight || !(eps >= 0.0f) || !std::isfinite(eps))
        throw std::invalid_argument("attention: invalid normalization");
    if (q_heads % kv_heads != 0) throw std::invalid_argument("attention: q_heads must be divisible by kv_heads");
    if (rotary_dim < 0 || rotary_dim > dim || (rotary_dim & 1))
        throw std::invalid_argument("attention: invalid rotary_dim");
    if (rotary_dim > 0 && !(rope_theta > 0.0f && std::isfinite(rope_theta)))
        throw std::invalid_argument("attention: invalid rope_theta");
    for (int i = 0; i < q_len; ++i)
        if (q_positions[i] < 0) throw std::invalid_argument("attention: negative query position");
    for (int i = 0; i < key_len; ++i)
        if (k_positions[i] < 0) throw std::invalid_argument("attention: negative key position");

    // Normalize and rotate private copies so the caller's projections remain
    // untouched and the reference cannot alias q/k inputs.
    std::vector<float> qn(q_len > 0 ? static_cast<size_t>(q_len) * q_heads * dim : 0);
    std::vector<float> kn(key_len > 0 ? static_cast<size_t>(key_len) * kv_heads * dim : 0);
    if (!qn.empty()) std::copy(q, q + qn.size(), qn.begin());
    if (!kn.empty()) std::copy(k, k + kn.size(), kn.begin());
    rms_norm_heads(qn.data(), q_len, q_heads, dim, q_norm_weight, eps);
    rms_norm_heads(kn.data(), key_len, kv_heads, dim, k_norm_weight, eps);
    apply_rope(qn.data(), q_len, q_heads, dim, q_positions, rotary_dim, rope_theta);
    apply_rope(kn.data(), key_len, kv_heads, dim, k_positions, rotary_dim, rope_theta);

    const int group = q_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(double(dim));
    std::vector<double> weights(key_len > 0 ? static_cast<size_t>(key_len) : 0);
    for (int qr = 0; qr < q_len; ++qr) {
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / group;
            const float* qp = qn.data() + (static_cast<size_t>(qr) * q_heads + qh) * dim;
            double maximum = -std::numeric_limits<double>::infinity();
            for (int kk = 0; kk < key_len; ++kk) {
                bool visible = true;
                if (is_causal) visible = k_positions[kk] <= q_positions[qr];
                if (visible && sliding_window > 0) {
                    // Positions are nonnegative. Widths are formed in unsigned
                    // arithmetic so extreme int64 positions cannot overflow a
                    // signed subtraction (undefined behavior).
                    const uint64_t q = static_cast<uint64_t>(q_positions[qr]);
                    const uint64_t k = static_cast<uint64_t>(k_positions[kk]);
                    if (is_causal) {
                        visible = q - k < static_cast<uint64_t>(sliding_window);
                    } else {
                        const uint64_t distance = q >= k ? q - k : k - q;
                        visible = distance < static_cast<uint64_t>(sliding_window);
                    }
                }
                if (!visible) {
                    weights[static_cast<size_t>(kk)] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                const float* kp = kn.data() + (static_cast<size_t>(kk) * kv_heads + kvh) * dim;
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) dot += double(qp[d]) * kp[d];
                const double score = dot * scale;
                weights[static_cast<size_t>(kk)] = score;
                maximum = std::max(maximum, score);
            }
            double denominator = 0.0;
            if (std::isfinite(maximum)) {
                for (int kk = 0; kk < key_len; ++kk) {
                    double& w = weights[static_cast<size_t>(kk)];
                    w = std::isfinite(w) ? std::exp(w - maximum) : 0.0;
                    denominator += w;
                }
            }
            float* out = output + (static_cast<size_t>(qr) * q_heads + qh) * dim;
            if (!(denominator > 0.0)) {
                std::fill(out, out + dim, 0.0f);
                continue;
            }
            for (int d = 0; d < dim; ++d) {
                double sum = 0.0;
                for (int kk = 0; kk < key_len; ++kk) {
                    const double w = weights[static_cast<size_t>(kk)];
                    if (w == 0.0) continue;
                    const float* vp = v + (static_cast<size_t>(kk) * kv_heads + kvh) * dim;
                    sum += w * double(vp[d]);
                }
                out[d] = float(sum / denominator);
            }
        }
    }
}

} // namespace herd::dflash2
