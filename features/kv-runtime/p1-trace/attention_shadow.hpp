#pragma once

#include "shadow.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace herd::kv::p1 {
inline constexpr std::size_t saw_attention_shadow_max_rows = 128;
inline constexpr std::size_t saw_attention_shadow_query_heads = 16;
inline constexpr std::size_t saw_attention_shadow_kv_heads = 2;

enum class SawAttentionCode : unsigned {
    ok,
    invalid_input,
    stream_capturing,
    hip_failure,
    cpu_reference_failure,
    comparison_failure,
};
struct SawAttentionResult {
    SawAttentionCode code = SawAttentionCode::invalid_input;
    hipError_t hip_error = hipSuccess;
    std::size_t prefix_rows = 0;
    std::size_t compared_heads = 0;
    std::size_t compared_channels = 0;
    std::size_t scale_mismatches = 0;      // Number of K/V scales, not rows.
    std::size_t code_mismatches = 0;       // Number of K/V packed bytes.
    std::size_t gpu_row_failures = 0;     // K/V rows that failed GPU encoding.
    std::size_t gpu_head_failures = 0;    // Q heads that failed GPU attention.
    std::size_t gpu_tolerance_failures = 0;
    double codec_max_abs = 0.;            // FP64 raw vs FP64 on actual packed SAW.
    double codec_rms = 0.;
    double gpu_max_abs = 0.;              // FP64 on actual packed SAW vs GPU.
    double gpu_rms = 0.;
};

namespace saw_attention_detail {
namespace s = herd::saw;
namespace g = s::gpu;
namespace common = saw_shadow_detail;

inline constexpr auto max_rows = saw_attention_shadow_max_rows;
inline constexpr auto q_heads = saw_attention_shadow_query_heads;
inline constexpr auto kv_heads = saw_attention_shadow_kv_heads;
inline constexpr auto dim = g::channels;
inline constexpr auto bytes_per_head = g::code_bytes;
inline constexpr auto physical_rows = max_rows * kv_heads;
inline constexpr auto heads_per_group = q_heads / kv_heads;
inline constexpr double inverse_sqrt_dim = 1. / 16.;
inline constexpr double gpu_abs_tolerance = 2e-5;
inline constexpr double gpu_rel_tolerance = 1e-5;
static_assert(dim == 256 && heads_per_group == 8, "only pinned Sage geometry");

struct PackedResults {
    std::uint8_t bytes[2][physical_rows * bytes_per_head];
    std::uint16_t scales[2][physical_rows];
    g::Status encode_status[2][physical_rows];
    g::Status attend_status[q_heads];
    float attention[q_heads * dim];
};

struct Device {
    PackedResults result;
    float input[2][physical_rows * dim];
    float query[q_heads * dim];
};
struct Host {
    PackedResults result;
    float input[2][physical_rows * dim];
    float query[q_heads * dim];
};

using Row = std::array<double, dim>;
using Rows = std::vector<Row>;
using common::field;

// A global-max softmax reference deliberately does not use the GPU online
// recurrence. Long double is not required for finite FP32 fixture inputs.
inline Row dense_fp64(const Row& q, const Rows& k, const Rows& v) {
    if (k.empty() || k.size() != v.size() || k.size() > max_rows)
        throw std::domain_error("SAW attention shadow: wrong dense shape");
    std::array<double, max_rows> scores{};
    double m = -std::numeric_limits<double>::infinity();
    for (std::size_t t = 0; t < k.size(); ++t) {
        double score = 0.;
        for (std::size_t c = 0; c < dim; ++c)
            score += q[c] * k[t][c];
        scores[t] = score * inverse_sqrt_dim;
        m = std::max(m, scores[t]);
    }
    Row out{};
    double z = 0.;
    for (std::size_t t = 0; t < k.size(); ++t) {
        const double w = std::exp(scores[t] - m);
        z += w;
        for (std::size_t c = 0; c < dim; ++c)
            out[c] += w * v[t][c];
    }
    if (!(z > 0. && std::isfinite(z)))
        throw std::domain_error("SAW attention shadow: invalid normalizer");
    for (auto& x : out) {
        x /= z;
        if (!std::isfinite(x))
            throw std::domain_error("SAW attention shadow: invalid reference output");
    }
    return out;
}

struct HostRef {
    Rows raw[2];
    Rows decoded[2];
    bool valid = true;
};

inline void populate_reference(HostRef& ref, const Host& host, std::size_t n,
                               std::size_t kv_head, SawAttentionResult& report) {
    for (std::size_t side = 0; side < 2; ++side) {
        ref.raw[side].resize(n);
        ref.decoded[side].resize(n);
        for (std::size_t token = 0; token < n; ++token) {
            const auto row = kv_head * n + token;
            const auto* input = host.input[side] + row * dim;
            const auto& sdk = host.result;
            if (sdk.encode_status[side][row] != g::Status::ok) {
                ++report.gpu_row_failures;
                ref.valid = false;
                continue;
            }
            const auto* codes = sdk.bytes[side] + row * bytes_per_head;
            const auto scale = sdk.scales[side][row];
            const auto domain = side == 0 ? s::Domain::rotated_post_rope : s::Domain::value;
            const auto expected = s::encode(side == 0 ? common::fp32_wht16(input)
                                                       : common::as_fp64(input), {}, domain);
            report.scale_mismatches += common::scale_bits(expected) != scale;
            for (std::size_t c = 0; c < bytes_per_head; ++c)
                report.code_mismatches += expected.codes[c] != codes[c];
            // This arm uses the exact GPU-produced representation, even if
            // the encoder parity check above found a difference.
            const s::PackedRow actual{{}, domain,
                {codes, codes + bytes_per_head},
                {static_cast<std::uint8_t>(scale),
                 static_cast<std::uint8_t>(scale >> 8u)}};
            const auto decoded = s::decode(actual);
            std::copy_n(input, dim, ref.raw[side][token].begin());
            std::copy(decoded.begin(), decoded.end(), ref.decoded[side][token].begin());
        }
    }
}

inline bool finite_copy(float* dest, const float* source, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        const float x = source[i];
        if (!std::isfinite(x)) return false;
        dest[i] = x;
    }
    return true;
}
}  // namespace saw_attention_detail

// Pure read-only diagnostic over a caller-owned host snapshot. K/V pointers
// are host contiguous [token][physical KV head][256], include every causal
// token through the current query (self), and belong to the same layer and
// sequence as the one normalized post-RoPE query [16][256]. Caller proves
// completeness, position order, and sequence identity before invocation.
// The trace must not be invoked during graph capture or on production.
inline SawAttentionResult verify_saw_attention_shadow(const float* host_post_rope_k,
    const float* host_projected_v, std::size_t prefix_rows, const float* host_post_rope_q,
    hipStream_t producer_stream) noexcept {
    using namespace saw_attention_detail;
    SawAttentionResult report;
    const auto aligned = [](const float* p) {
        return p && reinterpret_cast<std::uintptr_t>(p) % alignof(float) == 0;
    };
    if (!prefix_rows || prefix_rows > max_rows || !aligned(host_post_rope_k) ||
        !aligned(host_projected_v) || !aligned(host_post_rope_q))
        return report;
    report.prefix_rows = prefix_rows;

    const auto hip_fail = [&](hipError_t error) {
        report.code = SawAttentionCode::hip_failure;
        report.hip_error = error;
        return report;
    };
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    auto error = hipStreamIsCapturing(producer_stream, &capture);
    if (error != hipSuccess) return hip_fail(error);
    if (capture != hipStreamCaptureStatusNone) {
        report.code = SawAttentionCode::stream_capturing;
        return report;
    }

    common::Storage scratch;
    error = hipHostMalloc(&scratch.host, sizeof(Host));
    if (error != hipSuccess) return hip_fail(error);
    auto* host = ::new (scratch.host) Host{};
    const float* input[2] = {host_post_rope_k, host_projected_v};
    const auto count = prefix_rows * kv_heads;
    // Convert interleaved snapshot into contiguous per-physical-head
    // prefixes for the reused SAW attend port (which has no stride input).
    for (std::size_t side = 0; side < 2; ++side)
        for (std::size_t t = 0; t < prefix_rows; ++t)
            for (std::size_t head = 0; head < kv_heads; ++head)
                if (!finite_copy(host->input[side] + (head * prefix_rows + t) * dim,
                                 input[side] + (t * kv_heads + head) * dim, dim))
                    return report;
    if (!finite_copy(host->query, host_post_rope_q, q_heads * dim)) return report;

    error = hipMalloc(&scratch.device, sizeof(Device));
    if (error != hipSuccess) return hip_fail(error);
    auto* result = field<std::uint8_t>(scratch.device, offsetof(Device, result), 0, 0);
    auto* attend_status = field<g::Status>(result, offsetof(PackedResults, attend_status), 0, 0);
    auto* query = field<float>(scratch.device, offsetof(Device, query), 0, 0);
    auto* attention = field<float>(result, offsetof(PackedResults, attention), 0, 0);
    std::array<g::Rows, 2> packed{};
    error = hipMemsetAsync(result, 0, sizeof(PackedResults), producer_stream);
    for (std::size_t side = 0; side < 2 && error == hipSuccess; ++side) {
        auto* data = field<float>(scratch.device, offsetof(Device, input),
                                  sizeof(Device::input[0]), side);
        packed[side] = {
            field<std::uint8_t>(result, offsetof(PackedResults, bytes),
                                sizeof(PackedResults::bytes[0]), side),
            field<std::uint16_t>(result, offsetof(PackedResults, scales),
                                 sizeof(PackedResults::scales[0]), side),
            count,
        };
        auto* status = field<g::Status>(result, offsetof(PackedResults, encode_status),
                                        sizeof(PackedResults::encode_status[0]), side);
        error = hipMemcpyAsync(data, host->input[side], count * dim * sizeof(float),
                               hipMemcpyHostToDevice, producer_stream);
        if (error == hipSuccess)
            error = g::encode(data, packed[side], side == 0, status, producer_stream);
    }
    if (error == hipSuccess)
        error = hipMemcpyAsync(query, host->query, sizeof(Host::query),
                               hipMemcpyHostToDevice, producer_stream);
    for (std::size_t qh = 0; qh < q_heads && error == hipSuccess; ++qh) {
        const auto start = (qh / heads_per_group) * prefix_rows;
        const g::ConstRows keys{packed[0].codes + start * bytes_per_head,
                                packed[0].scales + start, prefix_rows};
        const g::ConstRows values{packed[1].codes + start * bytes_per_head,
                                  packed[1].scales + start, prefix_rows};
        error = g::attend(query + qh * dim, keys, values, prefix_rows, false,
                          attention + qh * dim, attend_status + qh, producer_stream);
    }
    if (error == hipSuccess)
        error = hipMemcpyAsync(&host->result, result, sizeof(PackedResults),
                               hipMemcpyDeviceToHost, producer_stream);
    const auto sync = hipStreamSynchronize(producer_stream);
    if (error != hipSuccess) return hip_fail(error);
    if (sync != hipSuccess) return hip_fail(sync);

    double codec_square = 0., gpu_square = 0.;
    try {
        std::array<HostRef, kv_heads> refs{};
        for (std::size_t head = 0; head < kv_heads; ++head)
            populate_reference(refs[head], *host, prefix_rows, head, report);
        for (std::size_t qh = 0; qh < q_heads; ++qh) {
            if (host->result.attend_status[qh] != g::Status::ok) {
                ++report.gpu_head_failures;
                continue;
            }
            const auto& ref = refs[qh / heads_per_group];
            if (!ref.valid) continue;
            const auto* in = host->query + qh * dim;
            Row q_raw{}, q_rot{};
            std::copy_n(in, dim, q_raw.begin());
            const auto rotated = s::wht(common::as_fp64(in), 16);
            std::copy(rotated.begin(), rotated.end(), q_rot.begin());
            const auto raw = dense_fp64(q_raw, ref.raw[0], ref.raw[1]);
            const auto exact = dense_fp64(q_rot, ref.decoded[0], ref.decoded[1]);
            for (std::size_t c = 0; c < dim; ++c) {
                const auto gpu = host->result.attention[qh * dim + c];
                const auto ce = std::abs(raw[c] - exact[c]);
                const auto ge = std::isfinite(gpu) ? std::abs(gpu - exact[c])
                                                    : std::numeric_limits<double>::infinity();
                report.codec_max_abs = std::max(report.codec_max_abs, ce);
                report.gpu_max_abs = std::max(report.gpu_max_abs, ge);
                codec_square += ce * ce;
                gpu_square += ge * ge;
                if (ge > gpu_abs_tolerance + gpu_rel_tolerance * std::abs(exact[c]))
                    ++report.gpu_tolerance_failures;
            }
            ++report.compared_heads;
            report.compared_channels += dim;
        }
    } catch (...) {
        report.code = SawAttentionCode::cpu_reference_failure;
        return report;
    }
    if (report.compared_channels) {
        report.codec_rms = std::sqrt(codec_square / static_cast<double>(report.compared_channels));
        report.gpu_rms = std::sqrt(gpu_square / static_cast<double>(report.compared_channels));
    }
    report.code = report.compared_heads == q_heads && !report.gpu_head_failures &&
        !report.gpu_row_failures && !report.scale_mismatches && !report.code_mismatches &&
        !report.gpu_tolerance_failures ? SawAttentionCode::ok : SawAttentionCode::comparison_failure;
    return report;
}

}  // namespace herd::kv::p1
