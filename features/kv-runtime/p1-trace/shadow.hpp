#pragma once

#include "saw/codec.hpp"
#include "saw/gpu.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace herd::kv::p1 {

enum class SawShadowCode : unsigned {
    ok,
    invalid_input,
    stream_capturing,
    hip_failure,
    cpu_reference_failure,
    comparison_failure,
};
struct SawShadowResult {
    SawShadowCode code = SawShadowCode::invalid_input;
    hipError_t hip_error = hipSuccess;
    std::size_t sampled_head_rows = 0;  // Number of sampled K/V pairs, not tensors.
    std::size_t scale_mismatches = 0;   // Count of differing packed K/V scales.
    std::size_t code_mismatches = 0;    // Count of differing packed K/V bytes.
    std::size_t decode_mismatches = 0;  // Count of differing channels vs GPU packed decode.
    std::size_t gpu_row_failures = 0;   // Count of K/V rows with either kernel status failed.
    std::size_t fp64_code_mismatches = 0;  // Non-gating K-only diagnostics.
    std::size_t fp64_scale_mismatches = 0;
};

namespace saw_shadow_detail {
namespace s = herd::saw;
namespace g = s::gpu;

inline constexpr std::size_t max_rows = 2;
inline constexpr std::size_t max_heads = 4;
inline constexpr auto heads = max_rows * max_heads;
inline constexpr auto channels = g::channels;
inline constexpr auto bytes_per_head = g::code_bytes;

// Bound all diagnostic memory at compile time; no potentially huge engine
// shape enters an allocation. Host storage is pinned only for this probe.
struct Payload {
    std::uint8_t codes[2][heads * bytes_per_head];
    std::uint16_t scales[2][heads];
    g::Status encoded[2][heads];
    g::Status decoded[2][heads];
    float outputs[2][heads * channels];
};
struct Host {
    Payload result;
    float raw[2][heads * channels];
};

struct Storage {
    void* host = nullptr;
    void* device = nullptr;
    ~Storage() {
        if (device) (void)hipFree(device);
        if (host) (void)hipHostFree(host);
    }
    Storage() = default;
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
};

template<class T>
T* field(void* base, std::size_t offset, std::size_t stride, std::size_t index) noexcept {
    return reinterpret_cast<T*>(static_cast<std::uint8_t*>(base) + offset + stride * index);
}

inline std::vector<double> as_fp64(const float* row) {
    return std::vector<double>(row, row + channels);
}

inline std::vector<double> fp32_wht16(const float* row) {
    std::array<float, channels> v{};
    std::copy_n(row, channels, v.begin());
    for (std::size_t block = 0; block < channels; block += 16)
        for (std::size_t stride = 1; stride < 16; stride *= 2)
            for (std::size_t j = 0; j < 16; j += 2 * stride)
                for (std::size_t i = block + j; i < block + j + stride; ++i) {
                    const float a = v[i], b = v[i + stride];
                    v[i] = a + b;
                    v[i + stride] = a - b;
                }
    std::vector<double> out(channels);
    for (std::size_t i = 0; i < channels; ++i) {
        const float h = v[i] * .25f;
        out[i] = static_cast<double>(h);
    }
    return out;
}

inline std::uint16_t scale_bits(const s::PackedRow& row) noexcept {
    return static_cast<std::uint16_t>(row.scales[0] |
                                     static_cast<unsigned>(row.scales[1]) << 8u);
}

}  // namespace saw_shadow_detail

// Read-only shadow for actual FP32 K/V in contiguous [token][physical KV
// head][256] order. The caller must establish that pointers and producer
// stream match the pinned engine ABI and keep input storage alive until
// return. Never call while recorded/captured; no engine destination is
// passed to any copy or kernel below. This is diagnostic, not a benchmark.
inline SawShadowResult verify_saw_shadow(const float* post_rope_k, const float* projected_v,
                                        std::size_t source_rows, std::size_t kv_heads,
                                        hipStream_t producer_stream) noexcept {
    using namespace saw_shadow_detail;
    SawShadowResult report;
    if (!post_rope_k || !projected_v || !source_rows || !kv_heads || kv_heads > max_heads ||
        reinterpret_cast<std::uintptr_t>(post_rope_k) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(projected_v) % alignof(float) != 0)
        return report;
    const auto hip_fail = [&](hipError_t error) {
        report.code = SawShadowCode::hip_failure;
        report.hip_error = error;
        return report;
    };
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    auto error = hipStreamIsCapturing(producer_stream, &capture);
    if (error != hipSuccess) return hip_fail(error);
    if (capture != hipStreamCaptureStatusNone) {
        report.code = SawShadowCode::stream_capturing;
        return report;
    }
    const std::size_t n = std::min(source_rows, max_rows) * kv_heads;
    report.sampled_head_rows = n;
    Storage scratch;
    error = hipHostMalloc(&scratch.host, sizeof(Host));
    if (error != hipSuccess) return hip_fail(error);
    auto* host = ::new (scratch.host) Host{};
    error = hipMalloc(&scratch.device, sizeof(Payload));
    if (error != hipSuccess) return hip_fail(error);

    const float* inputs[2] = {post_rope_k, projected_v};
    error = hipMemsetAsync(scratch.device, 0, sizeof(Payload), producer_stream);
    for (std::size_t i = 0; i < 2 && error == hipSuccess; ++i) {
        error = hipMemcpyAsync(host->raw[i], inputs[i], n * channels * sizeof(float),
                               hipMemcpyDeviceToHost, producer_stream);
        if (error != hipSuccess) break;
        auto* bytes = field<std::uint8_t>(scratch.device, offsetof(Payload, codes),
                                          sizeof(Payload::codes[0]), i);
        auto* scales = field<std::uint16_t>(scratch.device, offsetof(Payload, scales),
                                             sizeof(Payload::scales[0]), i);
        auto* encoded = field<g::Status>(scratch.device, offsetof(Payload, encoded),
                                         sizeof(Payload::encoded[0]), i);
        auto* decoded = field<g::Status>(scratch.device, offsetof(Payload, decoded),
                                         sizeof(Payload::decoded[0]), i);
        auto* output = field<float>(scratch.device, offsetof(Payload, outputs),
                                    sizeof(Payload::outputs[0]), i);
        error = g::encode(inputs[i], {bytes, scales, n}, i == 0, encoded, producer_stream);
        if (error != hipSuccess) break;
        // Decode in stored domain (no inverse transform): this checks the
        // decoder independently of FP32 WHT or quantization parity.
        error = g::decode({bytes, scales, n}, output, false, decoded, producer_stream);
    }
    if (error == hipSuccess)
        error = hipMemcpyAsync(&host->result, scratch.device, sizeof(Payload),
                               hipMemcpyDeviceToHost, producer_stream);
    // Drain submitted operations even after a subsequent launch/copy error.
    // The pinned scratch and inputs cannot go out of scope while in use.
    const auto sync = hipStreamSynchronize(producer_stream);
    if (error != hipSuccess) return hip_fail(error);
    if (sync != hipSuccess) return hip_fail(sync);

    try {
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                const auto& p = host->result;
                if (p.encoded[i][j] != g::Status::ok || p.decoded[i][j] != g::Status::ok) {
                    ++report.gpu_row_failures;
                    continue;
                }
                const auto* row = host->raw[i] + j * channels;
                const auto* packed_codes = p.codes[i] + j * bytes_per_head;
                const auto packed_scale = p.scales[i][j];
                const auto domain = i == 0 ? s::Domain::rotated_post_rope : s::Domain::value;
                const auto cpu_packed = s::encode(i == 0 ? fp32_wht16(row) : as_fp64(row), {}, domain);
                report.scale_mismatches += scale_bits(cpu_packed) != packed_scale;
                for (std::size_t c = 0; c < bytes_per_head; ++c)
                    report.code_mismatches += cpu_packed.codes[c] != packed_codes[c];
                if (i == 0) {
                    const auto ideal_packed = s::encode_key(as_fp64(row), {});
                    report.fp64_scale_mismatches += scale_bits(ideal_packed) != packed_scale;
                    for (std::size_t c = 0; c < bytes_per_head; ++c)
                        report.fp64_code_mismatches += ideal_packed.codes[c] != packed_codes[c];
                }
                const s::PackedRow gpu_packed{{}, domain,
                    {packed_codes, packed_codes + bytes_per_head},
                    {static_cast<std::uint8_t>(packed_scale),
                     static_cast<std::uint8_t>(packed_scale >> 8u)}};
                const auto cpu_decoded = s::decode(gpu_packed);
                for (std::size_t c = 0; c < channels; ++c)
                    report.decode_mismatches += cpu_decoded[c] != p.outputs[i][j * channels + c];
            }
    } catch (...) {
        // Avoid leaking shape or raw data through exception messages.
        report.code = SawShadowCode::cpu_reference_failure;
        return report;
    }
    report.code = report.scale_mismatches || report.code_mismatches ||
        report.decode_mismatches || report.gpu_row_failures
        ? SawShadowCode::comparison_failure : SawShadowCode::ok;
    return report;
}

}  // namespace herd::kv::p1
