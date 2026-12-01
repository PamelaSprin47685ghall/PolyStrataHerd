#pragma once

#include "hachiware/sage_capture_bridge.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace herd::hachiware::sage {

struct NativeTextRopeProfile {
    int n_rot;
    std::int64_t absolute_pos;
    std::int64_t text_turn;
    bool axes, freq, yarn, recorded;
};
enum class NativeTextRopeStatus { unsupported, nonfinite, tail_mismatch, pair_mismatch, valid };

struct NativeTextRopeResult {
    NativeTextRopeStatus status = NativeTextRopeStatus::unsupported;
    bool passed() const noexcept { return status == NativeTextRopeStatus::valid; }
    unsigned checked_pairs = 0;
    unsigned informative_pairs = 0;
};

inline constexpr double rope_pair_tolerance = 2e-6;

// The pinned head_norm_rope<false> native Qwen35 call has no frequency
// tensor; turn_of equals the absolute row for pure text without images.
// For j=0, powf(theta_scale, 0)=1 and the angle is the actual text turn.
// This deliberately checks only the j=0 pair and the entire untouched
// tail, not the angles at other rotated coordinates.
inline NativeTextRopeResult check_native_text_rope(const KvRow& row,
                                                    NativeTextRopeProfile p) noexcept {
    if (p.axes || p.freq || p.yarn || p.recorded || p.absolute_pos != p.text_turn ||
        p.absolute_pos <= 0 || p.absolute_pos >= 128 || p.n_rot < 2 || p.n_rot % 2 ||
        p.n_rot >= static_cast<int>(channels)) return {};
    const auto angle = static_cast<double>(p.text_turn);
    const auto c = std::cos(angle), s = std::sin(angle);
    unsigned informative = 0;
    for (std::size_t head=0; head<kv_heads; ++head) {
        const auto start = head*channels;
        const auto* pre = row.normalized_pre_rope_k.data()+start;
        const auto* post = row.native_post_rope_k.data()+start;
        for (std::size_t j=0; j<channels; ++j)
            if (!std::isfinite(pre[j]) || !std::isfinite(post[j]))
                return {NativeTextRopeStatus::nonfinite};
        // Tail uses precisely the native RMS/weight branch in both captures.
        const auto tail = static_cast<std::size_t>(p.n_rot);
        if (std::memcmp(pre+tail,post+tail,(channels-tail)*sizeof(float)) != 0)
            return {NativeTextRopeStatus::tail_mismatch};
        const auto half = tail/2;
        const double a=pre[0], b=pre[half];
        const double want0=a*c-b*s, want1=a*s+b*c;
        const double tol=rope_pair_tolerance*std::max({1.0,std::abs(a),std::abs(b)});
        if (std::abs(post[0]-want0)>tol || std::abs(post[half]-want1)>tol)
            return {NativeTextRopeStatus::pair_mismatch};
        // A near-zero or nearly unchanged pair cannot witness rotation
        // against the "post simply equals pre" mutant.
        if (std::max(std::abs(want0-a),std::abs(want1-b))>16*tol) ++informative;
    }
    return {NativeTextRopeStatus::valid,static_cast<unsigned>(kv_heads),informative};
}
} // namespace herd::hachiware::sage
