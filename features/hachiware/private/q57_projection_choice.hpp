#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace herd::hachiware::sage::q57_projection {

inline constexpr std::size_t width=256,heads=16,cells=width*heads,selected=9;
struct Call {
    const void* engine;
    const void* weight;
    const float* input;
    float* output;
    int rows;
    const void* quantized_input;
    int quantized_rows;
    const void* stream;
    bool operator==(const Call&) const noexcept=default;
};

// Independent full readback, after the actual stock and private gates.
// Exact bit equality covers signed zero and every nonselected channel.
inline bool audit(const float* stock,const float* alternate) noexcept {
    if (!stock || !alternate || stock==alternate) return false;
    for (std::size_t i=0;i<cells;++i) {
        if (!std::isfinite(stock[i]) || !std::isfinite(alternate[i])) return false;
        if (i/width!=selected && std::bit_cast<std::uint32_t>(stock[i])!=
                                std::bit_cast<std::uint32_t>(alternate[i])) return false;
    }
    return true;
}

enum class Decision { passthrough, exact_stock, exact_candidate, duplicate };
struct Choice {Decision decision; const float* input;};

// The caller (private q57 wrapper) qualifies the engine/lease/owner before
// construction, binds the exact final Engine::lin args, and calls select
// before launching it. A held selection is never relabeled as fallback.
class OneProjection final {
public:
    explicit OneProjection(Call exact) noexcept : exact_(exact) {}
    bool prepare(const float* detached,const float* audited_stock,const float* audited_candidate,
                 bool exact_writer_retired) noexcept {
        if (issued_ || detached_ || !exact_writer_retired ||
            !exact_.engine || !exact_.weight || !exact_.stream || !exact_.input || !exact_.output ||
            exact_.rows!=1 || exact_.quantized_input || exact_.quantized_rows ||
            !detached || !disjoint(detached,exact_.input) || !disjoint(detached,exact_.output) ||
            !audit(audited_stock,audited_candidate)) return false;
        detached_=detached;
        return true;
    }
    Choice select(const Call& actual) noexcept {
        if (!(actual==exact_)) return {Decision::passthrough,actual.input};
        if (issued_) return {Decision::duplicate,nullptr};
        issued_=true;
        return detached_ ? Choice{Decision::exact_candidate,detached_}
                         : Choice{Decision::exact_stock,exact_.input};
    }
private:
    static bool disjoint(const float* a,const float* b) noexcept {
        const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
        return x<=y ? y-x>=cells*sizeof(float) : x-y>=cells*sizeof(float);
    }
    Call exact_;
    const float* detached_=nullptr;
    bool issued_=false;
};

} // namespace herd::hachiware::sage::q57_projection
