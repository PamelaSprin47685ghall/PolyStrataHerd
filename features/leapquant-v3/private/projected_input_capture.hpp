#pragma once

// Host contract for a future isolated native source-projection capture.
// Only the uninstalled HIP adapter supplies original callbacks and a real fence.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace herd::leapquant::sage::probe::projection {
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
inline constexpr std::size_t rows=57;
enum class Tensor : std::uint8_t { proj, z, alpha, beta, conv, dt, a, o_norm };
inline constexpr std::array<std::size_t,8> extents{rows*8192,rows*4096,rows*32,rows*32,8192*4,32,32,128};
constexpr std::size_t offset(std::size_t k) noexcept {
    std::size_t n=0;
    for (std::size_t i=0;i<k;++i) n+=extents[i];
    return n;
}
inline constexpr std::size_t packed_floats=offset(8);
using Resident = std::array<const float*,8>;

struct Origin {
    std::uint64_t run, generation, engine, stream, capture_serial;
    std::uint32_t device, layer;
};
struct Call {
    std::uint64_t engine,stream;
    std::uint32_t layer,position,count;
};
struct Region { Tensor field; const float* data; std::size_t floats; };
struct Image {
    Origin origin;
    Call observed_convolution;
    std::uint32_t accepted_end, native_gdn_calls;
    std::vector<float> packed;  // typed f32 values, exact capture order above
};
using View = std::shared_ptr<const Image>;

class Capture final {
 public:
    explicit Capture(Origin o):origin_(o) {
        if (!o.run || !o.generation || !o.engine || !o.stream || !o.capture_serial ||
            o.layer>=40 || o.layer%4==3)
            throw std::invalid_argument("invalid source projection identity");
    }
    Capture(const Capture&)=delete;
    Capture& operator=(const Capture&)=delete;

    void begin(std::uint32_t native_position) {
        if (invalid_ || begun_ || native_position!=0) fail("projection probe is single cold p57");
        begun_=true;
    }
    template<class Original>
    void gdn(Call call,Original original) {
        if (invalid_ || !begun_ || completed_ || in_gdn_ ||
            !same_scope(call) || ordinal_>=30 || call.layer!=ordinal_+ordinal_/3)
            fail("unexpected projected-input GDN dispatch");
        in_gdn_=true;
        saw_conv_=false;
        active_=call;
        try {
            original();
            if (!saw_conv_) fail("native GDN omitted ordinary convolution");
            in_gdn_=false;
            ++ordinal_;
        } catch (...) {
            poison();
            throw;
        }
    }
    template<class Copy,class Original>
    void conv(Call call,const Resident& sources,Copy copy,Original original) {
        if (invalid_ || !in_gdn_ || saw_conv_ || !same_scope(call) || call.layer!=active_.layer)
            fail("projection copy outside exact native convolution");
        try {
            if (call.layer==origin_.layer) {
                for (auto p : sources)
                    if (!p) fail("missing actual native projected tensor pointer");
                // Queue before original: projections are earlier on this
                // stream, and later native gate transforms mutate scratch.
                for (std::size_t i=0;i<sources.size();++i)
                    copy(Region{static_cast<Tensor>(i),sources[i],extents[i]});
                seen_=true;
                selected_=call;
            }
            saw_conv_=true;
            original();
        } catch (...) {
            poison();
            throw;
        }
    }
    template<class Fence>
    View finish(std::uint32_t native_end,const float* staging,std::size_t count,Fence fence) {
        if (invalid_ || !begun_ || completed_ || in_gdn_ || !seen_ || ordinal_!=30 ||
            native_end!=rows || !staging || count!=packed_floats)
            fail("incomplete projection capture endpoint");
        try {
            fence();
            for (std::size_t i=0;i<count;++i)
                if (!std::isfinite(staging[i])) fail("nonfinite captured projection");
            Image out{origin_,selected_,native_end,ordinal_,std::vector<float>(count)};
            std::memcpy(out.packed.data(),staging,count*sizeof(float));
            auto snapshot=std::make_shared<const Image>(std::move(out));
            completed_=true;
            return snapshot;
        } catch (...) {
            poison();
            throw;
        }
    }
    void poison() noexcept { invalid_=true; }
 private:
    [[noreturn]] void fail(const char* reason) {
        poison();
        throw std::logic_error(reason);
    }
    bool same_scope(Call c) const noexcept {
        return c.engine==origin_.engine && c.stream==origin_.stream && c.position==0 && c.count==rows;
    }
    Origin origin_;
    Call active_{},selected_{};
    std::uint32_t ordinal_=0;
    bool begun_=false,in_gdn_=false,saw_conv_=false,seen_=false,completed_=false,invalid_=false;
};
}
