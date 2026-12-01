#pragma once
#include "native_saw_resident_gate.hpp"

namespace herd::kv::p1 {
using ShadowVector=long_g64::TiledVector;

// CPU-faithful prototype for the state of an all-device reduction. One
// sequence/head/query and ordered tile loop; no resident-sized scores,
// partitions or decoded arrays. CPU only, no HIP ABI or host pointer claim.
class DeviceMergeContract final {
    static constexpr auto channels=long_g64::Layout::channels;
    static_assert(channels != 0 && !(channels & (channels-1)));
    struct Summary {
        double max=-std::numeric_limits<double>::infinity();
        double mass=0;
        std::array<double,channels> weight{};
    };
public:
    explicit DeviceMergeContract(int layer,std::size_t physical_head,
        std::uint64_t visible_end,std::size_t tile_rows) noexcept
      : layer_(layer),head_(physical_head),end_(visible_end),tile_rows_(tile_rows) {
        if (layer<3 || layer>=40 || layer%4!=3 || head_>=2 ||
            !end_ || end_>NativeSawCapture::limit || !tile_rows_ || tile_rows_>NativeSawCapture::limit)
            status_=Status::invalid;
    }

    Status reduce(const long_g64::ReadTile& t,const ShadowVector& q,
                  const float* k,const float* v,Status packed) noexcept {
        if (status_!=Status::ok) return status_;
        if (packed!=Status::ok) return stop(packed);
        // Deterministic next canonical tile. No missing, duplicated or
        // early short tile can pretend to advance the visible count.
        if (!k || !v || next_>=end_ || t.layer!=layer_ || t.kv_head!=head_ ||
            t.rows.first!=next_ || t.rows.count!=std::min<std::uint64_t>(end_-next_,tile_rows_))
            return stop(Status::invalid);
        Summary local{};
        for (std::uint64_t row=0;row<t.rows.count;++row) {
            std::array<double,channels> dot{};
            const auto begin=row*channels;
            for (std::size_t c=0;c<channels;++c) {
                if (!std::isfinite(q[c]) || !std::isfinite(k[begin+c]) || !std::isfinite(v[begin+c]))
                    return stop(Status::invalid);
                dot[c]=static_cast<double>(q[c])*k[begin+c];
            }
            for (std::size_t w=channels;w>1;w/=2)
                for (std::size_t c=0;c<w/2;++c) dot[c]+=dot[c+w/2];
            Summary one{};
            one.max=dot[0]/16.;
            one.mass=1;
            std::copy_n(v+begin,channels,one.weight.begin());
            combine(local,one);
        }
        combine(sum_,local);
        next_+=t.rows.count;
        return Status::ok;
    }

    // Final publication is the caller's operation after exact completion
    // and ownership checks; this only stages into a private candidate.
    Status candidate(ShadowVector& out) const noexcept {
        if (status_!=Status::ok) return status_;
        if (next_!=end_ || !(sum_.mass>0.) || !std::isfinite(sum_.mass)) return Status::unvalidated;
        ShadowVector staged{};
        for (std::size_t c=0;c<channels;++c) {
            const auto v=sum_.weight[c]/sum_.mass;
            constexpr double limit=std::numeric_limits<float>::max();
            if (!std::isfinite(v)) return Status::invalid;
            staged[c]=static_cast<float>(std::clamp(v,-limit,limit));
        }
        out=staged;
        return Status::ok;
    }
private:
    static void combine(Summary& a,const Summary& b) noexcept {
        if (!b.mass) return;
        if (!a.mass) { a=b; return; }
        const auto m=std::max(a.max,b.max);
        const auto sa=std::exp(a.max-m),sb=std::exp(b.max-m);
        a.mass=a.mass*sa+b.mass*sb;
        for (std::size_t i=0;i<channels;++i) a.weight[i]=a.weight[i]*sa+b.weight[i]*sb;
        a.max=m;
    }
    Status stop(Status reason) noexcept { return status_=reason; }
    const int layer_;
    const std::size_t head_;
    const std::uint64_t end_;
    const std::size_t tile_rows_;
    std::uint64_t next_=0;
    Summary sum_{};
    Status status_=Status::ok;
};

} // namespace herd::kv::p1
