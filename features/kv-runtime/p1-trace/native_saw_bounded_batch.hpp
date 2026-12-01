#pragma once
#include "native_saw_capture.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace herd::kv::p1 {

inline constexpr std::size_t saw_tile_rows=8,saw_batch_tiles=8;
inline constexpr std::size_t saw_batch_rows=saw_tile_rows*saw_batch_tiles;

// Device backend, not this geometry planner, attests these actual physical
// allocations and bind them to the current model/slot/layout/owner.
struct SawMappedPlane {
    std::uintptr_t origin{}, allocation{};
    std::size_t allocation_bytes{};
    friend constexpr bool operator==(SawMappedPlane a,SawMappedPlane b) noexcept {
        return a.origin==b.origin && a.allocation==b.allocation &&
               a.allocation_bytes==b.allocation_bytes;
    }
};
using SawMappedTile=std::array<SawMappedPlane,4>;
struct SawPhysicalBatch {
    int layer{};
    std::size_t physical_head{};
    std::uint64_t start{};
    std::size_t rows{},tiles{};
    std::array<std::size_t,4> stride{},width{};
    SawMappedTile planes{};
};

namespace batch_detail {
inline bool bounded(SawMappedPlane p,std::size_t extent,std::size_t alignment) noexcept {
    const auto max=std::numeric_limits<std::uintptr_t>::max();
    return p.allocation && p.origin>=p.allocation && p.allocation_bytes &&
           p.allocation_bytes<=max-p.allocation && !(p.origin%alignment) &&
           p.origin-p.allocation<=p.allocation_bytes &&
           extent<=p.allocation_bytes-(p.origin-p.allocation);
}

class Assembler final {
public:
    template<class Consume>
    Status note(const long_g64::ReadTile& logical,const SawMappedTile& map,Consume&& consume) {
        if (!logical.rows.count || logical.rows.count>saw_tile_rows ||
            logical.rows.first!=next_ || logical.rows.first%saw_tile_rows)
            return Status::invalid;
        for (std::size_t i=0;i<map.size();++i)
            if (!bounded(map[i],logical.planes[i].extent,i%2 ? 2 : 1)) return Status::invalid;

        bool join=batch_.tiles && batch_.tiles<saw_batch_tiles;
        if (batch_.tiles && (logical.layer!=batch_.layer || logical.kv_head!=batch_.physical_head))
            return Status::invalid;
        for (std::size_t i=0;i<map.size() && join;++i) {
            const auto& b=batch_.planes[i];
            const auto& p=logical.planes[i];
            std::uintptr_t want=0;
            join=p.stride==batch_.stride[i] && p.row_bytes==batch_.width[i] &&
                 b.allocation==map[i].allocation && b.allocation_bytes==map[i].allocation_bytes &&
                 checked_add(b.origin,static_cast<std::uintptr_t>(batch_.rows*p.stride),want) &&
                 map[i].origin==want;
        }
        if (!join) {
            const auto status=flush(consume);
            if (status!=Status::ok) return status;
            batch_={logical.layer,logical.kv_head,logical.rows.first,0,0,{},{},map};
            for (std::size_t i=0;i<map.size();++i) {
                batch_.stride[i]=logical.planes[i].stride;
                batch_.width[i]=logical.planes[i].row_bytes;
            }
        }
        batch_.rows+=logical.rows.count;
        ++batch_.tiles;
        next_+=logical.rows.count;
        return Status::ok;
    }
    template<class Consume> Status flush(Consume&& consume) {
        if (!batch_.tiles) return Status::ok;
        const auto status=consume(batch_);
        batch_={};
        return status;
    }
private:
    SawPhysicalBatch batch_{};
    std::uint64_t next_=0;
};
} // namespace batch_detail

// Fixed logical tiles remain canonical under the exact per-layer lease.
// Only an actual physical gap/identity or the bounded scratch capacity
// splits a sequence of otherwise contiguous tiles. Partial consumption can
// have enqueued work; the adapter must drain before reuse on any non-ok.
template<class Map,class Consume>
Status visit_native_saw_batches(const NativeSawCapture& capture,NativeCaptureOwner owner,
        const long_g64::Layout& layout,const long_g64::TiledRead& reader,
        const NativeSawCapture::LayerSelfRead& view,int layer,std::size_t query_head,
        std::uint64_t query_position,Map&& map,Consume&& consume) {
    if (reader.tile_rows()!=saw_tile_rows) return Status::invalid;
    batch_detail::Assembler assembler;
    const auto guarded=[&](const SawPhysicalBatch& batch) {
        auto s=capture.validate_layer_self_read(owner,layout,view,layer);
        if (s!=Status::ok) return s;
        s=consume(batch);
        const auto still=capture.validate_layer_self_read(owner,layout,view,layer);
        return still!=Status::ok ? still : s;
    };
    const auto walked=capture.visit_layer_self_read(owner,layout,reader,view,layer,
        query_head,query_position,[&](const auto& tile) {
            SawMappedTile physical{};
            const auto s=map(tile,physical);
            if (s!=Status::ok) return s;
            return assembler.note(tile,physical,guarded);
        });
    if (walked!=Status::ok) return walked;
    return assembler.flush(guarded);
}
} // namespace herd::kv::p1
