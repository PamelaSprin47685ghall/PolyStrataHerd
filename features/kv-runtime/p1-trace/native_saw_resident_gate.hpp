#pragma once
#include "native_saw_capture.hpp"

namespace herd::kv::p1 {

// CPU-only independent admission for proposed native resident shadow backing.
// It neither owns an allocation nor turns a report into a hardware fence.
struct ShadowRange {
    std::uintptr_t base=0;
    std::size_t bytes=0;
    bool good() const noexcept {
        return base && !(base%alignof(float)) && bytes &&
               bytes<=std::numeric_limits<std::uintptr_t>::max()-base;
    }
    friend bool operator==(ShadowRange a,ShadowRange b) noexcept {
        return a.base==b.base && a.bytes==b.bytes;
    }
};
inline bool overlaps(ShadowRange a,ShadowRange b) noexcept {
    return a.base<=b.base ? b.base-a.base<a.bytes : a.base-b.base<b.bytes;
}

struct ResidentBinding {
    NativeCaptureOwner owner{};
    SeqKey seq{};
    std::uint64_t layout_generation=0;
    ShadowRange arena{}, pack{}, tile{};
    friend bool operator==(const ResidentBinding& a,const ResidentBinding& b) noexcept {
        return a.owner==b.owner && a.seq==b.seq && a.layout_generation==b.layout_generation &&
               a.arena==b.arena && a.pack==b.pack && a.tile==b.tile;
    }
};

struct ResidentHeadReceipt {
    ResidentBinding binding;
    int layer;
    std::size_t head;
    Range rows;
    ShadowRange native_k,native_v;
    std::array<long_g64::Layout::Slice,4> planes;
    // Independent integration must verify each completed decode/pack on
    // the bound stream before issuing this host receipt.
    bool completed;
};

class ResidentShadowGate final {
public:
    static constexpr auto cap=NativeSawCapture::limit;
    static constexpr std::size_t encoder_bytes=cap*(long_g64::Layout::channels*sizeof(float)+4);

    ResidentShadowGate(long_g64::Layout layout,ResidentBinding binding,
        std::size_t tile_rows,std::size_t arena_budget,std::size_t scratch_budget) noexcept
        : layout_(layout),binding_(binding),ledger_(binding.seq,binding.layout_generation,cap),tile_rows_(tile_rows) {
        // Independent budget domains: spare arena allowance cannot cover
        // short scratch. The arithmetic is bounded by the admitted rows.
        if (!tile_rows || tile_rows>cap) return;
        const auto tile_bytes=tile_rows*(long_g64::Layout::channels*(sizeof(std::uint16_t)+2*sizeof(float))+4);
        std::size_t scratch=0;
        ready_=binding.owner.engine && binding.owner.stream && binding.owner.device>=0 &&
            binding.seq.engine_generation && binding.seq.sequence_generation && !binding.seq.slot &&
            binding.layout_generation && layout.rows()>=cap &&
            binding.arena.good() && binding.pack.good() && binding.tile.good() &&
            binding.arena.bytes==layout.arena_bytes() && binding.arena.bytes<=arena_budget &&
            binding.pack.bytes>=encoder_bytes && binding.tile.bytes>=tile_bytes &&
            checked_add(binding.pack.bytes,binding.tile.bytes,scratch) && scratch<=scratch_budget &&
            !overlaps(binding.arena,binding.pack) && !overlaps(binding.arena,binding.tile) &&
            !overlaps(binding.pack,binding.tile);
    }
    bool ready() const noexcept { return ready_; }
    Epoch epoch() const noexcept { return ledger_.epoch(); }
    bool poisoned() const noexcept { return ledger_.poisoned(); }
    const long_g64::Layout& layout() const noexcept { return layout_; }

    Status begin(const ResidentBinding& current,std::uint64_t pos,std::uint64_t count) noexcept {
        if (!ready_) return Status::invalid;
        if (ledger_.poisoned()) return Status::poisoned;
        if (!(binding_==current) || pos!=ledger_.epoch().committed) return Status::stale;
        if (lease_) return Status::busy;
        Lease l{};
        auto status=ledger_.reserve(ledger_.epoch(),count,l);
        if (status==Status::ok) { lease_=l; head_receipts_=0; }
        return status;
    }

    Status note(const ResidentHeadReceipt& r) noexcept {
        if (!lease_) return Status::stale;
        // A mismatched completion identity is no evidence of retirement.
        if (!(binding_==r.binding) || !r.completed) return reject(false,Status::poisoned);
        const auto end=long_g64::Layout::layers*long_g64::Layout::kv_heads;
        if (head_receipts_>=end || r.layer!=3+4*static_cast<int>(head_receipts_/2) ||
            r.head!=head_receipts_%2 ||
            r.rows.first!=lease_->reserved.first || r.rows.count!=lease_->reserved.count ||
            !separate_native(r.native_k,r.native_v,r.rows.count)) return reject(true,Status::invalid);
        // Both GQA heads must come from the very same native producer span.
        if (!r.head) {
            layer_native_k_=r.native_k;
            layer_native_v_=r.native_v;
        } else if (!(layer_native_k_==r.native_k) || !(layer_native_v_==r.native_v)) {
            return reject(true,Status::invalid);
        }
        constexpr long_g64::Layout::Plane planes[]{
           long_g64::Layout::Plane::key_codes,long_g64::Layout::Plane::key_scales,
           long_g64::Layout::Plane::value_codes,long_g64::Layout::Plane::value_scales};
        for (std::size_t i=0;i<r.planes.size();++i) {
            long_g64::Layout::Slice want{};
            const auto& seen=r.planes[i];
            if (layout_.slice(r.layer,r.head,planes[i],r.rows,want)!=Status::ok ||
                want.offset!=seen.offset || want.stride!=seen.stride ||
                want.row_bytes!=seen.row_bytes || want.count!=seen.count || want.extent!=seen.extent)
                return reject(true,Status::invalid);
        }
        if (++head_receipts_==end) {
            const auto status=ledger_.validate(*lease_,lease_->reserved.count);
            if (status!=Status::ok) return reject(true,status);
        }
        return Status::ok;
    }

    Status prepare(const ResidentBinding& current,
                   std::optional<long_g64::TiledRead::PreparedView>& out) const noexcept {
        if (!(binding_==current) || !lease_) return Status::stale;
        return long_g64::TiledRead::prepare_view(ledger_,*lease_,out);
    }

    // Pure descriptor handoff for a future device adapter. Status::ok only
    // attests the serialized walk, not execution, drain or publication.
    template<class Visit>
    Status visit_tiles(const ResidentBinding& current,const long_g64::TiledRead& reader,
                       const long_g64::TiledRead::PreparedView* view,int layer,std::size_t head,
                       std::uint64_t position,Visit&& visit) const {
        if (!ready_) return Status::invalid;
        if (!(binding_==current)) return Status::stale;
        if (reader.tile_rows()>tile_rows_) return Status::limit;
        const auto guarded=[&](const long_g64::ReadTile& tile) {
            if (!(binding_==current)) return Status::stale;
            const auto status=visit(binding_,tile);
            return binding_==current ? status : Status::stale;
        };
        if (view) return reader.visit_prepared(layout_,ledger_,*view,layer,head,position,guarded);
        return reader.visit(layout_,ledger_,binding_.seq,ledger_.epoch(),layer,head,position,guarded);
    }

    // The trusted backend must consume only the passed bound allocation
    // and canonical slices. Recheck the caller binding after every tile,
    // before TiledRead can publish, in addition to its lease/epoch check.
    template<class Load>
    Status attend(const ResidentBinding& current,const long_g64::TiledRead& reader,
                  const long_g64::TiledRead::PreparedView* view,int layer,std::size_t head,
                  std::uint64_t position,const long_g64::TiledVector& q,float* ws,
                  std::size_t cells,long_g64::TiledVector& out,Load&& load) const {
        if (!ready_) return Status::invalid;
        if (!(binding_==current)) return Status::stale;
        if (reader.workspace_floats()>2*long_g64::Layout::channels*tile_rows_)
            return Status::limit;
        const auto guarded=[&](const long_g64::ReadTile& tile,float* k,float* v) {
            if (!(binding_==current)) return Status::stale;
            const auto status=load(binding_,tile,k,v);
            return binding_==current ? status : Status::stale;
        };
        if (view) return reader.attend_prepared(layout_,ledger_,*view,layer,head,position,q,ws,cells,out,guarded);
        return reader.attend(layout_,ledger_,binding_.seq,ledger_.epoch(),layer,head,position,q,ws,cells,out,guarded);
    }

    Status accept(const ResidentBinding& current,const NativeAcceptedEndpoint& e) noexcept {
        if (!lease_) return Status::stale;
        if (!(binding_==current) || !(binding_.owner==e.owner) || !(binding_.seq==e.seq) || !e.completed)
            return reject(false,Status::poisoned);
        if (e.accepted!=lease_->reserved.first+lease_->reserved.count)
            return reject(true,Status::stale);
        const auto status=ledger_.commit(*lease_,lease_->reserved.count);
        if (status!=Status::ok) return reject(true,status);
        lease_.reset();
        return Status::ok;
    }
private:
    static bool separate(ShadowRange a,ShadowRange b) noexcept { return !overlaps(a,b); }
    bool separate_native(ShadowRange k,ShadowRange v,std::uint64_t count) const noexcept {
        if (count>cap) return false;
        const auto bytes=count*NativeSawCapture::width*sizeof(float);
        if (!k.good() || !v.good() || k.bytes!=bytes || v.bytes!=bytes || !separate(k,v)) return false;
        for (const auto backing : {binding_.arena,binding_.pack,binding_.tile})
            if (!separate(k,backing) || !separate(v,backing)) return false;
        return true;
    }
    Status reject(bool retired,Status status) noexcept {
        const auto out=ledger_.discard(*lease_,!retired);
        lease_.reset();
        return out==Status::ok ? status : out;
    }
    const long_g64::Layout layout_;
    const ResidentBinding binding_;
    SequenceLedger ledger_;
    std::optional<Lease> lease_;
    ShadowRange layer_native_k_{},layer_native_v_{};
    std::size_t head_receipts_=0;
    const std::size_t tile_rows_;
    bool ready_=false;
};
} // namespace herd::kv::p1
