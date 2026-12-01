#pragma once
#include "native_saw_capture.hpp"

#include <algorithm>
#include <cmath>
#include <span>

namespace herd::kv::p1 {

// CPU-only staging authority. GPU allocations, fence identities, actual
// native call site and the output of the private gate MUST be verified by
// the caller. A bool in these records is not evidence of GPU completion.
class Q51PreparedProjection final {
public:
    static constexpr std::size_t queries=16, physical_heads=2, width=256, tiles=7;
    static constexpr std::size_t input_cells=queries*width;
    static constexpr unsigned endpoint=52;
    enum class Work { not_submitted, retired_failure, retired_ready, unknown };
    enum class Choice { unrelated, native, candidate, terminal };
    struct Allocation {
        const void* base;
        std::size_t bytes;
        friend bool operator==(Allocation,Allocation)=default;
    };
    struct Binding {
        NativeCaptureOwner owner;
        SeqKey seq;
        Epoch before;
        const void* block;
        const void* wo;
        Allocation original, candidate, query, gate, live_out, arena;
    };
    struct Call {
        NativeCaptureOwner owner;
        const void* block;
        const void* wo;
        const float* src;
        float* dst;
        int layer, position, rows;
        const void* xq;
        int xq_stride;
    };
    struct Head {
        std::size_t query, physical, cells;
        unsigned next;
        bool success;
    };
    struct Observed {
        Binding identity;
        std::uint64_t lease_id;
        Work work;
        std::array<Head,queries> heads;
        // Detached host snapshot of precisely the gated device candidate row.
        std::span<const float> gated;
    };
    struct Selection { Choice route; const float* input; };
    using Geometry=std::array<std::array<long_g64::ReadTile,tiles>,physical_heads>;

    Q51PreparedProjection(const NativeSawCapture& capture,const long_g64::Layout& layout,
                          Binding binding) noexcept
        : capture_(capture),layout_(layout),b_(binding),geometry_valid_(valid_binding(binding,layout)) {}
    Q51PreparedProjection(const Q51PreparedProjection&)=delete;
    Q51PreparedProjection& operator=(const Q51PreparedProjection&)=delete;

    Status collect(Geometry& dst,std::uint64_t& lease_id) noexcept {
        lease_id=0;
        if (!geometry_valid_ || phase_!=Phase::open || view_) return Status::invalid;
        const auto status=capture_.prepare_exact(b_.owner,b_.seq,b_.before,{51,1},view_,lease_id_);
        if (status!=Status::ok) return status;
        Geometry staged{};
        if (!current(&staged)) { view_.reset(); lease_id_=0; return Status::stale; }
        dst=staged;
        lease_id=lease_id_;
        return Status::ok;
    }

    Status claim_stage(const Binding& expected,std::uint64_t lease_id,Geometry& dst) noexcept {
        if (phase_!=Phase::open || claimed_) return Status::invalid;
        if (!matches_stage(expected,lease_id,&dst)) return Status::stale;
        claimed_=true;
        return Status::ok;
    }

    bool remains_staged(const Binding& expected,std::uint64_t lease_id) const noexcept {
        return claimed_ && matches_stage(expected,lease_id,nullptr);
    }

    // Exact-match caller must enqueue precisely once using the returned
    // backing. Mark it consumed before returning to prevent second/fallback
    // choice even if projection launch itself fails. Caller handles explicit
    // terminal without touching live output.
    Selection select_and_start(Call call,const Observed& result) noexcept {
        if (!is_projection(call)) return {Choice::unrelated,nullptr};
        if (phase_!=Phase::open || !geometry_valid_) return terminate();
        if (result.work==Work::unknown) return terminate();
        if (claimed_!=(result.work!=Work::not_submitted))
            return terminate();
        if (claimed_ &&
            (!lease_id_ || result.lease_id!=lease_id_ || !same(b_,result.identity)))
            return terminate(); // Wrong-operation completion does not certify retirement.
        const bool candidate=result.work==Work::retired_ready && current(nullptr) && valid_row(result);
        phase_=Phase::started;
        return candidate ? Selection{Choice::candidate,static_cast<const float*>(b_.candidate.base)}
                         : Selection{Choice::native,call.src};
    }

    // Observe after real native/ledger publish, never a substitute for it.
    // False is terminal, including a late enqueue, returned extent, or
    // retirement failure. No reopening selection from this state.
    bool finish(NativeAcceptedEndpoint endpoint_receipt,bool projection_retired) noexcept {
        const bool was_started=phase_==Phase::started;
        phase_=Phase::terminal;
        const auto observed=capture_.ledger().epoch();
        return was_started && projection_retired && endpoint_receipt.completed &&
            endpoint_receipt.owner==b_.owner && endpoint_receipt.seq==b_.seq &&
            endpoint_receipt.accepted==endpoint && capture_.ledger().seq()==b_.seq &&
            b_.before.revision<std::numeric_limits<std::uint64_t>::max() &&
            observed==Epoch{b_.before.layout_generation,b_.before.revision+1,endpoint};
    }

private:
    enum class Phase { open, started, terminal };
    using View=long_g64::TiledRead::PreparedView;

    static bool same(const Binding& x,const Binding& y) noexcept {
        return x.owner==y.owner && x.seq==y.seq && x.before==y.before &&
            x.block==y.block && x.wo==y.wo && x.original==y.original &&
            x.candidate==y.candidate && x.query==y.query && x.gate==y.gate &&
            x.live_out==y.live_out && x.arena==y.arena;
    }
    static bool separated(Allocation a,Allocation b) noexcept {
        const auto x=reinterpret_cast<std::uintptr_t>(a.base);
        const auto y=reinterpret_cast<std::uintptr_t>(b.base);
        return x<=y ? y-x>=a.bytes : x-y>=b.bytes;
    }
    static bool valid_binding(const Binding& b,const long_g64::Layout& layout) noexcept {
        if (!b.owner.engine || !b.owner.stream || b.owner.device<0 || !b.block || !b.wo ||
            !b.seq.engine_generation || !b.seq.sequence_generation || b.seq.slot ||
            !b.before.layout_generation || b.before.committed!=51 || b.before.revision!=33 ||
            layout.rows()!=long_g64::Layout::min_rows || b.arena.bytes!=layout.arena_bytes())
            return false;
        constexpr auto row_bytes=input_cells*sizeof(float);
        if (b.original.bytes!=row_bytes || b.candidate.bytes!=row_bytes || b.query.bytes!=row_bytes ||
            b.gate.bytes!=2*row_bytes || !b.live_out.bytes || b.live_out.bytes%sizeof(float))
            return false;
        const std::array areas{b.original,b.candidate,b.query,b.gate,b.live_out,b.arena};
        for (std::size_t i=0;i<areas.size();++i) {
            const auto at=reinterpret_cast<std::uintptr_t>(areas[i].base);
            if (!at || at%alignof(float) || areas[i].bytes>std::numeric_limits<std::uintptr_t>::max()-at)
                return false;
            for (std::size_t j=0;j<i;++j)
                if (!separated(areas[i],areas[j])) return false;
        }
        return true;
    }
    bool is_projection(Call c) const noexcept {
        return c.owner==b_.owner && c.block==b_.block && c.wo==b_.wo &&
            c.src==b_.original.base && c.dst==b_.live_out.base && c.layer==39 &&
            c.position==51 && c.rows==1 && !c.xq && !c.xq_stride;
    }
    bool current(Geometry* dst) const noexcept {
        namespace g=long_g64;
        if (!view_ || !(capture_.ledger().seq()==b_.seq) ||
            !(capture_.ledger().epoch()==b_.before)) return false;
        std::optional<g::TiledRead> reader;
        if (g::TiledRead::make(8,64*1024,reader)!=Status::ok) return false;
        for (std::size_t physical=0;physical<physical_heads;++physical) {
            std::size_t i=0;
            const auto status=reader->visit_prepared(layout_,capture_.ledger(),*view_,39,
                    physical*(queries/physical_heads),51,[&](const auto& t) {
                const auto first=i*8;
                if (i>=tiles || t.layer!=39 || t.kv_head!=physical || t.rows.first!=first ||
                    t.rows.count!=std::min<std::size_t>(8,endpoint-first)) return Status::invalid;
                for (const auto& p:t.planes)
                    if (p.offset>b_.arena.bytes || p.extent>b_.arena.bytes-p.offset)
                        return Status::invalid;
                if (dst) (*dst)[physical][i]=t;
                ++i;
                return Status::ok;
            });
            if (status!=Status::ok || i!=tiles) return false;
        }
        return true;
    }
    bool matches_stage(const Binding& expected,std::uint64_t lease_id,Geometry* dst) const noexcept {
        if (!geometry_valid_ || phase_!=Phase::open || !lease_id ||
            lease_id!=lease_id_ || !same(b_,expected)) return false;
        if (!dst) return current(nullptr);
        Geometry staged{};
        if (!current(&staged)) return false;
        *dst=staged;
        return true;
    }
    static bool valid_row(const Observed& r) noexcept {
        if (r.gated.size()!=input_cells ||
            !std::all_of(r.gated.begin(),r.gated.end(),[](float x){return std::isfinite(x);}))
            return false;
        for (std::size_t i=0;i<queries;++i) {
            const auto& h=r.heads[i];
            if (h.query!=i || h.physical!=i/(queries/physical_heads) ||
                h.cells!=width || h.next!=endpoint || !h.success) return false;
        }
        return true;
    }
    Selection terminate() noexcept { phase_=Phase::terminal; return {Choice::terminal,nullptr}; }
    const NativeSawCapture& capture_;
    const long_g64::Layout& layout_;
    const Binding b_;
    const bool geometry_valid_;
    std::optional<View> view_;
    std::uint64_t lease_id_=0;
    bool claimed_=false;
    Phase phase_=Phase::open;
};
} // namespace herd::kv::p1
