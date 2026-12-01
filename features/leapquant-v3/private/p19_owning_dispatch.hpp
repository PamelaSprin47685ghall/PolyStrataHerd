#pragma once

// Host-only ownership model for the separately qualified ordinary p19 route.
// Native state_, offsets, and saved formats are never rebound by this class.
#include "p19_restore_handoff.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

namespace herd::leapquant::sage::probe { class P19StockTransfer; }

namespace herd::leapquant::sage::probe::p19_owning_dispatch {
namespace h=p19_restore_handoff;
namespace r=h::r;
enum class Route { ordinary, load, save, snapshot, speculative, batch, captured };
enum class Decision { published, unowned, stale, failed_outer_commit, rejected_handoff };

struct Key {
    r::Pin experiment;
    std::uint64_t run,generation,stream;
    std::uint32_t device,layer,frontier;
    bool operator==(const Key& b) const noexcept {
        return experiment==b.experiment && run==b.run && generation==b.generation &&
            stream==b.stream && device==b.device && layer==b.layer && frontier==b.frontier;
    }
};
inline Key key(const h::State& s) noexcept {
    return {s.experiment,s.run,s.generation,s.stream,s.device,s.layer,s.frontier};
}
struct OuterCommit { Key from,to; bool accepted; };
struct TerminalPair { h::State at; std::uint64_t recording; r::ByteView past,matrix; };

class Dispatch final {
    struct Pair {
        // Copies ensure that a caller's writable buffers are never adopted.
        const std::vector<float> past,matrix,row;
        const h::State state;
        static h::Region region(const std::vector<float>& a) noexcept {
            return {reinterpret_cast<std::uintptr_t>(a.data()),a.size()*sizeof(float)};
        }
        Pair(Key k,const std::vector<float>& p,const std::vector<float>& m,const std::vector<float>& y)
            : past(p),matrix(m),row(y),
              state{k.experiment,k.run,k.generation,k.stream,k.device,k.layer,k.frontier,
                    region(past),region(matrix)} {}
        Pair(Key k,const float* terminal)
            : past(terminal,terminal+r::past_bytes/sizeof(float)),
              matrix(terminal+past.size(),terminal+past.size()+r::matrix_bytes/sizeof(float)),
              row(terminal+past.size()+matrix.size(),terminal+past.size()+matrix.size()+h::row_bytes/sizeof(float)),
              state{k.experiment,k.run,k.generation,k.stream,k.device,k.layer,k.frontier,
                    region(past),region(matrix)} {}
    };
    struct Authority {};
public:
    class Loan final {
        friend class Dispatch;
        std::shared_ptr<const Pair> pair_;
        explicit Loan(std::shared_ptr<const Pair> p):pair_(std::move(p)) {}
    public:
        Loan()=default;
        explicit operator bool() const noexcept {return bool(pair_);}
        // Keep the loan live through last use. These are host spans,
        // and not proof of retirement of an asynchronous device borrow.
        const h::State& state() const {return pair_->state;}
        const std::vector<float>& past() const {return pair_->past;}
        const std::vector<float>& matrix() const {return pair_->matrix;}
        const std::vector<float>& row() const {return pair_->row;}
    };
    class Draft final {
        friend class Dispatch;
        std::shared_ptr<const Authority> authority_;
        std::shared_ptr<const Pair> pair_;
        explicit Draft(std::shared_ptr<const Authority> a,std::shared_ptr<const Pair> p)
            :authority_(std::move(a)),pair_(std::move(p)) {}
    public:
        Draft()=default;
        explicit operator bool() const noexcept {return bool(pair_);}
        h::State at_import() const {auto s=pair_->state; s.frontier=19; return s;}
        const h::State& at_first_row() const {return pair_->state;}
    };

    Dispatch(Key initial,const std::vector<float>& p,const std::vector<float>& m)
        :authority_(std::make_shared<const Authority>()) {
        bool pinned=false;
        for (auto byte:initial.experiment) pinned|=byte!=0;
        if (pinned && initial.frontier==19 && initial.layer==0 && initial.run &&
                initial.generation && initial.stream && exact_pair(p,m))
            current_.store(std::make_shared<const Pair>(initial,p,m,std::vector<float>{}),
                           std::memory_order_relaxed);
    }
    Dispatch(const Dispatch&)=delete;
    Dispatch& operator=(const Dispatch&)=delete;

    Loan resolve(Route route,const Key& wanted) const noexcept {
        if (route!=Route::ordinary) return {};
        auto p=current_.load(std::memory_order_acquire);
        if (!p || !(key(p->state)==wanted)) return {};
        return Loan(std::move(p));
    }
    Draft stage(Route route,const Loan& base,std::uint64_t generation,
                const std::vector<float>& p,const std::vector<float>& m,const std::vector<float>& row) const {
        if (route!=Route::ordinary || !base || !exact_pair(p,m) || row.size()!=h::row_bytes/sizeof(float) ||
                !finite(row) ||
                base.state().frontier!=19 || generation<=base.state().generation ||
                current_.load(std::memory_order_acquire)!=base.pair_)
            return {};
        auto next=key(base.state());
        next.generation=generation;
        next.frontier=20;
        return Draft(authority_,std::make_shared<const Pair>(next,p,m,row));
    }
    Decision publish(Route route,const Loan& base,const Draft& draft,const OuterCommit& outer,
                     const h::Import& imported,const h::FirstRow& row,const TerminalPair& terminal,
                     r::ByteView expected_past,
                     r::ByteView expected_matrix,r::ByteView expected_row) noexcept {
        if (route!=Route::ordinary || !base || !draft || draft.authority_!=authority_)
            return Decision::unowned;
        auto observed=current_.load(std::memory_order_acquire);
        if (observed!=base.pair_) return Decision::stale;
        if (!outer.accepted || !(outer.from==key(base.state())) ||
                !(outer.to==key(draft.at_first_row())))
            return Decision::failed_outer_commit;
        if (h::audit(base.state(),draft.at_import(),observed->state,imported,row,
                     expected_past,expected_matrix,expected_row)!=h::Status::verified ||
                !matches_terminal(base.state(),draft,terminal,imported,row,
                                  expected_past,expected_matrix,expected_row) ||
                r::compare(view(draft.pair_->row),row.output).mismatches)
            return Decision::rejected_handoff;
        return current_.compare_exchange_strong(observed,draft.pair_,
                std::memory_order_acq_rel,std::memory_order_acquire) ? Decision::published : Decision::stale;
    }
private:
    friend class herd::leapquant::sage::probe::P19StockTransfer;
    // Sole friend validates the producer's sealed physical receipt.
    // Own a host copy without importing any GPU address or event value.
    Decision publish_stock_copy(Route route,const Loan& base,const OuterCommit& outer,
                                const std::vector<float>& terminal) {
        constexpr auto count=(r::past_bytes+r::matrix_bytes+h::row_bytes)/sizeof(float);
        if (route!=Route::ordinary || !base) return Decision::unowned;
        auto observed=current_.load(std::memory_order_acquire);
        if (observed!=base.pair_) return Decision::stale;
        auto next=key(base.state());
        if (next.frontier!=19 || !outer.accepted || !(outer.from==next) ||
                outer.to.generation<=next.generation)
            return Decision::failed_outer_commit;
        next.generation=outer.to.generation;
        next.frontier=20;
        if (!(outer.to==next)) return Decision::failed_outer_commit;
        if (terminal.size()!=count || !finite(terminal)) return Decision::rejected_handoff;
        auto draft=std::make_shared<const Pair>(next,terminal.data());
        return current_.compare_exchange_strong(observed,draft,
                std::memory_order_acq_rel,std::memory_order_acquire) ? Decision::published : Decision::stale;
    }
    static_assert(sizeof(float)==4);
    static bool finite(const std::vector<float>& a) noexcept {
        return std::all_of(a.begin(),a.end(),[](float f){return std::isfinite(f);});
    }
    static bool exact_pair(const std::vector<float>& p,const std::vector<float>& m) noexcept {
        return p.size()==r::past_bytes/sizeof(float) && m.size()==r::matrix_bytes/sizeof(float) &&
            finite(p) && finite(m);
    }
    static r::ByteView view(const std::vector<float>& a) noexcept {
        return {reinterpret_cast<const std::uint8_t*>(a.data()),a.size()*sizeof(float)};
    }
    static bool matches_terminal(const h::State& old,const Draft& d,const TerminalPair& t,
                                 const h::Import& imported,const h::FirstRow& row,
                                 r::ByteView p,r::ByteView m,r::ByteView y) noexcept {
        if (!(t.at==d.at_first_row()) || t.recording!=row.recording) return false;
        r::AddressRange pa{},ma{};
        if (!r::address(t.past,r::past_bytes,pa) || !r::address(t.matrix,r::matrix_bytes,ma))
            return false;
        const auto region=[](r::ByteView a) {
            return h::Region{reinterpret_cast<std::uintptr_t>(a.data),a.size};
        };
        const h::Region terminal[]{region(t.past),region(t.matrix)};
        if (h::overlap(terminal[0],terminal[1])) return false;
        // All nonterminal views have been extent-checked by the p19 audit.
        const h::Region forbidden[]{old.past,old.matrix,t.at.past,t.at.matrix,
            region(imported.past),region(imported.matrix),region(row.output),region(p),region(m),region(y)};
        for (auto x:terminal)
            for (auto y:forbidden)
                if (h::overlap(x,y)) return false;
        return !r::compare(view(d.pair_->past),t.past).mismatches &&
            !r::compare(view(d.pair_->matrix),t.matrix).mismatches;
    }
    const std::shared_ptr<const Authority> authority_;
    std::atomic<std::shared_ptr<const Pair>> current_{};
};

} // namespace herd::leapquant::sage::probe::p19_owning_dispatch
