#pragma once

// TODO(HachiWare-integration): Transition all readers of a physical KV group,
// including snapshots and restore, before retiring/reclaiming its old backing.
// The selected-head proof leaves the dense allocation and other readers live.

#include "q57_next_read.hpp"
#include "q57_resident_provider.hpp"
#include <atomic>

namespace herd::hachiware::sage {

// Private bridge to resident device inputs. Called only after the actual
// accepted native slot was detached/retired; the source is the same
// immutable factor pair, never a matrix synthesized from a label ticket.
class Q57ResidentAdapter final {
public:
    bool publish_accepted(const CaptureBridge& bridge,const FactorizedHeadBank& bank,
            const PublicationTicket& t,bool producer_retired,int device,hipStream_t stream) {
        const auto epoch=bridge.epoch();
        if(!producer_retired || bridge.publication_ready(t) || !(epoch==t.frontier) ||
           !epoch.committed || epoch.committed>std::numeric_limits<TokenId>::max() ||
           epoch.committed<q57_contract::rows || (bridge_ && bridge_!=&bridge))
            return false;
        const auto reading=bank.acquire(bridge,t.sequence,static_cast<TokenId>(epoch.committed-1));
        if(!reading) return false;
        const auto* origin=reading->factor_source();
        const auto* pair=reading->factor_pair();
        const auto* origin_ticket=reading->factor_ticket();
        if(!origin || !pair || !origin_ticket || !(origin_ticket->sequence==t.sequence) ||
           !(origin_ticket->base==t.base) || !(origin_ticket->frontier==t.frontier) ||
           origin_ticket->serial!=t.serial || origin_ticket->lease_id!=t.lease_id ||
           !(origin->sequence==t.sequence) || !(origin->epoch==epoch) ||
           !(origin->head==HeadId{39,1}) || origin->channels_covered!=channels ||
           origin->key_domain!=FactorDomain::normalized_pre_rope_key ||
           origin->value_domain!=FactorDomain::original_value || pair->channels_per_head!=channels ||
           !q57_contract::good_factor(pair->keys) || !q57_contract::good_factor(pair->values) ||
           origin->row_ids.size()!=q57_contract::rows || origin->row_ids!=reading->rows().positions)
            return false;
        if(!current_) {
            if(t.base.committed || t.base.revision || epoch.committed!=57 || epoch.revision!=1)
                return false;
            const auto incarnation=next_incarnation();
            const q57_resident::Scope base{t.sequence,t.base,incarnation,device,39,1};
            if(!incarnation || !provider_.open(base,origin->rope.model,origin->rope.policy))
                return false;
            bridge_=&bridge;
            owner_=incarnation;
        } else if (!(current_->epoch==t.base) || !(current_->sequence==t.sequence)
                   || current_->device!=device) return false;
        q57_resident::Factors factors{};
        std::copy_n(origin->row_ids.begin(),q57_contract::rows,factors.positions);
        std::copy_n(pair->keys.a.elements.begin(),q57_contract::rows,factors.key_coefficient);
        std::copy_n(pair->values.a.elements.begin(),q57_contract::rows,factors.value_coefficient);
        std::copy_n(pair->keys.b.elements.begin(),channels,factors.key_basis);
        std::copy_n(pair->values.b.elements.begin(),channels,factors.value_basis);
        factors.rotary_dimensions=origin->rope.dimensions;
        factors.theta_scale=origin->rope.theta_scale;
        const q57_resident::Scope next{t.sequence,epoch,owner_,device,39,1};
        if(!provider_.publish(next,next,origin->rope.model,origin->rope.policy,factors,stream))
            return false;
        current_=next;
        return true;
    }

    std::optional<q57_resident::Vector> run_q57(const CaptureBridge& bridge,
            const FactorizedHeadBank& bank,const Q57NextRead& read,hipStream_t stream) {
        const auto& lease=read.pending_lease();
        if(bridge_!=&bridge || !current_ || !(lease.base==current_->epoch) ||
           !(lease.seq==current_->sequence) || !read.still_current(bridge,bank))
            return std::nullopt;
        const auto token=provider_.lend(*current_,Q57NextRead::query,stream);
        if(!token) return std::nullopt;
        q57_resident::Query x{};
        std::copy_n(read.post_rope_query().begin(),channels,x.post_rope_q);
        std::copy_n(read.self_k().begin(),channels,x.self_k);
        std::copy_n(read.self_v().begin(),channels,x.self_v);
        auto out=provider_.run(*token,x);
        return provider_.release(*token) && read.still_current(bridge,bank) ? out : std::nullopt;
    }
private:
    static std::uint64_t next_incarnation() noexcept {
        static std::atomic<std::uint64_t> last{0};
        auto seen=last.load(std::memory_order_relaxed);
        while(seen!=std::numeric_limits<std::uint64_t>::max())
            if(last.compare_exchange_weak(seen,seen+1,std::memory_order_relaxed))return seen+1;
        return 0;
    }
    const CaptureBridge* bridge_=nullptr;
    std::uint64_t owner_=0;
    q57_resident::Provider provider_;
    std::optional<q57_resident::Scope> current_;
};

} // namespace herd::hachiware::sage
