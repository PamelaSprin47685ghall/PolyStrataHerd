#pragma once

#include "factorized_head_bank.hpp"
#include "q57_factor_packet.hpp"

namespace herd::hachiware::sage {

// Serialized CPU-side read after original layer-39 store/copy, while q57
// still belongs to the pending singleton. No native write, event, or
// factorization; failure means the caller stays on the original route.
class Q57NextRead final {
public:
    static constexpr TokenId query=57;
    static constexpr std::uint32_t layer=39,kv_head=1,q_head=9;
    using Vector=std::array<float,channels>;

    static std::optional<Q57NextRead> prepare(const CaptureBridge& bridge,
            const FactorizedHeadBank& bank,const kv::Lease& pending) {
        if (!eligible(bridge,pending)) return std::nullopt;
        // The bank read is for the already accepted q56 snapshot; the
        // only q57 contribution is the original pending singleton below.
        auto old=bank.acquire(bridge,pending.seq,query-1);
        if (!old) return std::nullopt;
        const auto& rows=old->rows();
        if (!(rows.head==HeadId{layer,kv_head}) || rows.channels!=channels ||
            rows.positions.size()!=8 || rows.keys.size()!=8*channels ||
            rows.values.size()!=rows.keys.size()) return std::nullopt;
        for (std::size_t i=0;i<8;++i)
            if (rows.positions[i]!=49+i) return std::nullopt;

        const auto* row=bridge.slab(query);
        const auto* kv=row+(layer/4)*3*kv_width;
        // CaptureBridge::capture already validated finite source spans and
        // made these owned copies after the original compute stream's copy.
        Q57NextRead out(std::move(*old),pending);
        std::copy_n(kv+2*kv_width+kv_head*channels,channels,out.self_k_.begin());
        std::copy_n(kv+kv_width+kv_head*channels,channels,out.self_v_.begin());
        std::copy_n(row+attention_layers*3*kv_width+q_head*channels,channels,out.q_.begin());
        return out;
    }

    const HeadRows& committed_rows() const noexcept {return old_.rows();}
    const Vector& self_k() const noexcept {return self_k_;}
    const Vector& self_v() const noexcept {return self_v_;}
    const Vector& post_rope_query() const noexcept {return q_;}
    const kv::Lease& pending_lease() const noexcept {return lease_;}
    // The rank-1 pair must be the actual prior fitted operands and its
    // row list must exactly equal the materialized bank support. A factor
    // built on a superset cannot silently become this compressed route.
    std::optional<q57_contract::Output> contract_retained(const CaptureBridge& bridge,
                                                      const FactorizedHeadBank& bank) const {
        const auto* source=qualified_factors(bridge,bank);
        if (!source) return std::nullopt;
        std::array<TokenId,q57_contract::rows> ids{};
        std::copy_n(source->row_ids.begin(),ids.size(),ids.begin());
        auto out=q57_contract::contract(*old_.factor_pair(),ids,source->rope.dimensions,
            source->rope.theta_scale,q_,self_k_,self_v_);
        return still_current(bridge,bank) ? out : std::nullopt;
    }
    std::optional<q57_contract::RankOnePacket> pack_retained(const CaptureBridge& bridge,
                                                       const FactorizedHeadBank& bank) const {
        const auto* source=qualified_factors(bridge,bank);
        if (!source) return std::nullopt;
        std::array<TokenId,q57_contract::rows> ids{};
        std::copy_n(source->row_ids.begin(),ids.size(),ids.begin());
        auto out=q57_contract::packet(*old_.factor_pair(),ids,source->rope.dimensions,
                                    source->rope.theta_scale,q_,self_k_,self_v_);
        return still_current(bridge,bank) ? out : std::nullopt;
    }
    // The diagnostic may retain immutable bytes, but it must revalidate
    // before any new work: a discarded/committed lease loses authority.
    bool still_current(const CaptureBridge& bridge,const FactorizedHeadBank& bank) const {
        if (!eligible(bridge,lease_)) return false;
        auto current=bank.acquire(bridge,lease_.seq,query-1);
        return current && &current->rows()==&old_.rows() && current->factor_pair()==old_.factor_pair();
    }

private:
    const FactorSource* qualified_factors(const CaptureBridge& bridge,const FactorizedHeadBank& bank) const {
        if (!still_current(bridge,bank)) return nullptr;
        const auto* source=old_.factor_source();
        if (!source || !old_.factor_pair() || !(source->head==HeadId{layer,kv_head}) ||
            !(source->sequence==lease_.seq) || !(source->epoch==lease_.base) ||
            source->key_domain!=FactorDomain::normalized_pre_rope_key ||
            source->value_domain!=FactorDomain::original_value ||
            source->channels_covered!=channels || source->row_ids!=old_.rows().positions)
            return nullptr;
        return source;
    }
    static bool eligible(const CaptureBridge& bridge,const kv::Lease& pending) noexcept {
        const auto epoch=bridge.epoch();
        return !bridge.ledger_.poisoned() && bridge.matches(pending) &&
            pending.base==epoch && epoch.committed==query && epoch.revision==1 &&
            pending.reserved.first==query && pending.reserved.count==1 &&
            bridge.pending_->reserved.first==query && bridge.pending_->reserved.count==1 &&
            bridge.anchor_layer_==layer && bridge.captured_[layer/4];
    }
    Q57NextRead(FactorizedHeadBank::ReadLease old,kv::Lease pending)
        : old_(std::move(old)),lease_(pending) {}
    FactorizedHeadBank::ReadLease old_;
    kv::Lease lease_;
    Vector self_k_{},self_v_{},q_{};
};

} // namespace herd::hachiware::sage
