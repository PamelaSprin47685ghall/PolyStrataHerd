#pragma once

#include "hachiware/sage_capture_bridge.hpp"
#include "full_head_row_gram.hpp"

namespace herd::hachiware::sage {

enum class FactorDomain { normalized_pre_rope_key, native_post_rope_key, original_value };

// External qualification names the independently trusted model and rotary
// policy. The digest fields are compared, never derived from labels or
// treated as authentication of an arbitrary caller-provided tensor.
struct BoundTextRope {
    kv::Digest model, policy;
    int dimensions;
    float theta_scale;
    bool ordinary_text, axes, freq, yarn, recorded;
};
struct FactorSource {
    kv::SeqKey sequence;
    kv::Epoch epoch;
    HeadId head;
    std::size_t channels_covered; // Bounded prefix of one captured physical head.
    FactorDomain key_domain, value_domain;
    BoundTextRope rope;
    std::vector<TokenId> row_ids;  // Exact sorted matrix-row -> absolute-ID binding.
};

// Bounded private CPU reference for one physical head. Its only
// construction path reads live committed CaptureBridge copies; arbitrary
// matrices/factors cannot be injected. No publication or serving is wired.
class CaptureBoundFactors final {
public:
    static constexpr std::size_t max_column_jacobi_channels = 64;

    static std::optional<CaptureBoundFactors> build(const CaptureBridge& capture,
          const PublicationTicket& ticket, FactorSource source, std::size_t rank_k, std::size_t rank_v) {
        if (!capture.publication_ready(ticket) || !(source.sequence==ticket.sequence) ||
            !(source.epoch==capture.epoch()) || source.epoch.committed>128 ||
            !supported(source.rope) || !source.channels_covered ||
            (source.channels_covered>max_column_jacobi_channels &&
             (source.channels_covered!=channels || source.row_ids.size()>row_gram::max_rows)) ||
            static_cast<std::size_t>(source.rope.dimensions)>source.channels_covered ||
            source.head.layer>=layers || source.head.layer%4!=3 ||
            source.head.kv_head>=kv_heads || source.key_domain!=FactorDomain::normalized_pre_rope_key ||
            source.value_domain!=FactorDomain::original_value ||
            !strict_ids(source.row_ids,source.epoch.committed) ||
            !rank_k || !rank_v || rank_k>std::min(source.row_ids.size(),source.channels_covered) ||
            rank_v>std::min(source.row_ids.size(),source.channels_covered)) return std::nullopt;
        const auto width=source.channels_covered;
        Matrix keys{source.row_ids.size(),width,{}}, values{source.row_ids.size(),width,{}};
        keys.elements.reserve(source.row_ids.size()*width);
        values.elements.reserve(source.row_ids.size()*width);
        for(const auto absolute:source.row_ids) {
            KvRow data{};
            if (capture.read(source.head.layer,absolute,data)!=kv::Status::ok) return std::nullopt;
            const auto offset=source.head.kv_head*channels;
            const auto* k=data.normalized_pre_rope_k.data()+offset;
            const auto* v=data.original_v.data()+offset;
            keys.elements.insert(keys.elements.end(),k,k+width);
            values.elements.insert(values.elements.end(),v,v+width);
        }
        if (width==channels) {
            auto key=wide_factor(keys,rank_k);
            auto value=wide_factor(values,rank_v);
            if (!key || !value) return std::nullopt;
            return CaptureBoundFactors(capture,ticket,std::move(source),
                                       {std::move(*key),std::move(*value),width});
        }
        return CaptureBoundFactors(capture,ticket,std::move(source),
                                   factorize_kv(keys,values,width,rank_k,rank_v));
    }

    std::optional<HeadRows> materialize(const CaptureBridge& capture, const PublicationTicket& ticket,
            const FactorSource& expected, TokenId query_pos, const std::vector<TokenId>& selected) const {
        if (&capture!=capture_ || !same_ticket(ticket_,ticket) || !capture.publication_ready(ticket) ||
            !same_source(source_,expected) || query_pos>=source_.epoch.committed ||
            source_.row_ids.empty() || source_.row_ids.back()>query_pos || // Even the shared fitted basis must be causal.
            !strict_ids(selected,std::uint64_t(query_pos)+1) ||
            !std::includes(source_.row_ids.begin(),source_.row_ids.end(),selected.begin(),selected.end()))
            return std::nullopt;
        // This CPU model explicitly implements rotary orientation. K is
        // rotated once at each absolute ID. V is never passed to rotation.
        const auto rotate=[&](TokenId absolute, std::vector<double>& key) {
            const auto half=static_cast<std::size_t>(source_.rope.dimensions)/2;
            for(std::size_t j=0;j<half;++j) {
                const auto a=key[j], b=key[j+half];
                const auto angle=double(absolute)*std::pow(double(source_.rope.theta_scale),double(j));
                const auto c=std::cos(angle), s=std::sin(angle);
                key[j]=a*c-b*s;
                key[j+half]=a*s+b*c;
            }
        };
        return reconstruct_active(factors_,source_.head,0,source_.row_ids,selected,
                                  std::uint64_t(query_pos)+1,rotate);
    }

private:
    // Only the publication composition may retain the original factors;
    // it does so before consuming the same live ticket.
    friend class FactorizedHeadBank;
    // At most eight committed rows: build U from XX^T, then T=U^T X.
    // This keeps the eigensystem at 8x8 instead of widening the 64-column
    // Jacobi solver to 256x256. Reject uncertified/ambiguous fits.
    static std::optional<Factor> wide_factor(const Matrix& input,std::size_t rank) {
        row_gram::Matrix x{};
        std::copy(input.elements.begin(),input.elements.end(),x.begin());
        row_gram::Fit fit{};
        if (row_gram::detail::solve(x,input.rows,rank,fit)!=row_gram::Result::ok)
            return std::nullopt;
        Factor factor{{input.rows,rank,{}},{rank,channels,{}}};
        factor.a.elements.reserve(input.rows*rank);
        for (std::size_t i=0;i<input.rows;++i) {
            const auto row=fit.u.begin()+i*row_gram::max_rows;
            factor.a.elements.insert(factor.a.elements.end(),row,row+rank);
        }
        factor.b.elements.assign(fit.thin.begin(),fit.thin.begin()+rank*channels);
        return factor;
    }

    CaptureBoundFactors(const CaptureBridge& capture, PublicationTicket ticket,
                        FactorSource source, FactorPair factors)
        : capture_(&capture), ticket_(ticket), source_(std::move(source)), factors_(std::move(factors)) {}

    static bool nonzero(const kv::Digest& d) noexcept {
        return std::any_of(d.begin(),d.end(),[](std::uint8_t x){ return x!=0; });
    }
    static bool strict_ids(const std::vector<TokenId>& ids, std::uint64_t limit) noexcept {
        return !ids.empty() && std::is_sorted(ids.begin(),ids.end()) && ids.back()<limit &&
               std::adjacent_find(ids.begin(),ids.end())==ids.end();
    }
    static bool supported(const BoundTextRope& r) noexcept {
        return nonzero(r.model) && nonzero(r.policy) && r.ordinary_text && !r.axes && !r.freq &&
               !r.yarn && !r.recorded && r.dimensions>=2 && r.dimensions%2==0 &&
               r.dimensions<=static_cast<int>(channels) && r.theta_scale>0.f && r.theta_scale<=1.f;
    }
    static bool same_rope(const BoundTextRope& a,const BoundTextRope& b) noexcept {
        return a.model==b.model && a.policy==b.policy && a.dimensions==b.dimensions &&
               a.theta_scale==b.theta_scale && a.ordinary_text==b.ordinary_text && a.axes==b.axes &&
               a.freq==b.freq && a.yarn==b.yarn && a.recorded==b.recorded;
    }
    static bool same_source(const FactorSource& a, const FactorSource& b) noexcept {
        return a.sequence==b.sequence && a.epoch==b.epoch && a.head==b.head &&
               a.channels_covered==b.channels_covered && a.key_domain==b.key_domain && a.value_domain==b.value_domain &&
               same_rope(a.rope,b.rope) && a.row_ids==b.row_ids;
    }
    static bool same_ticket(const PublicationTicket& a,const PublicationTicket& b) noexcept {
        return a.sequence==b.sequence && a.base==b.base && a.frontier==b.frontier &&
               a.lease_id==b.lease_id && a.serial==b.serial;
    }

    const CaptureBridge* capture_; // Compare identity only; never dereference a stored pointer.
    PublicationTicket ticket_;
    FactorSource source_;
    FactorPair factors_;
};

} // namespace herd::hachiware::sage
