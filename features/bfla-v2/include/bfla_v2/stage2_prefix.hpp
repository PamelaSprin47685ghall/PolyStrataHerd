#pragma once

// CPU oracle for a private causal Stage 2 adaptation, not paper tile parity.
#include "bfla_v2/index_reference.hpp"
#include "bfla_v2/stage1_shadow.hpp"

namespace herd::bfla_v2::stage2 {
using index_reference::Index;
using index_reference::BlockFeature;
using stage1::Phase;

struct Policy {
    Index block_rows, packed_group, reference_packed_rows, protected_groups, short_prompt;
    Index sink_tokens, local_alignment, local_windows;
    index_reference::Ratio keep;
    Index min_tokens;
    std::optional<Index> max_tokens;
};
struct Eval {
    Phase phase;
    Index prompt_rows, chunk_start, chunk_rows, query;
};
// These are completed block features for exactly [0, exclusive), in
// absolute block order. Trusted producer must also match layer, generation
// and stream; this CPU oracle sees only geometry, not producer identity.
struct History {
    const std::vector<BlockFeature>& blocks;
    Index exclusive;
};
struct Occupancy {
    Index block, first, exclusive;
    friend bool operator==(Occupancy a, Occupancy b) noexcept {
        return a.block == b.block && a.first == b.first && a.exclusive == b.exclusive;
    }
};
enum class Route { sparse, native_protected_chunk, native_forced };
struct Selection {
    Route route;
    Index protected_start;
    std::vector<Occupancy> read;
};

inline Selection select(const Policy& p, const Eval& e, const History& h,
                        const std::vector<double>& query_feature) {
    constexpr Index cap=524288; // checked host geometry only, no device capacity implication
    if (!p.block_rows || p.block_rows > cap || !p.local_alignment ||
        !p.local_windows || !p.packed_group || !p.reference_packed_rows ||
        !p.short_prompt || !p.keep.numerator || p.keep.numerator>p.keep.denominator ||
        !p.min_tokens || (p.max_tokens && *p.max_tokens<p.min_tokens) ||
        !e.prompt_rows || e.prompt_rows>cap || !e.chunk_rows ||
        e.chunk_start>=cap || e.chunk_rows>cap-e.chunk_start ||
        e.query<e.chunk_start || e.query-e.chunk_start>=e.chunk_rows)
        throw std::invalid_argument("invalid BFLA prefix selection policy or eval span");
    const Index end=e.chunk_start+e.chunk_rows;
    const Index protect=index_reference::protected_from(
        e.prompt_rows,p.packed_group,p.reference_packed_rows,p.protected_groups,p.short_prompt);
    if (e.phase == Phase::forced) {
        if (e.chunk_rows!=1 || e.chunk_start<e.prompt_rows)
            throw std::invalid_argument("invalid BFLA forced singleton");
        return {Route::native_forced,protect,{}};
    }
    if (e.phase!=Phase::prompt || end>e.prompt_rows)
        throw std::invalid_argument("invalid BFLA prompt span");
    if (end>protect) return {Route::native_protected_chunk,protect,{}};

    constexpr std::size_t feature_width = stage1::Shadow::feature_width;
    const Index current=e.query/p.block_rows;
    if (h.exclusive != current*p.block_rows || h.blocks.size()!=current)
        throw std::invalid_argument("BFLA Stage2 requires the exact strictly historical complete-block prefix");
    if (query_feature.size()!=feature_width ||
        !std::all_of(query_feature.begin(),query_feature.end(),[](double x){return std::isfinite(x);}))
        throw std::invalid_argument("BFLA Stage2 requires one finite compact query");
    const Index visible=e.query+1;
    const Index quota=index_reference::quota(visible,p.block_rows,p.keep,p.min_tokens,p.max_tokens);
    const Index aligned_index=e.query/p.local_alignment;
    const Index earlier=p.local_windows-1;
    const Index aligned=p.local_alignment*(aligned_index>=earlier?aligned_index-earlier:0);
    const Index local=std::min(current,aligned/p.block_rows);
    const Index sink=index_reference::ceil_div(p.sink_tokens,p.block_rows);
    std::vector<Index> fixed;
    struct Ranked { Index block; double score; };
    std::vector<Ranked> optional;
    for (Index b=0;b<=current;++b) {
        if (b<sink || b>=local) {
            fixed.push_back(b);
            continue;
        }
        const auto& key=h.blocks[b];
        if (key.codes.size()!=feature_width)
            throw std::invalid_argument("BFLA Stage2 historical feature width mismatch");
        // Packed argument has one logical Q only, replicated group times.
        // Current (even if full) is mandatory and never enters this scorer.
        const auto s=index_reference::score(query_feature,key,{0,p.packed_group,e.query,e.query},p.packed_group);
        if (!std::isfinite(s)) throw std::invalid_argument("non-finite BFLA Stage2 score");
        optional.push_back({b,s});
    }
    if (fixed.size()>quota || quota-fixed.size()>optional.size())
        throw std::invalid_argument("BFLA Stage2 mandatory support exceeds available quota");
    const auto n=quota-fixed.size();
    std::partial_sort(optional.begin(),optional.begin()+n,optional.end(),[](Ranked a,Ranked b) {
        return a.score!=b.score?a.score>b.score:a.block<b.block;
    });
    for (Index i=0;i<n;++i) fixed.push_back(optional[i].block);
    std::sort(fixed.begin(),fixed.end());
    Selection out{Route::sparse,protect,{}};
    for (const Index block:fixed) {
        const Index first=block*p.block_rows;
        out.read.push_back({block,first,first+std::min(p.block_rows,visible-first)});
    }
    return out;
}
} // namespace herd::bfla_v2::stage2
