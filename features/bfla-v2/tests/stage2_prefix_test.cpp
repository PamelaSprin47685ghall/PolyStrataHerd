// Independent CPU checks of the causal Stage 2 contract.
#include "bfla_v2/stage2_prefix.hpp"

#include <iostream>
#include <limits>

namespace s = herd::bfla_v2::stage2;
namespace ix = herd::bfla_v2::index_reference;
using Vec = std::vector<double>;
using Blocks = std::vector<ix::BlockFeature>;
constexpr auto width=herd::bfla_v2::stage1::Shadow::feature_width;

void check(bool ok,const char* err) { if (!ok) throw std::runtime_error(err); }
template<class F> void reject(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected reject");
}

// Model an existing Stage1 prefix delivered in split pieces. No future row
// (including the containing block's observed suffix) is part of pooling.
Blocks history_at(const std::vector<Vec>& keys,s::Index query,const std::vector<int>& splits) {
    const auto until=query/4*4;
    Blocks blocks;
    Vec open;
    s::Index at=0;
    for (int chunk:splits) {
        for (int i=0;i<chunk && at<until;++i,++at) {
            const auto& r=keys.at(at);
            open.insert(open.end(),r.begin(),r.end());
            if (open.size()==4*width) {
                blocks.push_back(ix::pool(open,width));
                open.clear();
            }
        }
    }
    check(at==until && open.empty(),"historical Stage1 geometry");
    return blocks;
}

int main() try {
    s::Policy p{4,8,32,2,4,1,4,1,{3,4},1,{}};
    s::Eval small{s::Phase::prompt,40,12,4,14};
    std::vector<Vec> keys(40,Vec(width,.1));
    for (int i=8;i<12;++i) keys[i][0]=.9;
    std::vector<Vec> qs(40,Vec(width,0));
    qs[14][0]=1;
    const auto a=history_at(keys,14,{40});
    auto more=keys;
    for (std::size_t i=15;i<more.size();++i) more[i][0]=std::numeric_limits<double>::quiet_NaN();
    qs[15][0]=std::numeric_limits<double>::quiet_NaN(); // never enters a query descriptor
    const auto b=history_at(more,14,{3,9,2,6,20});
    const auto orig=s::select(p,small,{a,12},qs[14]);
    s::Eval split=small;
    split.chunk_start=14;
    split.chunk_rows=1;
    const auto altered=s::select(p,split,{b,12},qs[14]);
    check(orig.route==s::Route::sparse && orig.protected_start==32,"sparse early route");
    check(orig.read==altered.read,"future values or chunk splits affected earlier sparse support");
    const std::vector<s::Occupancy> predicted{{0,0,4},{2,8,12},{3,12,15}};
    check(orig.read==predicted,"absolute sink, optional and clipped current occupancy");
    const auto ties=s::select(p,split,{a,12},Vec(width,0));
    check(ties.read==std::vector<s::Occupancy>{{0,0,4},{1,4,8},{3,12,15}},"tie favors lower block");

    auto local_two=p;
    local_two.local_windows=2;
    check(s::select(local_two,small,{a,12},Vec(width,0)).read==predicted,
          "aligned local history is mandatory regardless of scores");
    auto limited=p;
    limited.max_tokens=8;
    check(s::select(limited,small,{a,12},qs[14]).read==
              std::vector<s::Occupancy>{{0,0,4},{3,12,15}},
          "ratio then maximum in token units, rounded up once to block quota");

    auto extra=a;
    extra.push_back(a.back());
    auto short_history=a;
    short_history.pop_back();
    reject([&] { (void)s::select(p,small,{extra,16},qs[14]); });
    reject([&] { (void)s::select(p,small,{short_history,8},qs[14]); });
    reject([&] { (void)s::select(p,small,{a,13},qs[14]); });
    reject([&] { (void)s::select(p,small,{a,12},qs[15]); });
    auto invalid=a;
    invalid[2].codes[0]=0x7f;
    reject([&] { (void)s::select(p,small,{invalid,12},qs[14]); });
    s::Policy impossible=p;
    impossible.keep={1,100};
    reject([&] { (void)s::select(impossible,small,{a,12},qs[14]); });

    s::Eval boundary{s::Phase::prompt,40,30,2,31};
    const auto prefix=history_at(keys,31,{10,10,20});
    const auto just_before=s::select(p,boundary,{prefix,28},Vec(width,1));
    check(just_before.route==s::Route::sparse && just_before.read.back()==s::Occupancy{7,28,32},
          "wholly historical eval at safe side should run sparse");
    boundary.chunk_rows=3;
    for (s::Index q=30;q<33;++q) {
        boundary.query=q;
        const auto got=s::select(p,boundary,{Blocks{},0},{});
        check(got.route==s::Route::native_protected_chunk && got.read.empty(),
              "protected straddler must use original path for entire chunk");
    }
    const auto forced=s::select(p,{s::Phase::forced,40,40,1,40},{Blocks{},0},{});
    check(forced.route==s::Route::native_forced && forced.read.empty(),"forced must stay native");
    reject([&] { (void)s::select(p,{s::Phase::forced,40,40,2,40},{Blocks{},0},{}); });
    reject([&] { (void)s::select(p,{s::Phase::prompt,40,39,2,40},{Blocks{},0},{}); });
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
