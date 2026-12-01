#include "bfla_v2/stage1_shadow.hpp"
#include "bfla_v2/stage2_prefix.hpp"
#include <iostream>
#include <optional>

using namespace herd::bfla_v2;

void check(bool value, const char* msg) {
    if (!value) throw std::runtime_error(msg);
}
template<class F> void reject(F&& f) {
    try { f(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("expected logic error");
}
struct Fixture {
    int engine=0, block=0, other=0, pos=0, stores=0, captures=0;
    stage1::Shadow s{&engine, 260, 1};
    std::optional<stage1::Shadow::PrefixLease> retained;

    template<class Observe>
    auto run(stage1::Phase phase, int n, Observe&& observe, int fail=0) {
        return s.eval(&engine,phase,pos,n,[&] {
            for (int l=3;l<=39;l+=4) {
                s.attend(&engine,&block,l,pos,n,[&] {
                    s.store_with_prefix(&engine,&block,pos,n,[&] { ++stores; },
                        [&](float* p,std::size_t width) {
                            ++captures;
                            if (fail==1) throw std::logic_error("capture failure");
                            for (std::size_t j=0;j<width;++j) p[j] = static_cast<float>(
                                (pos + static_cast<int>(j/stage1::Shadow::key_width) +
                                 static_cast<int>(j%stage1::Shadow::key_width) + l) % 65 - 32);
                        },
                        [&](const auto& lease) {
                            observe(l,lease);
                            if (fail==2) throw std::logic_error("consumer failed");
                        });
                    if (retained)
                        reject([&] { (void)s.copy_historical_prefix(*retained,&engine,&block,l,pos,n,pos); });
                });
            }
            pos+=n;
        },[&] { return pos - (fail==3); });
    }
};

int main() try {
    Fixture f;
    const auto no_op=[](int,const auto&) {};
    f.run(stage1::Phase::prompt,120,no_op);
    check(f.s.blocks(3).empty(),"open tail is not committed block");
    stage1::Shadow::HistoricalPrefix first_seen{};
    f.run(stage1::Phase::prompt,20,[&](int l,const auto& lease) {
        if (f.retained) {
            // Stale same engine/block/position and newly active lease are
            // not interchangeable even during the following layer.
            reject([&] { (void)f.s.copy_historical_prefix(*f.retained,&f.engine,&f.block,l,120,20,128); });
        }
        if (l!=3) return;
        f.retained=lease;
        reject([&] { (void)f.s.blocks(3); });
        reject([&] { (void)f.s.copy_historical_prefix(lease,&f.other,&f.block,l,120,20,128); });
        reject([&] { (void)f.s.copy_historical_prefix(lease,&f.engine,&f.other,l,120,20,128); });
        reject([&] { (void)f.s.copy_historical_prefix(lease,&f.engine,&f.block,7,120,20,128); });
        reject([&] { (void)f.s.copy_historical_prefix(lease,&f.engine,&f.block,l,121,20,128); });
        reject([&] { (void)f.s.copy_historical_prefix(lease,&f.engine,&f.block,l,120,19,128); });
        reject([&] { (void)f.s.copy_historical_prefix(lease,&f.engine,&f.block,l,120,20,119); });
        reject([&] { (void)f.s.copy_historical_prefix(lease,&f.engine,&f.block,l,120,20,140); });
        const auto early=f.s.copy_historical_prefix(lease,&f.engine,&f.block,l,120,20,127);
        check(early.blocks.empty() && early.exclusive==0,
              "a fully produced block is not historical to its last query");
        first_seen=f.s.copy_historical_prefix(lease,&f.engine,&f.block,l,120,20,128);
        check(first_seen.blocks.size()==1 && first_seen.exclusive==128,
              "a block completed earlier in this same chunk is historical");
        const stage2::Policy policy{128,8,32,0,1,1,128,1,{1,1},1,{}};
        const auto support=stage2::select(policy,{stage1::Phase::prompt,260,120,20,128},
            {first_seen.blocks,128},std::vector<double>(32,0));
        check(support.read==std::vector<stage2::Occupancy>{{0,0,128},{1,128,129}},
              "strict history plus causal mandatory current occupancy");
    });
    const auto committed=f.s.blocks(3);
    check(committed.size()==1 && first_seen.blocks[0].codes==committed[0].codes &&
          first_seen.blocks[0].scale==committed[0].scale,"valid same-call copy agrees after accept");
    reject([&] { (void)f.s.copy_historical_prefix(*f.retained,&f.engine,&f.block,3,120,20,128); });
    f.run(stage1::Phase::prompt,120,no_op);
    bool forced_consumer=false;
    f.run(stage1::Phase::forced,1,[&](int,const auto&){ forced_consumer=true; });
    check(!forced_consumer && f.stores==40 && f.captures==30,"forced store has no prefix access");

    for (int fault=1;fault<=3;++fault) {
        Fixture bad;
        bool called=false;
        reject([&] { bad.run(stage1::Phase::prompt,1,[&](int,const auto& lease) {
            bad.retained=lease;
            called=true;
        },fault); });
        check(called==(fault!=1) && bad.s.poisoned(),"bad store/eval poison or premature consumer");
        reject([&] { (void)bad.s.blocks(3); });
        if (bad.retained)
            reject([&] { (void)bad.s.copy_historical_prefix(*bad.retained,&bad.engine,&bad.block,3,0,1,0); });
    }
    return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
