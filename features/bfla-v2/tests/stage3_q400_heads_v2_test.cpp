#include "../private/stage3_q400_heads_v2.hpp"
#include <iostream>

namespace s=herd::bfla_v2::stage3;
namespace q=s::q400_heads_v2;

int main(int argc,char**) {
    s::actual_sparse_shadow::Report r{};
    auto& d=r.shadow;
    d.query=400; d.copied_exclusive=512; d.causal_exclusive=401; d.protected_start=8096;
    d.selected={{0,0,128},{2,256,384},{3,384,401}};
    d.omitted.fill(.125L);
    d.kept[0]=.25f;
    d.kept[4]=-.25f;  // tie; the exporter must prove first channel 0.
    d.kept[s::width*8+255]=2.0f;
    r.kept_vs_cpu_full=s::compare_pre_gate(d.kept,d.full);
    r.kept_vs_cpu_full_by_head=s::actual_sparse_shadow::per_head_omission(d);
    const auto txt=q::serialize(r);
    if(argc>1) {
        std::cout.imbue(std::locale::classic());
        std::cout<<std::setprecision(21)<<"BFLA_Q400_READY a=1\n"
            <<"BFLA_Q400_OBS layer=3 begin=384 rows=128 query=400 staged_exclusive=512"
            <<" causal_exclusive=401 protected_start=8096 omitted_rows=128 forced_captures=0"
            <<" spans=0:0:128,2:256:384,3:384:401, kept_max_abs="<<r.kept_vs_cpu_full.max_abs
            <<" kept_rms="<<r.kept_vs_cpu_full.rms<<" omitted_mass=";
        for(auto x:d.omitted) std::cout<<x<<',';
        std::cout<<"\nBFLA_Q400_DONE a=1\n";
    } else std::cout<<txt;
    const auto refused=[&]() {
        try {(void)q::serialize(r);} catch(const std::invalid_argument&) {return true;}
        return false;
    };
    r.kept_vs_cpu_full_by_head[0].first_max_channel=4;
    if(!refused()) return 1;
    r.kept_vs_cpu_full_by_head[0].first_max_channel=0;
    r.kept_vs_cpu_full.rms=0;
    if(!refused()) return 2;
    r.kept_vs_cpu_full=s::compare_pre_gate(d.kept,d.full);
    d.selected.back().exclusive=512;
    if(!refused()) return 3;
}
