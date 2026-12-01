#include "../private/stage3_sparse_dry_run.hpp"
#include <iostream>

namespace b=herd::bfla_v2;
namespace s=b::stage3;
namespace d=s::sparse_dry_run;
using b::stage1::Phase;
void require(bool ok) { if (!ok) throw std::runtime_error("dry-run invariant"); }

struct Fixture {
    int engine=0,stream=0,block=0,wrong=0,pos=0;
    d::Protocol p{&engine,&stream,600,1,{128,8,256,2,64,1,128,1,{3,4},1,{}}};
    std::vector<std::int8_t> k,v;
    std::vector<std::uint16_t> ks,vs;
    std::vector<s::Query> q,out;
    std::array<int,1> native_scratch{71},isolated{72};

    template<class Alter>
    auto advance(int rows,int query,Alter alter,bool abort=false) {
        const auto n=static_cast<s::Index>(pos+rows);
        k.assign(n*s::code_stride,-128); v=k; // deliberately invalid payload; dry-run never decodes KV
        ks.assign(n*s::scale_stride,0x7e00); vs=ks;
        q.resize(rows); out.resize(rows);
        for (auto& x:q) x.fill(0.5f);
        for (auto& x:out) x.fill(151.f);
        auto result=p.eval(Phase::prompt,pos,rows,[&] {
            for (int il=3;il<=39;il+=4) p.attend(&block,il,pos,rows,[&] {
                d::Frame f{&engine,&block,&stream,il,static_cast<s::Index>(pos),static_cast<s::Index>(rows),
                    static_cast<s::Index>(query),d::Dispatch::pinned_resident_staged_q8_half,
                    {{k.data(),ks.data(),k.size(),ks.size()},{v.data(),vs.data(),v.size(),vs.size()},n},
                    q.data(),d::range(out.data(),out.size()),d::range(native_scratch.data(),1),d::range(isolated.data(),1)};
                alter(f);
                p.store(pos,rows,&block,f,[]{},[](float* x,std::size_t len) {
                    std::fill(x,x+len,1.f);
                });
            });
            if (!abort) pos+=rows;
        },[&]{ return pos; });
        for (auto& x:out) for (auto value:x) require(value==151.f);
        require(native_scratch[0]==71 && isolated[0]==72);
        return result;
    }
};
int main() {
    Fixture f;
    const auto unchanged=[](auto&){};
    require(f.advance(128,127,unchanged).size()==10);
    require(f.advance(128,255,unchanged).size()==10);
    // Rows [256,384), sample 300: exact current coverage stops at row 301.
    const auto pass=f.advance(128,300,unchanged);
    require(pass.size()==10 && pass[0].causal_exclusive==301 && pass[0].staged_exclusive==384 &&
            pass[0].occupancy.back().exclusive==301);
    const auto rejects=f.advance(32,394,[&](auto& x){
        switch (x.layer) {
        case 3: x.native_output=x.isolated_scratch; break;
        case 7: x.stream=&f.wrong; break;
        case 11: x.packed.ready_exclusive--; break;
        case 15: x.query=416; break;
        case 19: x.dispatch=d::Dispatch::unsupported; break;
        case 23: x.layer=3; break;
        case 27: x.block=&f.wrong; break;
        case 31: x.packed.value.codes=x.packed.key.codes; break;
        case 35: x.rows=31; break;
        default: x.engine=&f.wrong;
        }
    });
    require(rejects.empty() && f.p.counts().rejected==10);
    require(f.advance(1,416,unchanged).empty()); // actual short native dispatch
    require(f.advance(128,448,unchanged).empty()); // touches protected tail
    const auto before=f.p.counts();
    require(before.original_stores==60 && before.eligible==30 && before.rejected==30);
    Fixture rollback;
    bool failed=false;
    try { (void)rollback.advance(128,100,unchanged,true); }
    catch(const std::logic_error&) { failed=true; }
    require(failed && rollback.p.counts().original_stores==10 &&
            !rollback.p.counts().eligible && !rollback.p.counts().rejected);
    std::cout<<"BFLA_SPARSE_DRY_RUN_PASS\n";
}
