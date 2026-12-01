#include "../private/stage3_actual_sparse_shadow.hpp"
#include <iostream>
#include <limits>
#include <numeric>
namespace b=herd::bfla_v2;
namespace s=b::stage3;
namespace a=s::actual_sparse_shadow;
void check(bool ok) { if (!ok) throw std::runtime_error("actual shadow fixture"); }
int main() {
    // The head with more omitted mass need not have the worst output error.
    a::d::Report rank{};
    rank.omitted[2]=0.35L;
    rank.omitted[6]=0.01L;
    rank.full[2*s::width+9]=0.0035f;
    rank.full[6*s::width+4]=0.02f;
    rank.full[6*s::width+8]=-0.02f; // tied, earliest channel wins
    const auto heads=a::per_head_omission(rank);
    check(heads[2].mass>heads[6].mass && heads[2].max_abs<heads[6].max_abs &&
          heads[6].first_max_channel==4 && !heads[8].first_max_channel && heads[8].rms==0);
    check(std::abs(heads[6].rms-heads[6].max_abs*std::sqrt(2./s::width))<1e-14);
    rank.full[6*s::width+8]=std::numeric_limits<float>::quiet_NaN();
    bool rejected=false;
    try { (void)a::per_head_omission(rank); } catch(const std::invalid_argument&) { rejected=true; }
    check(rejected);
    const auto p=a::prompt_partition();
    check(p.size()==65 && p[3]==128 && p[63]==95 && p.back()==1 &&
          std::accumulate(p.begin(),p.end(),s::Index(0))==8160);
    for (int fault=0;fault<=3;++fault) {
        int engine=0,block=0,stream=0,pos=0,captures=0;
        a::Replay replay(&engine,&stream);
        s::Query q{};
        q.fill(1.f/32);
        s::PreGate fake_native{};
        fake_native.fill(7.f);
        constexpr auto n=a::first+a::rows;
        std::vector<std::int8_t> k(n*s::code_stride,1),v(k.size(),2);
        std::vector<std::uint16_t> ks(n*s::scale_stride,0x3800),vs(ks);
        for (s::Index i=128;i<384;++i)
            for (std::size_t j=0;j<s::code_stride;++j) v[i*s::code_stride+j]=8;
        const auto packed=[&](s::Index end) {
            return s::Backing{{k.data(),ks.data(),end*s::code_stride,end*s::scale_stride},
                {v.data(),vs.data(),end*s::code_stride,end*s::scale_stride},end};
        };
        for (int chunk=0;chunk<4;++chunk) {
            try {
                const auto r=replay.eval(b::stage1::Phase::prompt,pos,128,[&] {
                    for(int il=3;il<=39;il+=4) replay.attend(&block,il,pos,128,[&] {
                        replay.store(&block,il,pos,128,[]{},[](float* p,std::size_t z){std::fill(p,p+z,1.f);},[&] {
                            ++captures;
                            return b::sparse_diagnostic::Frame{&engine,&block,&stream,il,a::first,a::rows,a::query,
                                b::sparse_diagnostic::Source::native_q8_bytes_cpu_copy,q,packed(n)};
                        });
                        if (chunk!=3 || il!=3 || fault==3) return;
                        if (fault==1) k[0]=2; // changed visible resident byte
                        k[a::visible*s::code_stride]=-128; // unread future byte
                        replay.before_gate({&engine,&block,&stream,il,a::first,a::rows,a::query,
                            fault==2?s::pregate::Route::short_q8:s::pregate::Route::staged_q8_f16_work,
                            q,packed(a::visible),fake_native});
                    });
                    pos+=128;
                },[&]{return pos;});
                check(static_cast<bool>(r)==(chunk==3));
                if (r) {
                    check(!fault && r->shadow.selected.size()==3 &&
                        r->shadow.omitted[0]>0 && r->kept_vs_cpu_full.max_abs>0 &&
                        fake_native[0]==7.f);
                    double maximum=0, mean_squares=0;
                    for (std::size_t h=0;h<s::q_heads;++h) {
                        const auto& head=r->kept_vs_cpu_full_by_head[h];
                        check(head.mass==r->shadow.omitted[h] && head.first_max_channel);
                        maximum=std::max(maximum,head.max_abs);
                        mean_squares+=head.rms*head.rms/s::q_heads;
                    }
                    check(maximum==r->kept_vs_cpu_full.max_abs &&
                          std::abs(std::sqrt(mean_squares)-r->kept_vs_cpu_full.rms)<1e-12);
                }
            } catch(const std::logic_error&) { check(fault && chunk==3); }
        }
        check(captures==1);
    }
    std::cout<<"BFLA_ACTUAL_SPARSE_SHADOW_HOST_PASS\n";
}
