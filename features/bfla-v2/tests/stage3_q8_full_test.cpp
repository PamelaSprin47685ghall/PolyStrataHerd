#include "bfla_v2/stage3_q8_full.hpp"

#include <array>
#include <iostream>
#include <vector>

namespace s = herd::bfla_v2::stage3;
using Span = herd::bfla_v2::stage2::Occupancy;
void check(bool x,const char* why) { if (!x) throw std::runtime_error(why); }
template<class F> void reject(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}
struct Fixture {
    static constexpr unsigned rows=6;
    // Includes zero with nonzero codes, and subnormal binary16.
    static constexpr std::array<std::uint16_t,5> bits{0x3400,0x3800,0x3c00,0x0001,0x0000};
    static constexpr std::array<long double,5> val{.25L,.5L,1.L,1.L/(1u<<24),0.L};
    std::array<std::int8_t,s::code_stride*rows> k{},v{};
    std::array<std::uint16_t,s::scale_stride*rows> ks{},vs{};
    s::Query q{};
    Fixture() {
        for (unsigned row=0;row<rows;++row) {
            for (unsigned h=0;h<2;++h)
                for (unsigned j=0;j<256;++j) {
                    const auto at=row*512+h*256+j;
                    k[at]=static_cast<std::int8_t>(int((row*31+h*9+j*7)%21)-10);
                    v[at]=static_cast<std::int8_t>((h?-1:1)*int(5+(row*17+h*13+j*3)%19));
                }
            for (unsigned j=0;j<16;++j) {
                ks[row*16+j]=bits[(row+j)%bits.size()];
                vs[row*16+j]=bits[(2*row+3*j)%bits.size()];
            }
        }
        for (unsigned h=0;h<16;++h)
            for (unsigned j=0;j<256;++j)
                q[h*256+j]=(int((2*h+j*3)%17)-8)/16.0f;
    }
    s::Backing backing() const {
        return {{k.data(),ks.data(),k.size(),ks.size()},
                {v.data(),vs.data(),v.size(),vs.size()},rows};
    }
    s::PreGate dense(unsigned query) const {
        // Independently decode with fixture's known scale table, then form
        // all scores/normalized probabilities before any value accumulation.
        s::PreGate result{};
        for (unsigned h=0;h<16;++h) {
            const unsigned group=(h<8?0:1);
            std::vector<long double> weight(query+1);
            for (unsigned r=0;r<=query;++r) {
                long double score=0;
                for (unsigned j=0;j<256;++j)
                    score+=q[256*h+j]*k[512*r+256*group+j] *
                        val[(r+8*group+j/32)%bits.size()];
                weight[r]=score/std::sqrt(256.L);
            }
            const auto peak=*std::max_element(weight.begin(),weight.end());
            long double mass=0;
            for (auto& w:weight) { w=std::exp(w-peak); mass+=w; }
            for (auto& w:weight) w/=mass;
            for (unsigned j=0;j<256;++j) {
                long double x=0;
                for (unsigned r=0;r<=query;++r)
                    x+=weight[r]*v[512*r+256*group+j] *
                        val[(2*r+3*(8*group+j/32))%bits.size()];
                result[256*h+j]=static_cast<float>(x);
            }
        }
        return result;
    }
};
std::vector<Span> canonical(unsigned visible,unsigned block) {
    std::vector<Span> s;
    for (unsigned i=0;i<visible;i+=block) s.push_back({i/block,i,std::min(i+block,visible)});
    return s;
}

int main() try {
    const Fixture f;
    for (unsigned q=0;q<Fixture::rows;++q) {
        s::PreGate h{};
        const auto c=s::evaluate_full(f.backing(),f.q,q,2,canonical(q+1,2),h);
        check(c.first==0 && c.exclusive==q+1 && c.rows_per_head==q+1,"exact per-token coverage");
        const auto diff=s::compare_pre_gate(h,f.dense(q));
        check(diff.max_abs<1.0e-5 && diff.rms<1.0e-6,"independent dense pre-gate parity");
        if (q==4) check(h[0]>0 && h[8*256]<0 && h[0]!=h[256],"nonzero values, query and GQA groups");
    }
    auto poison=f;
    poison.k[3*512]=-128;
    poison.vs[3*16+8]=0x7e00;
    s::PreGate out{};
    const auto spans=canonical(3,2);
    const auto c=s::evaluate_full(poison.backing(),f.q,2,2,spans,out);
    check(c.exclusive==3 && s::compare_pre_gate(out,f.dense(2)).max_abs<1.0e-5,
          "future poisoned inputs must not be read");

    out.fill(-9.f);
    const auto sentinel=out;
    const std::vector<std::vector<Span>> invalid{
        {{0,0,2},{1,2,4}}, // includes future/padding
        {{1,2,3},{0,0,2}}, // reorders
        {{0,0,2},{0,2,3}}, // repeats logical block
        {{0,0,1},{1,2,3}}, // gap
        {{1,2,3}},          // sparse
        {{0,0,2},{1,2,3},{2,4,4}} // extra empty block
    };
    for (const auto& x:invalid) {
        reject([&] { (void)s::evaluate_full(f.backing(),f.q,2,2,x,out); });
        check(out==sentinel,"malformed occupancy cannot publish output");
    }
    auto short_backing=f.backing();
    --short_backing.value.scale_count;
    reject([&] { (void)s::evaluate_full(short_backing,f.q,2,2,spans,out); });
    reject([&] { (void)s::evaluate_full(poison.backing(),f.q,3,2,canonical(4,2),out); });
    auto partial_fail=f;
    partial_fail.vs[2*16+8]=0xfc00; // failure only after all first-group heads
    reject([&] { (void)s::evaluate_full(partial_fail.backing(),f.q,2,2,spans,out); });
    auto bad_q=f.q;
    bad_q.back()=std::numeric_limits<float>::quiet_NaN();
    reject([&] { (void)s::evaluate_full(f.backing(),bad_q,2,2,spans,out); });
    reject([&] { (void)s::compare_pre_gate(out,bad_q); });
    check(out==sentinel,"late group and numerical failures are atomic");

    auto extreme=f.q;
    extreme.fill(std::numeric_limits<float>::max());
    (void)s::evaluate_full(f.backing(),extreme,2,2,spans,out);
    check(std::all_of(out.begin(),out.end(),[](float x){return std::isfinite(x);}),
          "online max keeps exponentials finite");
    return 0;
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
