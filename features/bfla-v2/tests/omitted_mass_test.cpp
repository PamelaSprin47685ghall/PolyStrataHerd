#include "bfla_v2/omitted_mass.hpp"

#include <iostream>

namespace a=herd::bfla_v2::approx;
namespace s=herd::bfla_v2::stage3;
void check(bool v,const char* msg) { if (!v) throw std::runtime_error(msg); }
template<typename F> void reject(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}

int main() try {
    constexpr std::size_t rows=4;
    // Only V is needed. Poison future K/V and score independently.
    std::array<std::int8_t,rows*s::code_stride> codes{};
    std::array<std::uint16_t,rows*s::scale_stride> scales{};
    scales.fill(0x3c00);
    codes[0]=1;
    codes[s::code_stride]=3;
    for (std::size_t i=0;i<3;++i) codes[i*s::code_stride+s::width]=static_cast<std::int8_t>(i+7);
    codes[3*s::code_stride]=-128;
    scales[3*s::scale_stride]=0x7e00;
    const s::Backing backing{{nullptr,nullptr,0,0},{codes.data(),scales.data(),codes.size(),scales.size()},rows};
    const auto nan=std::numeric_limits<double>::quiet_NaN();
    const auto eps=std::numeric_limits<long double>::epsilon();
    const auto near=[eps](long double x,long double y) {
        return std::abs(x-y)<256*eps*std::max({1.L,std::abs(x),std::abs(y)});
    };
    const std::vector<a::Index> kept{0,1}, mandatory{0};
    std::vector<double> scores{0,0,8,nan};
    const a::Request fixed{2,0,0,scores,kept,mandatory};
    const auto large=a::diagnose(backing,fixed);
    const auto expected=1/(1+2*std::exp(-8.L));
    check(large.dropped_nonempty && near(large.omitted_mass,expected),"stable omitted mass");
    check(large.retained[0]==2 && large.dropped[0]==0 && near(large.full[0],2*(1-expected)),
          "same decoded V and omitted high-score row");
    check(near(large.full[0]-2,-2*expected) && near(large.bound[0],3*expected) &&
          near(large.max_identity_residual,0) && near(large.max_bound_excess,0),"identity and range");
    const std::vector<a::Index> all{0,1,2};
    const auto full=a::diagnose(backing,{2,0,0,scores,all,mandatory});
    check(full.omitted_mass==0 && !full.dropped_nonempty && full.full==full.retained &&
          full.max_identity_residual==0 && full.max_bound_excess==0,"full support");
    const auto other=a::diagnose(backing,{2,8,1,scores,kept,mandatory});
    check(near(other.retained[0],7.5L) && other.dropped[0]==9,"correct physical GQA values");
    const auto before=large.full;
    scores.back()=std::numeric_limits<double>::max();
    check(a::diagnose(backing,fixed).full==before,"future score/value are masked");
    scores={1e200,1e200,1e200,nan};
    const auto equal=a::diagnose(backing,fixed);
    check(near(equal.omitted_mass,1.L/3) && near(equal.full[0],4.L/3),"huge common offset");
    const auto offset=std::ldexp(1.0,53);
    scores={offset,offset,offset-80,nan};
    const auto tiny=a::diagnose(backing,fixed);
    const auto small=std::exp(-80.L);
    check(tiny.omitted_mass>0 && std::abs(tiny.omitted_mass/(small/(2+small))-1)<128*eps,
          "positive omitted mass survives even when dense output delta rounds away");
    check(near(tiny.max_identity_residual,0),"tiny-mass roundoff");
    const std::vector<std::vector<a::Index>> malformed{{},{0,3},{0,0,1},{1,0},{1}};
    for (const auto& bad:malformed)
        reject([&] { (void)a::diagnose(backing,{2,0,0,scores,bad,mandatory}); });
    const std::vector<a::Index> mandatory_future{3}, mandatory_current{2};
    reject([&] { (void)a::diagnose(backing,{2,0,0,scores,kept,mandatory_future}); });
    reject([&] { (void)a::diagnose(backing,{2,0,0,scores,kept,mandatory_current}); });
    reject([&] { (void)a::diagnose(backing,{2,8,0,scores,kept,mandatory}); });
    scores.back()=0;
    reject([&] { (void)a::diagnose(backing,{3,0,0,scores,kept,mandatory}); });
    return 0;
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
