#include "../private/softmax_tv_bound.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)
namespace s=herd::hachiware::sage;

template<std::size_t N>
std::array<long double,N> stable_probs(const std::array<s::CoordinateRow,N>& rows,double scale) {
    constexpr auto mask=N;
    std::array<long double,mask> prob{};
    const auto m=std::max_element(rows.begin(),rows.end(),[](const auto& a,const auto& b) {
        return a.unscaled_score<b.unscaled_score;
    })->unscaled_score;
    long double sum=0;
    for(std::size_t i=0;i<N;++i) {
        prob[i]=std::exp(static_cast<long double>(scale)*(static_cast<long double>(rows[i].unscaled_score)-m));
        sum+=prob[i];
    }
    for(auto& p:prob) p/=sum;
    return prob;
}
int main() {
    const double l2=std::log(2.);
    const std::array<s::CoordinateRow,2> p{{{0,l2,0},{3,0,3}}}, q{{{0,0,0},{3,l2,3}}};
    const auto calc=[&](const auto& a,const auto& b,double sa=1.,double sb=1.) {
        return s::softmax_tv_coordinate_bound({a.data(),a.size()},{b.data(),b.size()},3,sa,sb);
    };
    const auto measured=[&](const auto& a,const auto& b,double scale) {
        const auto pa=stable_probs(a,scale), pb=stable_probs(b,scale);
        long double tv=0,ya=0,yb=0;
        for(std::size_t i=0;i<a.size();++i) {
            tv+=std::abs(pa[i]-pb[i])/2;
            ya+=pa[i]*a[i].value; yb+=pb[i]*b[i].value;
        }
        return std::array<long double,2>{tv,std::abs(ya-yb)};
    };
    const auto sharp=calc(p,q);
    const auto observe=measured(p,q,1);
    CHECK(sharp && std::abs(sharp->tv-1.L/3)<1e-15);
    CHECK(std::abs(sharp->attention_error-1.L)<1e-15);
    CHECK(std::abs(observe[0]-sharp->tv)<1e-15 && std::abs(observe[1]-sharp->attention_error)<1e-15);
    auto perturbed=q; for(auto& x:perturbed) x.value+=0.25;
    const auto add=calc(p,perturbed);
    CHECK(add && add->max_value_error==0.25L &&
          std::abs(add->attention_error-measured(p,perturbed,1)[1])<1e-15);
    auto common=p;
    common[0].unscaled_score=901.; common[1].unscaled_score=900.;
    auto base=p; base[0].unscaled_score=1.;
    const auto unchanged=calc(base,common);
    CHECK(unchanged && unchanged->tv==0 && unchanged->attention_error==0);
    base[0].value=base[1].value=2.;
    common=base; common[0].unscaled_score=0; common[1].unscaled_score=1;
    const auto constant_v=calc(base,common);
    CHECK(constant_v && constant_v->tv>0 && constant_v->attention_error==0);

    // Stable at very large opposite finite scores, without exponentiating them.
    const double extreme=std::numeric_limits<double>::max();
    auto giant_shift=p;
    giant_shift[0].unscaled_score=giant_shift[1].unscaled_score=extreme;
    auto small_gap=p; small_gap[0].unscaled_score=1.;
    const auto centered=calc(small_gap,giant_shift);
    CHECK(centered && std::abs(centered->tv-std::tanh(0.25L))<1e-15);
    auto lo=p, hi=q;
    lo[0].unscaled_score=extreme; lo[1].unscaled_score=-extreme;
    hi[0].unscaled_score=-extreme; hi[1].unscaled_score=extreme;
    const auto saturates=calc(lo,hi);
    CHECK(saturates && saturates->tv==1 && saturates->attention_error==3);
    // At a scale which cannot be represented on a double-wide long double,
    // rejection is acceptable. Wider long doubles must remain finite.
    const auto giant_scale=calc(lo,hi,extreme,extreme);
    if (giant_scale) CHECK(giant_scale->tv==1 && std::isfinite(giant_scale->attention_error));

    const std::array<s::CoordinateRow,3> three_a{{{0,1042,5},{1,1043,-2},{2,1044,1}}};
    const std::array<s::CoordinateRow,3> three_b{{{0,-899,5.3},{1,-898,-2.2},{2,-896,2}}};
    for (double scale: {0.003,1.,4.}) {
        const auto b=calc(three_a,three_b,scale,scale);
        const auto m=measured(three_a,three_b,scale);
        CHECK(b && m[0]<=b->tv+1e-15 && m[1]<=b->attention_error+1e-15);
    }

    auto malformed=q; malformed[1].position=2;
    CHECK(!calc(p,malformed));
    malformed=q; malformed[1].position=p[0].position;
    auto same_duplicate=p; same_duplicate[1].position=p[0].position;
    CHECK(!calc(same_duplicate,malformed));
    malformed=q; malformed[1].position=4;
    auto future=p; future[1].position=4;
    CHECK(!calc(future,malformed));
    malformed=q; malformed[1].unscaled_score=std::numeric_limits<double>::quiet_NaN();
    CHECK(!calc(p,malformed));
    malformed=q; malformed[1].value=std::numeric_limits<double>::infinity();
    CHECK(!calc(p,malformed));
    CHECK(!calc(p,q,1.,2.) && !calc(p,q,0.,0.) &&
          !calc(p,q,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity()));
    CHECK(!s::softmax_tv_coordinate_bound({p.data(),0},{q.data(),0},3,1.,1.));
    CHECK(!s::softmax_tv_coordinate_bound({p.data(),2},{q.data(),1},3,1.,1.));
}
