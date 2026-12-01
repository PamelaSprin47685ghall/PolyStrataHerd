#include "detached_codec_matrix.hpp"
#include <array>
#include <iostream>

namespace lp=herd::leapquant;
namespace c=lp::private_codec;
#define CHECK(x) do { if (!(x)) { std::cerr<<__LINE__<<": " #x "\n"; return 1; } } while(false)
int main() {
    const lp::Vector native{13,1,-30, 2,0.1,20, -1,7,10};
    const lp::Vector logical{13,2,-1, 1,0.1,7, -30,20,10};
    std::array<float,9> a{};
    for(std::size_t i=0;i<a.size();++i) a[i]=static_cast<float>(native[i]);
    auto known=logical; known[4]=static_cast<double>(a[4]);
    const auto expected=lp::Boundary::encode(lp::Matrix(3,3,known),1,true).materialize();
    const auto wrong=lp::Boundary::encode(lp::Matrix(3,3,lp::Vector(a.begin(),a.end())),1,true).materialize();
    const auto got=c::pair_matrix_head(a.data(),a.size(),3,1,true);
    bool transpose_matters=false;
    double peak=0, l2=0;
    for(std::size_t k=0;k<3;++k) for(std::size_t v=0;v<3;++v) {
        const auto ix=v*3+k;
        const auto x=got.native[ix];
        CHECK(x==static_cast<float>(expected.values()[k*3+v]));
        transpose_matters |= x!=static_cast<float>(wrong.values()[ix]);
        const auto e=std::abs(static_cast<double>(x)-a[ix]);
        peak=std::max(peak,e); l2=std::hypot(l2,e);
    }
    CHECK(transpose_matters && got.factor_rank==1 && got.max_abs==peak && std::abs(got.l2-l2)<1e-12);
    a[7]=std::numeric_limits<float>::quiet_NaN();
    try { (void)c::pair_matrix_head(a.data(),a.size(),3,1,true); }
    catch(const std::domain_error&) { return 0; }
    return 1;
}
