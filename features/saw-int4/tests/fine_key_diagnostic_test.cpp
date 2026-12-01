#include "saw/fine_key_diagnostic.hpp"
#include <iostream>

using namespace herd::saw;
using namespace herd::saw::diagnostic;

namespace {
void require(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template<class Error,class F> void reject(F f) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error("expected error");
}

double squared_error(const DenseRow& a,const DenseRow& b) {
    require(a.size()==b.size(),"wrong geometry");
    double s=0.;
    for (std::size_t i=0;i<a.size();++i) s+=(a[i]-b[i])*(a[i]-b[i]);
    return s;
}

void layout_and_rounding() {
    constexpr std::array<double,4> scale{1.,.125,.5,2.};
    constexpr std::array<std::uint16_t,4> bits{0x3c00,0x3000,0x3800,0x4000};
    static_assert(fine_key_bytes==136);
    DenseRow rotated(fine_key_channels);
    for (std::size_t g=0;g<4;++g) {
        const auto at=g*64;
        rotated[at]=7*scale[g]; rotated[at+1]=-7*scale[g];
        rotated[at+2]=2.5*scale[g]; rotated[at+3]=3.5*scale[g];
        rotated[at+62]=-2.5*scale[g]; rotated[at+63]=-3.5*scale[g];
    }
    const auto raw=wht(rotated,16);
    const auto k=encode_fine_key(raw);
    for (std::size_t g=0;g<4;++g) {
        require(k[g*32]==0x97 && k[g*32+1]==0x42 && k[g*32+31]==0xce,"wrong nibble order or rounding");
        require(k[128+2*g]==(bits[g]&255) && k[129+2*g]==(bits[g]>>8),"wrong FP16 scale");
    }
    const auto recovered=wht(decode(unpack_fine_key(k)),16);
    require(std::abs(squared_error(raw,recovered)-5.265625)<1e-12,"fine reconstruction error unexpectedly large");
    auto malformed=k;
    malformed[0]=0x98;
    reject<std::domain_error>([&]{ fine_key_score(raw,malformed); });
    malformed=k; malformed[128]=0; malformed[129]=0x7c;
    reject<std::domain_error>([&]{ fine_key_score(raw,malformed); });
    reject<std::invalid_argument>([]{ encode_fine_key(DenseRow(128)); });
}

void causal_and_score() {
    DenseRow q(fine_key_channels), k1(q.size()), k2(q.size()), v1(q.size()), v2(q.size());
    // An isolated basis coordinate in different groups checks WHT is
    // orthonormal and scaling is 1/sqrt(256), not 1/sqrt(group).
    q[0]=16.; q[64]=16.;
    k1[0]=1.; k1[64]=.5;
    k2[0]=.25; k2[64]=4.;
    v1[0]=2.;v2[0]=9.;
    auto a=encode_fine_key(k1),b=encode_fine_key(k2),bad=b;
    bad[0]=0x88;
    const double score_a=fine_key_score(q,a),score_b=fine_key_score(q,b);
    require(std::abs(score_a-1.5)<.002 && std::abs(score_b-4.25)<.006,"wrong normalized dot");
    const double expected=(2.+9.*std::exp(score_b-score_a))/(1.+std::exp(score_b-score_a));
    for (auto shard : {1u,2u,256u}) {
        require(attend_fine_key_dense_v(q,{a,b,bad},{v1,v2,{}},{5,8,20},5,shard)[0]==2.,
                "future value influences self");
        require(std::abs(attend_fine_key_dense_v(q,{a,b,bad},{v1,v2,{}},{5,8,20},8,shard)[0]-expected)<1e-12,
                "incorrect weighted sum or sharding");
    }
    reject<std::invalid_argument>([&]{ attend_fine_key_dense_v(q,{a,b},{v1,v2},{5,5},5); });
    reject<std::domain_error>([&]{ attend_fine_key_dense_v(q,{a,bad},{v1,v2},{5,8},8); });
}

void controlled_dynamic_range() {
    constexpr std::array<double,4> level{4.,.9,.14,.021};
    DenseRow rotated(fine_key_channels);
    for (std::size_t i=0;i<rotated.size();++i)
        rotated[i]=level[i/64]*static_cast<double>(int((i*31+7)%41)-20)/20.;
    const auto raw=wht(rotated,16);
    const auto coarse=encode_key(raw,{16,256,Scale::f16});
    const auto fine=encode_fine_key(raw);
    const auto out_coarse=decode(coarse),out_fine=decode(unpack_fine_key(fine));
    const double ec=squared_error(rotated,out_coarse),ef=squared_error(rotated,out_fine);
    require(ef<.70*ec,"heterogeneous deterministic fixture did not benefit");
    std::cout<<"synthetic rotated K SSE: G256="<<ec<<" G64="<<ef<<"\n";
}
}  // namespace

int main() {
    try { layout_and_rounding(); causal_and_score(); controlled_dynamic_range(); }
    catch (const std::exception& failure) { std::cerr<<failure.what()<<'\n'; return 1; }
}
