#include "bfla_v2/index_reference.hpp"

#include <iostream>
#include <numeric>

namespace {
using namespace herd::bfla_v2::index_reference;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void near(double a, double b) { check(std::abs(a-b)<1e-12,"index reference mismatch"); }
template<class F> void rejects(F f) {
    try { f(); } catch (const invalid_argument&) { return; }
    throw std::runtime_error("malformed index input accepted");
}

void check_feature() {
    const std::vector<double> heads{1,2,3,4, -4,5,-6,7, 8,9,-10,11};
    auto invrms=[](const std::vector<double>& x, double eps) {
        return 1/std::sqrt(std::inner_product(x.begin(),x.end(),x.begin(),0.0)/x.size()+eps);
    };
    std::vector<double> mean(4);
    for (std::size_t i=0;i<3;++i) {
        const std::vector<double> h(heads.begin()+4*i,heads.begin()+4*(i+1));
        const double rms=invrms(h,1e-6);
        for (std::size_t j=0;j<4;++j) mean[j]+=h[j]*rms/3;
    }
    const std::vector<double> p{(mean[0]+mean[1])/std::sqrt(2.),(mean[2]+mean[3])/std::sqrt(2.)};
    const auto f=feature(heads,3,4,2,1e-6);
    const auto m=invrms(p,1e-6)/std::sqrt(2.);
    near(f[0],m*(p[0]+p[1])); near(f[1],m*(p[0]-p[1]));
    // Independent Sylvester matrix via binary dot parity; no butterfly.
    std::vector<double> x{1,2,3,4,5,6,7,8};
    const auto w=feature(x,1,8,8,1e-6);
    const auto first=invrms(x,1e-6);
    for (auto& j:x) j*=first;
    const auto second=invrms(x,1e-6)/std::sqrt(8.);
    for (unsigned i=0;i<8;++i) {
        double out=0;
        for (unsigned j=0;j<8;++j) {
            auto p=i&j;
            int sign=1;
            for (;p;p&=p-1) sign=-sign;
            out+=sign*x[j];
        }
        near(w[i],out*second);
    }
    check(feature({0,0,0,0},1,4,4,1e-6)==std::vector<double>(4),"zero feature");
    rejects([&]{ feature(heads,3,4,3,1e-6); });
    rejects([&]{ feature(heads,2,4,2,1e-6); });
    rejects([&]{ feature(heads,3,4,2,-1.0); });
}

void check_fp8() {
    // Independent anchors from the E4M3FN field layout, then exhaust the code space.
    near(decode_e4m3fn(0x01),1./512);
    near(decode_e4m3fn(0x07),7./512);
    near(decode_e4m3fn(0x08),1./64);
    near(decode_e4m3fn(0x38),1);
    near(decode_e4m3fn(0x78),256);
    near(decode_e4m3fn(0x7e),448);
    for (int i=0;i<256;++i) {
        if ((i&127)==127) continue;
        check(encode_e4m3fn(decode_e4m3fn(i))==i,"FP8 code round trip");
    }
    for (int i=0;i<126;++i) {
        const auto lower=decode_e4m3fn(i), upper=decode_e4m3fn(i+1);
        const double tie=(lower+upper)/2;
        check(encode_e4m3fn(tie)==(i+(i&1)),"FP8 tie not even");
        check(encode_e4m3fn(-tie)==((i+(i&1))|128),"negative FP8 tie not even");
    }
    check(encode_e4m3fn(1e12)==0x7e,"FP8 saturation");
    rejects([]{ decode_e4m3fn(0x7f); });
    rejects([]{ encode_e4m3fn(std::numeric_limits<double>::infinity()); });
    const auto block=pool({2,-1,4,-3},2);
    check(block.codes==std::vector<std::uint8_t>({0x7e,0xf9}),"quantized pooled block");
    near(block.scale,3./448);
    const auto zero=pool({0,0},2);
    check(zero.codes==std::vector<std::uint8_t>({0,0}),"zero block codes");
    near(zero.scale,1e-6/448);
}

void check_tiles_and_policy() {
    // Split token heads at M=5 and G=3, so rows 5..9 contribute [1,3,1].
    const auto t=tile(19,5,3,5,1);
    check(t.first==5&&t.last==10&&t.first_position==20&&t.last_position==22,"packed membership");
    const auto last=tile(19,4,3,5,2);
    check(last.first==10&&last.last==12&&last.last_position==22,"ragged last tile");
    const BlockFeature k{{0x38,0x38},1};
    const std::vector<double> q{99,99, -1,-1, 1,1, 2,2, 99,99};
    near(score(q,k,t,3),std::log(1+3*std::exp(std::sqrt(2.))+std::exp(2*std::sqrt(2.))));
    rejects([&]{ score(q,k,{0,1,0,0},0); });
    rejects([]{ tile(100,2,6,7,2); });
    // Clamping in token units before rounding differentiates the paper from B0.
    check(quota(66,64,{97,100},1,std::nullopt)==2,"token quota rounded too early");
    check(quota(65,64,{97,100},1,std::nullopt)==1,"token quota rounded too early");
    check(quota(301,64,{1,3},128,256)==2,"k_min floors token budget");
    check(quota(999,64,{1,3},128,256)==4,"k_max caps token budget");
    check(quota(80,64,{1,3},128,256)==2,"visible length caps quota");
    check(protected_from(100,3,13,2,7)==95,"tail partial group should protect all heads");
    check(protected_from(100,3,13,0,7)==100,"zero tail groups");
    check(protected_from(7,3,13,2,7)==0,"short prompt");
    const auto plan=select({0,1,17,18},2,5,2,4,2,{0,9,9,0,0,0,0,0,0,0});
    check(plan==std::vector<Index>({0,6,7,8,9}),
          "mandatory sink or aligned local band");
    // The same pinned tie excludes the higher ID given just one free slot.
    const auto one=select({0,1,17,18},2,6,2,4,2,{0,9,9,0,0,0,0,0,0,0});
    check(one==std::vector<Index>({0,1,6,7,8,9}),"quotas and tie break");
    rejects([]{ select({0,1,17,18},2,4,2,4,2,std::vector<double>(10)); });
}
}

int main() {
    try {
        check_feature(); check_fp8(); check_tiles_and_policy();
        std::cout << "PASS BFLA v2 CPU equation reference and exhaustive finite E4M3FN fixtures\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
