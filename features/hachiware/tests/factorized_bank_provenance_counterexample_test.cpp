// Counterexample, not an admission test for untrusted ActiveBank payloads.
#include "hachiware/reference.hpp"
#include <cmath>
#include <iostream>

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)
namespace h=herd::hachiware;

int main() {
    constexpr h::TokenId row=2;
    constexpr h::HeadId id{3,0};
    constexpr std::uint64_t committed=3;
    const auto absolute_rope=[](h::TokenId pos,std::vector<double>& k) {
        const auto a=k[0], b=k[1], angle=static_cast<double>(pos);
        k[0]=a*std::cos(angle)-b*std::sin(angle);
        k[1]=a*std::sin(angle)+b*std::cos(angle);
    };
    const auto materialize=[&](double k,double v) {
        const h::Matrix keys{1,2,{k,0.}}, values{1,2,{v,0.}};
        const auto factors=h::factorize_kv(keys,values,2,1,1);
        // At this interface the declared factor-row index is an independent
        // caller-provided value and cannot authenticate matrix provenance.
        return h::reconstruct_active(factors,id,0,{row},{row},committed,absolute_rope);
    };
    const auto accepted=materialize(2.,7.);
    const auto relabeled=materialize(3.,99.);
    CHECK(accepted.head==relabeled.head && accepted.channels==relabeled.channels);
    CHECK(accepted.positions==relabeled.positions && accepted.positions.front()<committed);
    CHECK(std::isfinite(relabeled.keys[0]) && std::isfinite(relabeled.values[0]));
    CHECK(std::abs(relabeled.keys[0]-3.*std::cos(2.))<1.e-12);
    CHECK(std::abs(relabeled.keys[1]-3.*std::sin(2.))<1.e-12);
    // With one retained position normalized softmax weight is exactly 1.
    // Wrong capture provenance affects the output despite rank-1 exact fit
    // on the supplied matrix and correct absolute position rotation.
    CHECK(std::abs(accepted.values[0]-7.)<1.e-12);
    CHECK(std::abs(relabeled.values[0]-99.)<1.e-12);
}
