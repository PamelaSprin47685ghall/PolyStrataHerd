#include "../private/full_head_mixed_output.hpp"
#include "../private/softmax_tv_bound.hpp"
#include <iostream>

namespace s=herd::hachiware::sage;
namespace g=s::row_gram;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)

int main() {
    g::MixedInput exact{}, reduced{};
    exact.positions={0,1};
    exact.scores={0,4};
    exact.values[255]=exact.values[g::width+255]=5;
    exact.values[7]=-1;
    exact.values[g::width+7]=1;
    // The two value columns are orthogonal and their squared norms are
    // 50 and 2. The best rank-one approximation keeps only channel 255.
    g::Fit fit;
    CHECK(g::detail::solve(exact.values,2,1,fit)==g::Result::ok);
    for(std::size_t i=0;i<2;++i) {
        CHECK(std::abs(fit.u[i*g::max_rows]*fit.thin[255]-5)<1e-12);
        CHECK(std::abs(fit.u[i*g::max_rows]*fit.thin[7])<1e-12);
    }
    reduced=exact;
    reduced.values[7]=reduced.values[g::width+7]=0;
    const s::CoordinateRow observed[]={{0,0,5},{1,4,5}};
    const auto scoped=s::softmax_tv_coordinate_bound({observed,2},{observed,2},1,1,1);
    CHECK(scoped && scoped->tv==0 && scoped->max_value_error==0 && scoped->attention_error==0);
    auto full=g::compare_mixed_head(exact,reduced,2,1,1);
    CHECK(full && full->observed_weight_tv==0 && full->first_max_channel==7);
    CHECK(std::abs(full->max_abs-std::tanh(2.L))<1e-15 && full->max_abs==full->l2);
    reduced.positions[1]=2;
    CHECK(!g::compare_mixed_head(exact,reduced,2,1,1));
    reduced=exact;
    reduced.values[4]=std::numeric_limits<double>::infinity(); // not selected
    CHECK(!g::compare_mixed_head(exact,reduced,2,1,1));
    full=g::compare_mixed_head(exact,exact,2,1,1);
    CHECK(full && !full->first_max_channel && full->max_abs==0 && full->l2==0);
}
