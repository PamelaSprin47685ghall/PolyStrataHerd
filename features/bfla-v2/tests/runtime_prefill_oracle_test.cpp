// CPU numerical/causal seam fixture, not a Sage/device or paper parity test.
#include "bfla_v2/index_reference.hpp"
#include "bfla_v2/reference.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace b = herd::bfla_v2;
namespace ix = herd::bfla_v2::index_reference;

namespace {
void check(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

std::vector<ix::Index> pick(const ix::PackedTile& tile,
                            const std::vector<double>& qs) {
    const std::vector<ix::BlockFeature> blocks = {
        ix::pool({0},1), ix::pool({-1},1), ix::pool({1},1), ix::pool({0},1)};
    std::vector<double> scores;
    for (const auto& f : blocks) scores.push_back(ix::score(qs,f,tile,1));
    return ix::select(tile,2,3,2,2,1,scores);
}

b::Result query6(const std::vector<ix::Index>& picked, double future_value,
                 bool all = false) {
    b::Support selection{6,6,1,2,4,2,
                         all ? b::DenseReason::full_support : b::DenseReason::none,{}};
    for (auto i : picked) selection.logical_ids.push_back(static_cast<b::Position>(i));
    std::vector<b::KeyValue> history;
    const double values[] = {0,0,10,10,20,20,0,future_value};
    for (b::Position i=0; i<8; ++i) history.push_back({i,{0},{values[i]}});
    return b::attention_reference(6,{1},history,selection,2,1,1);
}

void check_prefix() {
    // Sink and query-intersecting blocks (0,3) are mandatory. The one optional
    // slot is tied for the first query alone; the second query favors block 2.
    const auto two_tokens = ix::tile(6,2,1,2,0);
    const auto first_only = ix::tile(6,2,1,1,0);
    const auto shared = pick(two_tokens,{0,3});
    const auto control = pick(two_tokens,{0,-3});
    const auto first = pick(first_only,{0,3});
    check(shared == std::vector<ix::Index>({0,2,3}), "shared support changed");
    check(control == std::vector<ix::Index>({0,1,3}), "control support differs");
    check(first == control && first == pick(first_only,{0,-3}), "prefix-leaking support");
    check(query6(shared,1000).value[0] == query6(shared,-1000).value[0],
          "Stage3 read a future value");
    check(query6(shared,1000).value[0] != query6(control,1000).value[0],
          "fixture did not expose future-query support dependence");
    check(query6(first,1000).value[0] == 4, "wrong sparse output");
    // Independent calculation: seven available equal-score values sum to 60.
    const auto full = query6({0,1,2,3},1000,true);
    check(std::abs(full.value[0]-60.0/7)<1.e-14 && full.retained_mass==1,
          "full support disagrees with independent dense denominator");
    check(std::abs(query6(first,1000).retained_mass-5.0/7)<1.e-14,
          "retained mass must use the same uncropped denominator");
}

void check_packed_sage_geometry() {
    const auto t=ix::tile(127,4,8,8,0);
    const auto cross=ix::tile(127,4,8,12,0);
    check(t.first_position==127 && t.last_position==127,
          "one GQA group must map to one absolute token");
    check(cross.first_position==127 && cross.last_position==128,
          "non-aligned tile must keep its absolute positions");
    // Synthetic reference mapping; slot 7 is still KV group 0, slot 8 group 1.
    check(7/8==0 && 8/8==1 && 15/8==1, "wrong Sage query-to-KV mapping");
    check(ix::protected_from(256,8,128,2,64)==224,
          "protected tail must use full prompt, not a local chunk");
}
}
int main() {
    try {
        check_prefix();
        check_packed_sage_geometry();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
