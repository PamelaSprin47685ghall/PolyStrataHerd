#include "hachiware/reference.hpp"

#include <cstdlib>
#include <iostream>
#include <vector>

namespace h = herd::hachiware;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; std::abort(); } } while (false)

namespace {

// Build two-token, four-channel head rows with a distinct finite base value.
h::HeadRows make_head(h::HeadId id, double base) {
    h::HeadRows rows{id, 4, {0, 1}, {}, {}};
    for (std::size_t t = 0; t < 2; ++t) {
        for (std::size_t c = 0; c < 4; ++c) {
            rows.keys.push_back(base + static_cast<double>(t * 4 + c));
            rows.values.push_back(-base - static_cast<double>(t * 4 + c));
        }
    }
    return rows;
}

} // namespace

int main() {
    // Three physical heads in one bank: {39,0}, {39,1} (same layer, sibling
    // groups) and {3,1} (a different layer sharing kv_head 1). Publication
    // keeps the generation fixed and advances only the epoch.
    const auto h39_0 = make_head({39, 0}, 1.0);
    const auto h39_1 = make_head({39, 1}, 100.0);
    const auto h3_1 = make_head({3, 1}, 500.0);

    const h::ActiveBank bank0{0, 0, 2, {h39_0, h39_1, h3_1}};
    h::ActiveBanks banks(bank0);
    const auto captured = banks.acquire();

    // Replacing {39,0} must leave sibling {39,1} and cross-layer {3,1}
    // byte-for-byte exact.
    auto h39_0_scaled = h39_0;
    for (auto& x : h39_0_scaled.keys) x *= 10.0;
    const h::ActiveBank bank1{0, 1, 2, {h39_0_scaled, h39_1, h3_1}};
    CHECK(banks.publish(captured, bank1, h::CommittedBoundary{0, 1, 2}));
    const auto after1 = banks.acquire();
    CHECK(after1);
    CHECK(after1->generation == 0 && after1->epoch == 1);
    CHECK(after1->heads[0].keys == h39_0_scaled.keys);
    CHECK(after1->heads[1].keys == h39_1.keys); // sibling group untouched
    CHECK(after1->heads[1].values == h39_1.values);
    CHECK(after1->heads[2].keys == h3_1.keys);  // cross-layer untouched
    CHECK(after1->heads[2].values == h3_1.values);

    // A stale publication (captured no longer current) must fail and leave
    // the committed bank unchanged.
    const h::ActiveBank stale_next{0, 1, 2, {h39_0_scaled, h39_1, h3_1}};
    CHECK(!banks.publish(captured, stale_next, h::CommittedBoundary{0, 1, 2}));
    CHECK(banks.acquire() == after1);

    // Replacing cross-layer {3,1} must leave both {39,0} and {39,1} exact.
    auto h3_1_shifted = h3_1;
    for (auto& x : h3_1_shifted.values) x += 1.0;
    const h::ActiveBank bank2{0, 2, 2, {h39_0_scaled, h39_1, h3_1_shifted}};
    CHECK(banks.publish(after1, bank2, h::CommittedBoundary{0, 2, 2}));
    const auto after2 = banks.acquire();
    CHECK(after2);
    CHECK(after2->epoch == 2);
    CHECK(after2->heads[0].keys == h39_0_scaled.keys);
    CHECK(after2->heads[1].keys == h39_1.keys);
    CHECK(after2->heads[1].values == h39_1.values);
    CHECK(after2->heads[2].values == h3_1_shifted.values);

    // A structural change (dropping a head) is rejected outright and leaves
    // the bank unchanged.
    const h::ActiveBank bad_next{0, 3, 2, {h39_0_scaled, h39_1}};
    CHECK(!banks.publish(after2, bad_next, h::CommittedBoundary{0, 3, 2}));
    CHECK(banks.acquire() == after2);

    std::cout << "HACHI_SIBLING_ISOLATION_PASS heads=3 epoch=" << after2->epoch << "\n";
}
