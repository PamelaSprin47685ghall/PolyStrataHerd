#include "herd_kv/long_g64_tiled_read.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace g = herd::kv::long_g64;
namespace k = herd::kv;
using k::Status;
#define CHECK(... ) do { if (!(__VA_ARGS__)) throw std::logic_error(#__VA_ARGS__); } while (false)

static void commit(k::SequenceLedger& ledger, std::uint64_t n) {
    k::Lease l{};
    CHECK(ledger.reserve(ledger.epoch(), n, l) == Status::ok);
    CHECK(ledger.validate(l, n) == Status::ok);
    CHECK(ledger.commit(l, n) == Status::ok);
}

int main() try {
    std::optional<g::Layout> layout, large;
    CHECK(g::Layout::make(8192, std::numeric_limits<std::size_t>::max(), layout) == Status::ok);
    CHECK(g::Layout::make(524288, std::numeric_limits<std::size_t>::max(), large) == Status::ok);
    std::optional<g::TiledRead> plan;
    CHECK(g::TiledRead::make(0, 0, plan) == Status::limit);
    CHECK(g::TiledRead::make(g::TiledRead::max_tile_rows + 1, SIZE_MAX, plan) == Status::limit);
    CHECK(g::TiledRead::make(3, SIZE_MAX, plan) == Status::ok);
    const auto payload = plan->scratch_payload_bytes();
    CHECK(plan->workspace_floats() == 3 * 2 * 256);
    CHECK(g::TiledRead::make(3, payload - 1, plan) == Status::limit);
    CHECK(g::TiledRead::make(3, payload, plan) == Status::ok);

    const k::SeqKey seq{1, 5, 0};
    k::SequenceLedger ledger(seq, 1, layout->rows());
    commit(ledger, 24);
    k::Lease pending{};
    CHECK(ledger.reserve(ledger.epoch(), 5, pending) == Status::ok);
    CHECK(ledger.validate(pending, 5) == Status::ok);
    auto e = ledger.epoch();
    std::vector<float> ws(plan->workspace_floats());
    g::TiledVector q{}, out{}, untouched;
    untouched.fill(-987.5f);
    out = untouched;
    q[0] = 16;
    std::vector<k::Range> visited;
    auto load = [&](const g::ReadTile& tile, float* key, float* val) {
        CHECK(tile.layer == 39 && tile.kv_head == 1);
        CHECK(tile.rows.first + tile.rows.count <= 8);
        CHECK(tile.planes.at(0).count == tile.rows.count);
        CHECK(tile.planes.at(2).stride == 512);
        visited.push_back(tile.rows);
        std::fill_n(key, tile.rows.count * 256, 0.f);
        for (std::size_t r = 0; r < tile.rows.count; ++r) {
            const auto p = r + tile.rows.first;
            key[r * 256] = static_cast<float>(p) * .125f;
            for (std::size_t c = 0; c < 256; ++c)
                val[r * 256 + c] = static_cast<float>(p * 2 + c) * .03125f;
        }
        return Status::ok;
    };
    CHECK(plan->attend(*layout, ledger, seq, e, 39, 15, 7, q, ws.data(), ws.size(), out, load)
          == Status::ok);
    CHECK(visited.size() == 3);
    CHECK(visited[0].first == 0 && visited[0].count == 3);
    CHECK(visited[1].first == 3 && visited[1].count == 3);
    CHECK(visited[2].first == 6 && visited[2].count == 2);
    for (std::size_t c = 0; c < 256; ++c) {
        double weight = 0, sum = 0;
        for (unsigned p = 0; p < 8; ++p) {
            const double scaled = std::exp((static_cast<double>(p)-7.0)*.125);
            weight += scaled;
            sum += scaled * (2*p+c)*.03125;
        }
        CHECK(std::abs(out[c] - sum / weight) < 6e-7);
    }
    visited.clear();
    out = untouched;
    CHECK(plan->attend(*layout, ledger, seq, e, 39, 15, 24, q, ws.data(), ws.size(), out, load)
          == Status::limit); // validated pending is not ordinary visibility.
    CHECK(plan->attend(*layout, ledger, seq, e, 39, 15, 7, q, ws.data(), ws.size()-1, out, load)
          == Status::invalid);
    CHECK(plan->attend(*layout, ledger, seq, e, 38, 15, 7, q, ws.data(), ws.size(), out, load)
          == Status::invalid);
    CHECK(visited.empty() && out == untouched);
    auto incomplete = [](const g::ReadTile&, float*, float*) { return Status::ok; };
    CHECK(plan->attend(*layout, ledger, seq, e, 39, 15, 7, q, ws.data(), ws.size(), out, incomplete)
          == Status::invalid);
    CHECK(out == untouched);
    auto error_after_tile = [&](const g::ReadTile& t, float* a, float* b) {
        return t.rows.first ? Status::poisoned : load(t,a,b);
    };
    CHECK(plan->attend(*layout, ledger, seq, e, 39, 15, 7, q, ws.data(), ws.size(), out, error_after_tile)
          == Status::poisoned);
    CHECK(out == untouched);
    auto stale_during_load = [&](const g::ReadTile& t, float* a, float* b) {
        CHECK(ledger.commit(pending, 5) == Status::ok);
        return load(t,a,b);
    };
    CHECK(plan->attend(*layout, ledger, seq, e, 39, 15, 7, q, ws.data(), ws.size(), out, stale_during_load)
          == Status::stale);
    CHECK(out == untouched);

    k::SequenceLedger huge(seq, 1, large->rows());
    commit(huge, large->rows());
    auto early_exit = [](const g::ReadTile& t, float*, float*) {
        CHECK(t.rows.first == 0 && t.rows.count == 3 && t.kv_head == 0);
        return Status::unvalidated;
    };
    CHECK(plan->attend(*large, huge, seq, huge.epoch(), 3, 0, large->rows()-1,
                      q, ws.data(), ws.size(), out, early_exit) == Status::unvalidated);
    CHECK(out == untouched && plan->scratch_payload_bytes() == payload);

    q[0] = std::numeric_limits<float>::max();
    auto dramatic = [](const g::ReadTile& t, float* a, float* b) {
        for (std::size_t r = 0; r < t.rows.count; ++r) {
            bool wins = t.rows.first + r == 3;
            std::fill_n(a + r*256, 256, 0.0f);
            a[r*256] = wins ? std::numeric_limits<float>::max() : -std::numeric_limits<float>::max();
            std::fill_n(b + r*256, 256, wins ? 42.0f : -42.0f);
        }
        return Status::ok;
    };
    CHECK(plan->attend(*large, huge, seq, huge.epoch(), 3, 7, 7,
                      q, ws.data(), ws.size(), out, dramatic) == Status::ok);
    for (auto v : out) CHECK(v == 42);
    // Zero scores make visibility, rather than floating-point accuracy, decisive.
    CHECK(g::TiledRead::make(2, SIZE_MAX, plan) == Status::ok);
    ws.resize(plan->workspace_floats());
    q.fill(0);
    k::SequenceLedger tx(seq, 1, layout->rows());
    commit(tx, 2);
    const auto base = tx.epoch();
    k::Lease lease{};
    CHECK(tx.reserve(base, 3, lease) == Status::ok);
    std::optional<g::TiledRead::PreparedView> view;
    CHECK(plan->prepare_view(tx, lease, view) == Status::unvalidated && !view);
    CHECK(tx.validate(lease, 2) == Status::ok);
    auto forged = lease;
    ++forged.reserved.count;
    CHECK(plan->prepare_view(tx, forged, view) == Status::stale && !view);
    CHECK(plan->prepare_view(tx, lease, view) == Status::ok && view);
    CHECK(tx.validate(lease, 3) == Status::ok); // Does not widen an existing view.
    const float toy[]{1, 3, 9, 17, 101};
    std::uint64_t want_end = 2, seen_end = 0;
    auto toy_load = [&](const g::ReadTile& t, float* key, float* val) {
        CHECK(seen_end == t.rows.first && t.rows.count <= 2);
        seen_end += t.rows.count;
        CHECK(seen_end <= want_end);
        std::fill_n(key, t.rows.count * 256, 0.f);
        for (std::size_t i=0; i<t.rows.count; ++i)
            std::fill_n(val+i*256, 256, toy[t.rows.first+i]);
        return Status::ok;
    };
    auto ordinary = [&](std::uint64_t pos) {
        seen_end = 0;
        return plan->attend(*layout, tx, seq, tx.epoch(), 3, 0, pos,
                            q, ws.data(), ws.size(), out, toy_load);
    };
    auto prepared = [&](const k::SequenceLedger& l, std::uint64_t pos) {
        seen_end = 0;
        return plan->attend_prepared(*layout, l, *view, 3, 0, pos,
                                     q, ws.data(), ws.size(), out, toy_load);
    };
    CHECK(ordinary(1) == Status::ok && out[0] == 2 && seen_end == 2);
    out = untouched;
    CHECK(ordinary(2) == Status::limit && out == untouched && !seen_end);
    CHECK(prepared(tx, 1) == Status::limit && out == untouched && !seen_end);
    CHECK(prepared(tx, 4) == Status::limit && out == untouched && !seen_end);
    k::SequenceLedger other(seq, 1, layout->rows());
    commit(other, 2);
    k::Lease other_lease{};
    CHECK(other.reserve(other.epoch(), 3, other_lease) == Status::ok);
    CHECK(other.validate(other_lease, 3) == Status::ok);
    CHECK(prepared(other, 2) == Status::stale && out == untouched && !seen_end);
    want_end = 3;
    CHECK(prepared(tx, 2) == Status::ok && out[0] == 13.f/3.f && seen_end == 3);
    want_end = 4;
    CHECK(prepared(tx, 3) == Status::ok && out[0] == 7.5f && seen_end == 4);
    out = untouched;
    seen_end = 0;
    auto commit_during_read = [&](const g::ReadTile& t, float* key, float* val) {
        CHECK(tx.commit(lease, 2) == Status::ok);
        return toy_load(t, key, val);
    };
    CHECK(plan->attend_prepared(*layout, tx, *view, 3, 0, 3, q, ws.data(), ws.size(),
                                out, commit_during_read) == Status::stale);
    CHECK(out == untouched && seen_end == 2);
    CHECK(prepared(tx, 3) == Status::stale && !seen_end);
    CHECK(ordinary(3) == Status::ok && out[0] == 7.5f && seen_end == 4);
    out = untouched;
    CHECK(ordinary(4) == Status::limit && out == untouched && !seen_end);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
