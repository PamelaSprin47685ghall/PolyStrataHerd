#include "herd_kv/contract.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x << '\n'; return EXIT_FAILURE; } } while (false)
int main() {
    using namespace herd::kv;
    const SeqKey a{1, 2, 0}, b{1, 3, 0};
    SequenceLedger s(a, 1, 16), independent(b, 1, 16);
    Lease old{}, work{}, other{};
    CHECK(s.reserve(s.epoch(), 0, old) == Status::invalid);
    CHECK(s.reserve(s.epoch(), 17, old) == Status::limit);
    CHECK(s.reserve(s.epoch(), 8, old) == Status::ok);
    CHECK(s.reserve(s.epoch(), 1, work) == Status::busy);
    CHECK(s.commit(old, 1) == Status::unvalidated);
    CHECK(s.discard(old, false) == Status::ok);
    CHECK(s.reserve(s.epoch(), 8, work) == Status::ok);
    CHECK(s.validate(old, 8) == Status::stale);
    CHECK(independent.reserve(independent.epoch(), 8, other) == Status::ok);
    CHECK(s.validate(other, 4) == Status::stale);
    auto mutated = work;
    mutated.reserved.count = 9;
    CHECK(s.validate(mutated, 4) == Status::stale);
    CHECK(s.validate(work, 5) == Status::ok);
    CHECK(s.validate(work, 4) == Status::invalid);
    CHECK(s.commit(work, 6) == Status::unvalidated);
    CHECK(s.commit(work, 3) == Status::ok);
    CHECK(s.epoch().committed == 3 && independent.epoch().committed == 0);
    CHECK(s.reserve(work.base, 3, old) == Status::stale);

    const std::byte buffer[48]{};
    ReadPlane p{buffer, sizeof(buffer), 16, 8, 8, 2, Format::saw_s4_fp16,
                Domain::rotated_k, {0, 3}, a, s.epoch()};
    const auto check = [&](const ReadPlane& plane) {
        return validate_plane(plane, a, s.epoch(), Format::saw_s4_fp16, Domain::rotated_k);
    };
    CHECK(check(p) == Status::ok);
    p.size--;
    CHECK(check(p) == Status::invalid);
    p.size++;
    p.range.count++;
    CHECK(check(p) == Status::limit);
    p.range.count--;
    p.domain = Domain::post_rope_k;
    CHECK(check(p) == Status::unsupported);
    p.domain = Domain::rotated_k;
    p.seq = b;
    CHECK(check(p) == Status::stale);
    p.seq = a;
    p.row_stride = std::numeric_limits<std::size_t>::max();
    CHECK(check(p) == Status::overflow);

    CHECK(s.reserve(s.epoch(), 8, work) == Status::ok);
    CHECK(s.discard(work, true) == Status::ok);
    CHECK(s.poisoned() && s.epoch().committed == 3);
    CHECK(s.reserve(s.epoch(), 1, work) == Status::poisoned);
    CHECK(check(p) == Status::stale); // epoch revocation, not only range checks

    p.row_stride = 16;
    p.epoch = s.epoch();
    CHECK(s.read(p, Format::saw_s4_fp16, Domain::rotated_k) == Status::poisoned);

    std::mt19937 rng(20261129);
    SequenceLedger replay({2, 1, 0}, 3, 8192);
    std::uint64_t committed = 0, revision = 0;
    Lease previous{};
    for (int i=0; i<512; ++i) {
        Lease candidate{};
        const std::uint64_t count = 1 + rng() % 16;
        const std::uint64_t kept = rng() % (count + 1);
        CHECK(replay.reserve(replay.epoch(), count, candidate) == Status::ok);
        CHECK(replay.validate(previous, 1) == Status::stale);
        CHECK(candidate.reserved.first == committed);
        if (kept > 0) {
            CHECK(replay.validate(candidate, count) == Status::ok);
            CHECK(replay.commit(candidate, kept) == Status::ok);
            committed += kept;
            ++revision;
        } else {
            CHECK(replay.discard(candidate, false) == Status::ok);
        }
        CHECK(replay.epoch().committed == committed && replay.epoch().revision == revision);
        previous = candidate;
    }

    // Exercise the numeric endpoint without allocating the logical cache.
    const auto u64max = std::numeric_limits<std::uint64_t>::max();
    const auto sizemax = std::numeric_limits<std::size_t>::max();
    const SeqKey edge_key{4, 1, 0};
    SequenceLedger edge(edge_key, 1, u64max);
    Lease edge_lease{};
    CHECK(edge.reserve(edge.epoch(), u64max - 1, edge_lease) == Status::ok);
    CHECK(edge.validate(edge_lease, u64max - 1) == Status::ok);
    CHECK(edge.commit(edge_lease, u64max - 1) == Status::ok);
    CHECK(edge.epoch().committed == u64max - 1);
    CHECK(edge.reserve(edge.epoch(), 2, edge_lease) == Status::overflow);
    CHECK(edge.reserve(edge.epoch(), 1, edge_lease) == Status::ok);
    ReadPlane last{buffer, sizeof(buffer), 16, 8, 8, 2, Format::saw_s4_fp16,
                   Domain::rotated_k, {u64max - 1, 1}, edge_key, edge.epoch()};
    const auto edge_read = [&] {
        return edge.read(last, Format::saw_s4_fp16, Domain::rotated_k);
    };
    CHECK(edge_read() == Status::limit);
    CHECK(edge.validate(edge_lease, 1) == Status::ok);
    CHECK(edge_read() == Status::limit);
    CHECK(edge.commit(edge_lease, 1) == Status::ok);
    CHECK(edge.epoch().committed == u64max && edge_read() == Status::stale);
    last.epoch = edge.epoch();
    CHECK(edge_read() == Status::ok);
    last.range.count = 2;
    CHECK(edge_read() == Status::overflow); // End wraps, even though buffer fits.
    last.range = {u64max - 2, 2};
    last.row_stride = sizemax;
    CHECK(edge_read() == Status::overflow); // Last row extent wraps.
    last.row_stride = 16;
    last.head_stride = sizemax;
    CHECK(edge_read() == Status::overflow); // Last head extent wraps.
    last.head_stride = 8;
    last.size = 31;
    CHECK(edge_read() == Status::invalid);
    last.size = 32;
    CHECK(edge_read() == Status::ok);

    Digest d{};
    ArchiveIdentity none{1, 0, d, d, d, d, d, d, d, d, d};
    CHECK(!compatible(none, none));
    d[0] = 1;
    ArchiveIdentity id{1, 0, d, d, d, d, d, d, d, d, d};
    CHECK(compatible(id, id));
    auto wrong_rope = id;
    wrong_rope.rope[31] = 1;
    CHECK(!compatible(wrong_rope, id));
    auto wrong_policy = id;
    wrong_policy.policy[4] = 1;
    CHECK(!compatible(wrong_policy, id));
    auto wrong_prefix = id;
    ++wrong_prefix.prefix_tokens;
    CHECK(!compatible(wrong_prefix, id));
    wrong_prefix.prefix_tokens = id.prefix_tokens;
    wrong_prefix.prefix[0] = 2;
    CHECK(!compatible(wrong_prefix, id));
    return EXIT_SUCCESS;
}
