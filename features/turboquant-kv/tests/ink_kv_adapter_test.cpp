#include "ink_kv_adapter.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
int main() {
    using namespace herd::kv;
    using namespace herd::ink_kv;
    Identity a{{1, 2, 0}, {}, {}, 7};
    a.model[0] = 4; a.image[0] = 3;
    auto picture = a; picture.image[0] = 9;
    auto sequence = a; sequence.sequence.sequence_generation++;
    // An upper-core layer repeats on each pass at distinct slot_of indices.
    const auto slot_of = [](int il, int pass) { return pass ? 12 + (pass - 1) * 2 + il - 4 : il; };
    VisitLedgers visits;
    const auto v0 = unsigned(slot_of(4, 0)), v1 = unsigned(slot_of(4, 1)), v2 = unsigned(slot_of(4, 2));
    assert(visits.create(a, v0, 100) == Status::ok);
    assert(visits.create(a, v1, 100) == Status::ok);
    assert(visits.create(a, v2, 100) == Status::ok);
    assert(visits.create(sequence, v0, 100) == Status::ok);
    auto* l0 = visits.get(a, v0); auto* l1 = visits.get(a, v1);
    assert(l0 && l1 && l0 != l1 && !visits.get(picture, v0));
    Lease lease{};
    assert(l0->reserve(l0->epoch(), 5, lease) == Status::ok);
    assert(l0->validate(lease, 5) == Status::ok);
    assert(l0->commit(lease, 2) == Status::ok);
    assert(l0->epoch().committed == 2 && l1->epoch().committed == 0);
    assert(l0->reserve(l0->epoch(), 3, lease) == Status::ok);
    assert(l0->discard(lease, false) == Status::ok);
    assert(l0->epoch().committed == 2 && visits.get(sequence, v0)->epoch().committed == 0);
    visits.erase(picture, v0);
    assert(visits.get(a, v0) == l0);
    visits.erase(a, v0);
    assert(!visits.get(a, v0) && visits.get(a, v1));
    std::puts("PASS: Inkling visit, sequence, image identities and partial commit/rollback");
}
