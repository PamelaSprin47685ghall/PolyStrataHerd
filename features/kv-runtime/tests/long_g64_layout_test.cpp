#include "herd_kv/long_g64_layout.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>

using namespace herd::kv;
using long_g64::Layout;

#define CHECK(x) do { if (!(x)) { std::cerr << "line " << __LINE__ << ": " #x "\n"; std::abort(); } } while (0)

int main() {
    using P = Layout::Plane;
    constexpr std::size_t mib = 1024 * 1024;
    constexpr auto biggest = std::numeric_limits<std::uint64_t>::max();
    Layout::Slice s{};
    std::optional<Layout> layout;
    CHECK(Layout::make(biggest, 0, layout) == Status::limit && !layout);
    CHECK(Layout::make(8191, 0, layout) == Status::limit && !layout);
    CHECK(Layout::make(8192, 63 * mib, layout) == Status::limit && !layout);
    CHECK(Layout::make(8192, 64 * mib, layout) == Status::ok && layout);
    CHECK(layout->arena_bytes() == 63 * mib + 768 * 1024);
    const auto bytes8 = layout->arena_bytes();
    CHECK(Layout::make(524288, 4080 * mib - 1, layout) == Status::limit);
    CHECK(layout->arena_bytes() == bytes8); // failure leaves old plan untouched
    CHECK(Layout::make(524288, 4080 * mib, layout) == Status::ok);
    CHECK(layout->rows() == 524288 && layout->arena_bytes() == 4080 * mib);
    CHECK(layout->slice(0,0,P::key_codes,{0,1},s) == Status::invalid);
    CHECK(layout->slice(40,0,P::key_codes,{0,1},s) == Status::invalid);
    CHECK(layout->slice(3,2,P::key_codes,{0,1},s) == Status::invalid);
    CHECK(layout->slice(3,0,static_cast<P>(99),{0,1},s) == Status::unsupported);
    CHECK(layout->slice(3,0,P::key_codes,{0,0},s) == Status::invalid);
    CHECK(layout->slice(3,0,P::key_codes,{biggest,2},s) == Status::overflow);
    CHECK(layout->slice(3,0,P::key_codes,{524288,1},s) == Status::limit);
    CHECK(layout->slice(39,1,P::value_scales,{524287,1},s) == Status::ok);
    CHECK(s.offset + s.extent == layout->arena_bytes());
    CHECK(s.stride == 32 && s.row_bytes == 16 && s.extent == 16);
    CHECK(layout->slice(39,1,P::value_scales,{524287,2},s) == Status::limit);
    CHECK(s.offset + s.extent == layout->arena_bytes());

    // Model plane adjacency and V interleaving for every layer and head
    // at both boundaries without allocating the arena.
    for (int layer = 3; layer <= 39; layer += 4) {
        const auto n = layout->rows();
        auto next = n * 816 * static_cast<std::size_t>(layer / 4);
        for (std::size_t h = 0; h != 2; ++h) {
            for (const auto p : {P::key_codes, P::key_scales}) {
                CHECK(layout->slice(layer,h,p,{0,n},s) == Status::ok);
                CHECK(s.offset == next && s.extent == s.row_bytes * n);
                next += s.extent;
            }
        }
        for (const auto p : {P::value_codes, P::value_scales}) {
            CHECK(layout->slice(layer,0,p,{0,n},s) == Status::ok);
            CHECK(s.offset == next && s.extent + s.row_bytes == s.stride*n);
            const auto width = s.row_bytes;
            CHECK(layout->slice(layer,1,p,{0,n},s) == Status::ok);
            CHECK(s.offset == next + width && s.extent + s.offset == next + s.stride*n);
            next = s.offset + s.extent;
        }
        CHECK(next == n * 816 * static_cast<std::size_t>(layer / 4 + 1));
    }

    // Physical addresses may be calculated but reservation does not
    // publish until the existing ledger validates and commits the lease.
    const SeqKey key{1,1,0};
    SequenceLedger ledger(key,1,layout->rows());
    Lease lease{};
    CHECK(ledger.reserve(ledger.epoch(),layout->rows(),lease) == Status::ok);
    CHECK((layout->slice(39,1,P::value_scales,lease.reserved,s) == Status::ok));
    ReadPlane row{nullptr,0,32,16,16,2,Format::native_q8,Domain::value,
                  {0,1},key,ledger.epoch()};
    CHECK(ledger.read(row,Format::native_q8,Domain::value) == Status::limit);
    CHECK(ledger.commit(lease,1) == Status::unvalidated);
    CHECK(ledger.validate(lease,layout->rows()) == Status::ok);
    CHECK(ledger.commit(lease,1) == Status::ok);
    CHECK(ledger.read(row,Format::native_q8,Domain::value) == Status::stale);
    row.epoch = ledger.epoch();
    CHECK(ledger.read(row,Format::native_q8,Domain::value) == Status::invalid); // still no backing
    CHECK(ledger.reserve(ledger.epoch(),layout->rows(),lease) == Status::limit);
}
