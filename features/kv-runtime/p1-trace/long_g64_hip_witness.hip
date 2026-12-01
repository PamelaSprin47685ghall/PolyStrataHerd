// Standalone private witness. Build/link does not execute it.
#include "long_g64_hip_tile.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace g = herd::kv::long_g64;
namespace k = herd::kv;
using k::Status;

#define CHECK(expr) do { if (!(expr)) throw std::logic_error(#expr); } while (false)
static void hip_check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
static void unrecoverable_fence(hipError_t status) {
    if (status != hipSuccess) {
        // No pointer-owning destructors may run if preexisting asynchronous
        // writes or failed kernels might still access their allocations.
        std::cerr << "Cannot prove HIP completion; ending the isolated witness: "
                  << hipGetErrorString(status) << std::endl;
        std::_Exit(1);
    }
}

struct Stream {
    hipStream_t ptr = nullptr;
    Stream() { hip_check(hipStreamCreateWithFlags(&ptr, hipStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() {
        unrecoverable_fence(hipStreamSynchronize(ptr));
        if (hipStreamDestroy(ptr) != hipSuccess) std::_Exit(1);
    }
};

struct DeviceBuffer {
    const Stream& stream;
    void* ptr = nullptr;
    DeviceBuffer(const Stream& s, std::size_t bytes) : stream(s) { hip_check(hipMalloc(&ptr, bytes)); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        unrecoverable_fence(hipStreamSynchronize(stream.ptr));
        if (hipFree(ptr) != hipSuccess) std::_Exit(1);
    }
};

static constexpr auto layer = 39;
static constexpr std::size_t head = 1, qhead = 15;
static constexpr g::Layout::Plane kinds[]{g::Layout::Plane::key_codes, g::Layout::Plane::key_scales,
                                         g::Layout::Plane::value_codes, g::Layout::Plane::value_scales};
static void upload(const g::Layout& layout, void* arena, g::Layout::Plane plane,
                   std::uint64_t row, const void* host, std::size_t bytes) {
    g::Layout::Slice slice{};
    CHECK(layout.slice(layer, head, plane, {row, 1}, slice) == Status::ok);
    CHECK(bytes == slice.row_bytes);
    // Synchronous copy: no lifetime dependency on borrowed host samples.
    hip_check(hipMemcpy(static_cast<std::byte*>(arena) + slice.offset, host, bytes,
                        hipMemcpyHostToDevice));
}

static void fill_row(const g::Layout& layout, void* arena, std::uint64_t row, int val) {
    // Zero G64 nibble, binary16 group scale 1; Q8 exact v*1.
    std::array<std::uint8_t, g::Layout::g64_codes> key{};
    std::array<std::uint16_t, g::Layout::g64_scales / 2> ks{};
    ks.fill(0x3c00);
    std::array<std::int8_t, g::Layout::q8_codes> value{};
    value.fill(static_cast<std::int8_t>(val));
    std::array<std::uint16_t, g::Layout::q8_scales / 2> vs{};
    vs.fill(0x3c00);
    upload(layout, arena, kinds[0], row, key.data(), sizeof(key));
    upload(layout, arena, kinds[1], row, ks.data(), sizeof(ks));
    upload(layout, arena, kinds[2], row, value.data(), sizeof(value));
    upload(layout, arena, kinds[3], row, vs.data(), sizeof(vs));
}

static void commit(k::SequenceLedger& ledger, std::uint64_t count) {
    k::Lease lease{};
    CHECK(ledger.reserve(ledger.epoch(), count, lease) == Status::ok);
    CHECK(ledger.validate(lease, count) == Status::ok);
    CHECK(ledger.commit(lease, count) == Status::ok);
}

int main() try {
    std::optional<g::Layout> layout;
    CHECK(g::Layout::make(8192, SIZE_MAX, layout) == Status::ok);
    std::optional<g::TiledRead> reader;
    CHECK(g::TiledRead::make(2, SIZE_MAX, reader) == Status::ok);
    g::HipTileScratch info{};
    CHECK(g::hip_tile_scratch(2, info) == Status::ok && info.bytes == 5128);
    Stream stream;
    DeviceBuffer arena(stream, layout->arena_bytes()), scratch(stream, info.bytes);
    g::HipTileLoader loader(*layout, arena.ptr, layout->arena_bytes(), scratch.ptr,
                            info.bytes, info.rows, stream.ptr);
    const int toy[]{1, 3, 9, 17, 101};
    for (std::size_t row = 0; row < 5; ++row) fill_row(*layout, arena.ptr, row, toy[row]);

    k::SeqKey seq{1, 2, 0};
    k::SequenceLedger ledger(seq, 1, layout->rows());
    commit(ledger, 2);
    k::Lease lease{};
    CHECK(ledger.reserve(ledger.epoch(), 3, lease) == Status::ok);
    CHECK(ledger.validate(lease, 3) == Status::ok);
    std::optional<g::TiledRead::PreparedView> view;
    CHECK(reader->prepare_view(ledger, lease, view) == Status::ok);
    g::TiledVector q{}, out{}, unchanged{};
    // Nonzero Q ensures incorrect nonzero reconstruction can change weights.
    q.fill(1);
    unchanged.fill(-795);
    out = unchanged;
    std::vector<float> ws(reader->workspace_floats());
    std::uint64_t seen = 0, bound = 0;
    const auto observed_load = [&](const g::ReadTile& tile, float* a, float* b) {
        CHECK(tile.layer == layer && tile.kv_head == head);
        CHECK(tile.rows.first == seen && tile.rows.count && tile.rows.count <= 2);
        seen += tile.rows.count;
        CHECK(seen <= bound);
        return loader(tile, a, b);
    };
    const auto ordinary = [&](const k::SequenceLedger& l, std::uint64_t qpos) {
        seen = 0;
        return reader->attend(*layout, l, l.seq(), l.epoch(), layer, qhead, qpos, q, ws.data(), ws.size(),
                              out, observed_load);
    };
    const auto prepared = [&](const k::SequenceLedger& l, std::uint64_t qpos) {
        seen = 0;
        return reader->attend_prepared(*layout, l, *view, layer, qhead, qpos, q, ws.data(),
                                       ws.size(), out, observed_load);
    };
    const auto expect_all = [&](float value) {
        for (const auto x : out) CHECK(x == value);
    };
    bound = 2;
    CHECK(ordinary(ledger, 1) == Status::ok && seen == 2);
    expect_all(2);
    out = unchanged;
    CHECK(ordinary(ledger, 2) == Status::limit && seen == 0 && out == unchanged);
    bound = 3;
    CHECK(prepared(ledger, 2) == Status::ok && seen == 3); // Unpadded tail tile, with self.
    expect_all(13.f/3.f);
    bound = 4;
    CHECK(prepared(ledger, 3) == Status::ok && seen == 4);
    expect_all(7.5f);

    // Invalid G64 code in the second tile; tile 1 succeeds but no result may
    // be published. Invalid speculative Q8 row does not affect earlier queries.
    std::array<std::uint8_t, g::Layout::g64_codes> bad_k{};
    bad_k[0] = 0x08;
    upload(*layout, arena.ptr, kinds[0], 3, bad_k.data(), sizeof(bad_k));
    out = unchanged;
    CHECK(prepared(ledger, 3) == Status::invalid && seen == 4 && out == unchanged);
    CHECK(loader.last_hip_error() == hipSuccess);
    fill_row(*layout, arena.ptr, 3, 17);
    std::array<std::int8_t, g::Layout::q8_codes> bad_v{};
    bad_v.back() = -128;
    upload(*layout, arena.ptr, kinds[2], 4, bad_v.data(), sizeof(bad_v));
    bound = 5;
    CHECK(prepared(ledger, 4) == Status::invalid && seen == 5 && out == unchanged);
    bound = 4;
    CHECK(prepared(ledger, 3) == Status::ok && seen == 4);
    expect_all(7.5f);

    CHECK(ledger.commit(lease, 2) == Status::ok);
    out = unchanged;
    CHECK(prepared(ledger, 3) == Status::stale && seen == 0 && out == unchanged);
    CHECK(ordinary(ledger, 4) == Status::limit && seen == 0 && out == unchanged);
    CHECK(ordinary(ledger, 3) == Status::ok && seen == 4);
    expect_all(7.5f);

    // Reused physical storage after new generation. Neither the old view
    // nor old arena bytes can authorize access beyond the new frontier.
    k::SequenceLedger reset({1, 3, 0}, 2, layout->rows());
    out = unchanged;
    CHECK(prepared(reset, 0) == Status::stale && seen == 0 && out == unchanged);
    CHECK(ordinary(reset, 0) == Status::limit && seen == 0 && out == unchanged);
    fill_row(*layout, arena.ptr, 0, 11);
    commit(reset, 1);
    bound = 1;
    CHECK(ordinary(reset, 0) == Status::ok && seen == 1);
    expect_all(11);

    // Direct loader negative geometry probe only; malformed layout produces
    // no HIP operation and does not touch either host workspace.
    g::ReadTile malformed{layer, head, {0, 1}, {}};
    for (std::size_t i = 0; i < malformed.planes.size(); ++i)
        CHECK(layout->slice(layer, head, kinds[i], malformed.rows, malformed.planes[i]) == Status::ok);
    ++malformed.planes[3].offset;
    std::fill(ws.begin(), ws.end(), -301.f);
    CHECK(loader(malformed, ws.data(), ws.data() + reader->workspace_floats()/2) == Status::invalid);
    for (const auto x : ws) CHECK(x == -301.f);
    std::cout << "P1_SAW_LONG_TILE_HIP_WITNESS PASS rows=8192 tile=2 device_scratch=5128\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "P1_SAW_LONG_TILE_HIP_WITNESS FAIL " << e.what() << '\n';
    return 1;
}
