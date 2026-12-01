#include "long_g64_hip_tile.hpp"

#include <iostream>

namespace g = herd::kv::long_g64;
using herd::kv::Status;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)

int main() {
    g::HipTileScratch ws{};
    CHECK(g::hip_tile_scratch(0, ws) == Status::limit);
    CHECK(g::hip_tile_scratch(1025, ws) == Status::limit);
    CHECK(g::hip_tile_scratch(2, ws) == Status::ok);
    CHECK(ws.half_k == 0 && ws.k_status == 1024);
    CHECK(ws.decoded_k == 1032 && ws.decoded_v == 3080 && ws.bytes == 5128);

    std::optional<g::Layout> layout;
    CHECK(g::Layout::make(524288, SIZE_MAX, layout) == Status::ok);
    g::ReadTile tile{39, 1, {524286, 2}, {}};
    constexpr g::Layout::Plane kinds[]{g::Layout::Plane::key_codes, g::Layout::Plane::key_scales,
                                         g::Layout::Plane::value_codes, g::Layout::Plane::value_scales};
    for (std::size_t i = 0; i < tile.planes.size(); ++i) {
        CHECK(layout->slice(39, 1, kinds[i], tile.rows, tile.planes[i]) == Status::ok);
    }
    CHECK(g::canonical_tile(*layout, tile, ws) == Status::ok);
    auto invalid = tile;
    invalid.planes[1].offset += 2;
    CHECK(g::canonical_tile(*layout, invalid, ws) == Status::invalid);
    invalid = tile;
    invalid.planes[2].stride /= 2;
    CHECK(g::canonical_tile(*layout, invalid, ws) == Status::invalid);
    invalid = tile;
    invalid.rows = {524287, 2};
    CHECK(g::canonical_tile(*layout, invalid, ws) == Status::limit);
    invalid.rows = {0, 3};
    CHECK(g::canonical_tile(*layout, invalid, ws) == Status::limit);
    invalid = tile;
    invalid.kv_head = 2;
    CHECK(g::canonical_tile(*layout, invalid, ws) == Status::invalid);
    return 0;
}
