#pragma once

#include <cstdint>

namespace herd::grouped_moe {

// One descriptor per original (row, top-8 slot). count==0 masks a
// non-owned or previously encountered expert; do not dereference eid.
// Each used byte names one destination slot and its corresponding row.
struct alignas(16) RocmRouteSlot {
    int32_t eid;
    int32_t count;
    uint32_t dst_pack;
    uint32_t tok_pack;
};
static_assert(sizeof(RocmRouteSlot) == 16);

} // namespace herd::grouped_moe
