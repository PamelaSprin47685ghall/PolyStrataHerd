#pragma once

#include "bfla_v2/stage3_q8_full.hpp"
#include <hip/hip_runtime.h>

namespace herd::bfla_v2::stage3::hip_reference {
struct Workspace {
    float* tentative; // q_heads*width f32 device entries
    int* invalid;    // 1 device entry
};
enum class Status { pass, rejected };

// All pointers describe live, disjoint device allocations except read-only
// input planes may alias. Caller pins the stream, data and metadata until
// return. Declared counts cannot attest actual allocation sizes. No live
// engine binding, sparse routing, graph/default stream, or async publication.
// Rejected/malformed input, after successful runtime validation, leaves
// output unchanged. A HIP API failure throws; no rollback claim.
Status evaluate(const Backing&, const float* device_query, Index query_position,
                Index block_rows, const stage2::Occupancy* device_occupancy,
                std::size_t occupancy_count, Workspace, float* device_output,
                hipStream_t stream);
} // namespace herd::bfla_v2::stage3::hip_reference
