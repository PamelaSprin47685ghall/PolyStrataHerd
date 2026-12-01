#pragma once

#include "q8_sparse_tile.hpp"
#include <hip/hip_runtime.h>

namespace herd::bfla_v2::stage3::hip_sparse_witness {
struct Workspace {
    float* tentative; // q_heads*width f32 device entries
    int* invalid;    // 1 device entry
};
enum class Status { pass, rejected };

// All pointers describe live, disjoint device allocations except read-only
// input planes may alias. Synthetic geometry only: no Stage1 lease,
// ranking proof, runtime path, or actual device-fit claim. Caller pins the stream, data and metadata until
// return. Declared counts cannot attest actual allocation sizes. No live
// engine binding, sparse routing, graph/default stream, or async publication.
// Rejected/malformed input, after successful runtime validation, leaves
// output unchanged. A HIP API failure throws; no rollback claim.
Status evaluate(const Backing&, const float* device_query, Index query_position,
                const stage2::Policy& policy, const stage2::Occupancy* device_occupancy,
                std::size_t occupancy_count, Workspace, float* device_output,
                hipStream_t stream);
// Fixed model-free tile: exact 128 queries at positions 384..511, same native
// two-KV physical layout. Caller uploads fixed_tile_membership on owner
// stream. counters=null selects timing path; otherwise exactly tile_rows*16
// uint64 counters, one per CTA, written from the real K/V visit loop.
Status evaluate_tile(const Backing&,const float* device_queries,const stage2::Occupancy* device_membership,
                     bool missing,Workspace,float* device_output,std::uint64_t* counters,hipStream_t);
// Separately callable compile-only grouped reader; not selected by old witness.
Status evaluate_tile_grouped(const Backing&,const float* device_queries,const stage2::Occupancy* device_membership,
                             bool missing,Workspace,float* device_output,hipStream_t);
} // namespace herd::bfla_v2::stage3::hip_sparse_witness
