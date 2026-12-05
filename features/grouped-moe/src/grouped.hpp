#pragma once

#include <strata/kernels/native_mmvq.hpp>

namespace herd::grouped_moe {

constexpr int max_rows = 16;
constexpr int max_assignments = 8 * max_rows;

// A launch record lives in the engine's graph-owned group buffer. Offsets
// index the compact list of original assignment slots (route output order).
struct Groups {
    int count;
    int expert[max_assignments];
    unsigned char start[max_assignments];
    unsigned char slots[max_assignments];
    unsigned char size[max_assignments];
};
static_assert(sizeof(Groups) <= strata::kernels::kMmvqIdsGroupBytes);

void group(const int32_t* ids, int count, void* scratch, void* stream);
bool routed_supported(int type, int k, int n, int every, int count);
bool routed(int type, const strata::kernels::MmvqIds& ids, int count, int k, int n, void* stream);
bool cuda_direct(int type, const strata::kernels::MmvqSlots& args, int count, int k, int n, void* stream);
void dense(const void* w, const void* x, float* y, int k, int n, int rows, void* stream,
           const void* w2 = nullptr, float* y2 = nullptr, int n2 = 0);

} // namespace herd::grouped_moe
