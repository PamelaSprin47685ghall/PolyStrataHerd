#pragma once

#include "rocm_tp3_pp_schedule.hpp"
#include <hip/hip_runtime.h>
#include <memory>

namespace tp3_pp {

struct Frame {
    int rank, rows, layer;
    float *fo; // already gated, zero on rank 2; in/out on layers 0 and 39
    const float *dx;
    const int32_t *ids;
    const float *weights, *inject, *norm;
    float *residual, *xn;
    uint32_t *codes;
    float *scales;
    uint32_t *sums;
};

// One lifetime spans all windows. Only reset/check on a drained trio.
class Mailboxes {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Mailboxes();
    ~Mailboxes();
    void observe(Frame frame, hipStream_t stream);
    void reset(int arm);
    Projection *projection(int rank, int pair, int request);
    void submit(Frame frame, int arm, int stage, hipStream_t stream, int trace_index = -1);
    void check(int arm, int pairs, int traces, int first, int round);
    void close();
};

} // namespace tp3_pp
