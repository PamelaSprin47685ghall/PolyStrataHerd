#pragma once

#include "rocm_tp3_toss_protocol.hpp"
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace tp3_pp {

constexpr int stripes = 16;
constexpr int max_rows = 1024;
constexpr int max_pairs = 8;
constexpr int arms = 5;

// Reject duplicate and stray options before opening a production runtime.
inline bool options(const char *const *env) {
    constexpr std::string_view required[] = {
        "HERD_ROCM_MOE_PF_R8=1", "HERD_ROCM_MOE_PF_LOCAL_Q=1", "HERD_ROCM_MOE_PF_VEC_SX=1",
        "HERD_ROCM_MOE_PF_COMPACT_GRID=1", "HERD_ROCM_MOE_PF_GU_FAST128=1",
        "HERD_ROCM_SYM_TP3_PF_MAXROWS=1024", "HERD_ROCM_SYM_TP3_PF_MOE_AR_GR_NORM=1",
        "HERD_ROCM_SYM_TP3_GR_NORM_QUANT_XN=1"};
    unsigned seen = 0;
    for (; *env; ++env) {
        const std::string_view item(*env);
        if (!item.starts_with("HERD_")) continue;
        unsigned i = 0;
        while (i < std::size(required) && required[i] != item) ++i;
        if (i == std::size(required) || (seen & (1u << i))) return false;
        seen |= 1u << i;
    }
    return seen == (1u << std::size(required)) - 1;
}

// Only compare ticks recorded by the same rank on the same stream.
struct Stamp {
    uint64_t tick;
    int rank, j, round, arm, request;
};
struct Projection { Stamp start, stop; };

// First-read cost is not retry cost. A late peer remains a valid
// observation, but cannot be reported as a first-read hit.
constexpr bool valid_poll(uint64_t span, uint64_t ticks, uint64_t first_ticks, uint32_t first_miss,
                          uint32_t retries) {
    return first_ticks <= ticks && ticks <= span && first_miss <= 3 && retries != UINT32_MAX &&
           (first_miss ? retries > 0 : retries == 0 && first_ticks == ticks);
}

// Do not use command() to infer the slot in which projection 1 belongs:
// otherwise an accidentally reordered schedule would validate itself.
constexpr int projection_stage(int arm, int request) {
    return !request ? 0 : (arm == 2 || arm == 4 ? 1 : 2);
}

constexpr bool in_window(const Projection &p, int rank, int j, int round, int arm, int request,
                         uint64_t previous_stop, uint64_t next_start) {
    auto matches = [&](const Stamp &s) {
        return s.tick && s.tick != UINT64_MAX && s.rank == rank && s.j == j && s.round == round &&
               s.arm == arm && s.request == request;
    };
    return matches(p.start) && matches(p.stop) && previous_stop <= p.start.tick &&
           p.start.tick < p.stop.tick && p.stop.tick <= next_start;
}

struct Command {
    int request;
    bool push;
};

// A push includes the entire preceding production projection. The fused
// reference consumes in that same command; its logical wait has no dispatch.
constexpr Command command(int arm, int stage) {
    if (unsigned(arm) >= arms || unsigned(stage) >= 4)
        throw std::invalid_argument("invalid PP arm or stage");
    const auto op = tp3_toss::step(arm == 2 || arm == 4, stage);
    return {int(op) & 1, op == tp3_toss::Step::push0 || op == tp3_toss::Step::push1};
}

// ACKs release physical regions, not fractions of the current logical size.
#ifdef __HIPCC__
__host__ __device__
#endif
constexpr int begin_row(int lane) { return lane * (max_rows / stripes); }

#ifdef __HIPCC__
__host__ __device__
#endif
constexpr int end_row(int lane, int rows) {
    const int next = begin_row(lane + 1);
    return next < rows ? next : rows;
}

} // namespace tp3_pp
