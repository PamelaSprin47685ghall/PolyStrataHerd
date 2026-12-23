#pragma once

#include <hip/hip_runtime.h>
#include <rocm_tp3_gr_u8_pack.cuh>
#include "rocm_tp3_toss_wait.cuh"

namespace tp3_toss {
using Plan = source::RocmTp3GrU8;

// boxes[dst][src] lives on dst. Only src writes these lines. Its ACK is
// for the other direction: it releases the payload in boxes[src][dst].
struct alignas(64) Inbox {
    uint4 data[2][4][256];
    Line ready[2][4];
    Line ack[2][4];
};

struct View {
    Inbox* in[3];
    Inbox* out[3];
};

struct Sample {
    uint64_t start[4][2], stop[4][2];
    Probe probe[4][2];
};

namespace detail {

// The graph's stream dependencies delimit stages; no CTA waits for a
// different CTA of its own grid to be scheduled. Zero is never a ticket.
struct Phase {
    State* state;
    int index;
    Step op;
    uint64_t limit;
    Sample* sample;
};

template<bool Push, bool Trace>
__global__ void __launch_bounds__(Push ? 256 : 1024) exchange(Plan p, View view, Phase phase) {
    const int tid = threadIdx.x;
    const int lane = blockIdx.x;
    const int op = static_cast<int>(phase.op);
    const int row = 2 * (op & 1) + lane;
    const int a = (p.rank + 1) % 3, b = (p.rank + 2) % 3;
    __shared__ uint32_t ticket;
    // Never replace a ticket while other waves may still be reading it.
    __shared__ uint32_t failed;
    if (!tid) {
        if constexpr (Trace) phase.sample->start[op][lane] = wall_clock64();
        ticket = phase.state->begin(phase.index, lane, phase.op);
    }
    __syncthreads();
    const uint32_t seq = ticket;
    if (!seq) return;
    const int slot = bank(seq);
    uint4 packed{};
    if constexpr (Push) {
        // Do the second slot's actual local work before any wait on its
        // old bank. Keep the four registers private until both ACKs match.
        float4 x, y;
        source::sym_tp3_moe_combine_local_f4x2(row, tid, p.run_shared, p.fo, p.sg, p.d, p.w,
                                               p.ids, p.n_used, x, y);
        packed = source::sym_tp3_pack_f4x2_to_h8(x, y);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" :: "v"(packed.x), "v"(packed.y), "v"(packed.z), "v"(packed.w) : "memory");
#endif
        __syncthreads();
    }
    if (!tid) {
        Line& left = Push ? view.in[a]->ack[slot][row] : view.in[a]->ready[slot][row];
        Line& right = Push ? view.in[b]->ack[slot][row] : view.in[b]->ready[slot][row];
        Probe probe{};
        const uint32_t error = await_pair<Trace>(left, right, Push ? prior(seq) : seq, phase.limit, probe);
        if constexpr (Trace) phase.sample->probe[op][lane] = probe;
        failed = error;
        if (error) phase.state->retire(phase.index, lane, phase.op, seq, error);
    }
    __syncthreads();
    if (failed) return;
    auto* mine = view.in[p.rank]->data[slot][row];
    if constexpr (Push) {
        mine[tid] = packed;
        view.out[a]->data[slot][row][tid] = packed;
        view.out[b]->data[slot][row][tid] = packed;
        // Each writer drains its peer stores before lane zero publishes.
        __threadfence_system();
    } else {
        __shared__ float4 tile[512];
        if (tid < 256) {
            float4 m0, m1, a0, a1, b0, b1;
            source::sym_tp3_unpack_h8_to_f4x2(mine[tid], m0, m1);
            source::sym_tp3_unpack_h8_to_f4x2(source::sym_tp3_ld_vol_u4(&view.in[a]->data[slot][row][tid]), a0, a1);
            source::sym_tp3_unpack_h8_to_f4x2(source::sym_tp3_ld_vol_u4(&view.in[b]->data[slot][row][tid]), b0, b1);
            tile[2 * tid] = source::gr_ordered_sum(p.rank, m0, a0, b0);
            tile[2 * tid + 1] = source::gr_ordered_sum(p.rank, m1, a1, b1);
        }
        __syncthreads();
        source::rocm_tp3_gr_u8_pack<true>(p, row, tile);
    }
    // An ACK must follow the last RX reader. All 1024 consumers enter
    // the production pack together, or none do on a failed ticket.
    __syncthreads();
    if (!tid) {
        Line& left = Push ? view.out[a]->ready[slot][row] : view.out[a]->ack[slot][row];
        Line& right = Push ? view.out[b]->ready[slot][row] : view.out[b]->ack[slot][row];
        source::sym_tp3_store_flag_rel(&left.value, seq);
        source::sym_tp3_store_flag_rel(&right.value, seq);
        phase.state->retire(phase.index, lane, phase.op, seq, 0);
        if constexpr (Trace) phase.sample->stop[op][lane] = wall_clock64();
    }
}

inline void check_launch() {
    if (const auto error = hipGetLastError(); error != hipSuccess)
        throw std::runtime_error(std::string("TP3 handoff: ") + hipGetErrorString(error));
}

inline void check_plan(const Plan& p, hipStream_t stream) {
    if (!stream || p.rank < 0 || p.rank >= 3 || !p.moe || p.n_used != 8 ||
        p.run_shared != (p.rank != 2) || !source::gr_row_buffers_valid(p))
        throw std::invalid_argument("expected a complete TP3 R4 MoE plan with shared balance 0");
}

} // namespace detail

// The caller binds and checks all three views before the first launch.
// A launch failure invalidates all ranks; do not retry an individual node.
inline void enqueue(const Plan& p, View view, State* state, bool overlap, hipStream_t stream,
                    Sample* trace = nullptr, uint64_t limit = 500000000ULL) {
    detail::check_plan(p, stream);
    if (!state || !limit || view.in[p.rank] != view.out[p.rank])
        throw std::invalid_argument("invalid TP3 handoff state");
    for (int i = 0; i < 3; ++i) {
        if (!view.in[i] || !view.out[i] || (i != p.rank && view.in[i] == view.out[i]))
            throw std::invalid_argument("missing or aliased TP3 inbox");
    }
    for (int i = 0; i < 4; ++i) {
        const auto op = step(overlap, i);
        const detail::Phase phase{state, i, op, limit, trace};
        if (op == Step::push0 || op == Step::push1) {
            if (trace) detail::exchange<true, true><<<2, 256, 0, stream>>>(p, view, phase);
            else detail::exchange<true, false><<<2, 256, 0, stream>>>(p, view, phase);
        } else {
            if (trace) detail::exchange<false, true><<<2, 1024, 0, stream>>>(p, view, phase);
            else detail::exchange<false, false><<<2, 1024, 0, stream>>>(p, view, phase);
        }
        detail::check_launch();
    }
}

// Control: the original four-row coherent-host kernel, not a local copy
// of the new reduction. The original host checks still apply after drain.
inline void baseline(const Plan& p, uint4* tx[3][2], uint32_t* flags[3][2], uint32_t* seq,
                     uint32_t* done, hipStream_t stream) {
    detail::check_plan(p, stream);
    if (!seq || !done || seq == done) throw std::invalid_argument("invalid TP3 counters");
    const int r = p.rank, a = (r + 1) % 3, b = (r + 2) % 3;
    auto box = [&](int slot) -> source::GrRowMailbox {
        for (int i = 0; i < 3; ++i)
            if (!tx[i][slot] || !flags[i][slot]) throw std::invalid_argument("missing TP3 host mailbox");
        return {tx[r][slot], tx[a][slot], tx[b][slot], flags[r][slot], flags[a][slot], flags[b][slot]};
    };
    const auto first = box(0), second = box(1);
    source::rocm_tp3_gr_u8_rows_kernel<true><<<4, 1024, 0, stream>>>(p, first, second, seq, done);
    detail::check_launch();
}

} // namespace tp3_toss
