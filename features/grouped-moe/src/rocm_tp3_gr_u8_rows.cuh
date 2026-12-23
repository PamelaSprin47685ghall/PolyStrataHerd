#pragma once

// Included after the private coherent-host transport in musa_sym_tp3.hip.
#include "rocm_tp3_gr_u8_pack.cuh"
#include <stdexcept>
#include <string>

namespace herd::grouped_moe {
namespace {

constexpr int gr_rows = 4;
static_assert(kSymTp3World == 3 && kSymTp3Slots == 2 && kSymTp3MaxRows >= gr_rows && kSymTp3MaxDim == 2048);
// Decode publishes only word 0 of each flag line. Reserve the final word
// of slot 0 for the first failure on this rank and row, across graph replays.
static_assert(kSymTp3FlagStride == 16);
constexpr int gr_error_word = kSymTp3FlagStride - 1;

struct GrRowMailbox {
    uint4* tx;
    const uint4* peer_a;
    const uint4* peer_b;
    volatile uint32_t* flag;
    volatile uint32_t* flag_a;
    volatile uint32_t* flag_b;
};

// A later epoch in the same slot means the payload was overwritten. It
// must not satisfy this wait. The original helper also breaks on timeout
// but cannot tell its caller whether a peer actually published the row.
__device__ __forceinline__ uint32_t gr_wait_row(volatile uint32_t* flag, uint32_t seq) {
    const unsigned long long start = wall_clock64();
    uint32_t observed = sym_tp3_load_flag_acq(flag);
    while (observed < seq) {
        __builtin_amdgcn_s_sleep(1);
        if (wall_clock64() - start > kSymTp3HipSpinLimitTicks) return 1;
        observed = sym_tp3_load_flag_acq(flag);
    }
    __threadfence_system();
    return observed == seq ? 0u : 2u;
}

__device__ __forceinline__ float4 gr_ordered_sum(int rank, float4 mine, float4 a, float4 b) {
    float4 v0, v1, v2;
    sym_tp3_order3_f4(rank, mine, a, b, v0, v1, v2);
    return sym_tp3_sum3_f4_exact(v0, v1, v2);
}

template<bool Moe>
__global__ void __launch_bounds__(1024) rocm_tp3_gr_u8_rows_kernel(
    RocmTp3GrU8 p, GrRowMailbox first, GrRowMailbox second, uint32_t* sequence, uint32_t* done) {
    __shared__ float4 tile[512];
    __shared__ uint32_t failed;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t seq = *sequence + 1u;
    const auto box = ((seq - 1u) & 1u) ? second : first;
    const int idx = row * 256 + tid;
    auto* ao = reinterpret_cast<float4*>(p.ao);
    uint4 packed{};
    if (tid < 256) {
        float4 x, y;
        if constexpr (Moe) {
            sym_tp3_moe_combine_local_f4x2(row, tid, p.run_shared, p.fo, p.sg, p.d, p.w, p.ids, p.n_used, x, y);
        } else {
            x = ao[2 * idx];
            y = ao[2 * idx + 1];
        }
        packed = sym_tp3_pack_f4x2_to_h8(x, y);
        box.tx[idx] = packed;
        __threadfence_system();
    }
    __syncthreads();
    if (!tid) {
        const int offset = row * kSymTp3FlagStride;
        sym_tp3_store_flag_rel(box.flag + offset, seq);
        const uint32_t a = gr_wait_row(box.flag_a + offset, seq);
        const uint32_t b = gr_wait_row(box.flag_b + offset, seq);
        failed = a | (b << 2) | (seq == 0 ? 16u : 0u);
        if (failed) {
            auto* error = first.flag + offset + gr_error_word;
            if (!sym_tp3_load_flag_acq(error)) sym_tp3_store_flag_rel(error, failed);
        }
    }
    __syncthreads();
    // Do not read a stale peer payload. Retire this row even on error so
    // subsequent graph nodes can drain before the host rejects the result.
    if (!failed) {
        if (tid < 256) {
            float4 m0, m1, a0, a1, b0, b1;
            sym_tp3_unpack_h8_to_f4x2(packed, m0, m1);
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(box.peer_a + idx), a0, a1);
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(box.peer_b + idx), b0, b1);
            const float4 v0 = gr_ordered_sum(p.rank, m0, a0, b0);
            const float4 v1 = gr_ordered_sum(p.rank, m1, a1, b1);
            tile[2 * tid] = v0;
            tile[2 * tid + 1] = v1;
            if constexpr (!Moe) {
                ao[2 * idx] = v0;
                ao[2 * idx + 1] = v1;
            }
        }
        __syncthreads();
        rocm_tp3_gr_u8_pack<Moe>(p, row, tile);
    }
    __syncthreads();
    if (!tid) sym_tp3_advance_seq_last_cta(sequence, done, seq, gr_rows);
}

bool gr_row_buffers_valid(const RocmTp3GrU8& p) {
    if (!(p.eps > 0.f) || !std::isfinite(p.eps) || (p.moe && (p.n_used < 1 || p.n_used > 8))) return false;
    // All lengths are in 32-bit words. Check partial overlaps as well as
    // identical pointers before any rank publishes into a mailbox.
    constexpr size_t row = kSymTp3MaxDim;
    constexpr size_t batch = gr_rows * row;
    struct Buffer { const void* ptr; size_t words; size_t alignment; };
    const Buffer buffers[] = {
        {p.r_io, 4 * batch, 16}, {p.gr_xn, 4 * batch, 16}, {p.w_norm, 4 * row, 16},
        {p.inject, 4 * gr_rows, 4}, {p.seg_u32, 4 * 8 * 512, 4}, {p.seg_sc, 4 * 8, 4}, {p.seg_su, 4 * 8, 4},
        {p.ao, p.moe ? 0 : batch, 16}, {p.fo, p.moe && p.run_shared ? batch : 0, 16},
        {p.sg, p.moe && p.run_shared ? size_t(gr_rows) : 0, 4}, {p.d, p.moe ? batch * p.n_used : 0, 16},
        {p.ids, p.moe ? size_t(gr_rows * p.n_used) : 0, 4}, {p.w, p.moe ? size_t(gr_rows * p.n_used) : 0, 4},
    };
    for (const auto& buf : buffers) {
        if (!buf.words) continue;
        const uintptr_t start = reinterpret_cast<uintptr_t>(buf.ptr);
        if (!start || start % buf.alignment || start > UINTPTR_MAX - 4 * buf.words) return false;
        for (auto prev = buffers; prev != &buf; ++prev) {
            if (!prev->words) continue;
            const uintptr_t other = reinterpret_cast<uintptr_t>(prev->ptr);
            if (start >= other ? start - other < 4 * prev->words : other - start < 4 * buf.words) return false;
        }
    }
    return true;
}

void launch_gr_u8_rows(const RocmTp3GrU8& p, hipStream_t stream) {
    auto& rt = tp3_rt();
    const int rank = p.rank;
    const int a = (rank + 1) % kSymTp3World;
    const int b = (rank + 2) % kSymTp3World;
    auto mailbox = [&](int slot) -> GrRowMailbox {
        return {reinterpret_cast<uint4*>(rt.sync_buf_d[rank][rank][slot]),
                reinterpret_cast<const uint4*>(rt.sync_buf_d[rank][a][slot]),
                reinterpret_cast<const uint4*>(rt.sync_buf_d[rank][b][slot]),
                rt.sync_flag_d[rank][rank][slot], rt.sync_flag_d[rank][a][slot], rt.sync_flag_d[rank][b][slot]};
    };
    auto* seq = rt.sync_seq_d[rank];
    auto* done = rt.sync_done_d[rank];
    if (p.moe) rocm_tp3_gr_u8_rows_kernel<true><<<gr_rows, 1024, 0, stream>>>(p, mailbox(0), mailbox(1), seq, done);
    else rocm_tp3_gr_u8_rows_kernel<false><<<gr_rows, 1024, 0, stream>>>(p, mailbox(0), mailbox(1), seq, done);
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        throw std::runtime_error(std::string("TP3 U8 AR+GR launch failed: ") + hipGetErrorString(err));
    }
}

} // namespace

// Call after all three streams have completed, before committing tokens.
void check_rocm_tp3_gr_u8() {
    auto& rt = tp3_rt();
    if (!sym_tp3_is_ready()) throw std::runtime_error("TP3 U8 AR+GR runtime is not ready");
    for (int rank = 0; rank < kSymTp3World; ++rank) {
        const auto* flags = static_cast<const uint32_t*>(rt.sync_flag_h[rank][0]);
        for (int row = 0; row < gr_rows; ++row) {
            const auto code = __atomic_load_n(flags + row * kSymTp3FlagStride + gr_error_word, __ATOMIC_ACQUIRE);
            if (code) {
                throw std::runtime_error("TP3 U8 AR+GR sequence error: rank=" + std::to_string(rank) +
                    " row=" + std::to_string(row) + " status=" + std::to_string(code) +
                    " (peer A/B: 1/4 timeout, 2/8 ahead; 16 epoch overflow)");
            }
        }
    }
}

} // namespace herd::grouped_moe
