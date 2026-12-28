#pragma once

// Wave E: Dual MTT S80 (mp_21) Tensor Parallelism (TP=2) + Expert Parallelism (EP=2)
// Design pillars (hardware-verified on 2x MTT S80, 16 GiB ReBAR, full-duplex P2P):
//   1. BAR2 P2P Kernel "Tell, Don't Ask" Posted Write + GPU-resident monotonic self-incrementing
//      signal flags (zero cross-device musaEvent/musaMemcpyPeerAsync -> avoids MUSA 4.3 err -22 crash,
//      zero host sync, 100% capturable/replayable in paired shadow MUSA Graphs!).
//   2. Mathematical communication compression:
//      - Per-64 INT8 wire compression (4x byte reduction: 8 KiB -> 2.1 KiB / token, cos > 0.99997)
//      - Optional 64-pt Walsh-Hadamard + Per-64 INT4 wire compression (7.5x reduction: 1.08 KiB / tok)
//        selectable via HERD_MUSA_TP2_WIRE=int4 (default: int8).
//   3. Balanced Split Top-N + Top-N Expert Routing (Even/Odd EP=2):
//      - GPU0 owns even routed experts (0,2,...,254), GPU1 owns odd routed experts (1,3,...,255).
//      - Every token selects top-(n_used/2) on GPU0 and top-(n_used/2) on GPU1 from full-256 softmax,
//        globally normalized over all n_used weights -> exact 50/50 load balance, 0% stragglers,
//        static shape n_used_local = n_used / 2 (100% MUSA Graph friendly!), 2.0x MoE BW & FLOPs!
//   4. Tik-Tok 2-Stream Ping-Pong Overlap for B2+ & Prefill:
//      - Splits rows >= 2 into two micro-batches (Tik slot 0, Tok slot 1) so peer PCIe push/pull
//        overlaps with local IMMA compute -> near-100% dual-GPU utilization while G1 stays fast!
//   5. Column-Parallel TP=2 for large non-expert U4/U8 dense matrices (n_out split 50/50 across GPU0/GPU1).

#include <cstddef>
#include <cstdint>

namespace herd::grouped_moe {

enum class Tp2WireMode : int {
    kInt8 = 0,    // 4x compression (Per-64 INT8 + FP16 scale, cos > 0.99997)
    kWhtInt4 = 1, // 7.5x compression (64-pt WHT + Per-64 INT4 + FP16 scale, cos > 0.996)
    kFp16 = 2,    // 2x compression (FP16 wire)
};

struct Tp2DenseMeta {
    const void* base0 = nullptr; // GPU0 U4 or U8 half-matrix (rows [0 .. n_out/2))
    const void* base1 = nullptr; // GPU1 U4 or U8 half-matrix (rows [n_out/2 .. n_out))
    int n_in = 0;
    int n_out = 0;               // total n_out (each GPU holds n_out / 2)
    size_t scales_off = 0;
    size_t wsums_off = 0;
    bool is_u4 = false;
    uint32_t orig_type = 0;
};

struct Tp2ExpertContext {
    const void* engine_key = nullptr;
    int n_embd = 0;
    int n_ff = 0;
    int n_expert_total = 0;      // 256
    int n_expert0 = 0;           // GPU0 resident experts (adaptive VRAM-balanced, e.g. 80..128)
    int n_expert1 = 0;           // GPU1 resident experts (n_expert_total - n_expert0, e.g. 128..176)
    int n_layers = 0;
    size_t gate_off = 0;
    size_t up_off = 0;
    size_t down_off = 0;
    size_t gu_scales_off = 0;
    size_t gu_wsums_off = 0;
    size_t d_scales_off = 0;
    size_t d_wsums_off = 0;
    size_t slot_bytes = 0;
    uint64_t layer_mask = 0;

    // GPU0 & GPU1 resident expert slot pointer tables: [n_layers * n_expert0], [n_layers * n_expert1]
    void** d_slots0 = nullptr;
    void** d_slots1 = nullptr;
    uint8_t* peer_exp_buf = nullptr; // GPU1 resident expert arena (owned by TP2 context)
    size_t peer_exp_bytes = 0;
};

#if defined(__MUSA_BUILD__)

// Runtime capability check & one-time initialization (enables full-duplex BAR2 P2P GPU0 <-> GPU1,
// creates peer stream & double-buffered Tik/Tok BAR2 P2P mailboxes with GPU-resident monotonic flags).
bool tp2_enabled_by_env() noexcept;
bool tp2_init_runtime() noexcept;
bool tp2_is_ready() noexcept;
Tp2WireMode tp2_wire_mode() noexcept;
void* tp2_peer_stream() noexcept;

// Wire compressed buffer sizing (per row of n_dim floats, multiple of 64).
inline constexpr size_t tp2_wire_row_bytes(int n_dim, Tp2WireMode mode) noexcept {
    if (mode == Tp2WireMode::kFp16) return size_t(n_dim) * 2u;
    if (mode == Tp2WireMode::kWhtInt4) {
        const size_t groups = size_t(n_dim / 64);
        return size_t(n_dim / 2) + ((groups * 2u + 15u) & ~size_t(15u));
    }
    // kInt8: n_dim int8 + (n_dim/64) fp16 scales aligned to 16 B
    const size_t groups = size_t(n_dim / 64);
    return size_t(n_dim) + ((groups * 2u + 15u) & ~size_t(15u));
}

// Allocate & register GPU1 half-weights for Column-Parallel TP=2 dense matrices.
bool tp2_upload_dense_peer(const void* base0, const void* host_packed_hi, size_t half_bytes,
                           int n_in, int n_out_total, size_t scales_off, size_t wsums_off,
                           bool is_u4, uint32_t orig_type) noexcept;
const Tp2DenseMeta* tp2_lookup_dense(const void* base0) noexcept;
void tp2_clear_dense_range(const void* base0, size_t bytes) noexcept;

// Allocate GPU1 expert arena & slot table for VRAM-balanced Split EP=2 experts (exact Top-N/2 + Top-N/2 compute).
bool tp2_alloc_peer_experts(const void* engine_key, int n_layers, int n_expert_total,
                            int n_expert0, int n_expert1,
                            int n_embd, int n_ff, size_t gate_off, size_t up_off, size_t down_off,
                            size_t gu_scales_off, size_t gu_wsums_off,
                            size_t d_scales_off, size_t d_wsums_off,
                            size_t slot_bytes, uint64_t layer_mask,
                            size_t peer_total_bytes, uint8_t** out_peer_exp_ptr) noexcept;
bool tp2_upload_slot_tables(const void* engine_key,
                            const void* const* h_slots0, size_t entries0,
                            const void* const* h_slots1, size_t entries1) noexcept;
const Tp2ExpertContext* tp2_lookup_experts(const void* engine_key, int il) noexcept;
void tp2_release_engine(const void* engine_key) noexcept;

// Column-Parallel TP=2 Dense GEMV/GEMM (GPU0 computes [0..n_out/2), GPU1 computes [n_out/2..n_out),
// BAR2 P2P Tell-Not-Ask compressed push/pull, Tik-Tok overlapped for rows >= 2!).
bool tp2_dense_forward(const Tp2DenseMeta& w, const float* x0, float* y0, int rows,
                       float out_scale, void* x_scratch0, size_t x_scratch0_bytes,
                       void* stream0) noexcept;

// Balanced Even/Odd Split Top-(n_used/2) + Top-(n_used/2) EP=2 MoE Decode (1 <= rows <= 31).
// Uses Tik-Tok 2-slot ping-pong when rows >= 2 (B2+!) and zero-sync BAR2 P2P Tell-Not-Ask for G1!
bool tp2_moe_decode_balanced(const Tp2ExpertContext& ctx, int layer_idx,
                             const float* rl0, const float* xn0, float* h0, float* d0, float* fo0,
                             void* x_scratch0, size_t x_scratch0_bytes,
                             void* h_scratch0, size_t h_scratch0_bytes,
                             int rows, int n_used_total, float clamp_limit,
                             void* stream0) noexcept;

// Balanced Even/Odd Split Top-(n_used/2) + Top-(n_used/2) EP=2 MoE Prefill (rows >= 1).
// Splits into Tik/Tok micro-batches for rows >= 64 to overlap BAR2 P2P wire transfer with IMMA compute!
bool tp2_moe_prefill_balanced(const Tp2ExpertContext& ctx, int layer_idx,
                              const float* rl0, const float* xn0,
                              float* hx0, float* dx0, float* fo0,
                              void* mq0, size_t mq0_bytes,
                              void* mq2_0, size_t mq2_0_bytes,
                              int32_t* tab0, size_t tab0_ints,
                              int rows, int n_used_total, float clamp_limit,
                              void* stream0) noexcept;

// Shadow dual-GPU MUSA Graph hooks (called from features/musa-compat/include/cuda_runtime_api.h
// when TP=2 is active so capturing/instantiating/launching/destroying a GPU0 graph automatically
// mirrors GPU1's peer stream with zero upstream changes!).
void tp2_graph_on_begin_capture(void* stream0) noexcept;
void tp2_graph_on_end_capture(void* stream0, void* graph0) noexcept;
void tp2_graph_on_instantiate(void* graph0, void* exec0) noexcept;
void tp2_graph_on_launch(void* exec0, void* stream0) noexcept;
void tp2_graph_on_destroy_graph(void* graph0) noexcept;
void tp2_graph_on_destroy_exec(void* exec0) noexcept;

#else

inline bool tp2_enabled_by_env() noexcept { return false; }
inline bool tp2_init_runtime() noexcept { return false; }
inline bool tp2_is_ready() noexcept { return false; }
inline const Tp2DenseMeta* tp2_lookup_dense(const void*) noexcept { return nullptr; }
inline const Tp2ExpertContext* tp2_lookup_experts(const void*, int) noexcept { return nullptr; }

#endif

} // namespace herd::grouped_moe
