#pragma once

// Wave E-Sym: Symmetric Dual MTT S80 (mp_21) PP-Dense (20+20, zero mirror) +
//             2-Engine Tell-Not-Ask Direct DMA D2D + Continuous Interleaved Tik-Tok +
//             Optional Symmetric 40-Layer 128+128 EP=2 (zero single-stream idle).
//
// Hardware-verified invariants on 2x MTT S80 (mtgpu 5.2.0 / MUSA 4.3.0):
//   1. Direct hardware Copy Engine DMA via cudaMemcpyAsync(peer_dst, local_src, bytes,
//      cudaMemcpyDeviceToDevice, st_dma) after cudaDeviceEnablePeerAccess(0<->1):
//      - 87.8% concurrent overlap with full SM compute, immune to SM spin-wait blocking,
//      - 92.7% end-to-end utilization in 2-Engine Fork/Join Shadow MUSA Graphs (50/50 PASS),
//      - Zero driver export-semaphore crashes.
//   2. Small-message ultra-low-latency path (<= 8 KiB, single-stream G1):
//      - BAR2 P2P 1-CTA Per64-INT8 Posted Write (6.1-7.9 us one-way, 0 ordering errors across
//        2000 rounds; Graph 4B flag RTT 9.53 us).
//   3. Compute-First, Late-Wait Tik-Tok discipline:
//      - Never launch a spin-wait kernel on a second Compute Stream competing with compute on
//        the same card (mp_21 serializes Compute Streams -> 3.45x stall or deadlock).
//      - Instead, fork Direct DMA D2D onto the card's dedicated Copy Stream via same-device
//        EventRecord + StreamWaitEvent, immediately compute the other micro-batch on st_comp,
//        and late-wait with a 1-thread clock64() 8-cycle (~0.64 us) backoff flag kernel.
//   4. Strict dual-card symmetry:
//      - Plan A (HERD_MUSA_SYM_PP=1, default ON for 2-card split_):
//        Dense/KV/GDN split 20+20 (zero mirror, saves ~2 GiB/card) + 40/40 ALL-U4 experts,
//        GPU0 Whole-Pass MUSA Graph, step_picks_ propagation to GPU1 (8B picks vs 1 MiB/row),
//        2-Engine Direct DMA D2D handoff, and B2+ continuous interleaved Tik-Tok (~97% util).
//      - Plan B (HERD_MUSA_SYM_PP=1 + HERD_MUSA_SYM_EP2=1):
//        Same 20+20 PP-Dense/KV/GDN skeleton + 40-layer symmetric 128+128 EP=2 routed experts
//        so single-stream G1 also uses both GPUs on every MoE layer (zero single-stream idle).

#include <cstddef>
#include <cstdint>

namespace strata::poly {
class Engine;
}

namespace herd::grouped_moe {

struct ImmaU4DenseMeta;

struct SymEp2Context {
    const void* engine0 = nullptr; // GPU0 Engine (layers [lo0, hi0))
    const void* engine1 = nullptr; // GPU1 Engine (layers [lo1, hi1))
    int n_embd = 0;
    int n_ff = 0;
    int n_expert_total = 0;        // 256
    int n_expert_half = 0;         // 128 per card (exact 1:1 symmetric storage!)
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

    // Symmetric per-card expert slot tables [n_layers * 128] on GPU0 and GPU1
    void** d_slots[2] = {nullptr, nullptr};
};

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

// Environment configuration queries
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool sym_pp_parse_rocm_env_value(const char* v) noexcept;
#endif
bool sym_pp_enabled_by_env() noexcept;
bool sym_ep2_enabled_by_env() noexcept;
bool sym_split_lmhead_enabled_by_env() noexcept;
bool sym_pp_gpu0_draft_enabled_by_env() noexcept;
int sym_tiktok_burst() noexcept;

// Runtime lifecycle (idempotent; MUSA uses BAR2 P2P + 2-Engine DMA, HIP uses canPeer=0 Coherent-Host mailboxes).
bool sym_pp_init_runtime(bool with_ep2 = false) noexcept;
bool sym_pp_is_ready() noexcept;
bool sym_ep2_is_ready() noexcept;
void sym_pp_cleanup_all() noexcept;

// Double-buffered pinned host staging for zero-stall async H2D in continuous Tik-Tok.
float* sym_pp_host_r(int slot, size_t min_floats) noexcept;
long long* sym_pp_host_at(int dev, int slot, size_t min_items) noexcept;
void sym_pp_wait_h2d_done(int dev, int slot) noexcept;
void sym_pp_mark_h2d_done(int dev, int slot, void* st) noexcept;

// 2-Engine Tell-Not-Ask Direct DMA D2D activation handoff (GPU0 -> GPU1):
//   - send: forks from GPU0 st0 via same-device event -> dma_st[0] pushes r0 -> inbox1[slot]
//           and 4B monotonic flag -> flag1[slot] via cudaMemcpyDeviceToDevice, then marks
//           ev_dma_done[0][slot] so next stage0 launch protects r0 without host sync.
//   - protect_r0: makes GPU0 st0 wait on ev_dma_done[0][prev_slot] (0 us in steady state)
//                 before overwriting e0->r_ on the next Tik-Tok beat.
//   - recv: launches 1-thread clock64() 8-cycle backoff wait_flag on GPU1 st1, then copies
//           inbox1[slot] -> e1->r_ locally on GPU1 (100% MUSA Graph capturable!).
bool sym_pp_protect_r0(int prev_slot, void* st0) noexcept;
bool sym_pp_send_r_async(int slot, const float* r0, size_t bytes, void* st0,
                         float* host_pass_dst = nullptr,
                         const float* extra_src0 = nullptr,
                         size_t extra_bytes = 0) noexcept;
void sym_pp_wait_dma_done(int slot) noexcept;
bool sym_pp_recv_r_async(int slot, float* r1, size_t bytes, void* st1) noexcept;
// Wave X17-A: Scatter cross-card GPU0 DFlash-2 tap rows from pp_tap_inbox1[slot] into GPU1 landing.
bool sym_pp_scatter_g0_taps_async(int slot, float* landing, int out_row_off, int rows,
                                  int n_taps, int g0_n_taps, const int* g0_slot_ids,
                                  int n_embd, void* st1) noexcept;

// Wave CDM-11: Reverse GPU1 -> GPU0 2-Engine Direct DMA D2D handoff for blk.40 draft hn_ (64 KiB/beat):
//   - protect_hn1: GPU1 st1 waits on ev_dma_done[1][prev_slot] before overwriting e1->hn_+dh.
//   - send_hn_to_gpu0: GPU1 st1 bumps monotonic pp_hn_seq_tx1[slot] & forks dma_st[1] to push
//     e1->hn_+dh -> pp_hn_inbox0[slot] and 4B pp_hn_flag0[slot] on GPU0 (0 host sync!).
//   - wait_hn_dma_done: host-synchronizes ev_dma_done[1][slot] for clean exit drain.
//   - recv_hn_on_gpu0: GPU0 draft stream waits on pp_hn_flag0[slot] and copies pp_hn_inbox0[slot] -> hn0.
bool sym_pp_protect_hn1(int prev_slot, void* st1) noexcept;
bool sym_pp_send_hn_to_gpu0_async(int slot, const float* hn1, size_t bytes, void* st1) noexcept;
void sym_pp_wait_hn_dma_done(int slot) noexcept;
bool sym_pp_recv_hn_on_gpu0_async(int slot, float* hn0, size_t bytes, void* st0) noexcept;

// Direct DMA D2D synchronous handoff for large single-stream eval/prefill (bypasses host copy).
bool sym_pp_copy_r_direct_d2d(const float* r0, void* st0, float* r1, void* st1, size_t bytes) noexcept;

#if defined(__MUSA_BUILD__)
// Wave M1B (O-22) + Wave M3 (O-22b/22c): Single-stream dual-S80 split U3 lm_head (1940+1940).
bool sym_lmhead_split_ensure(const ImmaU4DenseMeta& w_gpu1) noexcept;
bool sym_lmhead_launch_gpu0(int rows, int logical_n_out, float out_scale, void* st0,
                            int split_blocks_override = 0) noexcept;
bool sym_lmhead_run_gpu1(const ImmaU4DenseMeta& w_gpu1, const float* x_gpu1, int rows,
                         int logical_n_out, float out_scale, void* out_likeliest,
                         void* scratch, size_t scratch_bytes, void* st1,
                         int split_blocks_override = 0) noexcept;
void sym_lmhead_abort_gpu0_wait(void* st1) noexcept;
#endif

// Wave M4-E1 + Wave N4-A + Wave X9-B: Multi-row Batched blk.40 MTP draft helpers (m in [1..8] non-contiguous seqs).
struct SymMtpHPtrs4 {
    const float* p[4];
};
#if defined(__MUSA_BUILD__)
using SymMtpHPtrs = SymMtpHPtrs4;
#endif
struct SymMtpHPtrs8 {
    const float* p[8];
};
struct SymMtpHPtrs16 {
    const float* p[16];
};
bool sym_mtp_eh_concat_ptrs(const float* e, SymMtpHPtrs4 h_ptrs,
                            const float* w_enorm, const float* w_hnorm,
                            float* eh_in, int n_embd, int hc, int m, float eps,
                            void* stream) noexcept;
// Wave N4-A (X-Ray Mine B): Device-side 4-pointer table staged outside DRBT graph (0 copy2, 0 graph-key blowup!).
bool sym_pp_stage_drbt_hptrs(int slot, const SymMtpHPtrs4& h_ptrs, void* st1,
                             const float* const** out_d_ptrs) noexcept;
// Wave X9-B: Device-side 8-pointer table staged outside DRW2B merged graph (hit_n + sub_m <= 8, 0 graph-key blowup!).
bool sym_pp_stage_drw2b_hptrs(int slot, const SymMtpHPtrs8& h_ptrs, int count, void* st1,
                              const float* const** out_d_ptrs) noexcept;
// Wave X21-C: Device-side 16-pointer table staged outside single-pass DRW2B_R16 (hit_n + sub_m <= 16).
bool sym_pp_stage_drw2b_hptrs16(int slot, const SymMtpHPtrs16& h_ptrs, int count, void* st1,
                                const float* const** out_d_ptrs) noexcept;
// Wave X35-B: Single contiguous 131456 B H2D staging (emb + at + hptrs16) & independent-stream 64B D2H for DRW2B.
float* sym_pp_drw2b_combo_begin(int slot) noexcept;
bool sym_pp_drw2b_combo_stage16(int slot, const SymMtpHPtrs16& h_ptrs, int count,
                                const int64_t* all_pos, const int64_t* all_turn, void* st1,
                                float** out_cur, long long** out_at,
                                const float* const** out_hptrs) noexcept;
bool sym_pp_drw2b_d2h_async(int slot, void* h_dst, const void* d_dst, size_t bytes, void* st1) noexcept;
bool sym_pp_drw2b_d2h_wait(int slot) noexcept;
// Wave X42-A: Device-indexed single-GPU/dual-GPU DRW2B & picks staging (decoupled from P2P sym_pp_is_ready() & dev=1).
bool sym_pp_stage_drw2b_hptrs16_dev(int dev, int slot, const SymMtpHPtrs16& h_ptrs, int count, void* st,
                                    const float* const** out_d_ptrs) noexcept;
float* sym_pp_drw2b_combo_begin_dev(int dev, int slot) noexcept;
bool sym_pp_drw2b_combo_stage16_dev(int dev, int slot, const SymMtpHPtrs16& h_ptrs, int count,
                                    const int64_t* all_pos, const int64_t* all_turn, void* st,
                                    float** out_cur, long long** out_at,
                                    const float* const** out_hptrs) noexcept;
bool sym_pp_draft_picks_buf_dev(int dev, void** out_d, void** out_h, int* out_cap) noexcept;
// Wave X11-A: Zero-cold-record 4-byte device-side parity table staged outside packed_tiktok graphs (2 devs x 2 mb_slots).
bool sym_pp_stage_gdn_parity(int dev, int mb_slot, const uint8_t* h_parity, int count,
                             void* stream, const uint8_t** out_d_parity) noexcept;
bool sym_mtp_eh_concat_dptrs(const float* e, const float* const* d_h_ptrs,
                             const float* w_enorm, const float* w_hnorm,
                             float* eh_in, int n_embd, int hc, int m, float eps,
                             void* stream) noexcept;
bool sym_pp_draft_picks_buf(void** out_d, void** out_h, int* out_cap) noexcept;
// Wave CDM-9B (B1): GPU 1->streams broadcast of compact [tot_rows, n_embd] embeddings in cur_in
// into [tot_rows, streams, n_embd] in r_out (4x smaller H2D & 0 redundant CPU stream memcpy).
bool sym_pp_broadcast_hc_rows(const float* cur_in, float* r_out,
                              int tot_rows, int streams, int n_embd,
                              void* stream) noexcept;

// Wave X3-C: Lazy GPU-resident draft tok_embd (first `dev_vocab` rows) + 1-CTA 0-shfl
// device-side embedding lookup & optional in-place at_io[0..1] advance from a Likeliest pick.
bool sym_pp_dev_embed_ensure(int dev, const void* host_tok_embd, uint32_t tok_type,
                             size_t tok_row_bytes, int dev_vocab, int n_embd) noexcept;
bool sym_pp_dev_embed_from_pick(int dev, const void* src_pick_likeliest, float* dst_cur,
                                long long* at_io, int src_at_row, void* stream) noexcept;
void sym_pp_dev_embed_cleanup() noexcept;

#if defined(__MUSA_BUILD__)
// Plan B: Symmetric 40-layer 128+128 EP=2 registry & bidirectional execution (owner_dev in {0, 1}).
bool sym_ep2_register(const SymEp2Context& ctx,
                      const void* const* h_slots0, size_t entries0,
                      const void* const* h_slots1, size_t entries1) noexcept;
const SymEp2Context* sym_ep2_lookup(const void* engine_key, int il, int* out_owner_dev) noexcept;
void sym_ep2_sync_peer(int peer_dev) noexcept;

// Bidirectional symmetric EP=2 MoE Decode (1 <= rows <= 31, owner_dev in {0, 1}):
//   - rows == 1: ultra-low-latency BAR2 1-CTA Per64-INT8 Posted Write (6-8 us) -> 4+4 experts.
//   - rows >= 2: 2-Engine Direct DMA D2D Tell-Not-Ask + Compute-First Tik-Tok -> 4+4 experts.
bool sym_ep2_moe_decode(const SymEp2Context& ctx, int owner_dev, int layer_idx,
                        const float* rl_owner, const float* xn_owner,
                        float* h_owner, float* d_owner, float* fo_owner,
                        void* x_scratch_owner, size_t x_scratch_bytes,
                        void* h_scratch_owner, size_t h_scratch_bytes,
                        int rows, int n_used_total, float clamp_limit,
                        void* st_owner) noexcept;

// Bidirectional symmetric EP=2 MoE Prefill (rows >= 1, owner_dev in {0, 1}):
//   Uses 2-Engine Direct DMA D2D chunked Tik-Tok for 88% compute-DMA overlap.
bool sym_ep2_moe_prefill(const SymEp2Context& ctx, int owner_dev, int layer_idx,
                         const float* rl_owner, const float* xn_owner,
                         float* hx_owner, float* dx_owner, float* fo_owner,
                         void* mq_owner, size_t mq_bytes,
                         void* mq2_owner, size_t mq2_bytes,
                         int32_t* tab_owner, size_t tab_ints,
                         int rows, int n_used_total, float clamp_limit,
                         void* st_owner) noexcept;
#else
inline const SymEp2Context* sym_ep2_lookup(const void*, int, int*) noexcept { return nullptr; }
inline void sym_ep2_sync_peer(int) noexcept {}
#endif

// Weak-hooked bridge invoked by batch-copy-draft's serve step closure when split_ && next_.
bool musa_sym_pp_bgen_step(strata::poly::Engine& e, void* session,
                           const void* slots_vec, int slot_count,
                           bool (*is_eos_fn)(const void*, int32_t)) noexcept;

// Wave X69: In-Graph 1-thread clock64() timestamp probe (HERD_MUSA_PROFILE_STAGE=4, default OFF).
uint64_t* sym_pp_graph_ts_buf(int dev, int cap) noexcept;
void sym_pp_graph_ts_mark(uint64_t* d_buf, int idx, void* stream) noexcept;
bool sym_pp_graph_ts_read(uint64_t* d_buf, uint64_t* h_buf, int n, void* stream) noexcept;

// Wave X93 Campaign 1: Controlled CDM CsFence-skip overlap runtime (HERD_MUSA_CDM_OVERLAP=1, default OFF).
bool musa_cdm_overlap_enabled() noexcept;
void musa_cdm_overlap_register_disjoint_pair(const void* fn_prev, const void* fn_next) noexcept;
void musa_cdm_overlap_mark_disjoint_next(void* stream) noexcept;
void musa_cdm_overlap_begin_instantiate(void* graph, const char* tag) noexcept;
void musa_cdm_overlap_end_instantiate(void* graph_exec) noexcept;
void musa_cdm_overlap_before_launch(void* graph_exec) noexcept;
void musa_cdm_overlap_after_launch(void* graph_exec) noexcept;
void musa_cdm_overlap_destroy_exec(void* graph_exec) noexcept;

// Wave X93 Campaign 1: GPU1 node#301 bar-safe float4 copy kernel (HERD_MUSA_GPU1_HN_COPY_KERNEL=1, default OFF).
bool musa_gpu1_hn_copy_kernel_enabled() noexcept;
void musa_launch_copy_f32_vec4_bar_safe(float* dst, const float* src, int n_f32, void* stream) noexcept;
const void* musa_copy_f32_vec4_bar_safe_fn_ptr() noexcept;

#else

inline bool sym_pp_enabled_by_env() noexcept { return false; }
inline bool sym_ep2_enabled_by_env() noexcept { return false; }
inline bool sym_pp_gpu0_draft_enabled_by_env() noexcept { return false; }
inline bool sym_pp_is_ready() noexcept { return false; }
inline bool sym_ep2_is_ready() noexcept { return false; }
inline bool sym_pp_protect_hn1(int, void*) noexcept { return false; }
inline bool sym_pp_send_hn_to_gpu0_async(int, const float*, size_t, void*) noexcept { return false; }
inline void sym_pp_wait_hn_dma_done(int) noexcept {}
inline bool sym_pp_recv_hn_on_gpu0_async(int, float*, size_t, void*) noexcept { return false; }
inline bool sym_pp_scatter_g0_taps_async(int, float*, int, int, int, int, const int*, int, void*) noexcept {
    return false;
}
inline const SymEp2Context* sym_ep2_lookup(const void*, int, int*) noexcept { return nullptr; }
struct SymMtpHPtrs4 {
    const float* p[4];
};
using SymMtpHPtrs = SymMtpHPtrs4;
struct SymMtpHPtrs8 {
    const float* p[8];
};
struct SymMtpHPtrs16 {
    const float* p[16];
};
inline bool sym_mtp_eh_concat_ptrs(const float*, SymMtpHPtrs4, const float*, const float*,
                                   float*, int, int, int, float, void*) noexcept { return false; }
inline bool sym_pp_stage_drbt_hptrs(int, const SymMtpHPtrs4&, void*, const float* const**) noexcept { return false; }
inline bool sym_pp_stage_drw2b_hptrs(int, const SymMtpHPtrs8&, int, void*, const float* const**) noexcept { return false; }
inline bool sym_pp_stage_drw2b_hptrs16(int, const SymMtpHPtrs16&, int, void*, const float* const**) noexcept { return false; }
inline float* sym_pp_drw2b_combo_begin(int) noexcept { return nullptr; }
inline bool sym_pp_drw2b_combo_stage16(int, const SymMtpHPtrs16&, int, const int64_t*, const int64_t*, void*,
                                       float**, long long**, const float* const**) noexcept { return false; }
inline bool sym_pp_drw2b_d2h_async(int, void*, const void*, size_t, void*) noexcept { return false; }
inline bool sym_pp_drw2b_d2h_wait(int) noexcept { return true; }
inline bool sym_pp_stage_drw2b_hptrs16_dev(int, int, const SymMtpHPtrs16&, int, void*,
                                           const float* const**) noexcept { return false; }
inline float* sym_pp_drw2b_combo_begin_dev(int, int) noexcept { return nullptr; }
inline bool sym_pp_drw2b_combo_stage16_dev(int, int, const SymMtpHPtrs16&, int, const int64_t*, const int64_t*, void*,
                                           float**, long long**, const float* const**) noexcept { return false; }
inline bool sym_pp_draft_picks_buf_dev(int, void**, void**, int*) noexcept { return false; }
inline bool sym_pp_stage_gdn_parity(int, int, const uint8_t*, int, void*, const uint8_t**) noexcept { return false; }
inline bool sym_mtp_eh_concat_dptrs(const float*, const float* const*, const float*, const float*,
                                    float*, int, int, int, float, void*) noexcept { return false; }
inline bool sym_pp_draft_picks_buf(void**, void**, int*) noexcept { return false; }
inline bool sym_pp_broadcast_hc_rows(const float*, float*, int, int, int, void*) noexcept { return false; }
inline bool sym_pp_dev_embed_ensure(int, const void*, uint32_t, size_t, int, int) noexcept { return false; }
inline bool sym_pp_dev_embed_from_pick(int, const void*, float*, long long*, int, void*) noexcept { return false; }
inline void sym_pp_dev_embed_cleanup() noexcept {}
inline uint64_t* sym_pp_graph_ts_buf(int, int) noexcept { return nullptr; }
inline void sym_pp_graph_ts_mark(uint64_t*, int, void*) noexcept {}
inline bool sym_pp_graph_ts_read(uint64_t*, uint64_t*, int, void*) noexcept { return false; }
inline bool musa_cdm_overlap_enabled() noexcept { return false; }
inline void musa_cdm_overlap_register_disjoint_pair(const void*, const void*) noexcept {}
inline void musa_cdm_overlap_mark_disjoint_next(void*) noexcept {}
inline void musa_cdm_overlap_begin_instantiate(void*, const char*) noexcept {}
inline void musa_cdm_overlap_end_instantiate(void*) noexcept {}
inline void musa_cdm_overlap_before_launch(void*) noexcept {}
inline void musa_cdm_overlap_after_launch(void*) noexcept {}
inline void musa_cdm_overlap_destroy_exec(void*) noexcept {}
inline bool musa_gpu1_hn_copy_kernel_enabled() noexcept { return false; }
inline void musa_launch_copy_f32_vec4_bar_safe(float*, const float*, int, void*) noexcept {}
inline const void* musa_copy_f32_vec4_bar_safe_fn_ptr() noexcept { return nullptr; }

#endif

} // namespace herd::grouped_moe
