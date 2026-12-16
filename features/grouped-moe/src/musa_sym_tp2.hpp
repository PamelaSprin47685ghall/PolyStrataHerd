#pragma once

// Wave CDM-10B: Symmetric Zero-Host BAR2-Spin TP+EP=2 for Dual MTT S80 (mp_21).
//
// Architecture (Scheme X — Dual Full-Layer Symmetric Qwen4 Engines, zero upstream changes):
//   - Both GPU0 (rank=0) and GPU1 (rank=1) own full layers [0..n_layer_) (+ optional blk.40 draft)
//     at exact half-width geometry:
//       * GDN 30L: k_heads 16->8, v_heads 32->16, d_inner 4096->2048, conv_dim 8192->4096
//                  (4-way [Q,K,V,Z] split on attn_qkv_gate, 3-way on ssm_conv1d, 2-way on beta_alpha,
//                   column split on ssm_out).
//       * QSA 10L (+ blk.40): n_head 16->8, n_kv 2->1, head_dim=256 (column split on attn_output;
//                  indexer & norms replicated for bit-identical top-K block selection).
//       * Routed MoE 41L: 128 even experts on rank 0, 128 odd experts on rank 1, exact global
//                  Top-8 routing with non-local slots marked eid=-1, wt=0.0f (0-ULP equivalent
//                  to single-card 256-expert routing; combine skips eid<0 to prevent 0*NaN).
//       * Shared Expert 41L: n_ff_shexp 512->256 (gate/up row-split, down column-split; shares the
//                  same BAR2 AllReduce with Routed MoE -> strictly 2 AllReduces/layer!).
//       * lm_head (output.weight): segmented-balanced 50/50 split so BOTH full vocab (248,320)
//                  AND draft vocab (131,072) split evenly 50/50 across GPU0 & GPU1, merging only
//                  8 B/row (val, global_tok) over BAR2 with deterministic tie-breaking (smaller ID).
//       * GR (2x hc), PLE (blk.1), router gate_inp, sh_gate_inp: replicated (~410 MiB/card).
//   - Synchronization:
//       * Double-buffered Ping-Pong BAR2 P2P mailboxes (slot = (seq - 1) & 1) with GPU-resident
//         monotonic sequence counters -> mathematically immune to consecutive-round overwrite
//         races, zero cross-device musaEvent/musaMemcpyPeerAsync, zero host sync, and 100%
//         capturable/replayable in symmetric dual-GPU MUSA Graphs!
//       * Persistent GPU1 PeerWorker thread keeps cold paths / prefill lockstep-deadlock-free.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>

namespace herd::grouped_moe {

struct ImmaU4DenseMeta;

// Strict fail-closed parser for HERD_MUSA_SYM_TP2 (host-testable without __MUSA_BUILD__).
// Accepts nullptr / "" / "0" -> false, "1" -> true; any other value aborts immediately.
inline bool sym_tp2_parse_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_MUSA_SYM_TP2='%s' (expected '0' or '1')\n",
                 v);
    std::abort();
}

// Strict fail-closed parser for HERD_ROCM_SYM_TP2 (host-testable without HIP build).
// Accepts nullptr / "" / "0" -> false, "1" -> true; any other value aborts immediately.
inline bool sym_tp2_parse_rocm_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2='%s' (expected '0' or '1')\n",
                 v);
    std::abort();
}

// Strict fail-closed parser for HERD_ROCM_SYM_TP2_AR_FP16 (host-testable without HIP build).
// Accepts nullptr / "" / "0" -> false (exact FP32 mailbox), "1" -> true (2x compressed FP16 mailbox);
// any other value aborts immediately.
inline bool sym_tp2_parse_rocm_ar_fp16_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_AR_FP16='%s' (expected '0' or '1')\n",
                 v);
    std::abort();
}

// Segmented-balanced 50/50 vocabulary split so both [0..draft_vocab) and [draft_vocab..n_vocab)
// divide evenly across rank 0 and rank 1 (64-row aligned for IMMA U3_g256).
// Example (n_vocab=248320, draft_vocab=131072):
//   Rank 0: [0 .. 65536) U [131072 .. 189696)  (124,160 rows; first 65,536 cover even half of draft)
//   Rank 1: [65536 .. 131072) U [189696 .. 248320) (124,160 rows; first 65,536 cover other half of draft)
struct SymTp2VocabLayout {
    int n_vocab = 0;
    int draft_vocab = 0;
    int half_draft = 0;
    int seg_b_start0 = 0;
    int seg_b_len0 = 0;
    int seg_b_start1 = 0;
    int seg_b_len1 = 0;
    int local_rows0 = 0;
    int local_rows1 = 0;

    inline int local_rows(int rank) const noexcept {
        return (rank == 0) ? local_rows0 : local_rows1;
    }

    inline int local_to_global(int rank, int local_idx) const noexcept {
        if (local_idx < half_draft) {
            return (rank == 0) ? local_idx : (half_draft + local_idx);
        }
        const int tail_off = local_idx - half_draft;
        return (rank == 0) ? (seg_b_start0 + tail_off) : (seg_b_start1 + tail_off);
    }

    // Active local row count to cover global prefix [0 .. eff_vocab) when eff_vocab is either
    // draft_vocab (exact 50/50 -> half_draft on each rank) or n_vocab (local_rows(rank)).
    inline int active_rows_for(int rank, int eff_vocab) const noexcept {
        if (eff_vocab <= 0 || eff_vocab >= n_vocab) return local_rows(rank);
        if (eff_vocab == draft_vocab) return half_draft;
        // General fallback: keep only rows whose global ID < eff_vocab (clipped at segment boundaries)
        if (eff_vocab <= half_draft) {
            return (rank == 0) ? eff_vocab : 0;
        }
        if (eff_vocab <= draft_vocab) {
            return (rank == 0) ? half_draft : (eff_vocab - half_draft);
        }
        if (eff_vocab <= seg_b_start1) {
            return (rank == 0) ? (half_draft + (eff_vocab - seg_b_start0)) : half_draft;
        }
        return (rank == 0) ? local_rows0 : (half_draft + (eff_vocab - seg_b_start1));
    }
};

inline SymTp2VocabLayout sym_tp2_make_vocab_layout(int n_vocab, int draft_vocab) noexcept {
    SymTp2VocabLayout lay{};
    lay.n_vocab = n_vocab;
    const int eff_draft = (draft_vocab > 0 && draft_vocab < n_vocab)
                              ? (draft_vocab & ~127)
                              : (n_vocab & ~127);
    lay.draft_vocab = eff_draft;
    lay.half_draft = eff_draft / 2;
    const int tail = n_vocab - eff_draft;
    const int len0 = (tail > 0) ? (((tail / 2) + 63) & ~63) : 0;
    lay.seg_b_start0 = eff_draft;
    lay.seg_b_len0 = (len0 <= tail) ? len0 : tail;
    lay.seg_b_start1 = eff_draft + lay.seg_b_len0;
    lay.seg_b_len1 = tail - lay.seg_b_len0;
    lay.local_rows0 = lay.half_draft + lay.seg_b_len0;
    lay.local_rows1 = lay.half_draft + lay.seg_b_len1;
    return lay;
}

// Deterministic tie-breaking pick merge (larger logit wins; exact tie picks smaller global token ID).
struct SymTp2Pick {
    float val;
    int32_t tok;
};

inline SymTp2Pick sym_tp2_merge_pick(SymTp2Pick a, SymTp2Pick b) noexcept {
    if (b.val > a.val) return b;
    if (a.val > b.val) return a;
    return (b.tok < a.tok) ? b : a;
}

// Registered per-Engine metadata for active symmetric TP+EP=2 instances.
struct SymTp2EngineInfo {
    const void* engine = nullptr;
    void* stream = nullptr;
    int rank = -1; // 0 (GPU0) or 1 (GPU1)
    int orig_k_heads = 0;
    int orig_v_heads = 0;
    int orig_d_inner = 0;
    int orig_conv_dim = 0;
    int orig_n_head = 0;
    int orig_n_kv = 0;
    int orig_n_ff_shexp = 0;
    int orig_n_expert = 0;
    int orig_n_used = 0;
    SymTp2VocabLayout vocab{};
    bool geom_applied = false;
};

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

// Environment & runtime lifecycle (strict fail-closed, Mystery 2 zero-leak cleanup).
bool sym_tp2_enabled_by_env() noexcept;
bool sym_tp2_init_runtime() noexcept;
bool sym_tp2_is_ready() noexcept;
void sym_tp2_cleanup_all() noexcept;

// Per-Engine registration (for O(1) lookup inside seams without touching upstream Engine layout).
bool sym_tp2_register_engine(const SymTp2EngineInfo& info) noexcept;
void sym_tp2_update_engine_stream(const void* engine, void* stream) noexcept;
void sym_tp2_unregister_engine(const void* engine) noexcept;
const SymTp2EngineInfo* sym_tp2_lookup_engine(const void* engine) noexcept;
const SymTp2EngineInfo* sym_tp2_lookup_stream(const void* stream) noexcept;

// Persistent GPU1 PeerWorker for deadlock-free lockstep cold paths / prefill.
void sym_tp2_run_parallel_with_gpu1(std::function<void()> fn0, std::function<void()> fn1);

// 1. Symmetric Zero-Host BAR2 P2P AllReduce (in-place FP32 sum across GPU0 & GPU1).
//    - rows <= 8, dim <= 2048: single 1-CTA 256T zero-atomic Ping-Pong BAR2 kernel.
//    - rows > 8 (prefill): chunked 3-kernel zero-atomic Ping-Pong BAR2 sequence.
//    - 100% capturable and replayable inside symmetric dual-GPU MUSA Graphs.
bool sym_tp2_allreduce_f32_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept;

// 2. Single-launch Fused MoE Combine (skips ids<0 -> 0*NaN immune!) + Shared Gate +
//    Zero-Host BAR2 P2P AllReduce + GR Residual Write (Decode / Window rows <= 31).
bool sym_tp2_moe_combine_allreduce_gr_write(int rank,
                                            float* r_io, const float* fo_partial, const float* sg,
                                            const float* d_buf, const float* wts, const int32_t* ids,
                                            const float* inject, float* tap_out, int64_t tap_stride,
                                            int n_embd, int n_used, int hc, int rows,
                                            void* stream) noexcept;

// 3. Prefill / Host-MoE path: accumulate local experts (explicitly skipping ids<0 -> 0*NaN immune!)
//    into fo_partial, then run BAR2 P2P AllReduce in-place on fo_partial.
bool sym_tp2_moe_sum_allreduce_f32(int rank,
                                   const float* d_buf, const int32_t* ids, const float* wts,
                                   float* fo_inout, int n_embd, int n_used, int rows,
                                   void* stream) noexcept;

// 4. Exact Global Top-8 Even/Odd Parity Filter: keeps global normalized weights verbatim,
//    sets non-local slots ((eid & 1) != rank) to eid = -1, wt = 0.0f.
bool sym_tp2_filter_parity_ids(int32_t* ids, float* wts, int total_slots, int rank,
                               void* stream) noexcept;

// 5. Segmented-Balanced Dual-GPU U3_g256 lm_head Argmax (full 248k or draft 131k):
//    Each rank runs U3_g256 argmax on its own local half rows (124,160 or 65,536), maps local
//    indices to exact global token IDs, exchanges 8 B/row over BAR2 Ping-Pong mailbox, and
//    writes deterministic merged Likeliest (token, logit) to out_likeliest on BOTH ranks
//    (or whichever rank supplies non-null out_likeliest).
bool sym_tp2_lmhead_argmax_segmented(int rank, const SymTp2VocabLayout& vocab,
                                     const ImmaU4DenseMeta& w_local, const float* x_local,
                                     int rows, int eff_vocab, float out_scale,
                                     void* out_likeliest, void* scratch, size_t scratch_bytes,
                                     void* stream) noexcept;

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Standalone HIP helpers for Sym-TP2 (avoids pulling in MUSA-only musa_sym_pp.{hpp,hip}).
// Wave R5-B: 8 slots so Sym-TP2 B=8 --batch-mtp drafts all 8 sequences in a single blk.40 pass.
struct SymMtpHPtrs {
    const float* p[8];
};
bool sym_tp2_broadcast_hc_rows(const float* cur_in, float* r_out,
                               int tot_rows, int streams, int n_embd,
                               void* stream) noexcept;
bool sym_tp2_mtp_eh_concat_ptrs(const float* e, SymMtpHPtrs h_ptrs,
                                const float* w_enorm, const float* w_hnorm,
                                float* eh_in, int n_embd, int hc, int m, float eps,
                                void* stream) noexcept;

// Wave R14-A: 8-slot batched D2D f32 copy descriptors & host launcher (replaces 8x serial
// __amd_rocclr_copyBuffer blit lock contention in B=8 --batch-mtp commit_all Phase B).
struct SymTp2CopyDsts8 {
    float* p[8];
};
struct SymTp2CopySrcs8 {
    const float* p[8];
};
bool sym_tp2_batched_copy_f32_ptrs(SymTp2CopyDsts8 dsts, SymTp2CopySrcs8 srcs,
                                   size_t n_floats, int count, void* stream) noexcept;

// Wave R15-A: Fused Per-Row FP16 AllReduce + GR-Prep (RMSNorm + unsigned-offset grouped quant)
// eliminating 80x imma_gr_prep_norm_quant_s8_kernel launches and 25 MiB/step HBM traffic.
// Wave R19-B2c: Optional Wave32 Group-Quantized INT8 AllReduce wire format (default FP16).
enum class SymTp2ArFmt : int {
    kFp16 = 0,
    kI8G64 = 1,
    kI8G256 = 2,
};
SymTp2ArFmt sym_tp2_parse_rocm_ar_fmt_env_value(const char* v) noexcept;
SymTp2ArFmt sym_tp2_rocm_ar_fmt() noexcept;

bool sym_tp2_rocm_ar_gr_prep_ready(int rows) noexcept;

bool sym_tp2_allreduce_gr_prep_f32(int rank, float* r_io, const float* block_out,
                                   const float* prev_inj, const float* w_norm,
                                   float* gr_xn, uint32_t* seg_u32, float* seg_sc,
                                   float* seg_gsum, int32_t* seg_xsum,
                                   int n_embd, int hc, int rows, int group_size,
                                   float eps, void* stream) noexcept;

bool sym_tp2_moe_combine_ar_gr_prep(int rank, float* r_io, const float* fo_partial,
                                    const float* sg, const float* d_buf,
                                    const float* wts, const int32_t* ids,
                                    const float* inject, const float* w_norm,
                                    float* gr_xn, uint32_t* seg_u32, float* seg_sc,
                                    float* seg_gsum, int32_t* seg_xsum,
                                    int n_embd, int n_used, int hc, int rows,
                                    int group_size, float eps, void* stream) noexcept;
#endif

#else

inline bool sym_tp2_enabled_by_env() noexcept { return false; }
inline bool sym_tp2_init_runtime() noexcept { return false; }
inline bool sym_tp2_is_ready() noexcept { return false; }
inline void sym_tp2_cleanup_all() noexcept {}
inline const SymTp2EngineInfo* sym_tp2_lookup_engine(const void*) noexcept { return nullptr; }
inline const SymTp2EngineInfo* sym_tp2_lookup_stream(const void*) noexcept { return nullptr; }

#endif

} // namespace herd::grouped_moe
