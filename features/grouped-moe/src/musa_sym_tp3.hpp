#pragma once

// Wave R21-C: Symmetric Zero-Host Coherent-Host Direct All-to-All TP+EP=3 Runtime &
// 2-Bank Split-Phase Ping-Pong Kernels for Triple ROCm GPUs (3x RX 6800 / gfx1030).
// Strictly HIP-only (compiles empty under MUSA to guarantee zero MUSA symbol pollution).

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>

namespace herd::grouped_moe {

constexpr int kSymTp3World = 3;
constexpr int kSymTp3Banks = 2;              // Bank A (0) / Bank B (1) independent Ping-Pong mailboxes
constexpr int kSymTp3Slots = 2;              // Double-buffered slots per bank (eliminates overwrite races)
constexpr int kSymTp3MaxRows = 16;           // Max decode/verify rows per bank (covers DFlash-2 n=8 & B=8 MTP 16)
constexpr int kSymTp3PrefillMaxRows = 1024;  // Bulk prefill chunk max rows
constexpr int kSymTp3MaxDim = 2048;          // Qwen4 n_embd = 2048
constexpr int kSymTp3FlagStride = 16;        // 16 uint32 = 64B cacheline stride per row (zero false sharing)

// Fail-closed ROCm Sym-TP3 environment parsers:
//   HERD_ROCM_SYM_TP3: unset / "" / "0" -> false (default OFF); "1" -> true; else stderr + std::abort().
inline bool sym_tp3_parse_rocm_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-tp3] FATAL: invalid HERD_ROCM_SYM_TP3='%s' "
                 "(expected unset, \"\", \"0\", or \"1\")\n",
                 v);
    std::abort();
}

// Fail-closed BAR2 P2P direct-VRAM mutual-push toggle:
//   HERD_ROCM_SYM_TP3_P2P: unset / "" / "0" -> false (default OFF); "1" -> true; else stderr + std::abort().
inline bool sym_tp3_parse_rocm_p2p_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-tp3] FATAL: invalid HERD_ROCM_SYM_TP3_P2P='%s' "
                 "(expected unset, \"\", \"0\", or \"1\")\n",
                 v);
    std::abort();
}

// Fail-closed 2-Bank Split-Phase Ping-Pong toggle:
//   HERD_ROCM_SYM_TP3_PINGPONG: unset / "" / "1" -> true (default ON when TP3 is active); "0" -> false; else abort.
inline bool sym_tp3_parse_rocm_pingpong_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-sym-tp3] FATAL: invalid HERD_ROCM_SYM_TP3_PINGPONG='%s' "
                 "(expected unset, \"\", \"1\", or \"0\")\n",
                 v);
    std::abort();
}

// Fail-closed prefill chunk max rows parser:
//   HERD_ROCM_SYM_TP3_PF_MAXROWS: unset / "" / "1024" -> 1024 (default); "512" -> 512; else stderr + std::abort().
inline int sym_tp3_parse_rocm_pf_max_rows_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0') return kSymTp3PrefillMaxRows;
    if (v[0] == '5' && v[1] == '1' && v[2] == '2' && v[3] == '\0') return 512;
    if (v[0] == '1' && v[1] == '0' && v[2] == '2' && v[3] == '4' && v[4] == '\0') return 1024;
    std::fprintf(stderr,
                 "[herd-sym-tp3] FATAL: invalid HERD_ROCM_SYM_TP3_PF_MAXROWS='%s' "
                 "(expected unset, \"\", \"512\", or \"1024\")\n",
                 v);
    std::abort();
}

inline int sym_tp3_prefill_max_rows() noexcept {
    static const int kMaxRows = sym_tp3_parse_rocm_pf_max_rows_env_value(
        std::getenv("HERD_ROCM_SYM_TP3_PF_MAXROWS"));
    return kMaxRows;
}

// Exact non-divisible-by-3 Qwen4-35B-A3B geometry for each rank in {0, 1, 2}.
// Rank 2 sits on PCIe Gen3 x16 and absorbs the extra GDN k-head & routed expert while skipping Shared Expert.
struct SymTp3Geometry {
    int rank = -1;
    bool valid = false;

    // GDN (30L): original k=16, v=32, d_inner=4096, conv=8192 (head_dim=128)
    //   Rank 0: k=5, v=10, d_in=1280, conv=2560
    //   Rank 1: k=5, v=10, d_in=1280, conv=2560
    //   Rank 2: k=6, v=12, d_in=1536, conv=3072
    int gdn_k_heads = 0;
    int gdn_v_heads = 0;
    int gdn_k_head_off = 0;
    int gdn_d_inner = 0;
    int gdn_conv_dim = 0;

    // QSA (10L + blk.40): original n_head=16, n_kv=2, head_dim=256
    //   Rank 0: n_head=6, n_kv=1, Q[0..5] -> KV 0, wo.n_in=1536
    //   Rank 1: n_head=4, n_kv=2, Q[6..7] -> KV 0 & Q[8..9] -> KV 1, wo.n_in=1024
    //   Rank 2: n_head=6, n_kv=1, Q[10..15] -> KV 1, wo.n_in=1536
    int qsa_n_head = 0;
    int qsa_n_kv = 0;
    int qsa_q_head_off = 0;
    int qsa_kv_head_off = 0;
    int qsa_wo_n_in = 0;

    // Shared Expert (41L): original n_ff_shexp=512
    //   Rank 0: run_shared=true,  sh_ff=256, sh_off=0
    //   Rank 1: run_shared=true,  sh_ff=256, sh_off=256
    //   Rank 2: run_shared=false, sh_ff=256, sh_off=0 (dummy shape, skipped at runtime -> fo=0)
    int sh_ff = 256;
    int sh_off = 0;
    bool run_shared = false;

    // Routed MoE (41L, 256 experts): eid % 3 == expert_rem
    //   Rank 0: rem=1 (85 experts), router_parity_code=49 ((3<<4)|1)
    //   Rank 1: rem=2 (85 experts), router_parity_code=50 ((3<<4)|2)
    //   Rank 2: rem=0 (86 experts), router_parity_code=48 ((3<<4)|0)
    int expert_rem = 0;
    int router_parity_code = 0;

    // Maps local GDN v-head lh in [0, gdn_v_heads) to global v-head in [0, orig_v_heads)
    // preserving v_head % orig_k_heads == gdn_k_head_off + (lh % gdn_k_heads).
    int map_gdn_v_head(int lh, int orig_k_heads = 16) const noexcept {
        if (!valid || gdn_k_heads <= 0 || lh < 0 || lh >= gdn_v_heads) return -1;
        return (lh / gdn_k_heads) * orig_k_heads + gdn_k_head_off + (lh % gdn_k_heads);
    }
};

inline bool sym_tp3_qsa_swap_12_enabled() noexcept {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    const char* v = std::getenv("HERD_ROCM_TP3_QSA_SWAP_12");
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) {
        cached = 0;
    } else if (v[0] == '1' && v[1] == '\0') {
        cached = 1;
    } else {
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_TP3_QSA_SWAP_12=\"%s\" (expected 0/1)\n", v);
        std::abort();
    }
    return cached != 0;
}

inline int sym_tp3_shared_bal_mode() noexcept {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* v = std::getenv("HERD_ROCM_TP3_SHARED_BAL");
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) {
        cached = 0;
    } else if (v[0] == '1' && v[1] == '\0') {
        cached = 1;
    } else if (v[0] == '2' && v[1] == '\0') {
        cached = 2;
    } else if (v[0] == 51 && v[1] == 0) {
        cached = 3;
    } else {
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_TP3_SHARED_BAL=\"%s\" (expected 0/1/2/3)\n", v);
        std::abort();
    }
    return cached;
}

inline bool sym_tp3_shared_bal_enabled() noexcept {
    return sym_tp3_shared_bal_mode() != 0;
}

inline SymTp3Geometry sym_tp3_geometry_for_rank(int rank) noexcept {
    const int sh_bal_mode = sym_tp3_shared_bal_mode();
    const bool qsa_swap_12 = sym_tp3_qsa_swap_12_enabled();
    SymTp3Geometry g{};
    if (rank == 0) {
        g.rank = 0;
        g.valid = true;
        g.gdn_k_heads = 5;
        g.gdn_v_heads = 10;
        g.gdn_k_head_off = 0;
        g.gdn_d_inner = 1280;
        g.gdn_conv_dim = 2560;
        g.qsa_n_head = 6;
        g.qsa_n_kv = 1;
        g.qsa_q_head_off = 0;
        g.qsa_kv_head_off = 0;
        g.qsa_wo_n_in = 1536;
        g.sh_ff = 256;
        g.sh_off = 0;
        g.run_shared = (sh_bal_mode != 1);
        g.expert_rem = 1;
        g.router_parity_code = (kSymTp3World << 4) | g.expert_rem;
    } else if (rank == 1) {
        g.rank = 1;
        g.valid = true;
        g.gdn_k_heads = 5;
        g.gdn_v_heads = 10;
        g.gdn_k_head_off = 5;
        g.gdn_d_inner = 1280;
        g.gdn_conv_dim = 2560;
        if (qsa_swap_12) {
            g.qsa_n_head = 6;
            g.qsa_n_kv = 1;
            g.qsa_q_head_off = 10;
            g.qsa_kv_head_off = 1;
            g.qsa_wo_n_in = 1536;
        } else {
            g.qsa_n_head = 4;
            g.qsa_n_kv = 2;
            g.qsa_q_head_off = 6;
            g.qsa_kv_head_off = 0;
            g.qsa_wo_n_in = 1024;
        }
        g.sh_ff = 256;
        g.sh_off = (sh_bal_mode == 0 || sh_bal_mode == 3) ? 256 : 0;
        g.run_shared = (sh_bal_mode == 0 || sh_bal_mode == 3);
        g.expert_rem = 2;
        g.router_parity_code = (kSymTp3World << 4) | g.expert_rem;
    } else if (rank == 2) {
        g.rank = 2;
        g.valid = true;
        g.gdn_k_heads = 6;
        g.gdn_v_heads = 12;
        g.gdn_k_head_off = 10;
        g.gdn_d_inner = 1536;
        g.gdn_conv_dim = 3072;
        if (qsa_swap_12) {
            g.qsa_n_head = 4;
            g.qsa_n_kv = 2;
            g.qsa_q_head_off = 6;
            g.qsa_kv_head_off = 0;
            g.qsa_wo_n_in = 1024;
        } else {
            g.qsa_n_head = 6;
            g.qsa_n_kv = 1;
            g.qsa_q_head_off = 10;
            g.qsa_kv_head_off = 1;
            g.qsa_wo_n_in = 1536;
        }
        g.sh_ff = (sh_bal_mode == 1) ? 512 : 256;
        g.sh_off = (sh_bal_mode == 2) ? 256 : 0;
        g.run_shared = (sh_bal_mode == 1 || sh_bal_mode == 2);
        g.expert_rem = 0;
        g.router_parity_code = (kSymTp3World << 4) | g.expert_rem;
    }
    return g;
}

// 3-Way 64-Row-Aligned Sharded Vocab Layout preserving exact draft prefix partitioning.
// For Qwen4 (248320, 131072):
//   local_draft = {43712, 43712, 43648}, local_tail = {39104, 39104, 39040},
//   local_rows  = {82816, 82816, 82688}.
struct SymTp3VocabLayout {
    int total_vocab = 0;
    int draft_vocab = 0;
    int local_draft[kSymTp3World] = {0, 0, 0};
    int local_tail[kSymTp3World] = {0, 0, 0};
    int local_rows[kSymTp3World] = {0, 0, 0};
    int draft_start[kSymTp3World] = {0, 0, 0};
    int tail_start[kSymTp3World] = {0, 0, 0};

    bool valid() const noexcept {
        if (total_vocab <= 0 || (total_vocab & 63) != 0) return false;
        if (draft_vocab < 0 || draft_vocab > total_vocab || (draft_vocab & 63) != 0) return false;
        int sum_d = 0, sum_t = 0, sum_r = 0;
        for (int r = 0; r < kSymTp3World; ++r) {
            if (local_draft[r] < 0 || (local_draft[r] & 63) != 0) return false;
            if (local_tail[r] < 0 || (local_tail[r] & 63) != 0) return false;
            if (local_rows[r] != local_draft[r] + local_tail[r]) return false;
            if ((local_rows[r] & 63) != 0) return false;
            sum_d += local_draft[r];
            sum_t += local_tail[r];
            sum_r += local_rows[r];
        }
        return sum_d == draft_vocab && sum_t == (total_vocab - draft_vocab) && sum_r == total_vocab;
    }

    int local_to_global(int rank, int local_row) const noexcept {
        if (rank < 0 || rank >= kSymTp3World || local_row < 0 || local_row >= local_rows[rank]) return -1;
        if (local_row < local_draft[rank]) return draft_start[rank] + local_row;
        return tail_start[rank] + (local_row - local_draft[rank]);
    }

    int rank_of_global(int global_row) const noexcept {
        if (global_row < 0 || global_row >= total_vocab) return -1;
        if (global_row < draft_vocab) {
            for (int r = 0; r < kSymTp3World; ++r) {
                if (global_row < draft_start[r] + local_draft[r]) return r;
            }
            return -1;
        }
        for (int r = 0; r < kSymTp3World; ++r) {
            if (global_row < tail_start[r] + local_tail[r]) return r;
        }
        return -1;
    }

    int global_to_local(int global_row) const noexcept {
        const int r = rank_of_global(global_row);
        if (r < 0) return -1;
        if (global_row < draft_vocab) return global_row - draft_start[r];
        return local_draft[r] + (global_row - tail_start[r]);
    }
};

inline SymTp3VocabLayout sym_tp3_make_vocab_layout(int total_vocab, int draft_vocab) noexcept {
    SymTp3VocabLayout L{};
    if (total_vocab <= 0 || (total_vocab & 63) != 0) return L;
    int dv = draft_vocab;
    if (dv <= 0 || dv >= total_vocab) {
        dv = total_vocab;
    } else {
        dv = (dv / 64) * 64;
        if (dv <= 0) dv = 64;
        if (dv > total_vocab) dv = total_vocab;
    }
    const int tail_vocab = total_vocab - dv;
    L.total_vocab = total_vocab;
    L.draft_vocab = dv;

    auto split64 = [](int n, int out[kSymTp3World]) noexcept {
        const int nb = n >> 6;
        const int q = nb / kSymTp3World;
        const int rem = nb % kSymTp3World;
        for (int r = 0; r < kSymTp3World; ++r) {
            out[r] = (q + (r < rem ? 1 : 0)) << 6;
        }
    };
    split64(dv, L.local_draft);
    split64(tail_vocab, L.local_tail);

    int d_cur = 0;
    int t_cur = dv;
    for (int r = 0; r < kSymTp3World; ++r) {
        L.draft_start[r] = d_cur;
        L.tail_start[r] = t_cur;
        L.local_rows[r] = L.local_draft[r] + L.local_tail[r];
        d_cur += L.local_draft[r];
        t_cur += L.local_tail[r];
    }
    return L;
}

// Per-Engine metadata registered during TP3 model load.
struct SymTp3EngineInfo {
    const void* engine = nullptr;
    void* stream = nullptr;
    int rank = 0;
    SymTp3Geometry geom{};
    int orig_n_head = 0;
    int orig_n_kv = 0;
    int orig_k_heads = 0;
    int orig_v_heads = 0;
    int orig_d_inner = 0;
    int orig_conv_dim = 0;
    int orig_n_ff_shexp = 0;
    SymTp3VocabLayout vocab{};
};

// Environment & lifecycle queries
bool sym_tp3_enabled_by_env() noexcept;
bool sym_tp3_p2p_enabled_by_env() noexcept;
bool sym_tp3_p2p_active() noexcept;
bool sym_tp3_pingpong_enabled_by_env() noexcept;
bool sym_tp3_init_runtime() noexcept;
bool sym_tp3_is_ready() noexcept;
void sym_tp3_cleanup_all() noexcept;

// Engine & stream registration (supports rank 0, 1, 2)
void sym_tp3_register_engine(const SymTp3EngineInfo& info) noexcept;
void sym_tp3_unregister_engine(const void* engine) noexcept;
const SymTp3EngineInfo* sym_tp3_lookup_engine(const void* engine) noexcept;
const SymTp3EngineInfo* sym_tp3_lookup_stream(const void* stream) noexcept;

// 2-Thread persistent PeerWorker pool (GPU0 main thread + persistent GPU1 & GPU2 workers).
// Throws transparently if any of the 3 ranks raises an exception.
void sym_tp3_run_parallel_3(std::function<void()> fn0,
                            std::function<void()> fn1,
                            std::function<void()> fn2);

// ============================================================================
// Synchronous 1-Launch Direct All-to-All Kernels (0-ULP strict (v0+v1)+v2)
// ============================================================================

// Bulk/per-row in-place AllReduce on buf[rows, dim] (rows in 1..512, dim == 2048).
bool sym_tp3_allreduce_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept;

// Prefill Attn/GDN fused bulk FP16 AllReduce + GR residual + RMSNorm -> r_io, gr_xn (default OFF, fail-closed).
bool sym_tp3_pf_ar_gr_norm_enabled() noexcept;
bool sym_tp3_gr_norm_quant_xn_enabled() noexcept;
bool sym_tp3_allreduce_bulk_fp16_gr_norm(int rank,
                                         float* r_io,
                                         const float* block_out,
                                         const float* prev_inject,
                                         const float* w_norm,
                                         float* gr_xn,
                                         int rows, int dim, int hc,
                                         float eps, void* stream,
                                         uint32_t* x_u32_out = nullptr,
                                         float* x_scales = nullptr,
                                         uint32_t* x_sums = nullptr) noexcept;

// Split-phase bulk FP16 AllReduce for Prefill Tik-Tok (double-slot prefill_buf_d / prefill_flag_d).
bool sym_tp3_push_bulk_fp16(int rank, const float* buf, int rows, int dim, uint32_t seq_off, void* stream,
                            const float* d_buf = nullptr, const int32_t* ids = nullptr,
                            const float* wts = nullptr, int n_used = 0) noexcept;
bool sym_tp3_wait_reduce_bulk_fp16(int rank, float* buf, int rows, int dim,
                                   uint32_t seq_off, uint32_t advance_n, void* stream) noexcept;

// Prefill / Host-MoE / Decode local sum (skipping ids < 0 -> 0*NaN immune) + chunked in-place AllReduce.
bool sym_tp3_moe_sum_allreduce_f32(int rank,
                                   const float* d_buf, const int32_t* ids, const float* wts,
                                   float* fo_inout, int n_embd, int n_used, int rows,
                                   void* stream, int layer = -1) noexcept;

// Toggle for fused Prefill MoE-Sum + 3-Rank FP16 Bulk AllReduce + GR Write/RMSNorm (+ optional QUANT_XN).
bool sym_tp3_pf_moe_ar_gr_norm_enabled() noexcept;

bool sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm(int rank,
                                                 float* r_io,
                                                 const float* fo_inout,
                                                 const float* d_buf,
                                                 const int32_t* ids,
                                                 const float* wts,
                                                 int n_used,
                                                 const float* prev_inject,
                                                 const float* w_norm,
                                                 float* gr_xn,
                                                 int rows, int dim, int hc,
                                                 float eps, void* stream,
                                                 uint32_t* x_u32_out = nullptr,
                                                 float* x_scales = nullptr,
                                                 uint32_t* x_sums = nullptr, int layer = -1) noexcept;

// Per-row Attn AllReduce + Inplace GR Residual Update + 4-Stream GR-Prep (rows in 1..16, n_embd=2048, hc=4).
bool sym_tp3_allreduce_gr_prep(int rank,
                               float* r_io,
                               const float* block_out,
                               const float* prev_inj,
                               const float* w_norm,
                               float* gr_xn,
                               uint32_t* seg_u32,
                               float* seg_sc,
                               float* seg_gsum,
                               int32_t* seg_xsum,
                               int group_size,
                               int rows,
                               float eps,
                               void* stream) noexcept;

// Per-row MoE Combine (skips ids<0 & skips fo when !run_shared) + 3-Rank AR + GR Residual Write [+ tap_out].
bool sym_tp3_moe_combine_allreduce_gr_write(int rank,
                                            bool run_shared,
                                            float* r_io,
                                            const float* fo_partial,
                                            const float* sg,
                                            const float* d_buf,
                                            const float* wts,
                                            const int32_t* ids,
                                            const float* inject,
                                            float* tap_out,
                                            int64_t tap_stride,
                                            int n_embd,
                                            int n_used,
                                            int hc,
                                            int rows,
                                            void* stream) noexcept;

// Per-row MoE Combine + 3-Rank AR + GR Residual Write + 4-Stream GR-Prep (rows in 1..16, n_embd=2048, hc=4).
bool sym_tp3_moe_combine_allreduce_gr_prep(int rank,
                                           bool run_shared,
                                           float* r_io,
                                           const float* fo_partial,
                                           const float* sg,
                                           const float* d_buf,
                                           const float* wts,
                                           const int32_t* ids,
                                           const float* inject,
                                           const float* w_norm,
                                           float* gr_xn,
                                           uint32_t* seg_u32,
                                           float* seg_sc,
                                           float* seg_gsum,
                                           int32_t* seg_xsum,
                                           int group_size,
                                           int n_used,
                                           int rows,
                                           float eps,
                                           void* stream) noexcept;

// ============================================================================
// 2-Bank Split-Phase Ping-Pong Kernels (bank in {0, 1}, 0-deadlock, 100% Graph)
//   Phase 1 (non-blocking Push): packs & writes tx_buf[rank][bank][slot] + local_buf + release flag, returns immediately.
//   Phase 2 (WaitReduce): waits 2 peer flags for [bank][slot], sums strictly (v0+v1)+v2, updates r_io [+ GR-prep].
// ============================================================================

bool sym_tp3_push_attn_ar(int rank, int bank, const float* block_out, int rows, void* stream) noexcept;

bool sym_tp3_wait_reduce_attn_inplace(int rank, int bank, float* buf, int rows, void* stream) noexcept;

bool sym_tp3_wait_reduce_attn_gr_prep(int rank, int bank,
                                      float* r_io,
                                      const float* prev_inj,
                                      const float* w_norm,
                                      float* gr_xn,
                                      uint32_t* seg_u32,
                                      float* seg_sc,
                                      float* seg_gsum,
                                      int32_t* seg_xsum,
                                      int group_size,
                                      int rows,
                                      float eps,
                                      void* stream) noexcept;

bool sym_tp3_push_moe_combine_ar(int rank, int bank, bool run_shared,
                                 const float* fo_partial,
                                 const float* sg,
                                 const float* d_buf,
                                 const float* wts,
                                 const int32_t* ids,
                                 int n_used,
                                 int rows,
                                 void* stream) noexcept;

bool sym_tp3_wait_reduce_moe_gr_write(int rank, int bank,
                                      float* r_io,
                                      const float* inject,
                                      float* tap_out,
                                      int64_t tap_stride,
                                      int hc,
                                      int rows,
                                      void* stream) noexcept;

bool sym_tp3_wait_reduce_moe_gr_prep(int rank, int bank,
                                     float* r_io,
                                     const float* inject,
                                     const float* w_norm,
                                     float* gr_xn,
                                     uint32_t* seg_u32,
                                     float* seg_sc,
                                     float* seg_gsum,
                                     int32_t* seg_xsum,
                                     int group_size,
                                     int rows,
                                     float eps,
                                     void* stream) noexcept;

// ============================================================================
// 3-Way LM-Head Partial Argmax Merge (tie -> smallest global_tok) & Mod-3 Expert Filter
// ============================================================================

bool sym_tp3_lmhead_reduce_merge(int rank,
                                 const float* d_bmax,
                                 const int32_t* d_bidx,
                                 const float* d_bsum,
                                 int num_blocks,
                                 int rows,
                                 const SymTp3VocabLayout& vocab,
                                 void* out_likeliest,
                                 void* stream) noexcept;

bool sym_tp3_filter_experts_mod3(int32_t* ids, float* wts, int total, int target_rem, void* stream) noexcept;

// Wave A: 0-ULP split-column GDN state update for prefill (HERD_ROCM_GDN_PF_COLS={4,8,16}, default OFF)
bool rocm_gdn_step_sigmoid_split(float* qkv, float* alpha, float* beta,
                                 const float* dt, const float* a, float* s,
                                 const float* z, const float* o_norm, float* out,
                                 int dim, int n_head, int k_heads, int rows,
                                 float norm_eps, void* stream,
                                 float* snap, size_t stride, unsigned snaps) noexcept;

bool rocm_gdn_step_seqs_sigmoid_split(float* qkv, float* alpha, float* beta,
                                      const float* dt, const float* a,
                                      int n_seqs, const int* first, const int* seq_rows,
                                      float* const* states, float* const* snaps,
                                      const float* z, const float* o_norm, float* out,
                                      int dim, int n_head, int k_heads, int rows,
                                      float norm_eps, void* stream) noexcept;

} // namespace herd::grouped_moe

#endif // defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
