#!/usr/bin/env python3
"""Offline generator & verifier for the canonical 186def83 Draft+Commit Steelman overlay.

Scope (zero R4 Verify numerical drift, zero new GPU kernels, zero drift on 988 prod kernels):
  - DC-1: HERD_ROCM_TP3_COMMIT_GRAPH (Graph-backed / zero-H2D / batched-M2 TP3 Commit)
  - DC-2: HERD_ROCM_TP3_DRAFT_QSA_PAIR (Draft L40 QSA 2-row fused precheck + dkey flag isolation)
  - DC-3a: HERD_ROCM_TP3_DRAFT_SKIP_DEAD_SHARED (Skip Rank2 dead shared + mandatory fo_ zeroing)
  - DC-4b: HERD_ROCM_TP3_DRAFT_PARALLEL_PROLOGUE (3-rank parallel Draft prologue via sym_tp3_run_parallel_3)
  - DC-4c: HERD_ROCM_TP3_MISS_ROLLBACK_AUX_STREAM (Aux-stream miss GDN state_ rollback + RAII drain)

All flags default OFF and fail-closed via herd::grouped_moe::tp3_dc::resolve_strict_bool_flag().
Canonical 186def83 source (/tmp/tp3-five-overlay/after/features/grouped-moe/src/seams.cpp) is NEVER
modified in place; all patching and reverse-recovery checks run inside an isolated scratch directory.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CANONICAL_SEAMS_DEFAULT = Path("/tmp/tp3-five-overlay/after/features/grouped-moe/src/seams.cpp")
CANONICAL_SEAMS_SHA256 = "4c46f05b2b270acf728fcc31e94e59fedab743e98cc4432e98c11ea1d82740f2"
R8_OBJECTS_DIR_DEFAULT = Path.home() / ".cache/tp3-186def83.gWHpAEjo/r8-objects.bJP5Ys4r"
REPO_ROOT = Path(__file__).resolve().parents[3]
HOST_HEADER_PATH = REPO_ROOT / "features/grouped-moe/src/rocm_tp3_draft_commit_host.hpp"
DEFAULT_OUT_DIR = Path("/tmp/tp3-steelman-dc")

EXPECTED_PROD_OBJECTS = {
    "objects/imma_gr_u4_asym.hip.o": "f952c74f214dd9d1e808f0b729b01c427152b0d17b4e26f66e73db65d1e0b5dc",
    "objects/imma_repack.hip.o": "eadcb12c76b78bf06f2a0d7871d504b70f83fd9052bbf31529fa5d369ebd43a9",
    "objects/imma_u4_experts.hip.o": "91b4878413f45eb8886af595943c8a06435c55787e7af61c8f0e3ea6648b215c",
    "objects/musa_sym_tp3.hip.o": "7c520f4a8a2aa7c6dfe9b874dc991c60a7a1c5034d171bd478945851797d9b6c",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replace_exact_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"[{label}] expected exactly 1 occurrence of anchor, found {count}")
    return text.replace(old, new, 1)


def build_patched_seams(orig_text: str) -> str:
    text = orig_text

    # Hunk 1: Include pure-host Draft+Commit policy header (zero HIP runtime dependency).
    text = replace_exact_once(
        text,
        """#if defined(STRATA_USE_HIP)
#include "musa_sym_tp3.hpp"
#include <cublas_v2.h>
#endif""",
        """#if defined(STRATA_USE_HIP)
#include "musa_sym_tp3.hpp"
#include "rocm_tp3_draft_commit_host.hpp"
#include <cublas_v2.h>
#endif""",
        "hunk1_include",
    )

    # Hunk 2: DC-2 Draft L40 2-row QSA seam hook (zero new GPU kernels; safe per-slot KV bounds).
    text = replace_exact_once(
        text,
        """// Set only while recording or executing the selected TP3 verify work.
thread_local const Qwen4* tp3_pair_engine = nullptr;""",
        """// Set only while recording or executing the selected TP3 verify work.
thread_local const Qwen4* tp3_pair_engine = nullptr;
// Set only while recording or executing TP3 Draft L40 2-row sparse QSA work.
thread_local const Qwen4* tp3_draft_pair_engine = nullptr;""",
        "hunk2a_draft_pair_tls",
    )

    text = replace_exact_once(
        text,
        """void q4_attn_prof_seam(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (n == 4 && e == tp3_pair_engine && e->rows_of_ && e->n_rows_of_ == n &&
        il >= e->lo_ && il < e->hi_ && &b == &e->blocks_[size_t(il)] && !b.gdn)
        return q4_attn_pair(*e, b);""",
        """void q4_attn_draft_2row(Qwen4& e, Qwen4::Block& b) {
    constexpr int n = 2;
    static_assert(n < kStageRows);
    Q4IdxSeqs index{};
    gm::Tp3QsaCache caches[n]{};
    for (int slot = 0; slot < n; ++slot) {
        caches[slot] = gm::tp3_qsa_cache(e, b, e.rows_of_[slot].seq);
        index.raw_ring[slot] = caches[slot].raw;
        index.pool[slot] = caches[slot].pool;
    }
    const long long* at = e.at_;
    // Batched 2-row projections, index pool store, and RoPE (zero new GPU kernels).
    e.lin_pair(b.idx_q_proj, b.idx_k_proj, e.xn_, e.idx_qraw_, e.idx_kraw_, n, nullptr);
    q4_idx_store_pool_seqs(e.idx_kraw_, fp(b.idx_k_norm), index, at, e.idx_dim_, b.idx_block,
                           e.n_rot_, e.theta_scale_, e.sections_, n, e.rms_eps_, e.st_);
    e.lin(b.wq, e.xn_, e.qg_, n, e.xq_);
    e.lin_pair(b.wk, b.wv, e.xn_, e.kraw_, e.v_, n, e.xq_);
    auto rope = [&](const float* x, int stride, const Dev& norm, float* out, int dim, int heads) {
        head_norm_rope_rows(x, stride, fp(norm), out, dim, heads, e.n_rot_, e.theta_scale_,
                            n, e.rms_eps_, e.st_, e.sections_, at + 1);
    };
    rope(e.idx_qraw_, e.idx_dim_, b.idx_q_norm, e.idx_q_, e.idx_dim_, e.idx_heads_);
    rope(e.qg_, 2 * e.head_dim_, b.q_norm, e.q_, e.head_dim_, e.n_head_);
    rope(e.kraw_, e.head_dim_, b.k_norm, e.k_, e.head_dim_, e.n_kv_);

    const int kv_stride = e.n_kv_ * e.head_dim_;
    const int q_stride = e.n_head_ * e.head_dim_;
    const int idx_q_stride = e.idx_heads_ * e.idx_dim_;
    const int top_blocks = e.qsa_top_blocks(b.idx_block);
    const int64_t keep_pos = e.pos_;
    for (int slot = 0; slot < n; ++slot) {
        const long long* slot_at = at + 2 * slot;
        const int64_t slot_pos = e.rows_of_[slot].pos;
        e.pos_ = slot_pos;
        const int sized = e.room(1);
        const int max_blocks = sized / b.idx_block;
        const float* k_row = e.k_ + size_t(slot) * size_t(kv_stride);
        const float* v_row = e.v_ + size_t(slot) * size_t(kv_stride);
        const float* iq_row = e.idx_q_ + size_t(slot) * size_t(idx_q_stride);
        const float* q_row = e.q_ + size_t(slot) * size_t(q_stride);
        float* att_row = e.att_ + size_t(slot) * size_t(q_stride);
        store_f16_at(k_row, caches[slot].keys, kv_stride, slot_at, 1, 0, e.st_);
        store_f16_at(v_row, caches[slot].vals, kv_stride, slot_at, 1, 0, e.st_);
        q4_qsa_score(iq_row, caches[slot].pool, e.score_, max_blocks, max_blocks,
                     e.idx_heads_, e.idx_dim_, b.idx_block, slot_pos, 1, e.st_, slot_at);
        q4_qsa_topk(e.score_, max_blocks, e.qsa_sel_ids_, e.qsa_sel_cap_, e.qsa_sel_count_,
                    top_blocks, b.idx_block, slot_pos, 1, e.st_, slot_at);
        q4_qsa_attend(q_row, caches[slot].keys, caches[slot].vals, Kvq8{}, Kvq8{},
                      e.qsa_sel_ids_, e.qsa_sel_cap_, e.qsa_sel_count_, att_row,
                      e.score_, e.score_floats_, e.head_dim_, e.n_head_, e.n_kv_, 1,
                      e.attn_scale_, 0, e.st_);
    }
    e.pos_ = keep_pos;

    if (b.wo.type != kTypeF32 && b.wo.type != kTypeBF16) {
        q4_mul_sigmoid_q8_1(e.att_, e.qg_, e.q8_, e.head_dim_, e.n_head_, n, e.st_);
        e.lin(b.wo, e.att_, e.ao_, n, e.q8_);
    } else {
        mul_sigmoid(e.att_, e.qg_ + e.head_dim_, e.head_dim_, n * e.n_head_, 2 * e.head_dim_, false, e.st_);
        e.lin(b.wo, e.att_, e.ao_, n);
    }
}

void q4_attn_prof_seam(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (n == 4 && e == tp3_pair_engine && e->rows_of_ && e->n_rows_of_ == n &&
        il >= e->lo_ && il < e->hi_ && &b == &e->blocks_[size_t(il)] && !b.gdn)
        return q4_attn_pair(*e, b);
    if (n == 2 && e == tp3_draft_pair_engine && e->rows_of_ && e->n_rows_of_ == n &&
        il == e->n_layer_ && &b == &e->blocks_[size_t(il)] && !b.gdn)
        return q4_attn_draft_2row(*e, b);""",
        "hunk2b_q4_attn_draft_2row",
    )

    # Hunk 3: 5 fail-closed flags (DRY via rocm_tp3_draft_commit_host.hpp) + AuxRollback runtime state.
    # Register early fail-closed env validation inside register_seams() alongside rocm_tp3_qsa_pair_enabled().
    text = replace_exact_once(
        text,
        """    (void)rocm_tp3_qsa_pair_enabled();""",
        """    (void)rocm_tp3_qsa_pair_enabled();
    (void)gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvCommitGraph, std::getenv(gm::tp3_dc::kEnvCommitGraph));
    (void)gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftQsaPair, std::getenv(gm::tp3_dc::kEnvDraftQsaPair));
    (void)gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftSkipDeadShared, std::getenv(gm::tp3_dc::kEnvDraftSkipDeadShared));
    (void)gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftParallelPrologue, std::getenv(gm::tp3_dc::kEnvDraftParallelPrologue));
    (void)gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvMissRollbackAuxStream, std::getenv(gm::tp3_dc::kEnvMissRollbackAuxStream));""",
        "hunk3a_register_seams_fail_closed",
    )

    text = replace_exact_once(
        text,
        """struct SymTp3ReuseAnchorEmbed {
    const float* emb = nullptr;
    const long long* at = nullptr;
    int m = 0;
};""",
        """static inline bool sym_tp3_commit_graph_enabled() noexcept {
    static const bool kOn = gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvCommitGraph, std::getenv(gm::tp3_dc::kEnvCommitGraph));
    return kOn;
}

static inline bool sym_tp3_draft_qsa_pair_enabled() noexcept {
    static const bool kOn = gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftQsaPair, std::getenv(gm::tp3_dc::kEnvDraftQsaPair));
    return kOn;
}

static inline bool sym_tp3_draft_skip_dead_shared_enabled() noexcept {
    static const bool kOn = gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftSkipDeadShared, std::getenv(gm::tp3_dc::kEnvDraftSkipDeadShared));
    return kOn;
}

static inline bool sym_tp3_draft_parallel_prologue_enabled() noexcept {
    static const bool kOn = gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftParallelPrologue, std::getenv(gm::tp3_dc::kEnvDraftParallelPrologue));
    return kOn;
}

static inline bool sym_tp3_miss_rollback_aux_stream_enabled() noexcept {
    static const bool kOn = gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvMissRollbackAuxStream, std::getenv(gm::tp3_dc::kEnvMissRollbackAuxStream));
    return kOn;
}

struct SymTp3MissRollbackAuxState {
    cudaStream_t aux_st[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t verify_done_ev[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t rollback_done_ev[3] = {nullptr, nullptr, nullptr};
    gm::tp3_dc::AuxRollbackFenceTracker tracker{};
    uint64_t next_token = 1;

    void ensure_rank(int r) {
        if (r < 0 || r >= 3) throw std::runtime_error("TP3 aux rollback: invalid rank");
        if (aux_st[r]) return;
        tp3_check(cudaSetDevice(r), "TP3 aux rollback: SetDevice failed");
        tp3_check(cudaStreamCreateWithFlags(&aux_st[r], cudaStreamNonBlocking),
                  "TP3 aux rollback: StreamCreateWithFlags failed");
        tp3_check(cudaEventCreateWithFlags(&verify_done_ev[r], cudaEventDisableTiming),
                  "TP3 aux rollback: verify EventCreateWithFlags failed");
        tp3_check(cudaEventCreateWithFlags(&rollback_done_ev[r], cudaEventDisableTiming),
                  "TP3 aux rollback: rollback EventCreateWithFlags failed");
    }
};

static inline SymTp3MissRollbackAuxState& sym_tp3_miss_rollback_aux_state() noexcept {
    static SymTp3MissRollbackAuxState s_state{};
    return s_state;
}

struct SymTp3DrainWaitCtx {
    Engine* trio[3];
    SymTp3MissRollbackAuxState* aux;
};

static inline void sym_tp3_aux_drain_wait_cb(int rank, uint64_t /*token*/, void* raw_ctx) {
    auto* ctx = static_cast<SymTp3DrainWaitCtx*>(raw_ctx);
    if (!ctx || !ctx->aux || rank < 0 || rank >= 3 || !ctx->trio[rank] || !ctx->aux->rollback_done_ev[rank]) {
        return;
    }
    tp3_check(cudaSetDevice(ctx->trio[rank]->device_), "TP3 aux drain: SetDevice failed");
    tp3_check(cudaStreamWaitEvent(static_cast<cudaStream_t>(ctx->trio[rank]->st_),
                                  ctx->aux->rollback_done_ev[rank], 0),
              "TP3 aux drain: StreamWaitEvent failed");
}

struct SymTp3ReuseAnchorEmbed {
    const float* emb = nullptr;
    const long long* at = nullptr;
    int m = 0;
};""",
        "hunk3_flags_and_aux_state",
    )

    # Hunk 4: Unconditional RAII drain of pending aux-stream Miss GDN rollbacks before Verify touches state_/step_snap_.
    text = replace_exact_once(
        text,
        """    // Single CPU embed pass -> H2D outside graph capture (graph sees fixed device ptrs).
    const size_t e_row = size_t(e0->n_embd_);""",
        """    // DC-4c Poka-Yoke: unconditionally wait on any pending aux-stream GDN state_ rollback
    // before Verify (or tail non-MTP step) can read state_ or overwrite step_snap_.
    {
        auto& aux = sym_tp3_miss_rollback_aux_state();
        SymTp3DrainWaitCtx drain_ctx{{e0, e1, e2}, &aux};
        gm::tp3_dc::ScopedVerifyRollbackDrain drain_guard(aux.tracker, &sym_tp3_aux_drain_wait_cb, &drain_ctx);
        for (int r = 0; r < 3; ++r) {
            if (aux.tracker.assert_safe_to_touch_state_or_snap(r) != gm::tp3_dc::RollbackHazard::kNone ||
                aux.tracker.assert_safe_to_overwrite_snap(r) != gm::tp3_dc::RollbackHazard::kNone) {
                throw std::runtime_error("TP3 aux rollback hazard remained pending before verify");
            }
        }
    }

    // Single CPU embed pass -> H2D outside graph capture (graph sees fixed device ptrs).
    const size_t e_row = size_t(e0->n_embd_);""",
        "hunk4_verify_entry_drain",
    )

    # Hunk 5: Draft batch trio — DC-4b parallel prologue + DC-2 Draft L40 QSA_PAIR + DC-3a skip Rank2 dead shared.
    text = replace_exact_once(
        text,
        """    if (use_draft_pin) {
        for (int r = 1; r < 3; ++r) {
            std::memcpy(dpin[r]->emb, dpin[0]->emb, need_floats * sizeof(float));
            std::memcpy(dpin[r]->at, dpin[0]->at, size_t(m) * 2u * sizeof(long long));
        }
    }

    for (int r = 0; r < 3; ++r) {
        tp3_check(cudaSetDevice(r), "TP3: SetDevice failed");
        for (int k = 0; k < m; ++k) {
            const int sk = seqs[k];
            trio[r]->hold(sk);
            trio[r]->cover(pos_arr[k] + 1);
            h_ptrs[r].p[k] = trio[r]->seq_state(sk, trio[r]->hn_);
            rows[r][k] = {sk, pos_arr[k], nullptr};
        }
        cudaStream_t st = static_cast<cudaStream_t>(trio[r]->st_);
        const float* src_emb = use_draft_pin ? dpin[r]->emb : h_emb_fb.data();
        const long long* src_at = use_draft_pin ? dpin[r]->at : h_at_fb;
        if (cudaMemcpyAsync(trio[r]->cur_, src_emb, need_floats * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(trio[r]->at_, src_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            throw std::runtime_error("TP3: draft upload failed");
        }
        if (use_draft_pin && dpin[r]->ev) {
            tp3_check(cudaEventRecord(dpin[r]->ev, st), "TP3: EventRecord failed");
        }
    }

    auto make_draft_body = [&](int r, bool emit_d2h) {
        Qwen4* q4 = q4s[r];
        const gm::SymTp3EngineInfo* tp = tps[r];
        const gm::ImmaU4DenseMeta* out_u4 = out_u4s[r];
        void* d_sc = ds[r];
        size_t d_sc_b = ds_b[r];
        gm::SymMtpHPtrs hp = h_ptrs[r];
        Engine::Row* rvec = rows[r];
        return [q4, tp, out_u4, d_sc, d_sc_b, hp, rvec, emit_d2h, il, m, dr, e_row]() {
            tp3_check(cudaSetDevice(q4->device_), "TP3: SetDevice failed");
            struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{q4->whole_rec_, q4->whole_rec_};
            HipDeferMulsigGuard hip_defer_mulsig_guard{};
            HipDeferTp2MoeArGuard hip_defer_tp2_moe_ar_guard{};
            q4->whole_rec_ = false;
            g_allow_defer_moe_combine = false;
            g_allow_defer_tp2_moe_ar = false;
            g_moe_xn_cache = {};
            g_deferred_shared = {};
            q4->moe_left_ = false;
            q4->moe_left_scale_ = nullptr;

            Layer& L = q4->layers_[size_t(il)];
            auto& B = q4->blocks_[size_t(il)];
            if (!gm::sym_tp2_mtp_eh_concat_ptrs(q4->cur_, hp,
                                                static_cast<const float*>(q4->d_enorm_.p),
                                                static_cast<const float*>(q4->d_hnorm_.p),
                                                q4->gr_xn_, q4->n_embd_, q4->hc_, m, q4->rms_eps_, q4->st_)) {
                throw std::runtime_error("sym_tp3_draft_batch_trio: sym_tp2_mtp_eh_concat_ptrs failed");
            }
            const int total_s = m * q4->hc_;
            if (total_s <= q4->rows_) {
                q4->lin(q4->d_proj_, q4->gr_xn_, q4->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, q4->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    q4->lin(q4->d_proj_, q4->gr_xn_ + size_t(s) * size_t(2 * q4->n_embd_),
                            q4->r_ + size_t(s) * e_row, ms);
                }
            }
            q4->gr_read(B.hc_attn, q4->r_, q4->xn_, q4->xq_, q4->gr_inj_attn_, m);
            q4->rows_of_ = rvec;
            q4->n_rows_of_ = m;
            q4->block_attend(0, m);
            q4->rows_of_ = nullptr;
            q4->n_rows_of_ = 0;
            q4->gr_read_after_write(B.hc_ffn, q4->r_, q4->ao_, q4->gr_inj_attn_, q4->xn_, q4->xq_, q4->gr_inj_ffn_, m);
            q4->moe_router(L, m);
            q4->moe_shared(L, il, m);
            q4->tok_ = nullptr;
            if (!q4->moe_card(L, il, m, false, -1, 0, false)) {
                if (q4->moe(L, il, m)) q4->moe_add(m);
            }
            q4->layer_tail(L, il, m);
            q4->gr_read(q4->d_hc_head_, q4->r_, q4->xn_, q4->xq_, nullptr, m);
            flush_pending_moe_combine();
            void* out_dst = emit_d2h ? static_cast<void*>(q4->d_picks_) : nullptr;
            if (!sym_tp3_lmhead_argmax_segmented(
                    tp->rank, tp->vocab, *out_u4, q4->xn_, m, dr, q4->output_.scale,
                    out_dst, d_sc, imma_work_scratch_bytes(d_sc_b), q4->st_)) {
                throw std::runtime_error("sym_tp3_draft_batch_trio: lmhead_argmax_segmented failed");
            }
            if (emit_d2h) {
                tp3_check(cudaMemcpyAsync(q4->h_picks_, q4->d_picks_, size_t(m) * sizeof(Likeliest),
                                      cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(q4->st_)), "TP3: MemcpyAsync failed");
            }
        };
    };

    auto work0 = make_draft_body(0, false);
    auto work1 = make_draft_body(1, false);
    auto work2 = make_draft_body(2, true);
    const bool use_dgraph = sym_tp3_rocm_graph_enabled() &&
                            e0->opt_.graphs && e1->opt_.graphs && e2->opt_.graphs &&
                            !e0->prompt_scratch_ && !e1->prompt_scratch_ && !e2->prompt_scratch_;
    bool ran_dgraph = false;
    if (use_dgraph) {
        auto fill_tp3_dkey = [&](Engine* e, std::vector<int>& k) {
            k.clear();
            const size_t est = size_t(8 + 2 * m);
            if (k.capacity() < est) k.reserve(est);
            k.push_back(0x53544433); // STD3 symmetric TP+EP=3 draft namespace
            k.push_back(m);
            k.push_back(dr);
            const int64_t keep_pos = e->pos_;
            const bool dk_at = (sym_tp3_rocm_graph_vkey_at_mode() & 2) != 0;
            for (int i = 0; i < m; ++i) {
                e->pos_ = pos_arr[i];
                k.push_back(seqs[i]);
                if (dk_at) k.push_back(int(pos_arr[i]));
                k.push_back(e->head_key(il, 1));
            }
            e->pos_ = keep_pos;
        };""",
        """    const bool parallel_prologue = sym_tp3_draft_parallel_prologue_enabled();
    // Bind main-thread address of thread_local `rows` before parallel 3-rank dispatch:
    // C++ `[&]` does not capture thread_local variables, so writing `rows[r][k]` inside
    // sym_tp3_run_parallel_3 workers silently writes worker-private TLS instead of main `rows`.
    Engine::Row (*const rows_shared)[kMaxDraftM] = rows;
    auto prepare_draft_rank = [&](int r) {
        if (use_draft_pin && r > 0) {
            std::memcpy(dpin[r]->emb, dpin[0]->emb, need_floats * sizeof(float));
            std::memcpy(dpin[r]->at, dpin[0]->at, size_t(m) * 2u * sizeof(long long));
        }
        tp3_check(cudaSetDevice(r), "TP3: SetDevice failed");
        for (int k = 0; k < m; ++k) {
            const int sk = seqs[k];
            trio[r]->hold(sk);
            trio[r]->cover(pos_arr[k] + 1);
            h_ptrs[r].p[k] = trio[r]->seq_state(sk, trio[r]->hn_);
            rows_shared[r][k] = {sk, pos_arr[k], nullptr};
        }
        cudaStream_t st = static_cast<cudaStream_t>(trio[r]->st_);
        const float* src_emb = use_draft_pin ? dpin[r]->emb : h_emb_fb.data();
        const long long* src_at = use_draft_pin ? dpin[r]->at : h_at_fb;
        if (cudaMemcpyAsync(trio[r]->cur_, src_emb, need_floats * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(trio[r]->at_, src_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            throw std::runtime_error("TP3: draft upload failed");
        }
        if (use_draft_pin && dpin[r]->ev) {
            tp3_check(cudaEventRecord(dpin[r]->ev, st), "TP3: EventRecord failed");
        }
    };
    if (parallel_prologue) {
        gm::sym_tp3_run_parallel_3(
            [&]() { prepare_draft_rank(0); },
            [&]() { prepare_draft_rank(1); },
            [&]() { prepare_draft_rank(2); });
    } else {
        if (use_draft_pin) {
            for (int r = 1; r < 3; ++r) {
                std::memcpy(dpin[r]->emb, dpin[0]->emb, need_floats * sizeof(float));
                std::memcpy(dpin[r]->at, dpin[0]->at, size_t(m) * 2u * sizeof(long long));
            }
        }
        for (int r = 0; r < 3; ++r) {
            tp3_check(cudaSetDevice(r), "TP3: SetDevice failed");
            for (int k = 0; k < m; ++k) {
                const int sk = seqs[k];
                trio[r]->hold(sk);
                trio[r]->cover(pos_arr[k] + 1);
                h_ptrs[r].p[k] = trio[r]->seq_state(sk, trio[r]->hn_);
                rows[r][k] = {sk, pos_arr[k], nullptr};
            }
            cudaStream_t st = static_cast<cudaStream_t>(trio[r]->st_);
            const float* src_emb = use_draft_pin ? dpin[r]->emb : h_emb_fb.data();
            const long long* src_at = use_draft_pin ? dpin[r]->at : h_at_fb;
            if (cudaMemcpyAsync(trio[r]->cur_, src_emb, need_floats * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(trio[r]->at_, src_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
                throw std::runtime_error("TP3: draft upload failed");
            }
            if (use_draft_pin && dpin[r]->ev) {
                tp3_check(cudaEventRecord(dpin[r]->ev, st), "TP3: EventRecord failed");
            }
        }
    }

    const bool use_dgraph = sym_tp3_rocm_graph_enabled() &&
                            e0->opt_.graphs && e1->opt_.graphs && e2->opt_.graphs &&
                            !e0->prompt_scratch_ && !e1->prompt_scratch_ && !e2->prompt_scratch_;
    const bool draft_skip_dead_shared = sym_tp3_draft_skip_dead_shared_enabled();
    gm::tp3_dc::DraftQsaPairQuery dq{};
    dq.m = m;
    dq.graph_enabled = use_dgraph;
    dq.flag_enabled = sym_tp3_draft_qsa_pair_enabled();
    dq.qsa_topk_and_attend_ready = (original_rocm_qsa_topk != nullptr && original_rocm_qsa_attend != nullptr);
    dq.turboquant_active = (herd::find("turboquant-kv.qwen4_attn") != nullptr);
    dq.all_three_ranks_ok =
        (m == 2 &&
         [&]() {
             for (int r = 0; r < 3; ++r) {
                 const auto& b = q4s[r]->blocks_[size_t(il)];
                 if (b.gdn || b.idx_block <= 0 || q4s[r]->qsa_top_blocks(b.idx_block) <= 0 ||
                     q4s[r]->opt_.kv_format != KvFmt::kF16 || q4s[r]->kv_ring() != 0 || q4s[r]->basinkv_on() ||
                     !b.idx_q_proj.p || !b.idx_k_proj.p || !b.idx_q_norm.p || !b.idx_k_norm.p ||
                     !b.wq.p || !b.wk.p || !b.wv.p || !b.wo.p || !b.q_norm.p || !b.k_norm.p ||
                     !b.idx_raw_ring || !b.idx_pool || !b.keys || !b.vals ||
                     !gm::tp3_qsa_disjoint(gm::tp3_qsa_cache(*q4s[r], b, seqs[0]),
                                           gm::tp3_qsa_cache(*q4s[r], b, seqs[1]), q4s[r]->n_kv_)) {
                     return false;
                 }
             }
             return true;
         }());
    if (m >= 1) {
        dq.pos[0] = pos_arr[0];
        dq.turn[0] = turn_arr[0];
        dq.seq[0] = seqs[0];
    }
    if (m >= 2) {
        dq.pos[1] = pos_arr[1];
        dq.turn[1] = turn_arr[1];
        dq.seq[1] = seqs[1];
    }
    const int l40_idx_block = q4s[0]->blocks_[size_t(il)].idx_block;
    dq.sparse_from = (l40_idx_block > 0 && q4s[0]->qsa_dense_limit(l40_idx_block) > 0)
                         ? int64_t(q4s[0]->qsa_dense_limit(l40_idx_block)) + 1
                         : 2048;
    dq.max_context = e0->max_context();
    const auto dq_dec = gm::tp3_dc::check_draft_qsa_pair(dq);
    const bool draft_qsa_pair = dq_dec.eligible;
    const int dkey_flags = (draft_qsa_pair ? gm::tp3_dc::kDraftKeyFlagQsaPair : 0) |
                           (draft_skip_dead_shared ? gm::tp3_dc::kDraftKeyFlagSkipDeadShared : 0);

    auto make_draft_body = [&](int r, bool emit_d2h) {
        Qwen4* q4 = q4s[r];
        const gm::SymTp3EngineInfo* tp = tps[r];
        const gm::ImmaU4DenseMeta* out_u4 = out_u4s[r];
        void* d_sc = ds[r];
        size_t d_sc_b = ds_b[r];
        gm::SymMtpHPtrs hp = h_ptrs[r];
        Engine::Row* rvec = rows[r];
        return [q4, tp, out_u4, d_sc, d_sc_b, hp, rvec, emit_d2h, il, m, dr, e_row,
                draft_qsa_pair, draft_skip_dead_shared]() {
            tp3_check(cudaSetDevice(q4->device_), "TP3: SetDevice failed");
            struct DraftPairScope {
                const Qwen4* prev;
                ~DraftPairScope() { tp3_draft_pair_engine = prev; }
            } dp_scope{tp3_draft_pair_engine};
            tp3_draft_pair_engine = draft_qsa_pair ? q4 : nullptr;
            struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{q4->whole_rec_, q4->whole_rec_};
            HipDeferMulsigGuard hip_defer_mulsig_guard{};
            HipDeferTp2MoeArGuard hip_defer_tp2_moe_ar_guard{};
            q4->whole_rec_ = false;
            g_allow_defer_moe_combine = false;
            g_allow_defer_tp2_moe_ar = false;
            g_moe_xn_cache = {};
            g_deferred_shared = {};
            q4->moe_left_ = false;
            q4->moe_left_scale_ = nullptr;

            Layer& L = q4->layers_[size_t(il)];
            auto& B = q4->blocks_[size_t(il)];
            if (!gm::sym_tp2_mtp_eh_concat_ptrs(q4->cur_, hp,
                                                static_cast<const float*>(q4->d_enorm_.p),
                                                static_cast<const float*>(q4->d_hnorm_.p),
                                                q4->gr_xn_, q4->n_embd_, q4->hc_, m, q4->rms_eps_, q4->st_)) {
                throw std::runtime_error("sym_tp3_draft_batch_trio: sym_tp2_mtp_eh_concat_ptrs failed");
            }
            const int total_s = m * q4->hc_;
            if (total_s <= q4->rows_) {
                q4->lin(q4->d_proj_, q4->gr_xn_, q4->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, q4->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    q4->lin(q4->d_proj_, q4->gr_xn_ + size_t(s) * size_t(2 * q4->n_embd_),
                            q4->r_ + size_t(s) * e_row, ms);
                }
            }
            q4->gr_read(B.hc_attn, q4->r_, q4->xn_, q4->xq_, q4->gr_inj_attn_, m);
            q4->rows_of_ = rvec;
            q4->n_rows_of_ = m;
            q4->block_attend(0, m);
            q4->rows_of_ = nullptr;
            q4->n_rows_of_ = 0;
            q4->gr_read_after_write(B.hc_ffn, q4->r_, q4->ao_, q4->gr_inj_attn_, q4->xn_, q4->xq_, q4->gr_inj_ffn_, m);
            q4->moe_router(L, m);
            const auto sh_dec = gm::tp3_dc::decide_draft_shared(tp->rank, draft_skip_dead_shared, tp->geom.run_shared);
            if (!sh_dec.skip_shared_kernels) {
                q4->moe_shared(L, il, m);
            } else if (sh_dec.must_zero_fo) {
                tp3_check(cudaMemsetAsync(q4->fo_, 0, size_t(m) * size_t(q4->n_embd_) * sizeof(float),
                                          static_cast<cudaStream_t>(q4->st_)),
                          "TP3: draft dead-shared fo_ zeroing failed");
            }
            q4->tok_ = nullptr;
            if (!q4->moe_card(L, il, m, false, -1, 0, false)) {
                if (q4->moe(L, il, m)) q4->moe_add(m);
            }
            q4->layer_tail(L, il, m);
            q4->gr_read(q4->d_hc_head_, q4->r_, q4->xn_, q4->xq_, nullptr, m);
            flush_pending_moe_combine();
            void* out_dst = emit_d2h ? static_cast<void*>(q4->d_picks_) : nullptr;
            if (!sym_tp3_lmhead_argmax_segmented(
                    tp->rank, tp->vocab, *out_u4, q4->xn_, m, dr, q4->output_.scale,
                    out_dst, d_sc, imma_work_scratch_bytes(d_sc_b), q4->st_)) {
                throw std::runtime_error("sym_tp3_draft_batch_trio: lmhead_argmax_segmented failed");
            }
            if (emit_d2h) {
                tp3_check(cudaMemcpyAsync(q4->h_picks_, q4->d_picks_, size_t(m) * sizeof(Likeliest),
                                      cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(q4->st_)), "TP3: MemcpyAsync failed");
            }
        };
    };

    auto work0 = make_draft_body(0, false);
    auto work1 = make_draft_body(1, false);
    auto work2 = make_draft_body(2, true);
    bool ran_dgraph = false;
    if (use_dgraph) {
        auto fill_tp3_dkey = [&](Engine* e, std::vector<int>& k) {
            const int64_t keep_pos = e->pos_;
            const bool dk_at = (sym_tp3_rocm_graph_vkey_at_mode() & 2) != 0;
            int head_keys[kMaxDraftM] = {};
            for (int i = 0; i < m; ++i) {
                e->pos_ = pos_arr[i];
                head_keys[i] = e->head_key(il, 1);
            }
            e->pos_ = keep_pos;
            gm::tp3_dc::build_draft_graph_key(m, dr, dkey_flags, dk_at, seqs, pos_arr, head_keys, k);
        };""",
        "hunk5_draft_batch_dc2_dc3a_dc4b",
    )

    # Hunk 6: sym_tp3_bgen_step_trio — DC-1 Graph-backed zero-H2D Commit + DC-4c Aux-Stream Miss GDN rollback + exit RAII drain.
    text = replace_exact_once(
        text,
        """        struct RestoreTrioMtp {
            Engine* r[3];
            int h[3];
            ~RestoreTrioMtp() {
                for (int i = 0; i < 3; ++i) {
                    if (r[i] && r[i]->bound_ != h[i]) {
                        (void)cudaSetDevice(i);
                        try { r[i]->hold(h[i]); } catch (...) {}
                    }
                }
                (void)cudaSetDevice(0);
            }
        } rt{{&e0, e1, e2}, {home0, home1, home2}};""",
        """        struct RestoreTrioMtp {
            Engine* r[3];
            int h[3];
            ~RestoreTrioMtp() {
                // DC-4c exit safety: always drain & synchronize aux-stream rollbacks on normal or exception exit.
                auto& aux = sym_tp3_miss_rollback_aux_state();
                SymTp3DrainWaitCtx drain_ctx{{r[0], r[1], r[2]}, &aux};
                try {
                    gm::tp3_dc::ScopedVerifyRollbackDrain drain_guard(
                        aux.tracker, &sym_tp3_aux_drain_wait_cb, &drain_ctx);
                    for (int i = 0; i < 3; ++i) {
                        if (aux.aux_st[i]) {
                            (void)cudaSetDevice(i);
                            (void)cudaStreamSynchronize(aux.aux_st[i]);
                        }
                    }
                } catch (...) {}
                for (int i = 0; i < 3; ++i) {
                    if (r[i] && r[i]->bound_ != h[i]) {
                        (void)cudaSetDevice(i);
                        try { r[i]->hold(h[i]); } catch (...) {}
                    }
                }
                (void)cudaSetDevice(0);
            }
        } rt{{&e0, e1, e2}, {home0, home1, home2}};""",
        "hunk6a_exit_raii_drain",
    )

    text = replace_exact_once(
        text,
        """            auto commit_one = [&](Engine* eng) {
                return [eng, &seqs, &anchors, &guesses, &v_at, &kept_arr, m]() {
                    tp3_check(cudaSetDevice(eng->device_), "TP3: SetDevice failed");
                    cudaStream_t st = static_cast<cudaStream_t>(eng->st_);
                    const size_t dh = size_t(eng->draft_h_floats());
                    for (int i = 0; i < m; ++i) {
                        const int64_t p_start = v_at[2 * i];
                        const int32_t pair_toks[2] = {anchors[i], guesses[i]};
                        eng->hold(seqs[i]);
                        if (kept_arr[i] == 1) {
                            if (eng->rec_n_ > 0 && eng->step_snap_) {
                                tp3_check(cudaMemcpyAsync(eng->state_, eng->step_snap_ + size_t(i) * eng->rec_n_,
                                                      eng->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st), "TP3: MemcpyAsync failed");
                            }
                            if (eng->hn_) {
                                tp3_check(cudaMemcpyAsync(eng->hn_, eng->r_ + size_t(2 * i) * dh,
                                                      dh * sizeof(float), cudaMemcpyDeviceToDevice, st), "TP3: MemcpyAsync failed");
                            }
                            eng->on_keep_truncate(p_start + 1, 1, 2);
                            eng->pos_ = p_start;
                            eng->on_keep(p_start, 1);
                            eng->on_after_keep(p_start + 1);
                            eng->pos_ = p_start + 1;
                            eng->ahead_pos_ = -1;
                        } else {
                            if (eng->hn_) {
                                tp3_check(cudaMemcpyAsync(eng->hn_ + dh, eng->r_ + size_t(2 * i) * dh,
                                                      2u * dh * sizeof(float), cudaMemcpyDeviceToDevice, st), "TP3: MemcpyAsync failed");
                            }
                            eng->pos_ = p_start;
                            eng->draft_rows(pair_toks, /*first=*/1, /*n=*/2);
                            eng->on_keep(p_start, 2);
                            eng->on_after_keep(p_start + 2);
                            eng->pos_ = p_start + 2;
                            eng->ahead_pos_ = -1;
                        }
                        eng->stats_.tokens += kept_arr[i];
                    }
                    if (!tp3_async_commit) {
                        tp3_check(cudaStreamSynchronize(st), "TP3: StreamSynchronize failed");
                    }
                };
            };
            auto c0 = commit_one(&e0);
            auto c1 = commit_one(e1);
            auto c2 = commit_one(e2);
            gm::sym_tp3_run_parallel_3(c0, c1, c2);""",
        """            const bool commit_graph_on = sym_tp3_commit_graph_enabled();
            const bool aux_miss_on = sym_tp3_miss_rollback_aux_stream_enabled();
            Qwen4* cq4[3] = {dynamic_cast<Qwen4*>(&e0), dynamic_cast<Qwen4*>(e1), dynamic_cast<Qwen4*>(e2)};
            Engine* c_trio[3] = {&e0, e1, e2};
            gm::tp3_dc::CommitPlan cplan{};
            if ((commit_graph_on || aux_miss_on) && (m == 1 || m == 2) && cq4[0] && cq4[1] && cq4[2]) {
                gm::tp3_dc::CommitSlotInput c_in[2]{};
                for (int i = 0; i < m; ++i) {
                    c_in[i].seq = seqs[i];
                    c_in[i].kept = kept_arr[i];
                    c_in[i].p_start = v_at[2 * i];
                    c_in[i].has_rec_state = (e0.rec_n_ > 0 && e0.step_snap_ != nullptr);
                    c_in[i].has_hn = (e0.hn_ != nullptr);
                }
                const bool block_layer_ok = (cq4[0]->block_layer_ && cq4[1]->block_layer_ && cq4[2]->block_layer_ &&
                                             cq4[0]->opt_.kv_format == KvFmt::kF16 &&
                                             cq4[1]->opt_.kv_format == KvFmt::kF16 &&
                                             cq4[2]->opt_.kv_format == KvFmt::kF16 &&
                                             cq4[0]->kv_ring() == 0 && cq4[1]->kv_ring() == 0 && cq4[2]->kv_ring() == 0);
                const bool any_basinkv = (cq4[0]->basinkv_on() || cq4[1]->basinkv_on() || cq4[2]->basinkv_on());
                const bool any_df2 = (cq4[0]->df2_ || cq4[1]->df2_ || cq4[2]->df2_);
                cplan = gm::tp3_dc::plan_tp3_commit(
                    c_in, m, /*cur_preserved_after_verify=*/true, block_layer_ok, any_basinkv, any_df2, aux_miss_on);
            }

            const bool use_dc1_graph =
                commit_graph_on && cplan.eligible && sym_tp3_rocm_graph_enabled() &&
                e0.opt_.graphs && e1->opt_.graphs && e2->opt_.graphs &&
                !e0.prompt_scratch_ && !e1->prompt_scratch_ && !e2->prompt_scratch_;

            if (use_dc1_graph) {
                const int il_draft = e0.n_layer_;
                const size_t dh = size_t(e0.draft_h_floats());
                const size_t e_row = size_t(e0.n_embd_);
                long long hit_at_host[4] = {0, 0, 0, 0};
                if (cplan.hit_count > 0) {
                    tp3_check(cudaSetDevice(0), "TP3 commit: SetDevice failed");
                    for (int h = 0; h < cplan.hit_count; ++h) {
                        const int si = cplan.hit_slot_indices[h];
                        e0.hold(seqs[si]);
                        hit_at_host[2 * h] = cplan.hit_pos[h];
                        hit_at_host[2 * h + 1] = e0.turn(cplan.hit_pos[h]);
                    }
                    // Tiny 16B/32B coordinate-only upload (zero CPU embedding, zero 16 KiB H2D).
                    for (int r = 0; r < 3; ++r) {
                        tp3_check(cudaSetDevice(r), "TP3 commit: SetDevice failed");
                        tp3_check(cudaMemcpyAsync(c_trio[r]->at_, hit_at_host,
                                                  size_t(cplan.hit_count) * 2u * sizeof(long long),
                                                  cudaMemcpyHostToDevice,
                                                  static_cast<cudaStream_t>(c_trio[r]->st_)),
                                  "TP3 commit: tiny at_ H2D failed");
                    }
                }

                auto make_commit_graph_work = [&](int r) {
                    Qwen4* q4 = cq4[r];
                    return [q4, r, &seqs, &cplan, m, il_draft, dh, e_row]() {
                        tp3_check(cudaSetDevice(q4->device_), "TP3 commit graph: SetDevice failed");
                        cudaStream_t st = static_cast<cudaStream_t>(q4->st_);
                        // 1. Copy hn_ out of r_ BEFORE d_proj_ overwrites r_.
                        gm::SymMtpHPtrs hit_h_ptrs{};
                        for (int i = 0; i < m; ++i) {
                            float* dst_hn = q4->seq_state(seqs[i], q4->hn_);
                            if (dst_hn) {
                                tp3_check(cudaMemcpyAsync(dst_hn,
                                                          q4->r_ + size_t(cplan.hn_dst_r_row_idx[i]) * dh,
                                                          dh * sizeof(float), cudaMemcpyDeviceToDevice, st),
                                          "TP3 commit graph: hn_ dst copy failed");
                            }
                        }
                        for (int h = 0; h < cplan.hit_count; ++h) {
                            const int si = cplan.hit_slot_indices[h];
                            float* slot_hn = q4->seq_state(seqs[si], q4->hn_);
                            if (slot_hn) {
                                tp3_check(cudaMemcpyAsync(slot_hn + dh,
                                                          q4->r_ + size_t(cplan.hit_r_row_idx[h]) * dh,
                                                          dh * sizeof(float), cudaMemcpyDeviceToDevice, st),
                                          "TP3 commit graph: hn_ + dh copy failed");
                                hit_h_ptrs.p[h] = slot_hn + dh;
                            }
                            // Compact Verify's preserved token-1 embedding cur_[2*si+1] -> cur_[h] (8 KiB D2D).
                            if (cplan.hit_cur_row_idx[h] != h) {
                                tp3_check(cudaMemcpyAsync(q4->cur_ + size_t(h) * e_row,
                                                          q4->cur_ + size_t(cplan.hit_cur_row_idx[h]) * e_row,
                                                          e_row * sizeof(float), cudaMemcpyDeviceToDevice, st),
                                          "TP3 commit graph: cur_ compact D2D failed");
                            }
                        }
                        // 2. Batched HIT block_rows (m_hit == 1 or 2) with zero CPU embed / zero embedding H2D.
                        if (cplan.hit_count > 0) {
                            const int mh = cplan.hit_count;
                            auto& B = q4->blocks_[size_t(il_draft)];
                            if (!gm::sym_tp2_mtp_eh_concat_ptrs(q4->cur_, hit_h_ptrs,
                                                                static_cast<const float*>(q4->d_enorm_.p),
                                                                static_cast<const float*>(q4->d_hnorm_.p),
                                                                q4->gr_xn_, q4->n_embd_, q4->hc_, mh, q4->rms_eps_, q4->st_)) {
                                throw std::runtime_error("TP3 commit graph: sym_tp2_mtp_eh_concat_ptrs failed");
                            }
                            const int total_s = mh * q4->hc_;
                            q4->lin(q4->d_proj_, q4->gr_xn_, q4->r_, total_s);
                            q4->gr_read(B.hc_attn, q4->r_, q4->xn_, q4->xq_, q4->gr_inj_attn_, mh);
                            if (B.idx_block > 0) {
                                Q4IdxSeqs idx{};
                                for (int h = 0; h < mh; ++h) {
                                    const auto cache = gm::tp3_qsa_cache(*q4, B, seqs[cplan.hit_slot_indices[h]]);
                                    idx.raw_ring[h] = cache.raw;
                                    idx.pool[h] = cache.pool;
                                }
                                q4->lin(B.idx_k_proj, q4->xn_, q4->idx_kraw_, mh);
                                q4_idx_store_pool_seqs(q4->idx_kraw_, fp(B.idx_k_norm), idx, q4->at_,
                                                       q4->idx_dim_, B.idx_block, q4->n_rot_, q4->theta_scale_,
                                                       q4->sections_, mh, q4->rms_eps_, q4->st_);
                            }
                            q4->lin_pair(B.wk, B.wv, q4->xn_, q4->kraw_, q4->v_, mh, q4->xq_);
                            head_norm_rope_rows(q4->kraw_, q4->head_dim_, fp(B.k_norm), q4->k_, q4->head_dim_,
                                                q4->n_kv_, q4->n_rot_, q4->theta_scale_, mh, q4->rms_eps_,
                                                q4->st_, q4->sections_, q4->at_ + 1);
                            const int kv_stride = q4->n_kv_ * q4->head_dim_;
                            for (int h = 0; h < mh; ++h) {
                                const auto cache = gm::tp3_qsa_cache(*q4, B, seqs[cplan.hit_slot_indices[h]]);
                                store_f16_at(q4->k_ + size_t(h) * size_t(kv_stride), cache.keys, kv_stride,
                                             q4->at_ + 2 * h, 1, 0, q4->st_);
                                store_f16_at(q4->v_ + size_t(h) * size_t(kv_stride), cache.vals, kv_stride,
                                             q4->at_ + 2 * h, 1, 0, q4->st_);
                            }
                        }
                        // 3. Inline MISS GDN state_ rollback when aux-stream split is OFF.
                        if (!cplan.use_aux_stream_for_miss_state && q4->rec_n_ > 0 && q4->step_snap_) {
                            for (int ms = 0; ms < cplan.miss_count; ++ms) {
                                const int si = cplan.miss_slot_indices[ms];
                                float* dst_state = q4->seq_state(seqs[si], q4->state_);
                                if (dst_state) {
                                    tp3_check(cudaMemcpyAsync(dst_state,
                                                              q4->step_snap_ + size_t(si) * q4->rec_n_,
                                                              q4->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st),
                                              "TP3 commit graph: inline miss state_ rollback failed");
                                }
                            }
                        }
                    };
                };

                thread_local std::vector<int> tl_tp3_ck[3];
                cudaGraphExec_t cge[3] = {nullptr, nullptr, nullptr};
                for (int r = 0; r < 3; ++r) {
                    int head_keys[2] = {0, 0};
                    const int64_t keep_pos = c_trio[r]->pos_;
                    for (int i = 0; i < m; ++i) {
                        c_trio[r]->pos_ = v_at[2 * i] + (kept_arr[i] == 2 ? 1 : 0);
                        head_keys[i] = c_trio[r]->head_key(il_draft, 1);
                    }
                    c_trio[r]->pos_ = keep_pos;
                    gm::tp3_dc::build_commit_graph_key(
                        r, m, cplan.pattern_mask, seqs, head_keys, cplan.use_aux_stream_for_miss_state, tl_tp3_ck[r]);
                    cge[r] = sym_tp2_lookup_cached_graph(c_trio[r], tl_tp3_ck[r]);
                }
                auto cw0 = make_commit_graph_work(0);
                auto cw1 = make_commit_graph_work(1);
                auto cw2 = make_commit_graph_work(2);
                if (!cge[0]) cge[0] = sym_tp2_capture_graph_only<true>(&e0, tl_tp3_ck[0], cw0);
                if (cge[0] && !cge[1]) cge[1] = sym_tp2_capture_graph_only<true>(e1, tl_tp3_ck[1], cw1);
                if (cge[0] && cge[1] && !cge[2]) cge[2] = sym_tp2_capture_graph_only<true>(e2, tl_tp3_ck[2], cw2);
                if (cge[0] && cge[1] && cge[2]) {
                    sym_tp3_launch_graph_trio(cge[0], e0.st_, cge[1], e1->st_, cge[2], e2->st_);
                } else {
                    gm::sym_tp3_run_parallel_3(cw0, cw1, cw2);
                }

                // 4. DC-4c Aux-stream Miss GDN state_ rollback overlapping with next beat's Draft.
                if (cplan.use_aux_stream_for_miss_state && e0.rec_n_ > 0 && e0.step_snap_) {
                    auto& aux = sym_tp3_miss_rollback_aux_state();
                    const uint64_t tok = aux.next_token++;
                    for (int r = 0; r < 3; ++r) {
                        aux.ensure_rank(r);
                        tp3_check(cudaSetDevice(r), "TP3 aux rollback: SetDevice failed");
                        cudaStream_t main_st = static_cast<cudaStream_t>(c_trio[r]->st_);
                        tp3_check(cudaEventRecord(aux.verify_done_ev[r], main_st),
                                  "TP3 aux rollback: EventRecord verify_done failed");
                        tp3_check(cudaStreamWaitEvent(aux.aux_st[r], aux.verify_done_ev[r], 0),
                                  "TP3 aux rollback: StreamWaitEvent verify_done failed");
                        for (int ms = 0; ms < cplan.miss_count; ++ms) {
                            const int si = cplan.miss_slot_indices[ms];
                            float* dst_state = c_trio[r]->seq_state(seqs[si], c_trio[r]->state_);
                            if (dst_state) {
                                tp3_check(cudaMemcpyAsync(dst_state,
                                                          c_trio[r]->step_snap_ + size_t(si) * c_trio[r]->rec_n_,
                                                          c_trio[r]->rec_n_ * sizeof(float),
                                                          cudaMemcpyDeviceToDevice, aux.aux_st[r]),
                                          "TP3 aux rollback: state_ D2D failed");
                            }
                        }
                        tp3_check(cudaEventRecord(aux.rollback_done_ev[r], aux.aux_st[r]),
                                  "TP3 aux rollback: EventRecord rollback_done failed");
                        const auto hz = aux.tracker.issue_miss_state_copy(r, static_cast<uint64_t>(beats), tok);
                        if (hz != gm::tp3_dc::RollbackHazard::kNone) {
                            throw std::runtime_error("TP3 aux rollback: tracker detected pending hazard");
                        }
                    }
                }

                // 5. Update host sequence bookkeeping on all 3 ranks.
                for (int r = 0; r < 3; ++r) {
                    Engine* eng = c_trio[r];
                    for (int i = 0; i < m; ++i) {
                        const int64_t p_start = v_at[2 * i];
                        eng->hold(seqs[i]);
                        if (kept_arr[i] == 1) {
                            eng->on_keep_truncate(p_start + 1, 1, 2);
                            eng->pos_ = p_start;
                            eng->on_keep(p_start, 1);
                            eng->on_after_keep(p_start + 1);
                            eng->pos_ = p_start + 1;
                            eng->ahead_pos_ = -1;
                        } else {
                            eng->pos_ = p_start;
                            eng->on_keep(p_start, 2);
                            eng->on_after_keep(p_start + 2);
                            eng->pos_ = p_start + 2;
                            eng->ahead_pos_ = -1;
                        }
                        eng->stats_.tokens += kept_arr[i];
                    }
                    if (!tp3_async_commit) {
                        tp3_check(cudaSetDevice(eng->device_), "TP3 commit: SetDevice failed");
                        tp3_check(cudaStreamSynchronize(static_cast<cudaStream_t>(eng->st_)),
                                  "TP3 commit: StreamSynchronize failed");
                    }
                }
            } else {
                const bool split_miss_aux_only = (aux_miss_on && cplan.use_aux_stream_for_miss_state);
                auto commit_one = [&](Engine* eng) {
                    return [eng, &seqs, &anchors, &guesses, &v_at, &kept_arr, m, split_miss_aux_only]() {
                        tp3_check(cudaSetDevice(eng->device_), "TP3: SetDevice failed");
                        cudaStream_t st = static_cast<cudaStream_t>(eng->st_);
                        const size_t dh = size_t(eng->draft_h_floats());
                        for (int i = 0; i < m; ++i) {
                            const int64_t p_start = v_at[2 * i];
                            const int32_t pair_toks[2] = {anchors[i], guesses[i]};
                            eng->hold(seqs[i]);
                            if (kept_arr[i] == 1) {
                                if (!split_miss_aux_only && eng->rec_n_ > 0 && eng->step_snap_) {
                                    tp3_check(cudaMemcpyAsync(eng->state_, eng->step_snap_ + size_t(i) * eng->rec_n_,
                                                          eng->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st), "TP3: MemcpyAsync failed");
                                }
                                if (eng->hn_) {
                                    tp3_check(cudaMemcpyAsync(eng->hn_, eng->r_ + size_t(2 * i) * dh,
                                                          dh * sizeof(float), cudaMemcpyDeviceToDevice, st), "TP3: MemcpyAsync failed");
                                }
                                eng->on_keep_truncate(p_start + 1, 1, 2);
                                eng->pos_ = p_start;
                                eng->on_keep(p_start, 1);
                                eng->on_after_keep(p_start + 1);
                                eng->pos_ = p_start + 1;
                                eng->ahead_pos_ = -1;
                            } else {
                                if (eng->hn_) {
                                    tp3_check(cudaMemcpyAsync(eng->hn_ + dh, eng->r_ + size_t(2 * i) * dh,
                                                          2u * dh * sizeof(float), cudaMemcpyDeviceToDevice, st), "TP3: MemcpyAsync failed");
                                }
                                eng->pos_ = p_start;
                                eng->draft_rows(pair_toks, /*first=*/1, /*n=*/2);
                                eng->on_keep(p_start, 2);
                                eng->on_after_keep(p_start + 2);
                                eng->pos_ = p_start + 2;
                                eng->ahead_pos_ = -1;
                            }
                            eng->stats_.tokens += kept_arr[i];
                        }
                        if (!tp3_async_commit) {
                            tp3_check(cudaStreamSynchronize(st), "TP3: StreamSynchronize failed");
                        }
                    };
                };
                auto c0 = commit_one(&e0);
                auto c1 = commit_one(e1);
                auto c2 = commit_one(e2);
                gm::sym_tp3_run_parallel_3(c0, c1, c2);
                if (split_miss_aux_only && e0.rec_n_ > 0 && e0.step_snap_) {
                    auto& aux = sym_tp3_miss_rollback_aux_state();
                    const uint64_t tok = aux.next_token++;
                    for (int r = 0; r < 3; ++r) {
                        aux.ensure_rank(r);
                        tp3_check(cudaSetDevice(r), "TP3 aux rollback: SetDevice failed");
                        cudaStream_t main_st = static_cast<cudaStream_t>(c_trio[r]->st_);
                        tp3_check(cudaEventRecord(aux.verify_done_ev[r], main_st),
                                  "TP3 aux rollback: EventRecord verify_done failed");
                        tp3_check(cudaStreamWaitEvent(aux.aux_st[r], aux.verify_done_ev[r], 0),
                                  "TP3 aux rollback: StreamWaitEvent verify_done failed");
                        for (int ms = 0; ms < cplan.miss_count; ++ms) {
                            const int si = cplan.miss_slot_indices[ms];
                            float* dst_state = c_trio[r]->seq_state(seqs[si], c_trio[r]->state_);
                            if (dst_state) {
                                tp3_check(cudaMemcpyAsync(dst_state,
                                                          c_trio[r]->step_snap_ + size_t(si) * c_trio[r]->rec_n_,
                                                          c_trio[r]->rec_n_ * sizeof(float),
                                                          cudaMemcpyDeviceToDevice, aux.aux_st[r]),
                                          "TP3 aux rollback: state_ D2D failed");
                            }
                        }
                        tp3_check(cudaEventRecord(aux.rollback_done_ev[r], aux.aux_st[r]),
                                  "TP3 aux rollback: EventRecord rollback_done failed");
                        const auto hz = aux.tracker.issue_miss_state_copy(r, static_cast<uint64_t>(beats), tok);
                        if (hz != gm::tp3_dc::RollbackHazard::kNone) {
                            throw std::runtime_error("TP3 aux rollback: tracker detected pending hazard");
                        }
                    }
                }
            }""",
        "hunk6b_commit_dc1_dc4c",
    )

    return text


def generate_unified_diff(orig_text: str, patched_text: str) -> str:
    diff_lines = list(
        difflib.unified_diff(
            orig_text.splitlines(keepends=True),
            patched_text.splitlines(keepends=True),
            fromfile="a/features/grouped-moe/src/seams.cpp",
            tofile="b/features/grouped-moe/src/seams.cpp",
            n=3,
        )
    )
    if not diff_lines:
        raise RuntimeError("Generated empty diff unexpectedly")
    return "".join(diff_lines)


def run_cmd(cmd: list[str], cwd: Path | None = None, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        input=input_text,
        text=True,
        capture_output=True,
        check=False,
    )


def verify_header_compiles(header_path: Path) -> dict[str, str]:
    results: dict[str, str] = {}
    snippet = f'#include "{header_path}"\nint main() {{ return 0; }}\n'
    for compiler in ("g++", "clang++"):
        exe = shutil.which(compiler)
        if not exe:
            raise RuntimeError(f"Required C++ compiler not found: {compiler}")
        res = run_cmd(
            [exe, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{REPO_ROOT}", "-fsyntax-only", "-x", "c++", "-"],
            input_text=snippet,
        )
        if res.returncode != 0:
            raise RuntimeError(f"{compiler} header syntax check failed:\n{res.stderr}")
        results[compiler] = "PASS (-std=c++17 -Wall -Wextra -Werror)"
    return results


def verify_zero_hip_drift(patch_text: str, r8_objects_dir: Path) -> dict[str, object]:
    # 1. Confirm patch only touches seams.cpp (0 .hip files, 0 __global__ kernels).
    touched_files = [line[4:].strip() for line in patch_text.splitlines() if line.startswith("+++ ")]
    if touched_files != ["b/features/grouped-moe/src/seams.cpp"]:
        raise RuntimeError(f"Overlay touched unexpected files: {touched_files}")
    if "__global__" in patch_text:
        raise RuntimeError("Overlay must not add or modify any __global__ GPU kernel")

    # 2. Verify all 4 canonical 186def83 production .hip.o hashes remain bit-identical.
    obj_status: dict[str, str] = {}
    if r8_objects_dir.is_dir():
        for rel, expected_sha in EXPECTED_PROD_OBJECTS.items():
            p = r8_objects_dir / rel
            if not p.is_file():
                raise RuntimeError(f"Missing canonical production object: {p}")
            actual = sha256_file(p)
            if actual != expected_sha:
                raise RuntimeError(f"Production object hash mismatch for {rel}: {actual} != {expected_sha}")
            obj_status[rel] = actual
    else:
        raise RuntimeError(f"Canonical r8-objects directory not found: {r8_objects_dir}")

    return {
        "touched_files": touched_files,
        "new_hip_files": 0,
        "new_global_kernels": 0,
        "canonical_prod_objects_verified": obj_status,
        "elf_988_kernel_drift": "ZERO (no .hip translation unit modified or recompiled)",
    }


def verify_patch_roundtrip_and_negative(
    canonical_seams: Path, patch_path: Path, expected_patched_sha: str
) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="tp3_dc_rt_") as tmp:
        work = Path(tmp)
        target = work / "features/grouped-moe/src/seams.cpp"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(canonical_seams, target)
        orig_sha = sha256_file(target)
        assert orig_sha == CANONICAL_SEAMS_SHA256

        # Forward patch with --fuzz=0
        fwd = run_cmd(["patch", "-p1", "--fuzz=0", "--batch", "-i", str(patch_path)], cwd=work)
        if fwd.returncode != 0:
            raise RuntimeError(f"Forward patch failed:\n{fwd.stdout}\n{fwd.stderr}")
        patched_sha = sha256_file(target)
        if patched_sha != expected_patched_sha:
            raise RuntimeError(f"Patched SHA256 mismatch: {patched_sha} != {expected_patched_sha}")

        # Reverse patch with --fuzz=0
        rev = run_cmd(["patch", "-R", "-p1", "--fuzz=0", "--batch", "-i", str(patch_path)], cwd=work)
        if rev.returncode != 0:
            raise RuntimeError(f"Reverse patch failed:\n{rev.stdout}\n{rev.stderr}")
        restored_sha = sha256_file(target)
        if restored_sha != CANONICAL_SEAMS_SHA256:
            raise RuntimeError(f"Restored SHA256 mismatch: {restored_sha} != {CANONICAL_SEAMS_SHA256}")

        # Negative test 1: tampered canonical source rejected by hash gate
        tampered = work / "tampered_seams.cpp"
        tampered.write_bytes(canonical_seams.read_bytes() + b"\n// tampered\n")
        tampered_sha = sha256_file(tampered)
        hash_rejected = (tampered_sha != CANONICAL_SEAMS_SHA256)

        # Negative test 2: wrong-tree anchor mutation rejected by patch --fuzz=0
        bad_work = work / "bad_tree"
        bad_target = bad_work / "features/grouped-moe/src/seams.cpp"
        bad_target.parent.mkdir(parents=True, exist_ok=True)
        bad_text = canonical_seams.read_text(encoding="utf-8").replace(
            "thread_local const Qwen4* tp3_pair_engine = nullptr;",
            "thread_local const Qwen4* wrong_tree_pair_engine = nullptr;",
            1,
        )
        bad_target.write_text(bad_text, encoding="utf-8")
        bad_fwd = run_cmd(["patch", "-p1", "--fuzz=0", "--batch", "--dry-run", "-i", str(patch_path)], cwd=bad_work)
        if bad_fwd.returncode == 0:
            raise RuntimeError("Wrong-tree negative test unexpectedly succeeded!")

        return {
            "orig_sha256": orig_sha,
            "patched_sha256": patched_sha,
            "restored_sha256": restored_sha,
            "byte_exact_restore": restored_sha == orig_sha,
            "negative_tampered_hash_rejected": hash_rejected,
            "negative_wrong_tree_patch_exit_code": bad_fwd.returncode,
        }


def verify_no_invalid_url_and_hygiene(patch_text: str) -> dict[str, object]:
    header_text = HOST_HEADER_PATH.read_text(encoding="utf-8")
    for name, body in (("host_header", header_text), ("overlay_patch", patch_text)):
        if "[invalid URL]" in body or "http://" in body or "https://" in body:
            raise RuntimeError(f"Found forbidden URL/pollution token in {name}")
    return {"url_hygiene": "PASS"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate & verify canonical 186def83 Draft+Commit overlay.")
    ap.add_argument("--canonical-seams", type=Path, default=CANONICAL_SEAMS_DEFAULT)
    ap.add_argument("--r8-objects-dir", type=Path, default=R8_OBJECTS_DIR_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--verify-only-tampered", type=Path, default=None,
                    help="Test fail-closed rejection on a caller-provided wrong/tampered seams.cpp.")
    args = ap.parse_args()

    if args.verify_only_tampered is not None:
        got = sha256_file(args.verify_only_tampered)
        if got != CANONICAL_SEAMS_SHA256:
            print(f"REJECTED_WRONG_HASH: {got} != {CANONICAL_SEAMS_SHA256}", file=sys.stderr)
            return 2
        return 0

    if not args.canonical_seams.is_file():
        print(f"ERROR: canonical seams.cpp not found: {args.canonical_seams}", file=sys.stderr)
        return 1
    actual_sha = sha256_file(args.canonical_seams)
    if actual_sha != CANONICAL_SEAMS_SHA256:
        print(
            f"ERROR: canonical seams.cpp SHA256 mismatch: {actual_sha} != {CANONICAL_SEAMS_SHA256}",
            file=sys.stderr,
        )
        return 2

    orig_text = args.canonical_seams.read_text(encoding="utf-8")
    patched_text = build_patched_seams(orig_text)
    patch_text = generate_unified_diff(orig_text, patched_text)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    patch_path = args.out_dir / "draft_commit_186def83.patch"
    patched_copy = args.out_dir / "seams.patched.cpp"
    patch_path.write_text(patch_text, encoding="utf-8")
    patched_copy.write_text(patched_text, encoding="utf-8")
    patched_sha = sha256_file(patched_copy)
    patch_sha = sha256_file(patch_path)

    report = {
        "canonical_seams": str(args.canonical_seams),
        "canonical_seams_sha256": actual_sha,
        "host_header": str(HOST_HEADER_PATH),
        "host_header_sha256": sha256_file(HOST_HEADER_PATH),
        "overlay_patch": str(patch_path),
        "overlay_patch_sha256": patch_sha,
        "patched_seams_copy": str(patched_copy),
        "patched_seams_sha256": patched_sha,
        "header_compile": verify_header_compiles(HOST_HEADER_PATH),
        "roundtrip_and_negative": verify_patch_roundtrip_and_negative(
            args.canonical_seams, patch_path, patched_sha
        ),
        "zero_hip_and_988_elf_drift": verify_zero_hip_drift(patch_text, args.r8_objects_dir),
        "hygiene": verify_no_invalid_url_and_hygiene(patch_text),
    }

    # Confirm canonical source untouched after everything
    if sha256_file(args.canonical_seams) != CANONICAL_SEAMS_SHA256:
        raise RuntimeError("Canonical seams.cpp was unexpectedly modified!")

    report_path = args.out_dir / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
