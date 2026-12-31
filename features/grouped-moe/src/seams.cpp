#include "grouped.hpp"
#include "decode.hpp"
#include "hook_pad.hpp"
#include "prefill.hpp"
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#define HERD_IMMA_REPACK_ENGINE 1
#include "gguf_types.hpp"
#include "imma_repack.hpp"
#include "imma_gr_u4_asym.hpp"
#include "imma_u4_experts.hpp"
#include "musa_sym_tp2.hpp"
#if defined(STRATA_USE_HIP)
#include "musa_sym_tp3.hpp"
#include "rocm_tp3_draft_commit_host.hpp"
#include <cublas_v2.h>
#endif
#if defined(STRATA_USE_HIP) && (defined(__GNUC__) || defined(__clang__))
// Upstream poly/runtime.hpp::ck() calls cudaGetLastError() without (void), which
// triggers -Werror=unused-result against ROCm's [[nodiscard]] hipGetLastError().
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif
#include "runtime.hpp"
#if defined(STRATA_USE_HIP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic pop
#endif
#include <cuda_runtime.h>
#if defined(__MUSA_BUILD__)
#include "musa_weight_upload.hpp"
#endif
#include <strata/artifact/gguf_reader.hpp>
#include <strata/quant/dequant.hpp>
#include <algorithm>
#include <array>
#if __cplusplus >= 202002L
#include <bit>
#endif
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <exception>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>
#endif
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#include "musa_sym_pp.hpp"
#include "musa_bgen_profile.hpp"
#include <dlfcn.h>
#include <optional>
#endif
#if defined(STRATA_USE_HIP)
#ifndef cudaStreamCaptureModeRelaxed
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#endif
#ifndef cudaErrorUnknown
#define cudaErrorUnknown hipErrorUnknown
#endif
#endif

#include <herd/env.hpp>
#include <herd/patch.hpp>
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
namespace herd::grouped_moe {
bool herd_rocm_try_attn_value_split(const float* q, const uint16_t* kcache, const uint16_t* vcache,
                                    int64_t pos, int rows, float* score, int chunk, float* out,
                                    int dim, int n_head, int kv_heads, float scale, void* stream,
                                    int window, int ring, bool whole, const long long* at, int room,
                                    size_t score_floats, const float* sinks, float* ml_out);
}
#endif

#include "qwen35.hpp"
#include "qwen4.hpp"
#include "qwen4_kernels.hpp"
#if defined(STRATA_USE_HIP)
#include "rocm_gdn_r4.hpp"
#include "rocm_qsa.hpp"
#include "rocm_tp3_pair_room.hpp"
#include "rocm_tp3_qsa_pair_host.hpp"
#endif
#include "inkling2.hpp"
#if !defined(STRATA_USE_HIP)
#include "lfm2moe.hpp"
#endif
#include "mmq.hpp"

#include <atomic>
#include <cstdio>
#include <mutex>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {
using namespace strata::kernels;
using namespace strata::poly;
#include "seams_p4_part1.inl"
#include "seams_p4_part2.inl"
#include "seams_p4_part3.inl"
             int rows_per_x, bool xq_is_half) {
#if defined(HERD_IMMA_REPACK_ENGINE)
    // Wave M10-S2C: Consume deferred q4_mtp_eh_concat directly into fused eh_concat + CompactX(4096) + U8 d_proj!
    if (g_pending_eh_concat.valid) {
        if (!xq_is_half && !xq && (rows_per_x == 0 || rows_per_x == w.n_out) &&
            g_pending_eh_concat.eh_in == x &&
            g_pending_eh_concat.rows * g_pending_eh_concat.hc == rows &&
            2 * g_pending_eh_concat.n_embd == w.n_in &&
            g_pending_eh_concat.stream == e->st_) {
            if (const auto* u8 = gm::imma_lookup_u8(w.p)) {
                const auto p = g_pending_eh_concat;
                g_pending_eh_concat = {};
                size_t ds_bytes = 0;
                void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                gm::ImmaCompactX cx{};
                if (ds &&
                    gm::imma_u8_eh_concat_compact_4096(p.e, p.h, p.w_enorm, p.w_hnorm,
                                                       p.n_embd, p.hc, p.rows, p.eps,
                                                       ds, work_bytes, e->st_, &cx) &&
                    gm::imma_u8_decode_prequant(*u8, cx, y, e->st_, w.scale)) {
                    return;
                }
                g_pending_eh_concat = p;
            }
        }
        flush_pending_eh_concat();
    }
    // Wave X4-A: Consume zero-alloc PerHead128 U8 activation from GDN/QSA directly into
    // 256-CTA 0-shfl U4 `wo` decode. Unconditionally clears flag at top so stale flags never leak.
    if (g_pending_ph128.valid) {
        const auto p = g_pending_ph128;
        clear_pending_ph128();
        if (p.expected_x == x && p.stream == e->st_) {
            if (!e->opt_.dump && !xq_is_half && (rows_per_x == 0 || rows_per_x == w.n_out) &&
                p.q8 != nullptr && p.rows == rows && p.n_in == w.n_in) {
                const auto* u4 = gm::imma_lookup_u4_dense(w.p);
                if (u4 != nullptr &&
                    (u4->n_in == 2048 || u4->n_in == 4096) && u4->smooth_off == 0u &&
                    u4->asym_group == 0 && !u4->is_u3 && rows >= 1 && rows <= 16) {
                    const gm::ImmaPerHead128X px = gm::imma_ph128_view_from_q8(p.q8, u4->n_in, rows);
                    if (gm::imma_u4_dense_decode_perhead128(*u4, px, y, e->st_, w.scale)) {
                        return;
                    }
                }
            }
            // Wave X41-D Poka-Yoke: upstream GDN/QSA skipped writing `e->att_` and handed off
            // PerHead128 activation in `p.q8`; silently falling back to stale `e->att_` corrupts output.
            std::fprintf(stderr,
                         "[herd-musa] FATAL: pending PerHead128 wo dispatch rejected "
                         "(rows=%d n_in=%d)\n",
                         rows, w.n_in);
            std::abort();
        }
    }
    // Wave G3 + Wave M10-S2A: Consume deferred QSA q4_mul_sigmoid_q8_1 directly inside
    // U4 (40 backbone layers) or U8 (blk.40) 64x512T SK4 inline-mulsig attn_output!
    if (g_pending_mulsig.valid) {
        if (!xq_is_half && (rows_per_x == 0 || rows_per_x == w.n_out) &&
            g_pending_mulsig.att == x && g_pending_mulsig.q8 == xq &&
            g_pending_mulsig.rows == rows && g_pending_mulsig.stream == e->st_) {
            if (const auto* u4 = gm::imma_lookup_u4_dense(w.p)) {
                const auto p = g_pending_mulsig;
                g_pending_mulsig = {};
                size_t ds_bytes = 0;
                void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                if (gm::imma_u4_dense_decode_mulsig(*u4, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) {
                    return;
                }
                g_pending_mulsig = p;
            } else if (const auto* u8 = gm::imma_lookup_u8(w.p)) {
                const auto p = g_pending_mulsig;
                g_pending_mulsig = {};
                size_t ds_bytes = 0;
                void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                if (gm::imma_u8_dense_decode_mulsig(*u8, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) {
                    return;
                }
                g_pending_mulsig = p;
            }
        }
        flush_pending_mulsig();
    }
#endif
    if (xq_is_half) {
        original_lin(e, w, x, y, rows, xq, rows_per_x, xq_is_half);
        return;
    }
#if defined(HERD_IMMA_REPACK_ENGINE)
    const bool imma_lin_on = imma_repack_active();
    if (const auto* u4 = imma_lin_on ? gm::imma_lookup_u4_dense(w.p) : nullptr) {
        if (rows_per_x == 0 || rows_per_x == w.n_out) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
            // Only treat xq as authoritative when xq != e->xq_ (e.g., e->q8_ from mul_sigmoid);
            // when x == e->xn_ && xq == e->xq_, or Qwen4 GDN ssm_out (x == q4->gated_ && xq == e->q8_,
            // where GDN already wrote exact gated RMSNorm FP32 into gated_), FP32 is strictly higher
            // precision (skips double-quant) and unlocks the 31.46 us FP32-inline 32x512T SK2 kernel!
            auto* q4_lin_e = dynamic_cast<Qwen4*>(e);
            const bool is_gdn_gated = (q4_lin_e && x && x == q4_lin_e->gated_ && xq == e->q8_);
            const void* imma_xq = ((x && x == e->xn_ && xq == e->xq_) || is_gdn_gated) ? nullptr : xq;
            if (rows >= 1 && rows < 32) {
                gm::ImmaU4DenseMeta u4_view = *u4;
                if (w.n_out > 0 && w.n_out < u4_view.n_out) {
                    const int pad = gm::imma_pad64(w.n_out);
                    if (pad <= (u4_view.n_out_padded > 0 ? u4_view.n_out_padded : u4_view.n_out)) {
                        u4_view.n_out = w.n_out;
                        u4_view.n_out_padded = pad;
                    }
                }
                if (ds && gm::imma_u4_dense_decode(u4_view, x, y, rows, e->st_, ds, work_bytes, imma_xq, w.scale)) {
                    return;
                }
            } else if (rows >= 32) {
                if (e->mqx_ && !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                    const size_t per_row = gm::imma_u4_x_per256_bytes(w.n_in, 64) / 64u + 64u;
                    const int cap_rows = int(std::min<size_t>(size_t(rows), e->mqx_bytes_ / std::max<size_t>(per_row, 1u)));
                    const int step = std::max(64, (cap_rows / 64) * 64);
                    if (step > 0 && gm::imma_u4_x_per256_bytes(w.n_in, std::min(rows, step)) <= e->mqx_bytes_) {
                        for (int r0 = 0; r0 < rows; r0 += step) {
                            const int m = std::min(step, rows - r0);
                            gm::imma_u4_dense_prefill(*u4, x + size_t(r0) * size_t(w.n_in),
                                                      y + size_t(r0) * size_t(w.n_out),
                                                      m, e->mqx_, e->mqx_bytes_, e->st_, w.scale);
                        }
                        return;
                    }
                }
                if (ds) {
                    for (int r0 = 0; r0 < rows; r0 += 24) {
                        const int m = std::min(24, rows - r0);
                        gm::imma_u4_dense_decode(*u4, x + size_t(r0) * size_t(w.n_in),
                                                 y + size_t(r0) * size_t(w.n_out),
                                                 m, e->st_, ds, work_bytes, nullptr, w.scale);
                    }
                    return;
                }
            }
        }
    }
    if (const auto* imma = imma_lin_on ? gm::imma_lookup_u8(w.p) : nullptr) {
        if (rows_per_x == 0 || rows_per_x == w.n_out) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
            const void* imma_xq = (x && x == e->xn_ && xq == e->xq_) ? nullptr : xq;
            if (rows >= 1 && rows < 32) {
                // Wave F3: In Qwen4-35B-A3B, L.gate_inp is F32 while B.sh_gate_inp is BF16, so upstream
                // Qwen4::fuse_sh_gate() returns false and calls lin(L.gate_inp, xn_, rl_, n) directly.
                // Intercept here to fuse Router + sh_gate_inp into 1 launch AND populate isolated top-128 KiB
                // g_moe_xn_cache so moe_shared & moe_card reuse CompactX(xn_) with ZERO redundant quant!
                if (x && x == e->xn_ && y == e->rl_ && ds && ds_bytes >= kMoeXnCacheBytes + (size_t(128) << 10)) {
                    if (auto* q4 = dynamic_cast<Qwen4*>(e)) {
                        const int il_lo = std::max(0, q4->lo_);
                        const int hi_cap = (q4->draft_ && q4->hi_ == q4->n_layer_) ? (q4->n_layer_ + 1) : q4->hi_;
                        const int il_hi = std::min<int>(int(q4->layers_.size()), hi_cap);
                        for (int il = il_lo; il < il_hi; ++il) {
                            if (q4->layers_[size_t(il)].gate_inp.p == w.p && il < int(q4->blocks_.size())) {
                                const Dev& shg = q4->blocks_[size_t(il)].sh_gate_inp;
                                if (shg.p && shg.n_out == 1 && shg.n_in == w.n_in && shg.scale == 1.0f &&
                                    (shg.type == ggml_bf16 || shg.type == ggml_f32) && q4->sg_) {
                                    void* xn_slot = static_cast<uint8_t*>(ds) + (ds_bytes - kMoeXnCacheBytes);
                                    gm::ImmaCompactX cx{};
                                    const auto* sym_tp2_eng_rt = gm::sym_tp2_lookup_engine(e);
#if defined(STRATA_USE_HIP)
                                    const auto* sym_tp3_eng_rt = gm::sym_tp3_lookup_engine(e);
                                    const int exp_rem_rt = sym_tp3_eng_rt ? sym_tp3_eng_rt->geom.expert_rem : -1;
                                    const int parity_rank_rt = sym_tp3_eng_rt ? ((gm::kSymTp3World << 4) | exp_rem_rt)
                                                                              : (sym_tp2_eng_rt ? sym_tp2_eng_rt->rank : -1);
#else
                                    const int parity_rank_rt = sym_tp2_eng_rt ? sym_tp2_eng_rt->rank : -1;
#endif
                                    const bool want_fused_top8 =
                                        rows >= 2 && rows <= 16 && q4->n_used_ == 8 &&
                                        rows * q4->n_used_ <= q4->card_rows() &&
                                        q4->n_expert_ >= 8 && q4->n_expert_ <= 256 &&
                                        q4->d_ids_ != nullptr && q4->d_wts_ != nullptr && !q4->opt_.dump;
                                    bool routed_in_router = false;
#if defined(__MUSA_BUILD__)
                                    bool sh_gu_pre_ok = false;
                                    // Wave X98c Campaign 1 Steelman (Small-First Pair 1): when OVERLAP=2,
                                    // launch sh_gu_r2 (16x128T) right after quant_u8 and BEFORE router_128cta
                                    // via pre_router_fn hook so (sh_gu_r2, router_128cta) runs Zero-Fence.
                                    gm::ImmaU4SharedAppend sh_ov_pre{};
                                    bool (*pre_rt_fn)(void*, const gm::ImmaCompactX&, void*) = nullptr;
                                    const void* pre_rt_kfn = nullptr;
                                    const int sh_ov_mode = gm::imma_musa_moe_256_sh16_overlap_mode();
                                    if ((sh_ov_mode == 2 || sh_ov_mode == 3) && rows == 2 &&
                                        q4->n_embd_ == 2048 && q4->n_ff_shexp_ == 512 &&
                                        q4->g_ && ((reinterpret_cast<uintptr_t>(q4->g_) & 15u) == 0u) &&
                                        q4->all_cached() && !q4->bell_ && !q4->card_far_ && !q4->opt_.dump) {
                                        const Layer& L_mo = q4->layers_[size_t(il)];
                                        const auto* g_u4 = gm::imma_lookup_u4_dense(L_mo.sh_gate.p);
                                        const auto* u_u4 = gm::imma_lookup_u4_dense(L_mo.sh_up.p);
                                        const auto* d_u4 = gm::imma_lookup_u4_dense(L_mo.sh_down.p);
                                        if (g_u4 && u_u4 && d_u4 && !g_u4->is_u3 && !u_u4->is_u3 && !d_u4->is_u3 &&
                                            g_u4->n_in == 2048 && g_u4->n_out == 512 &&
                                            u_u4->n_in == 2048 && u_u4->n_out == 512 &&
                                            d_u4->n_in == 512 && d_u4->n_out == 2048) {
                                            sh_ov_pre = gm::ImmaU4SharedAppend{
                                                g_u4, u_u4, d_u4, q4->g_, q4->fo_,
                                                q4->clamp_shexp_[size_t(il)],
                                                L_mo.sh_gate.scale, L_mo.sh_up.scale,
                                                L_mo.sh_down.scale, false, nullptr};
                                            if (sh_ov_mode == 3) {
                                                pre_rt_fn = [](void* u, const gm::ImmaCompactX& qcx, void* st) -> bool {
                                                    return gm::imma_launch_moe_shared_gu_only_r2(
                                                        *static_cast<const gm::ImmaU4SharedAppend*>(u), qcx, 2, st);
                                                };
                                                pre_rt_kfn = gm::imma_u4_shared_gu_only_r2_kernel_ptr();
                                            } else {
                                                pre_rt_fn = [](void* u, const gm::ImmaCompactX& qcx, void* st) -> bool {
                                                    return gm::imma_launch_moe_shared_gu_r2(
                                                        *static_cast<const gm::ImmaU4SharedAppend*>(u), qcx, 2, st);
                                                };
                                                pre_rt_kfn = gm::imma_u4_shared_gu_r2_kernel_ptr();
                                            }
                                        }
                                    }
#endif
#if defined(STRATA_USE_HIP)
                                    const bool r4 = want_fused_top8 && !sym_tp2_eng_rt &&
                                        rocm_route_r4(q4, sym_tp3_eng_rt, il, rows);
                                    auto* plan = r4 ? rocm_route_plan_slot(xn_slot) : nullptr;
                                    bool wrote_plan = false;
#endif
                                    if (gm::imma_u8_router_and_shgate(*imma, shg.p, shg.type == ggml_bf16,
                                            x, y, q4->sg_, rows, xn_slot, kMoeXnCacheBytes - kMoeSlotBarBytes,
                                            e->st_, w.scale, &cx,
                                            want_fused_top8 ? q4->d_ids_ : nullptr,
                                            want_fused_top8 ? q4->d_wts_ : nullptr,
                                            parity_rank_rt, &routed_in_router
#if defined(__MUSA_BUILD__)
                                            , pre_rt_fn, pre_rt_fn ? &sh_ov_pre : nullptr, pre_rt_kfn, &sh_gu_pre_ok
#elif defined(STRATA_USE_HIP)
                                            , nullptr, nullptr, nullptr, nullptr, r4, plan, &wrote_plan
#endif
                                            )) {
                                        g_moe_xn_cache = {e, e->xn_, rows, cx, true, il, -1, nullptr,
                                                          routed_in_router ? il : -1,
                                                          routed_in_router ? parity_rank_rt : -2};
#if defined(__MUSA_BUILD__)
                                        if (sh_gu_pre_ok) {
                                            g_moe_xn_cache.sh_gu_done_layer = il;
                                            g_moe_xn_cache.sh_h_buf = q4->g_;
                                        }
#endif
#if defined(STRATA_USE_HIP)
                                        if (routed_in_router && wrote_plan) {
                                            g_moe_xn_cache.plan = plan;
                                            g_moe_xn_cache.plan_stream = e->st_;
                                            g_moe_xn_cache.plan_ids = q4->d_ids_;
                                        }
#endif
                                        return;
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                if (ds && gm::imma_u8_decode(*imma, x, y, rows, e->st_, ds, work_bytes,
                                             nullptr, nullptr, imma_xq, w.scale, 1.0f)) {
                    return;
                }
            } else if (rows >= 32) {
                if (e->mqx_ && !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                    const size_t per_row = gm::imma_u8_x_scratch_bytes(w.n_in, 64) / 64u + 64u;
                    const int cap_rows = int(std::min<size_t>(size_t(rows), e->mqx_bytes_ / std::max<size_t>(per_row, 1u)));
                    const int step = std::max(64, (cap_rows / 64) * 64);
                    if (step > 0 && gm::imma_u8_x_scratch_bytes(w.n_in, std::min(rows, step)) <= e->mqx_bytes_) {
                        for (int r0 = 0; r0 < rows; r0 += step) {
                            const int m = std::min(step, rows - r0);
                            gm::imma_u8_prefill(*imma, x + size_t(r0) * size_t(w.n_in),
                                                y + size_t(r0) * size_t(w.n_out),
                                                m, e->mqx_, e->mqx_bytes_, e->st_, w.scale);
                        }
                        return;
                    }
                }
                if (ds) {
                    for (int r0 = 0; r0 < rows; r0 += 24) {
                        const int m = std::min(24, rows - r0);
                        gm::imma_u8_decode(*imma, x + size_t(r0) * size_t(w.n_in),
                                           y + size_t(r0) * size_t(w.n_out), m, e->st_,
                                           ds, work_bytes, nullptr, nullptr, nullptr, w.scale, 1.0f);
                    }
                    return;
                }
            }
        }
    }
#endif
#if defined(STRATA_USE_HIP)
    // Use the prompt's planar INT8 buffer, not the decode Q8_1 image.
    const bool shape = (w.n_in == 2048 || w.n_in == 4096) && w.n_out > 0 && w.n_out % 64 == 0;
    if (w.type == ggml_q8_0 && shape && rows >= 512 && rows <= 65535 * 64 &&
        e->mmq_ && !e->prompt_lent_ && !e->work_lent_ && Mmq::int8(w.type, w.n_in)) {
        Mmq::quantize(x, nullptr, e->mqx_, w.type, w.n_in, w.n_in, rows, e->st_);
        gm::prefill_i8(w.type, w.p, 0, w.n_out, w.n_in, e->mqx_, rows, nullptr, 1, rows, nullptr, y, w.n_out, e->st_);
        return;
    }
#endif
    // Below kStageRows, the upstream path would prepare these same Q8_1
    // bytes and split the projection into an 8-row call and a remainder.
    // On CUDA, upstream native_mmvq already uses exact s26ts reduction for K-quants;
    // on HIP and MUSA (where upstream b=32 wastes 75% of 128-lane warps), route to 128-thread batched_kquant.
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const bool kquant = (w.type == ggml_q4_K || w.type == ggml_q5_K || w.type == ggml_q6_K) &&
                        w.scale == 1.0f && (rows_per_x == 0 || rows_per_x == w.n_out) &&
#if defined(__MUSA_BUILD__)
                        rows >= 1 && rows <= gm::max_rows &&
#else
                        rows >= 2 && rows <= gm::max_rows &&
#endif
                        native_mmvq_multi_exact() &&
                        gm::kquant_supported(w.type, w.n_in, w.n_out, rows);
#else
    constexpr bool kquant = false;
#endif
#if defined(__MUSA_BUILD__)
    const bool q8_fast = w.type == ggml_q8_0 && w.scale == 1.0f &&
                         (rows_per_x == 0 || rows_per_x == w.n_out) &&
                         dense_ok(w.p, w.n_in, w.n_out, rows);
    if (!kquant && !q8_fast) {
#else
    if (!kquant && (w.type != ggml_q8_0 || rows <= 8 || !dense_ok(w.p, w.n_in, w.n_out, rows))) {
#endif
        original_lin(e, w, x, y, rows, xq, rows_per_x, xq_is_half);
        return;
    }
    if (!xq) {
        native_quantize_q8_1(x, e->q8_, w.n_in * rows, 1, e->st_);
        xq = e->q8_;
    }
    gm::dense_typed(w.type, w.p, xq, y, w.n_in, w.n_out, rows, e->st_);
}

void lin_pair(Engine* e, const Dev& a, const Dev& b, const float* x, float* ya, float* yb, int rows, const void* xq) {
#if defined(HERD_IMMA_REPACK_ENGINE)
    flush_pending_eh_concat();
    {
        const bool imma_pair_on = imma_repack_active();
        const auto* u4a = imma_pair_on ? gm::imma_lookup_u4_dense(a.p) : nullptr;
        const auto* u4b = imma_pair_on ? gm::imma_lookup_u4_dense(b.p) : nullptr;
        const auto* ia = imma_pair_on ? gm::imma_lookup_u8(a.p) : nullptr;
        const auto* ib = imma_pair_on ? gm::imma_lookup_u8(b.p) : nullptr;
        // Wave F2: 1-launch fused U8 Router (ffn_gate_inp) + BF16/F32 Shared Gate (sh_gate_inp, n_out=1).
        // Quantizes FP32 xn ONCE into the isolated top 128 KiB xn_slot so downstream moe_shared &
        // moe_card reuse it with ZERO redundant quantization and ZERO slow gemv_kernel<unsigned short>!
        if (ia && !u4b && !ib && b.p && b.n_out == 1 && b.scale == 1.0f &&
            (b.type == ggml_bf16 || b.type == ggml_f32) && a.n_in == b.n_in &&
            rows >= 1 && rows < 32 && x && ya && yb && e->st_) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            if (ds && ds_bytes >= (size_t(256) << 10)) {
                const bool cache_xn = (x == e->xn_) && (ds_bytes >= kMoeXnCacheBytes + (size_t(128) << 10));
                void* q_buf = cache_xn ? static_cast<void*>(static_cast<uint8_t*>(ds) + (ds_bytes - kMoeXnCacheBytes))
                                       : ds;
                const size_t q_bytes = cache_xn ? (kMoeXnCacheBytes - kMoeSlotBarBytes) : imma_work_scratch_bytes(ds_bytes);
                gm::ImmaCompactX cx{};
                if (gm::imma_u8_router_and_shgate(*ia, b.p, b.type == ggml_bf16, x, ya, yb,
                                                  rows, q_buf, q_bytes, e->st_, a.scale, &cx)) {
                    if (cache_xn) {
                        g_moe_xn_cache = {e, e->xn_, rows, cx, true};
                    }
                    return;
                }
            }
        }
        if (u4a || u4b || ia || ib) {
            if ((u4a || ia) && (u4b || ib) && a.n_in == b.n_in && ya && yb && e->st_) {
                const auto first = reinterpret_cast<uintptr_t>(ya), second = reinterpret_cast<uintptr_t>(yb);
                const auto bytes = size_t(first <= second ? a.n_out : b.n_out) * size_t(rows) * sizeof(float);
                const bool disjoint = (first <= second ? second - first : first - second) >= bytes;
                if (disjoint && rows >= 1 && rows < 32) {
                    const void* imma_xq = (x && x == e->xn_ && xq == e->xq_) ? nullptr : xq;
                    // Wave L2A (P1-3): Coalesce 2-matrix n_in==2048 pairs (e.g., GPU0 L1 PLE key+value: 3 -> 1 launch!)
                    // directly into 1-launch inline-quant imma_mixed_u4u8_decode (160x256T, 0 LMEM!).
                    if (rows <= 2 && a.n_in == 2048 && x && !imma_xq) {
                        auto make_desc = [](const gm::ImmaU4DenseMeta* u4, const gm::ImmaU8Meta* u8,
                                            float oscale) -> gm::ImmaGrMatDesc {
                            if (u4) {
                                return {u4->base, u4->scales_off, u4->wsums_off, u4->n_in, u4->n_out,
                                        (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out,
                                        !u4->is_u3, oscale, u4->is_u3, u4->smooth_off};
                            }
                            return {u8->base, u8->scales_off, u8->wsums_off, u8->n_in, u8->n_out,
                                    (u8->n_out_padded > 0) ? u8->n_out_padded : u8->n_out,
                                    false, oscale, false, 0u};
                        };
                        gm::ImmaGrMatDesc mats[2] = {make_desc(u4a, ia, a.scale), make_desc(u4b, ib, b.scale)};
                        float* ys[2] = {ya, yb};
                        if (gm::imma_mixed_u4u8_decode(mats, ys, 2, x, rows, e->st_)) return;
                    }
                    size_t ds_bytes = 0;
                    void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                    const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                    gm::ImmaCompactX cx{};
                    const bool have_cx = ds && gm::imma_quant_compact_u8(x, imma_xq, a.n_in, rows, ds, work_bytes, e->st_, &cx);
                    if (have_cx) {
                        const bool ok1 = u4a ? gm::imma_u4_dense_decode_prequant(*u4a, cx, ya, e->st_, a.scale)
                                             : gm::imma_u8_decode_prequant(*ia, cx, ya, e->st_, a.scale);
                        const bool ok2 = u4b ? gm::imma_u4_dense_decode_prequant(*u4b, cx, yb, e->st_, b.scale)
                                             : gm::imma_u8_decode_prequant(*ib, cx, yb, e->st_, b.scale);
                        if (ok1 && ok2) return;
                    }
                } else if (disjoint && ia && ib && rows >= 32 && x && e->mqx_ &&
                           !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                    const gm::ImmaU8Meta* metas[2] = {ia, ib};
                    const float oscales[2] = {a.scale, b.scale};
                    const size_t per_row = gm::imma_u8_x_scratch_bytes(a.n_in, 64) / 64u + 64u;
                    const int cap_rows = int(std::min<size_t>(size_t(rows), e->mqx_bytes_ / std::max<size_t>(per_row, 1u)));
                    const int step = std::max(64, (cap_rows / 64) * 64);
                    if (step > 0 && gm::imma_u8_x_scratch_bytes(a.n_in, std::min(rows, step)) <= e->mqx_bytes_) {
                        for (int r0 = 0; r0 < rows; r0 += step) {
                            const int m = std::min(step, rows - r0);
                            float* ys_off[2] = {
                                ya + size_t(r0) * size_t(a.n_out),
                                yb + size_t(r0) * size_t(b.n_out),
                            };
                            gm::imma_u8_prefill_multi(metas, ys_off, 2,
                                                      x + size_t(r0) * size_t(a.n_in), m,
                                                      e->mqx_, e->mqx_bytes_, e->st_, oscales);
                        }
                        return;
                    }
                }
            }
            e->lin(a, x, ya, rows, xq);
            e->lin(b, x, yb, rows, xq);
            return;
        }
    }
#endif
    // The audited callers provide Q8_1 for the common input. Keep the
    // original quantization and scaling paths for all other calls.
    static_assert(gm::max_rows == 16); // below the pinned upstream kStageRows (32)
    const bool same_q8 = a.type == ggml_q8_0 && b.type == ggml_q8_0 &&
#if defined(__MUSA_BUILD__)
        rows >= 1 &&
#else
        rows > 8 &&
#endif
        dense_ok(a.p, a.n_in, a.n_out, rows) && dense_ok(b.p, b.n_in, b.n_out, rows);
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const bool same_kq = (a.type == ggml_q4_K || a.type == ggml_q5_K || a.type == ggml_q6_K) &&
        a.type == b.type &&
#if defined(__MUSA_BUILD__)
        rows >= 1 &&
#else
        rows >= 2 &&
#endif
        native_mmvq_multi_exact() &&
        gm::kquant_supported(a.type, a.n_in, a.n_out, rows) &&
        gm::kquant_supported(b.type, b.n_in, b.n_out, rows);
#else
    constexpr bool same_kq = false;
#endif
    if (rows <= gm::max_rows && xq && ya && yb && e->st_ && a.n_in == b.n_in &&
        a.scale == 1.0f && b.scale == 1.0f && (same_q8 || same_kq) &&
        a.n_out <= std::numeric_limits<int>::max() - b.n_out) {
        const auto first = reinterpret_cast<uintptr_t>(ya), second = reinterpret_cast<uintptr_t>(yb);
        const auto bytes = size_t(first <= second ? a.n_out : b.n_out) * rows * sizeof(float);
        if ((first <= second ? second - first : first - second) >= bytes) {
            gm::dense_typed(a.type, a.p, xq, ya, a.n_in, a.n_out, rows, e->st_, b.p, yb, b.n_out);
            return;
        }
    }
    original_lin_pair(e, a, b, x, ya, yb, rows, xq);
}

#if defined(HERD_IMMA_REPACK_ENGINE)
void (*original_sym_step3)(Engine*, const int*, const int32_t*, int) = nullptr;
void (*original_sym_step4)(Engine*, const int*, const int32_t*, int, const int32_t*) = nullptr;
void (*original_sym_draft_many)(Engine*, const int*, const int32_t*, int, int32_t*) = nullptr;
void (*original_sym_keep_step)(Engine*, const int*) = nullptr;
void (*original_sym_eval)(Engine*, const int32_t*, int, bool) = nullptr;
bool (*original_sym_read)(Engine*, const int32_t*, int, const Engine::Mark*, int,
                          const std::function<bool(int, int)>*, const Engine::CoRead*, int) = nullptr;
void (*original_sym_window)(Engine*, const int32_t*, int) = nullptr;
int32_t (*original_sym_draft)(Engine*, int32_t, int, float*) = nullptr;
#if defined(STRATA_USE_HIP)
void (*original_sym_keep)(Engine*, int) = nullptr;
#endif
int (*original_most_likely)(const float*, int) = nullptr;
void (*original_q4_draft_step)(Qwen4*, int32_t, int) = nullptr;
void (*original_q4_draft_rows)(Qwen4*, const int32_t*, int, int) = nullptr;

// Wave L5: Single-stream MTP fast_picks — audited main.cpp Session::generate ABI
// (verified via CUDA & S80 objdump: Session::follow @ 0xc28, Session::reads_logits @ 0xc38).
struct SymSamplingAbi {
    float temperature, top_p, min_p;
    int top_k, penalty_last_n;
    float penalty_repeat, penalty_freq, penalty_present;
    unsigned long long seed;
};

struct SymGenResultAbi {
    int64_t produced, resume, read, gave_way, guessed, guessed_right;
    double prompt_ms, decode_ms;
    const char* finish;
};

struct SymOnceOnTokenAbi {
    void* a;
    void* b;
    void* c;
};
struct SymOnceOnProgressAbi {};

using SymGenerateServeFn = SymGenResultAbi (*)(
    void*, const std::vector<int32_t>&, const void*, int32_t, int64_t, int64_t,
    const SymSamplingAbi&, const std::atomic<bool>&, void*, void*,
    const std::function<bool(int64_t)>*, bool);
using SymGenerateOnceFn = SymGenResultAbi (*)(
    void*, const std::vector<int32_t>&, const void*, int32_t, int64_t, int64_t,
    const SymSamplingAbi&, const std::atomic<bool>&, SymOnceOnTokenAbi, SymOnceOnProgressAbi,
    const std::function<bool(int64_t)>*, bool);

constexpr char kSymGenerateServeSymbol[] =
    "_ZN12_GLOBAL__N_17Session8generateIZNS_L5serveERS0_EUliE1_ZNS_L5serveES2_EUllldbE_EENS0_6ResultERKSt6vectorIiSaIiEERKNS_8PicturesEillRKNS_8SamplingERKSt6atomicIbET_T0_PKSt8functionIFblEEb";
constexpr char kSymGenerateOnceSymbol[] =
    "_ZN12_GLOBAL__N_17Session8generateIZNS_L4onceERS0_RKSt6vectorIiSaIiEERKNS_8PicturesEixRKNS_8SamplingEiEUliE_ZNS_L4onceES2_S7_SA_ixSD_iEUllldbE_EENS0_6ResultES7_SA_illSD_RKSt6atomicIbET_T0_PKSt8functionIFblEEb";
constexpr size_t kSymSessionFollowOffset = 0xc28;
constexpr size_t kSymSessionReadsLogitsOffset = 0xc38;

SymGenerateServeFn original_generate_serve = nullptr;
SymGenerateOnceFn original_generate_once = nullptr;

inline bool sym_sampling_is_greedy(const SymSamplingAbi& s) noexcept {
    return s.temperature <= 0.f &&
           (s.penalty_last_n == 0 ||
            (s.penalty_repeat == 1.f && s.penalty_freq == 0.f && s.penalty_present == 0.f));
}

struct SymFastPicksCtx {
    bool eligible = false;
    const float* base_ptr = nullptr;
    int vocab = 0;
    int valid_rows = 0;
    const Likeliest* picks_ptr = nullptr;
};

thread_local SymFastPicksCtx g_fast_picks{};

inline void sym_fast_picks_clear_window() noexcept {
    g_fast_picks.base_ptr = nullptr;
    g_fast_picks.vocab = 0;
    g_fast_picks.valid_rows = 0;
    g_fast_picks.picks_ptr = nullptr;
}

struct SymFastPicksGuard {
    bool prev_eligible;
    explicit SymFastPicksGuard(bool eligible) noexcept : prev_eligible(g_fast_picks.eligible) {
        g_fast_picks = {};
        g_fast_picks.eligible = eligible;
    }
    ~SymFastPicksGuard() noexcept {
        // Restore ONLY outer eligibility and ALWAYS clear window ticket so nested/re-entrant calls
        // can never resurrect stale picks from a clobbered h_picks_ buffer.
        g_fast_picks = {};
        g_fast_picks.eligible = prev_eligible;
    }
};

inline bool sym_session_fast_picks_eligible(const void* session_self, const SymSamplingAbi& s,
                                            bool prefill_only) noexcept {
    if (!session_self || prefill_only || !sym_sampling_is_greedy(s)) {
        return false;
    }
    const auto* base = static_cast<const uint8_t*>(session_self);
    const void* follow_ptr = nullptr;
    bool reads_logits = false;
    std::memcpy(&follow_ptr, base + kSymSessionFollowOffset, sizeof(follow_ptr));
    std::memcpy(&reads_logits, base + kSymSessionReadsLogitsOffset, sizeof(reads_logits));
    return (follow_ptr == nullptr) && !reads_logits;
}

SymGenResultAbi musa_generate_serve(void* self, const std::vector<int32_t>& ids, const void* pictures,
                                    int32_t pad, int64_t turn_at, int64_t max_new,
                                    const SymSamplingAbi& s, const std::atomic<bool>& stop,
                                    void* on_token, void* on_progress,
                                    const std::function<bool(int64_t)>* between, bool prefill_only) {
#if defined(STRATA_USE_HIP)
    if (!gm::sym_tp2_enabled_by_env()) {
        return original_generate_serve(self, ids, pictures, pad, turn_at, max_new, s, stop,
                                       on_token, on_progress, between, prefill_only);
    }
#endif
    SymFastPicksGuard guard(sym_session_fast_picks_eligible(self, s, prefill_only));
    return original_generate_serve(self, ids, pictures, pad, turn_at, max_new, s, stop,
                                   on_token, on_progress, between, prefill_only);
}

SymGenResultAbi musa_generate_once(void* self, const std::vector<int32_t>& ids, const void* pictures,
                                   int32_t pad, int64_t turn_at, int64_t max_new,
                                   const SymSamplingAbi& s, const std::atomic<bool>& stop,
                                   SymOnceOnTokenAbi on_token, SymOnceOnProgressAbi on_progress,
                                   const std::function<bool(int64_t)>* between, bool prefill_only) {
#if defined(STRATA_USE_HIP)
    if (!gm::sym_tp2_enabled_by_env()) {
        return original_generate_once(self, ids, pictures, pad, turn_at, max_new, s, stop,
                                      on_token, on_progress, between, prefill_only);
    }
#endif
    SymFastPicksGuard guard(sym_session_fast_picks_eligible(self, s, prefill_only));
    return original_generate_once(self, ids, pictures, pad, turn_at, max_new, s, stop,
                                  on_token, on_progress, between, prefill_only);
}

int musa_most_likely(const float* logits, int n) {
#if defined(STRATA_USE_HIP)
    if (!gm::sym_tp2_enabled_by_env() && !gm::sym_tp3_enabled_by_env()) {
        return original_most_likely(logits, n);
    }
#endif
    if (g_fast_picks.valid_rows > 0 && g_fast_picks.base_ptr && g_fast_picks.picks_ptr &&
        logits && g_fast_picks.vocab > 0 && n == g_fast_picks.vocab) {
        const uintptr_t p_addr = reinterpret_cast<uintptr_t>(logits);
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(g_fast_picks.base_ptr);
        const size_t stride_bytes = size_t(g_fast_picks.vocab) * sizeof(float);
        const size_t total_bytes = size_t(g_fast_picks.valid_rows) * stride_bytes;
        if (p_addr >= base_addr) {
            const size_t byte_off = size_t(p_addr - base_addr);
            if (byte_off < total_bytes && (byte_off % stride_bytes) == 0u) {
                const int row = int(byte_off / stride_bytes);
                return g_fast_picks.picks_ptr[row].token;
            }
        }
    }
    return original_most_likely(logits, n);
}
#endif

#include "seams_musa_sym_pp.inl"


#if defined(__MUSA_BUILD__)

std::unique_ptr<Engine> musa_engine_open(const Options& o) {
    struct DraftReqGuard {
        int prev;
        ~DraftReqGuard() { g_sym_tp2_open_draft_req = prev; }
    } drg{g_sym_tp2_open_draft_req};
    g_sym_tp2_open_draft_req = o.draft ? 1 : 0;
    auto eng = original_engine_open(o);
    return eng;
}

void musa_engine_load(Engine* e, const Options& o) {
#if defined(__MUSA_BUILD__)
    const bool pinned = gm::MusaWeightUpload::enabled();
#endif
    if (e && e->split_ && gm::sym_tp2_enabled_by_env() && dynamic_cast<Qwen4*>(e) != nullptr) {
        int dev = 0;
        (void)cudaGetDevice(&dev);
        if ((dev == 0 || dev == 1) && gm::sym_tp2_init_runtime()) {
            e->lo_ = 0;
            e->end_ = -1;
            Options so = o;
            if (g_sym_tp2_open_draft_req >= 0) {
                so.draft = (g_sym_tp2_open_draft_req != 0);
            }
            gm::SymTp2EngineInfo pre{};
            pre.engine = e;
            pre.stream = nullptr;
            pre.rank = dev;
            (void)gm::sym_tp2_register_engine(pre);
            try {
                original_engine_load(e, so);
            } catch (...) {
                gm::sym_tp2_unregister_engine(e);
                throw;
            }
            gm::sym_tp2_update_engine_stream(e, e->st_);
            return;
        }
    }
    // Wave X42-B: Single-GPU compact U3 load slimming (stage_mib 128->1 saves 127 MiB;
    // prompt_batch > 256 -> 256 halves draft state_floats rows_*dh on <= 18 GiB cards).
    if (e && !e->split_ && !e->next_ && dynamic_cast<Qwen4*>(e) != nullptr) {
        const char* u3_env = ::herd::env_str("HERD_MUSA_U3_EXPERTS");
        const bool u3_req = u3_env &&
            ((u3_env[0] == '1' && u3_env[1] == '\0') ||
             std::strcmp(u3_env, "main") == 0 || std::strcmp(u3_env, "MAIN") == 0 ||
             std::strcmp(u3_env, "auto") == 0 || std::strcmp(u3_env, "AUTO") == 0);
        if (u3_req) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                total_b > 0 && total_b <= (size_t(18) << 30)) {
                Options so = o;
                bool trimmed = false;
                if (so.stage_mib == 0) {
                    so.stage_mib = 1;
                    trimmed = true;
                }
                if (so.draft && so.batch > 0 && so.prompt_batch > 256) {
                    so.prompt_batch = 256;
                    trimmed = true;
                }
                if (trimmed) {
                    std::fprintf(stderr,
                                 "[herd-musa] single-GPU U3 compact load on dev=%d (total=%zu MiB): "
                                 "stage_mib=%d->%d prompt_batch=%d->%d\n",
                                 e->device_, total_b >> 20,
                                 o.stage_mib, so.stage_mib, o.prompt_batch, so.prompt_batch);
                    original_engine_load(e, so);
                    return;
                }
            } else {
                (void)cudaGetLastError();
            }
        }
    }
#if defined(__MUSA_BUILD__)
    if (e && e->split_ && dynamic_cast<Qwen4*>(e) &&
        imma_repack_active() && !gm::sym_tp2_enabled_by_env()) {
        // Wave S80-2M: Split-PP (e->split_) disables lend/widens in upstream engine.cpp,
        // causing default stage_mib==0 to dmalloc 2048 MiB capped to 1 full layer (~502/562 MiB/GPU)
        // of unused expert staging buffer even though U3 packs 100% of routed experts into VRAM.
        // Mirror Wave X42-B on <= 18 GiB MUSA cards when HERD_MUSA_U3_EXPERTS is active.
        Options so = o;
        if (so.stage_mib == 0) {
            const char* u3_env = ::herd::env_str("HERD_MUSA_U3_EXPERTS");
            const bool u3_req = u3_env &&
                ((u3_env[0] == '1' && u3_env[1] == '\0') ||
                 std::strcmp(u3_env, "main") == 0 || std::strcmp(u3_env, "MAIN") == 0 ||
                 std::strcmp(u3_env, "auto") == 0 || std::strcmp(u3_env, "AUTO") == 0);
            if (u3_req) {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                    total_b > 0 && total_b <= (size_t(18) << 30)) {
                    so.stage_mib = 1;
                    int cur_dev = e->device_;
                    if (cur_dev < 0) (void)cudaGetDevice(&cur_dev);
                    std::fprintf(stderr,
                                 "[herd-musa] split-PP U3 compact stage on dev=%d (total=%zu MiB): "
                                 "stage_mib=0->1\n",
                                 cur_dev, total_b >> 20);
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
        if (pinned) {
            gm::MusaWeightUpload upload(e, pinned);
            original_engine_load(e, so);
            upload.finish(e->device_);
            return;
        }
        original_engine_load(e, so);
        return;
    }
#endif
    original_engine_load(e, o);
}
#endif

#include "seams_rocm_dispatch.inl"

int register_seams() {
    enum class Pad { none, clang, compiler };
    bool prompt_only = false;
#if !defined(STRATA_USE_HIP)
    prompt_only = ::herd::env_flag_01("HERD_GROUPED_MOE_INKLING_PREFILL_ONLY", false);
#endif
    const struct {
        const char* symbol;
        const char* name;
        void* replacement;
        void** original;
        Pad pad = Pad::none;
        bool grouped_prompt = false;
        bool enabled = true;
    } seams[] = {
        {"_ZN6strata4poly6Engine8lin_pairERKNS0_3DevES4_PKfPfS7_iPKv", "grouped-moe.wide-q8-pair", herd::raw(&lin_pair), reinterpret_cast<void**>(&original_lin_pair), Pad::compiler},
        {"_ZN6strata7kernels21native_mmvq_ids_groupEPKiiPvS3_", "grouped-moe.assignments", herd::raw(&make_groups), reinterpret_cast<void**>(&original_group), Pad::clang},
        {"_ZN6strata7kernels15native_mmvq_idsEiRKNS0_7MmvqIdsEiiiPv", "grouped-moe.routed", herd::raw(&routed), reinterpret_cast<void**>(&original_ids), Pad::clang},
        {"_ZN6strata7kernels16native_q8_0_mmvqEPKvS2_PfiiiPv", "grouped-moe.q8", herd::raw(&dense), reinterpret_cast<void**>(&original_dense), Pad::clang},
        {"_ZN6strata7kernels16native_mmvq_pairEiPKvS2_S2_PfS3_iiiPvi", "grouped-moe.q8-pair", herd::raw(&pair), reinterpret_cast<void**>(&original_pair), Pad::clang},
        {"_ZN6strata4poly6Engine8moe_cardERNS0_5LayerEiibiib", "grouped-moe.wide-route", herd::raw(&moe_card), reinterpret_cast<void**>(&original_moe)},
        {"_ZN6strata4poly6Engine7lin_rawERKNS0_3DevEPKfPfiPKvib", "grouped-moe.wide-q8", herd::raw(&lin_raw), reinterpret_cast<void**>(&original_lin), Pad::compiler},
#if defined(STRATA_USE_HIP)
        {"_ZN6strata4poly11q4_qsa_topkEPKfiPiiS3_iiliPvPKx", "grouped-moe.rocm-qsa-topk",
         herd::raw(&rocm_qsa_topk_hook), reinterpret_cast<void**>(&original_rocm_qsa_topk),
         Pad::compiler, false, true},
        {"_ZN6strata4poly13q4_qsa_attendEPKfPKtS4_NS0_4Kvq8ES5_PKiiS7_PfS8_miiiifiPv", "grouped-moe.rocm-qsa-attend",
         herd::raw(&rocm_qsa_attend_hook), reinterpret_cast<void**>(&original_rocm_qsa_attend),
         Pad::compiler, false, true},
        {"_ZN6strata7kernels18gemm_iq_i8_groupedEiPKvmiiS2_lPKiiiS4_PflPvS4_PKl", "grouped-moe.routed-prefill", herd::raw(&routed_prefill), reinterpret_cast<void**>(&original_prefill), Pad::compiler},
        {"_ZN6strata4poly8gemv_f32EPKfS2_PfiiiiPv", "grouped-moe.fp32", herd::raw(&fp32), reinterpret_cast<void**>(&original_fp32), Pad::clang},
        {"_ZN6strata4poly9gemv_pairEiPKvS2_PKfPfS5_iiiiPv", "grouped-moe.fp32-pair", herd::raw(&fp32_pair), reinterpret_cast<void**>(&original_fp32_pair), Pad::clang},
        {"_ZN6strata4poly6Qwen3510moe_sharedERKNS0_5LayerEii", "grouped-moe.shared-decode", herd::raw(&shared), reinterpret_cast<void**>(&original_shared)},
#endif
        {"_ZN6strata4poly5Qwen410moe_sharedERKNS0_5LayerEii", "grouped-moe.qwen4-shared-decode", herd::raw(&q4_shared), reinterpret_cast<void**>(&original_q4_shared)},
#if defined(HERD_IMMA_REPACK_ENGINE)
        {"_ZN6strata4poly5Qwen49gr_finishERKNS1_9GrWeightsEbPfPvS5_i", "grouped-moe.qwen4-gr-finish", herd::raw(&q4_gr_finish), reinterpret_cast<void**>(&original_q4_gr_finish)},
        {"_ZN6strata4poly5Qwen47gr_readERKNS1_9GrWeightsEPKfPfPvS7_i", "grouped-moe.qwen4-gr-read", herd::raw(&q4_gr_read_musa), reinterpret_cast<void**>(&original_q4_gr_read), Pad::compiler},
        {"_ZN6strata4poly5Qwen419gr_read_after_writeERKNS1_9GrWeightsEPfPKfS7_S5_PvS5_i", "grouped-moe.qwen4-gr-read-after-write", herd::raw(&q4_gr_read_after_write_musa), reinterpret_cast<void**>(&original_q4_gr_read_after_write), Pad::compiler},
#if defined(STRATA_USE_HIP)
        {"_ZN6strata4poly19q4_mul_sigmoid_q8_1EPKfS2_PviiiS3_", "grouped-moe.qwen4-mul-sigmoid-q8", herd::raw(&q4_mul_sigmoid_q8_1_seam), reinterpret_cast<void**>(&original_q4_mul_sigmoid_q8_1), Pad::compiler},
        {"_ZN6strata4poly16q4_mtp_eh_concatEPKfS2_S2_S2_PfiiifPv", "grouped-moe.qwen4-mtp-eh-concat", herd::raw(&q4_mtp_eh_concat_seam), reinterpret_cast<void**>(&original_q4_mtp_eh_concat), Pad::compiler},
        {"_ZN6strata4poly23q4_moe_combine_gr_writeEPfPKfS3_S3_S3_S3_PKiS3_S1_liiiiPv", "grouped-moe.qwen4-moe-combine-gr-write", herd::raw(&q4_moe_combine_gr_write_seam), reinterpret_cast<void**>(&original_q4_moe_combine_gr_write), Pad::compiler},
        {"_ZN6strata4poly11q4_gr_writeEPfPKfS3_iiiPv", "grouped-moe.qwen4-gr-write", herd::raw(&q4_gr_write_seam), reinterpret_cast<void**>(&original_q4_gr_write), Pad::compiler},
#else
        {"_ZN6strata4poly19q4_mul_sigmoid_q8_1EPKfS2_PviiiS3_", "grouped-moe.qwen4-mul-sigmoid-q8", herd::raw(&q4_mul_sigmoid_q8_1_seam), reinterpret_cast<void**>(&original_q4_mul_sigmoid_q8_1)},
        {"_ZN6strata4poly16q4_mtp_eh_concatEPKfS2_S2_S2_PfiiifPv", "grouped-moe.qwen4-mtp-eh-concat", herd::raw(&q4_mtp_eh_concat_seam), reinterpret_cast<void**>(&original_q4_mtp_eh_concat), Pad::compiler},
        {"_ZN6strata4poly23q4_moe_combine_gr_writeEPfPKfS3_S3_S3_S3_PKiS3_S1_liiiiPv", "grouped-moe.qwen4-moe-combine-gr-write", herd::raw(&q4_moe_combine_gr_write_seam), reinterpret_cast<void**>(&original_q4_moe_combine_gr_write)},
#endif
        {"_ZN6strata4poly5Qwen49lin_mixedEPKPKNS0_3DevEPKPfii", "grouped-moe.qwen4-lin-mixed", herd::raw(&q4_lin_mixed), reinterpret_cast<void**>(&original_q4_lin_mixed)},
        {"_ZNK6strata4poly5Qwen413moe_sum_laterEi", "grouped-moe.qwen4-moe-sum-later", herd::raw(&q4_moe_sum_later), reinterpret_cast<void**>(&original_q4_moe_sum_later)},
        {"_ZN6strata4poly6Engine9upload_asEPKNS_10TensorInfoERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEllNS1_4WantEPFffE", "grouped-moe.musa-imma-upload-as", herd::raw(&musa_upload_as), reinterpret_cast<void**>(&original_upload_as), Pad::compiler},
        {"_ZN6strata4poly6Engine17fill_expert_cacheEv", "grouped-moe.musa-imma-fill-experts", herd::raw(&musa_fill_expert_cache), reinterpret_cast<void**>(&original_fill_expert_cache), Pad::compiler},
        {"_ZN6strata4poly6Engine3moeERNS0_5LayerEiiPKSt8functionIFvvEE", "grouped-moe.musa-imma-moe-host", herd::raw(&musa_moe_host), reinterpret_cast<void**>(&original_moe_host), Pad::compiler},
        {"_ZN6strata4poly6Engine10moe_routerERKNS0_5LayerEi", "grouped-moe.musa-moe-router", herd::raw(&musa_moe_router), reinterpret_cast<void**>(&original_moe_router), Pad::compiler},
#endif
#if defined(__MUSA_BUILD__)
        {"_ZN6strata4poly8gemv_f32EPKfS2_PfiiiiPv", "grouped-moe.musa-fp32", herd::raw(&musa_gemv_f32_seam), reinterpret_cast<void**>(&original_musa_gemv_f32), Pad::clang},
        {"_ZN6strata4poly9gemv_pairEiPKvS2_PKfPfS5_iiiiPv", "grouped-moe.musa-fp32-pair", herd::raw(&musa_gemv_pair_seam), reinterpret_cast<void**>(&original_musa_gemv_pair), Pad::clang},
        {"_ZN6strata4poly6Engine4stepEPKiS3_i", "grouped-moe.musa-sym-pp-step3", herd::raw(&musa_sym_pp_step3), reinterpret_cast<void**>(&original_sym_step3), Pad::compiler},
        {"_ZN6strata4poly6Engine4stepEPKiS3_iS3_", "grouped-moe.musa-sym-pp-step4", herd::raw(&musa_sym_pp_step4), reinterpret_cast<void**>(&original_sym_step4), Pad::compiler},
        {"_ZN6strata4poly6Engine10draft_manyEPKiS3_iPi", "grouped-moe.musa-sym-pp-draft-many", herd::raw(&musa_sym_pp_draft_many), reinterpret_cast<void**>(&original_sym_draft_many), Pad::compiler},
        {"_ZN6strata4poly6Engine9keep_stepEPKi", "grouped-moe.musa-sym-pp-keep-step", herd::raw(&musa_sym_pp_keep_step), reinterpret_cast<void**>(&original_sym_keep_step), Pad::compiler},
        {"_ZN6strata4poly6Engine4evalEPKiib", "grouped-moe.musa-sym-pp-eval", herd::raw(&musa_sym_pp_eval), reinterpret_cast<void**>(&original_sym_eval), Pad::compiler},
        {"_ZN6strata4poly6Engine4readEPKiiPKNS1_4MarkEiPKSt8functionIFbiiEEPKNS1_6CoReadEi", "grouped-moe.musa-sym-pp-read", herd::raw(&musa_sym_pp_read), reinterpret_cast<void**>(&original_sym_read), Pad::compiler},
        {"_ZN6strata4poly6Engine6windowEPKii", "grouped-moe.musa-sym-pp-window", herd::raw(&musa_sym_pp_window), reinterpret_cast<void**>(&original_sym_window), Pad::compiler},
        {"_ZN6strata4poly6Engine5draftEiiPf", "grouped-moe.musa-sym-pp-draft", herd::raw(&musa_sym_pp_draft), reinterpret_cast<void**>(&original_sym_draft), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_stepEii", "grouped-moe.qwen4-draft-step", herd::raw(&musa_q4_draft_step), reinterpret_cast<void**>(&original_q4_draft_step), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_rowsEPKiii", "grouped-moe.qwen4-draft-rows", herd::raw(&musa_q4_draft_rows), reinterpret_cast<void**>(&original_q4_draft_rows), Pad::compiler},
        {"_ZN6strata4poly11most_likelyEPKfi", "grouped-moe.musa-most-likely", herd::raw(&musa_most_likely), reinterpret_cast<void**>(&original_most_likely), Pad::compiler},
        {"_ZN6strata4poly6Engine4openERKNS0_7OptionsE", "grouped-moe.musa-engine-open", herd::raw(&musa_engine_open), reinterpret_cast<void**>(&original_engine_open), Pad::compiler},
        {"_ZN6strata4poly6Engine4loadERKNS0_7OptionsE", "grouped-moe.musa-engine-load", herd::raw(&musa_engine_load), reinterpret_cast<void**>(&original_engine_load), Pad::compiler},
        {"_ZN6strata4poly6Engine3h2dEPvPKvm", "grouped-moe.musa-engine-h2d", herd::raw(&musa_engine_h2d), reinterpret_cast<void**>(&original_engine_h2d), Pad::compiler},
        {"_ZN6strata4poly6EngineD2Ev", "grouped-moe.musa-engine-destroy", herd::raw(&musa_engine_destroy), reinterpret_cast<void**>(&original_musa_engine_destroy), Pad::compiler},
#elif defined(STRATA_USE_HIP)
        {"_ZN6strata4poly6Engine4stepEPKiS3_i", "grouped-moe.rocm-sym-tp2-step3", herd::raw(&rocm_sym_tp2_step3), reinterpret_cast<void**>(&original_sym_step3), Pad::compiler},
        {"_ZN6strata4poly6Engine4stepEPKiS3_iS3_", "grouped-moe.rocm-sym-tp2-step4", herd::raw(&rocm_sym_tp2_step4), reinterpret_cast<void**>(&original_sym_step4), Pad::compiler},
        {"_ZN6strata4poly6Engine10draft_manyEPKiS3_iPi", "grouped-moe.rocm-sym-tp2-draft-many", herd::raw(&rocm_sym_tp2_draft_many), reinterpret_cast<void**>(&original_sym_draft_many), Pad::compiler},
        {"_ZN6strata4poly6Engine9keep_stepEPKi", "grouped-moe.rocm-sym-tp2-keep-step", herd::raw(&rocm_sym_tp2_keep_step), reinterpret_cast<void**>(&original_sym_keep_step), Pad::compiler},
        {"_ZN6strata4poly6Engine4evalEPKiib", "grouped-moe.rocm-sym-tp2-eval", herd::raw(&rocm_sym_tp2_eval), reinterpret_cast<void**>(&original_sym_eval), Pad::compiler},
        {"_ZN6strata4poly6Engine4readEPKiiPKNS1_4MarkEiPKSt8functionIFbiiEEPKNS1_6CoReadEi", "grouped-moe.rocm-sym-tp2-read", herd::raw(&rocm_sym_tp2_read), reinterpret_cast<void**>(&original_sym_read), Pad::compiler},
        {"_ZN6strata4poly6Engine6windowEPKii", "grouped-moe.rocm-sym-tp2-window", herd::raw(&rocm_sym_tp2_window), reinterpret_cast<void**>(&original_sym_window), Pad::compiler},
        {"_ZN6strata4poly6Engine4keepEi", "grouped-moe.rocm-sym-tp2-keep", herd::raw(&rocm_sym_tp2_keep), reinterpret_cast<void**>(&original_sym_keep), Pad::compiler},
        {"_ZN6strata4poly6Engine5draftEiiPf", "grouped-moe.rocm-sym-tp2-draft", herd::raw(&rocm_sym_tp2_draft), reinterpret_cast<void**>(&original_sym_draft), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_stepEii", "grouped-moe.qwen4-draft-step", herd::raw(&musa_q4_draft_step), reinterpret_cast<void**>(&original_q4_draft_step), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_rowsEPKiii", "grouped-moe.qwen4-draft-rows", herd::raw(&musa_q4_draft_rows), reinterpret_cast<void**>(&original_q4_draft_rows), Pad::compiler},
        {rocm_gdn_symbol, "grouped-moe.qwen4-gdn-prof",
         herd::raw(&rocm_gdn_hook),
         reinterpret_cast<void**>(&original_q4_gdn_prof), Pad::compiler},
        {"_ZN6strata4poly16gdn_step_sigmoidEPfS1_S1_PKfS3_S1_S3_S3_S1_iiiifPvS1_mj", "grouped-moe.rocm-gdn-step-sigmoid-split", herd::raw(&rocm_gdn_step_sigmoid_seam), reinterpret_cast<void**>(&original_gdn_step_sigmoid), Pad::compiler},
        {"_ZN6strata4poly21gdn_step_seqs_sigmoidEPfS1_S1_PKfS3_RKNS0_9SeqStatesES3_S3_S1_iiiifPv", "grouped-moe.rocm-gdn-step-seqs-sigmoid-split", herd::raw(&rocm_gdn_step_seqs_sigmoid_seam), reinterpret_cast<void**>(&original_gdn_step_seqs_sigmoid), Pad::compiler},
        {"_ZN6strata4poly5Qwen44attnERNS1_5BlockEili", "grouped-moe.qwen4-attn-prof", herd::raw(&q4_attn_prof_seam), reinterpret_cast<void**>(&original_q4_attn_prof), Pad::compiler},
        {"_ZN6strata4poly11most_likelyEPKfi", "grouped-moe.rocm-most-likely", herd::raw(&musa_most_likely), reinterpret_cast<void**>(&original_most_likely), Pad::compiler},
        {"_ZN6strata4poly6Engine4openERKNS0_7OptionsE", "grouped-moe.rocm-sym-tp2-engine-open", herd::raw(&rocm_sym_tp2_engine_open), reinterpret_cast<void**>(&original_engine_open), Pad::compiler},
        {"_ZN6strata4poly6Engine4loadERKNS0_7OptionsE", "grouped-moe.rocm-sym-tp2-engine-load", herd::raw(&rocm_sym_tp2_engine_load), reinterpret_cast<void**>(&original_engine_load), Pad::compiler},
        {"_ZN6strata4poly5Qwen413load_geometryEv", "grouped-moe.rocm-sym-tp2-q4-geometry", herd::raw(&rocm_sym_tp2_q4_load_geometry), reinterpret_cast<void**>(&original_q4_load_geometry), Pad::compiler},
        {"_ZN6strata4poly6EngineD2Ev", "grouped-moe.rocm-engine-destroy", herd::raw(&rocm_engine_destroy), reinterpret_cast<void**>(&original_musa_engine_destroy), Pad::compiler},
#endif
        {"_ZN6strata4poly6Qwen3510route_cardEiiPiPf", "grouped-moe.route-group", herd::raw(&route_card), reinterpret_cast<void**>(&original_route_card)},
        {"_ZN6strata4poly5Qwen410route_cardEiiPiPf", "grouped-moe.qwen4-route-group", herd::raw(&q4_route_card), reinterpret_cast<void**>(&original_q4_route_card)},
        {"_ZN6strata4poly8Inkling210route_cardEiiPiPf", "grouped-moe.inkling-route-group", herd::raw(&ink_route_card), reinterpret_cast<void**>(&original_ink_route_card)},
        {"_ZN6strata4poly6Engine8moe_rowsERNS0_5LayerEii", "grouped-moe.prompt", herd::raw(&moe_rows), reinterpret_cast<void**>(&original_moe_rows), Pad::compiler, true},
#if !defined(STRATA_USE_HIP)
        {"_ZN6strata7kernels17native_mmvq_slotsEiRKNS0_9MmvqSlotsEiiiPv", "grouped-moe.inkling-slots", herd::raw(&slots), reinterpret_cast<void**>(&original_slots), Pad::compiler},
#if defined(__MUSA_BUILD__)
        {"_ZN6strata7kernels16gemm_iq_i8_takesEii", "grouped-moe.musa-i8-takes", herd::raw(&musa_i8_takes), reinterpret_cast<void**>(&original_i8_takes), Pad::compiler, true},
        {"_ZN6strata4poly8gemm_f32EPvPKfS3_Pfiiii", "grouped-moe.musa-gemm-f32", herd::raw(&musa_gemm_f32_seam), reinterpret_cast<void**>(&original_gemm_f32), Pad::compiler, true},
#endif
        {"_ZN6strata7kernels18gemm_iq_i8_groupedEiPKvmiiS2_lPKiiiS4_PflPvS4_PKl", "grouped-moe.prompt-i8", herd::raw(&i8_prefill), reinterpret_cast<void**>(&original_i8_prefill), Pad::compiler, true},
        {"_ZN6strata7kernels19gemm_iq_f16_groupedEiPKvmiiS2_iPKiiiPfiPv", "grouped-moe.prompt-product", herd::raw(&f16_prefill), reinterpret_cast<void**>(&original_f16_prefill), Pad::compiler, true},
#endif
        {"_ZN6strata4poly17swiglu_clamp_rowsEPKfPfiifPvPKNS0_12ExpertScalesE", "grouped-moe.routed-swiglu", herd::raw(&swiglu_rows), reinterpret_cast<void**>(&original_swiglu_rows), Pad::clang},
#if !defined(STRATA_GPU_METAL)
        {"_ZN6strata4poly20swiglu_clamp_q8_rowsEPKfPviifS3_PKNS0_12ExpertScalesE", "grouped-moe.routed-swiglu-q8", herd::raw(&swiglu_q8_rows), reinterpret_cast<void**>(&original_swiglu_q8_rows), Pad::clang},
#endif
        {"_ZN6strata7kernels20native_quantize_q8_1EPKfPviiS3_", "grouped-moe.routed-quantize", herd::raw(&quantize), reinterpret_cast<void**>(&original_quantize), Pad::clang},
#if defined(__MUSA_BUILD__)
        {"_ZN6strata7kernels11native_mmvqEiPKvS2_PfiiiPv", "grouped-moe.musa-native-mmvq-u3", herd::raw(&musa_native_mmvq), reinterpret_cast<void**>(&original_native_mmvq), Pad::compiler},
#endif
    };
    // Qualify the CUDA prompt products without changing resident decode math.
    int registered = 0;
    for (const auto& seam : seams) {
        if (!seam.enabled) continue;
        if (prompt_only && !seam.grouped_prompt) continue;
        void* target = herd::resolve(seam.symbol);
        if (!target) {
            std::fprintf(stderr, "[herd] grouped-moe: required symbol %s not found\n", seam.symbol);
            std::abort();
        }
        if (seam.pad != Pad::none)
            gm::prepare_hook_pad(target, seam.symbol,
#if defined(STRATA_USE_HIP)
                                 seam.pad == Pad::compiler
#else
                                 true
#endif
            );
        (void)herd::add_for(module, seam.name, target, seam.replacement, seam.original, nullptr);
        ++registered;
    }
#if defined(HERD_IMMA_REPACK_ENGINE)
    // Wave L5 + Wave R3-A: Optional single-stream Session::generate hooks (serve & once) for MTP fast_picks.
    // Resolved optionally so engine-only test binaries without main.cpp never abort.
    const struct {
        const char* symbol;
        const char* name;
        void* replacement;
        void** original;
    } opt_seams[] = {
        {kSymGenerateServeSymbol, "grouped-moe.musa-generate-serve", herd::raw(&musa_generate_serve),
         reinterpret_cast<void**>(&original_generate_serve)},
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        {kRocmAttendSymbol, "grouped-moe.rocm-attend-split", herd::raw(&rocm_attend_hook),
         reinterpret_cast<void**>(&original_rocm_attend)},
#endif
        {kSymGenerateOnceSymbol, "grouped-moe.musa-generate-once", herd::raw(&musa_generate_once),
         reinterpret_cast<void**>(&original_generate_once)},
    };
    for (const auto& opt : opt_seams) {
        if (void* target = herd::resolve(opt.symbol)) {
            gm::prepare_hook_pad(target, opt.symbol, true);
            (void)herd::add_for(module, opt.name, target, opt.replacement, opt.original, nullptr);
            ++registered;
        }
    }
#endif
    return registered;
}
} // namespace

#include "seams_musa_bgen_tp3.inl"

#if defined(__MUSA_BUILD__)
extern "C" void herd_musa_sym_cleanup_all() noexcept __attribute__((weak));
extern "C" void herd_musa_free_prefill_scratches(int dev) noexcept __attribute__((weak));

// Wave L5 (Mystery 2 fix): Safe MUSA Engine pre-destructor sequence invoked before ~Engine():
//   1. Tear down sym_pp P2P allocations while both Engines are still alive (before next_.reset());
//   2. Synchronize streams and destroy ALL GraphExecs BEFORE ~Engine() calls cudaFree(dev_allocs_),
//      eliminating mtgpu 5.2.0 BO reference retention on GPU1 e1->dense_ (720 / 772 MiB leak!);
//   3. Reclaim grouped-moe per-Engine static GPU allocations (g_draft_slots);
//   4. Optionally suppress ~Engine() cudaStreamDestroy(st_) on P2P-touched streams to avoid
//      mtgpu 5.2.0 / libmusart glibc `corrupted double-linked list` SIGABRT on process exit.
extern "C" __attribute__((visibility("default"))) void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept {
    auto* e = static_cast<strata::poly::Engine*>(engine_ptr);
    if (!e) return;

    static std::atomic<bool> s_sym_pp_ever_active{false};
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);

    // Step 1: When tearing down the head engine (e->next_ != nullptr), drain both devices and release
    // cross-card P2P inbox/flag allocations BEFORE next_.reset() tears down GPU1 Engine.
    if (e->next_ && herd::grouped_moe::sym_pp_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
        (void)cudaSetDevice(e->device_);
        if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
        (void)cudaSetDevice(e->next_->device_);
        if (e->next_->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->next_->st_));
        if (herd_musa_sym_cleanup_all) herd_musa_sym_cleanup_all();
    } else if (herd::grouped_moe::sym_pp_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
    }
    if (e->next_ && herd::grouped_moe::sym_tp2_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
        (void)cudaSetDevice(e->device_);
        if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
        (void)cudaSetDevice(e->next_->device_);
        if (e->next_->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->next_->st_));
        herd::grouped_moe::sym_tp2_cleanup_all();
    } else if (herd::grouped_moe::sym_tp2_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
    }
    herd::grouped_moe::sym_tp2_unregister_engine(e);

    // Step 2: Synchronize streams and destroy every captured GraphExec BEFORE ~Engine() calls cudaFree(dev_allocs_)!
    (void)cudaSetDevice(e->device_);
    if (e->swap_st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->swap_st_));
    if (e->up_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->up_));
    if (e->rs_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->rs_));
    if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    auto& lru = sym_graph_lru(dev_idx);
    lru.erase(std::remove_if(lru.begin(), lru.end(),
                             [e](const SymGraphLruSlot& s) { return s.eng == e; }),
              lru.end());

    try {
        ++e->rec_call_;
        e->drop_recordings();
        e->trim_step_graphs(0, true);
    } catch (...) {
    }
    for (void* g : e->graphs_) {
        if (g) (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g));
    }
    e->graphs_.clear();
    e->step_passes_.clear();
    e->rec_made_.clear();
    (void)cudaGetLastError();

    // Step 3: Free per-Engine resident device slot tables allocated by grouped-moe.
    while (g_draft_slots_lock.exchange(true, std::memory_order_acquire)) {}
    for (int i = 0; i < 8; ++i) {
        if (g_draft_slots[i].eng == e) {
            if (g_draft_slots[i].dev_slots) {
                (void)cudaFree(g_draft_slots[i].dev_slots);
                g_draft_slots[i].dev_slots = nullptr;
            }
            g_draft_slots[i].eng = nullptr;
            g_draft_slots[i].n_expert = 0;
            break;
        }
    }
    g_draft_slots_lock.store(false, std::memory_order_release);
    if (herd_musa_free_prefill_scratches) herd_musa_free_prefill_scratches(e->device_);
    gm::imma_release_u4_scratch(e->device_);
    gm::imma_release_repack_scratch(e->device_);
    gm::sym_pp_dev_embed_cleanup();

    // Step 4: Guard against mtgpu 5.2.0 / libmusart heap corruption (`corrupted double-linked list`)
    // when ~Engine() calls cudaStreamDestroy on P2P-touched e->st_ during process shutdown.
    if (s_sym_pp_ever_active.load(std::memory_order_relaxed)) {
        e->st_ = nullptr;
    }
    (void)cudaSetDevice(prev_dev);
}
#endif // __MUSA_BUILD__

#if defined(HERD_IMMA_REPACK_ENGINE)
// Wave M1 (O-07 / P0-1) + Wave R3-C: Zero-coupling weak-linkable C ABI for leapquant-v3 to fuse 30-layer GDN
// wqkv_gate(U4) + beta_alpha(U8) with inline conv4 + SiLU + past/snap_past + alpha/beta epilogue (0 barriers!).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r1(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return false;
#endif
    if (!wqkv_gate_p || !ba_p || !x) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_r1(
        d_wqkv, d_ba, x, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r2(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return false;
#endif
    if (!wqkv_gate_p || !ba_p || !x) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_r2(
        d_wqkv, d_ba, x, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

// Wave M10-D: Zero-coupling weak-linkable C ABI for single-seq GDN causal windows (rows in {1..4}).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_rN(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return false;
#endif
    if (!wqkv_gate_p || !ba_p || !x || rows < 1 || rows > 4) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_rN(
        d_wqkv, d_ba, x, rows, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

// Wave X40-2a: Zero-coupling weak-linkable C ABI for single-seq GDN causal windows (rows in [5..8]).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r8(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
    if (!wqkv_gate_p || !ba_p || !x || rows < 5 || rows > 8) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_r8(
        d_wqkv, d_ba, x, rows, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

// Wave M10-S4B + Wave CDM-9C2: Zero-coupling weak-linkable C ABI for multi-seq GDN O-07 fusion (rows in 2..8, n_seq in 1..4).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_seqs4(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w,
    int n_seq, const int* seq_first, const int* seq_rows,
    float* const* seq_past, float* const* seq_snap,
    float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    void* stream) noexcept {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return false;
#endif
    if (!wqkv_gate_p || !ba_p || !x) return false;
    if (rows < 2 || rows > 8 || n_seq < 1 || n_seq > 4) return false;
    if (!seq_first || !seq_rows || !seq_past || !seq_snap) return false;
    // Per-sequence value gate (fail-closed -> upstream fallback, never abort:
    // these are runtime slice data, not operator config). The callee also
    // re-validates the exact disjoint partition; this early exit keeps absurd
    // slices out of descriptor packing on the weak-link boundary.
    for (int i = 0; i < n_seq; ++i) {
        if (seq_first[i] < 0 || seq_rows[i] < 1 || seq_rows[i] > 2 || seq_first[i] + seq_rows[i] > rows) return false;
    }
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    gm::ImmaGdnSeqConv4 sc{};
    sc.n_seq = n_seq;
    if (n_seq > 0) { sc.first0 = seq_first[0]; sc.rows0 = seq_rows[0]; sc.past0 = seq_past[0]; sc.snap0 = seq_snap[0]; }
    if (n_seq > 1) { sc.first1 = seq_first[1]; sc.rows1 = seq_rows[1]; sc.past1 = seq_past[1]; sc.snap1 = seq_snap[1]; }
    if (n_seq > 2) { sc.first2 = seq_first[2]; sc.rows2 = seq_rows[2]; sc.past2 = seq_past[2]; sc.snap2 = seq_snap[2]; }
    if (n_seq > 3) { sc.first3 = seq_first[3]; sc.rows3 = seq_rows[3]; sc.past3 = seq_past[3]; sc.snap3 = seq_snap[3]; }
#if defined(__MUSA_BUILD__)
    if (g_packed_dparity.active && g_packed_dparity.d_parity) {
        sc.d_parity = g_packed_dparity.d_parity;
    }
#endif
    if (rows <= 4 && gm::imma_mixed2_u4u8_inline_gdn_conv_seqs4(
            d_wqkv, d_ba, x, rows, qkv_gate_out, conv_w, sc,
            qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream)) {
        return true;
    }
    gm::ImmaCompactX cx{};
    if (!gm::imma_quant_compact_u8_gdn_scratch(x, 2048, rows, stream, &cx)) return false;
    return gm::imma_mixed2_u4u8_prequant_gdn_conv_seqs4(
        d_wqkv, d_ba, cx, qkv_gate_out, conv_w, sc,
        qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream);
}

#if defined(STRATA_USE_HIP)
// Wave R12-C: Zero-coupling weak-linkable C ABI for ROCm HIP multi-seq GDN O-07 fusion (rows in 2..16, n_seq in 1..8).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_seqs8(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w,
    int n_seq, const int* seq_first, const int* seq_rows,
    float* const* seq_past, float* const* seq_snap,
    float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    void* stream) noexcept {
    if (!imma_repack_active()) return false;
    if (!wqkv_gate_p || !ba_p || !x) return false;
    if (rows < 2 || rows > 16 || n_seq < 1 || n_seq > 8) return false;
    if (!seq_first || !seq_rows || !seq_past || !seq_snap) return false;
    for (int i = 0; i < n_seq; ++i) {
        if (seq_first[i] < 0 || seq_rows[i] < 1 || seq_rows[i] > 2 || seq_first[i] + seq_rows[i] > rows) {
            return false;
        }
    }
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    gm::ImmaGdnSeqConv8 sc{};
    sc.n_seq = n_seq;
    for (int i = 0; i < n_seq; ++i) {
        sc.first[i] = seq_first[i];
        sc.rows[i] = seq_rows[i];
        sc.past[i] = seq_past[i];
        sc.snap[i] = seq_snap[i];
    }
    gm::ImmaCompactX cx{};
    if (!gm::imma_quant_compact_u8_gdn_scratch(x, 2048, rows, stream, &cx)) return false;
    return gm::imma_mixed2_u4u8_prequant_gdn_conv_seqs8(
        d_wqkv, d_ba, cx, qkv_gate_out, conv_w, sc,
        qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream);
}
#endif // STRATA_USE_HIP
#endif // HERD_IMMA_REPACK_ENGINE

#if defined(__MUSA_BUILD__)
// Wave M6-C: Zero-coupling weak-linkable C ABI for turboquant-kv to fuse 10+1 QSA layers
// (imma_mixed3/4 projection + q4_prep_5in1 into 1x 87/86-CTA U8-first kernel, rows in {1, 2}).
extern "C" __attribute__((visibility("default"))) bool herd_imma_qsa_mixed_prep_rN(
    const void* wq_p, float wq_scale, int wq_n_in, int wq_n_out,
    const void* wk_p, float wk_scale, int wk_n_in, int wk_n_out,
    const void* wv_p, float wv_scale, int wv_n_in, int wv_n_out,
    const void* widx_p, float widx_scale, int widx_n_in, int widx_n_out,
    const float* x, float* qg_out, float* q_out,
    const float* q_norm, const float* k_norm,
    void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
    const float* idx_k_norm, float* idx_raw_ring, float* idx_pool,
    int idx_block, int n_rot, float theta_scale,
    long long pos, long long turn0, int rows, float eps,
    const long long* at, uint16_t* hot_k, uint16_t* hot_v,
    void* stream) noexcept {
    (void)wq_p; (void)wq_scale; (void)wq_n_in; (void)wq_n_out;
    (void)wk_p; (void)wk_scale; (void)wk_n_in; (void)wk_n_out;
    (void)wv_p; (void)wv_scale; (void)wv_n_in; (void)wv_n_out;
    (void)widx_p; (void)widx_scale; (void)widx_n_in; (void)widx_n_out;
    (void)x; (void)qg_out; (void)q_out; (void)q_norm; (void)k_norm;
    (void)k_codes; (void)k_scales; (void)v_codes; (void)v_scales;
    (void)idx_k_norm; (void)idx_raw_ring; (void)idx_pool;
    (void)idx_block; (void)n_rot; (void)theta_scale;
    (void)pos; (void)turn0; (void)rows; (void)eps;
    (void)at; (void)hot_k; (void)hot_v; (void)stream;
    return false;
}

// RC-5: Format-aware companion to herd_imma_qsa_mixed_prep_rN (preserves locked 39-param C ABI above).
// Delegates to herd_imma_qsa_mixed_prep_rN when idx_fmt == 0; supports quantized idx_pool (1=Q4G32, 2=Q8G16)
// via imma_qsa_mixed_prep_rN + herd::idx_pool_quant::encode_block_128_smem on SMEM sm.saw.sv[1].
extern "C" __attribute__((visibility("default"))) bool herd_imma_qsa_mixed_prep_rN_fmt(
    const void* wq_p, float wq_scale, int wq_n_in, int wq_n_out,
    const void* wk_p, float wk_scale, int wk_n_in, int wk_n_out,
    const void* wv_p, float wv_scale, int wv_n_in, int wv_n_out,
    const void* widx_p, float widx_scale, int widx_n_in, int widx_n_out,
    const float* x, float* qg_out, float* q_out,
    const float* q_norm, const float* k_norm,
    void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
    const float* idx_k_norm, float* idx_raw_ring, float* idx_pool,
    int idx_block, int n_rot, float theta_scale,
    long long pos, long long turn0, int rows, float eps,
    const long long* at, uint16_t* hot_k, uint16_t* hot_v,
    void* stream, int idx_fmt) noexcept {
    if (idx_fmt == 0) {
        return herd_imma_qsa_mixed_prep_rN(
            wq_p, wq_scale, wq_n_in, wq_n_out,
            wk_p, wk_scale, wk_n_in, wk_n_out,
            wv_p, wv_scale, wv_n_in, wv_n_out,
            widx_p, widx_scale, widx_n_in, widx_n_out,
            x, qg_out, q_out, q_norm, k_norm,
            k_codes, k_scales, v_codes, v_scales,
            idx_k_norm, idx_raw_ring, idx_pool,
            idx_block, n_rot, theta_scale,
            pos, turn0, rows, eps,
            at, hot_k, hot_v, stream);
    }
    if (idx_fmt != 1 && idx_fmt != 2) return false;
#if defined(HERD_IMMA_REPACK_ENGINE)
    if (!imma_repack_active()) return false;
    if (!wq_p || !wk_p || !wv_p || !x || !qg_out || !q_out ||
        !k_codes || !k_scales || !v_codes || !v_scales || !stream) {
        return false;
    }
    if ((rows < 1 || rows > 3) || wq_n_in != 2048 || wk_n_in != 2048 || wv_n_in != 2048) return false;
    if (wq_n_out != 8192 || wk_n_out != 512 || wv_n_out != 512) return false;
    const bool has_idx = (idx_block > 0 && widx_p != nullptr);
    if (idx_block > 0) {
        if (!has_idx || widx_n_in != 2048 || widx_n_out != 128 || idx_block > 31) return false;
        if (!idx_k_norm || !idx_raw_ring || !idx_pool) return false;
    }
    auto resolve_mat = [](const void* p, float scale, int n_in, int n_out, gm::ImmaGrMatDesc& out) -> bool {
        if (!p) return false;
        if (const gm::ImmaU4DenseMeta* u4 = gm::imma_lookup_u4_dense(p)) {
            if (u4->is_u3 || u4->smooth_off != 0 || u4->n_in != n_in || u4->n_out != n_out) return false;
            out = {u4->base, u4->scales_off, u4->wsums_off, u4->n_in, u4->n_out,
                   (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out, true, scale, false};
            return true;
        }
        if (const gm::ImmaU8Meta* u8 = gm::imma_lookup_u8(p)) {
            if (u8->n_in != n_in || u8->n_out != n_out) return false;
            out = {u8->base, u8->scales_off, u8->wsums_off, u8->n_in, u8->n_out,
                   (u8->n_out_padded > 0) ? u8->n_out_padded : u8->n_out, false, scale, false};
            return true;
        }
        return false;
    };
    gm::ImmaQsaMixedPrepDesc desc{};
    if (!resolve_mat(wq_p, wq_scale, wq_n_in, wq_n_out, desc.wq)) return false;
    if (!resolve_mat(wk_p, wk_scale, wk_n_in, wk_n_out, desc.wk)) return false;
    if (!resolve_mat(wv_p, wv_scale, wv_n_in, wv_n_out, desc.wv)) return false;
    if (has_idx && !resolve_mat(widx_p, widx_scale, widx_n_in, widx_n_out, desc.widx)) return false;
    desc.has_idx = has_idx;
    desc.x = x;
    desc.qg_out = qg_out;
    desc.q_out = q_out;
    desc.q_norm = q_norm;
    desc.k_norm = k_norm;
    desc.k_codes = static_cast<uint8_t*>(k_codes);
    desc.k_scales = k_scales;
    desc.v_codes = static_cast<uint8_t*>(v_codes);
    desc.v_scales = v_scales;
    desc.idx_k_norm = idx_k_norm;
    desc.idx_raw_ring = idx_raw_ring;
    desc.idx_pool = idx_pool;
    desc.idx_block = idx_block;
    desc.n_rot = n_rot;
    desc.theta_scale = theta_scale;
    desc.pos = pos;
    desc.turn0 = turn0;
    desc.rows = rows;
    desc.eps = eps;
    desc.at = at;
    desc.hot_k = hot_k;
    desc.hot_v = hot_v;
    desc.idx_pool_fmt = idx_fmt;
    if (rows == 3) {
        desc.rows = 2;
        if (!gm::imma_qsa_mixed_prep_rN(desc, stream)) return false;
        desc.rows = 1;
        desc.x = x + size_t(2) * 2048;
        desc.qg_out = qg_out + 16384;
        desc.q_out = q_out + 8192;
        desc.pos = pos + 2;
        desc.turn0 = turn0 + 2;
        desc.at = at ? at + 4 : nullptr;
        return gm::imma_qsa_mixed_prep_rN(desc, stream);
    }
    return gm::imma_qsa_mixed_prep_rN(desc, stream);
#else
    (void)wq_p; (void)wq_scale; (void)wq_n_in; (void)wq_n_out;
    (void)wk_p; (void)wk_scale; (void)wk_n_in; (void)wk_n_out;
    (void)wv_p; (void)wv_scale; (void)wv_n_in; (void)wv_n_out;
    (void)widx_p; (void)widx_scale; (void)widx_n_in; (void)widx_n_out;
    (void)x; (void)qg_out; (void)q_out; (void)q_norm; (void)k_norm;
    (void)k_codes; (void)k_scales; (void)v_codes; (void)v_scales;
    (void)idx_k_norm; (void)idx_raw_ring; (void)idx_pool;
    (void)idx_block; (void)n_rot; (void)theta_scale;
    (void)pos; (void)turn0; (void)rows; (void)eps;
    (void)at; (void)hot_k; (void)hot_v; (void)stream;
    return false;
#endif
}

// Wave M10-Q3: Zero-coupling Poka-Yoke C ABI for leapquant-v3 Split-V GDN + wo scalar inv_rms fusion.
// Both probe and decode share resolve_u4_gdn_scale_wo so an eligible probe guarantees decode acceptance.
static const gm::ImmaU4DenseMeta* resolve_u4_gdn_scale_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
    if (!wo_p || rows < 1 || rows > 4 || (n_in != 4096 && n_in != 2048) || n_out < 1024) return nullptr;
    const gm::ImmaU4DenseMeta* u4 = gm::imma_lookup_u4_dense(wo_p);
    if (!u4 || !u4->base || u4->is_u3 || u4->smooth_off != 0u || u4->asym_group != 0) return nullptr;
    if (u4->n_in != n_in || u4->n_out != n_out) return nullptr;
    const int n_pad = (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out;
    if (n_pad < 1024 || !gm::imma_u4_eligible_shape(n_in, n_pad)) return nullptr;
    return u4;
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_has_u4_gdn_scale_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
    return resolve_u4_gdn_scale_wo(wo_p, n_in, n_out, rows) != nullptr;
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_u4_dense_gdn_scale_decode(
    const void* wo_p, float out_scale, int n_in, int n_out,
    const float* x_scaled, const float* ss, float* y,
    int rows, float eps, void* stream) noexcept {
    const gm::ImmaU4DenseMeta* u4 = resolve_u4_gdn_scale_wo(wo_p, n_in, n_out, rows);
    if (!u4 || !x_scaled || !ss || !y || !stream) return false;
    return gm::imma_u4_dense_decode_gdn_scale(*u4, x_scaled, ss, y, rows, eps, stream, out_scale);
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_u4_dense_gdn_scale_gate_decode(
    const void* wo_p, float out_scale, int n_in, int n_out,
    const float* x_raw, const float* ss, const float* o_norm,
    const float* z_base, size_t z_row_stride, bool output_sigmoid,
    float* y, int rows, float eps, void* stream) noexcept {
    const gm::ImmaU4DenseMeta* u4 = resolve_u4_gdn_scale_wo(wo_p, n_in, n_out, rows);
    if (!u4 || !x_raw || !ss || !o_norm || !z_base || !y || !stream) return false;
    return gm::imma_u4_dense_decode_gdn_scale(
        *u4, x_raw, ss, y, rows, eps, stream, out_scale,
        o_norm, z_base, z_row_stride, output_sigmoid);
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_rec_state_banks(
    const void* engine, float** out_cur_base, float** out_alt_base) noexcept {
    (void)engine;
    (void)out_cur_base;
    (void)out_alt_base;
    return false;
}

#if defined(__MUSA_BUILD__)
extern "C" __attribute__((visibility("default"))) bool herd_imma_packed_dparity_ptr(
    const void* engine, const uint8_t** out_d_parity) noexcept {
    if (!g_packed_dparity.active || engine == nullptr || engine != g_packed_dparity.engine ||
        g_packed_dparity.d_parity == nullptr) {
        return false;
    }
    if (out_d_parity) *out_d_parity = g_packed_dparity.d_parity;
    return true;
}
#endif

// Wave M10-R4B (Bug #1): Report whether grouped-moe's musa_sym_pp_step4 hook is actively installed
// so outer turboquant-kv::batch_step_cuda yields hot_tail prepare_single/batch routing to step4/step3
// (and still runs prepare_batch when grouped-moe is disabled or unhooked).
extern "C" __attribute__((visibility("default"))) bool herd_grouped_moe_owns_step4_hot_tail() noexcept {
    return original_sym_step4 != nullptr;
}
#endif

#if defined(__MUSA_BUILD__) || (defined(STRATA_USE_HIP) && defined(HERD_IMMA_REPACK_ENGINE))
// Wave X4-A + Wave R18-B2: Cross-module C ABI for GDN/QSA PerHead128 U4 wo fusion
// (MUSA/HIP: rows <= 16).
extern "C" __attribute__((visibility("default"))) bool herd_imma_can_perhead128_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
#if defined(STRATA_USE_HIP)
    if (!wo_p || rows < 1 || rows > 16 || (n_in != 2048 && n_in != 4096)) return false;
    if (n_in == 4096 && rows >= 9) return false;
#else
    if (!wo_p || rows < 1 || rows > 16 || (n_in != 2048 && n_in != 4096)) return false;
#endif
    const gm::ImmaU4DenseMeta* u4 = gm::imma_lookup_u4_dense(wo_p);
    if (!u4 || u4->is_u3 || u4->smooth_off != 0u || u4->asym_group != 0) return false;
    if (u4->n_in != n_in || u4->n_out != n_out) return false;
    const int n_pad = (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out;
    return n_pad >= 1024 && n_pad <= 4096 && gm::imma_u4_eligible_shape(n_in, n_pad);
}

extern "C" __attribute__((visibility("default"))) void herd_imma_arm_pending_perhead128(
    const void* expected_x, void* q8_buf, int n_in, int rows, void* stream) noexcept {
#if defined(STRATA_USE_HIP)
    if (!expected_x || !q8_buf || (n_in != 2048 && n_in != 4096) || rows < 1 || rows > 16 || !stream) {
#else
    if (!expected_x || !q8_buf || (n_in != 2048 && n_in != 4096) || rows < 1 || rows > 16 || !stream) {
#endif
        clear_pending_ph128();
        return;
    }
    g_pending_ph128 = {expected_x, q8_buf, n_in, rows, stream, true};
}
#endif

HERD_MODULE(grouped_moe, "grouped-moe", "Grouped experts, fused routing and batched products on HIP and CUDA", nullptr,
            false, preflight, register_seams, nullptr)
