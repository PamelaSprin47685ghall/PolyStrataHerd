#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>
#include <herd/module.hpp>
#include <herd/patch.hpp>
#include <herd_kv/kv_extension.hpp>
#include <herd_kv/qwen35_cache_binding.hpp>
#include <herd_kv/qwen4_cache_binding.hpp>
#include <attention_gpu.hpp>
#include <b1_vmm_lease.hpp>
#include <bfla_prefill.hpp>
#include <hachi_gpu.hpp>
#include <hachi_ink_gpu.hpp>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <unordered_map>
#include <ink_kv_attention.hpp>
#include <inkling2.hpp>
#include <kv_storage_layout.hpp>
#include <qwen35.hpp>
#include <qwen4_kernels.hpp>
#include <mmq.hpp>
#include <lfm2moe.hpp>
#include <runtime.hpp>
#include <qsa_fp16_musa.hpp>
#include <herd/env.hpp>
#include <idx_pool_quant.hpp>
#include <saw4_gpu.hpp>
#include <turbo3_gpu.hpp>
#include <turbo4_gpu.hpp>
#include <vmm_kv_plane.hpp>
#include <strata/poly/kernels.hpp>
#include <strata/kernels/native_mmvq.hpp>
#include <tuple>
#include <utility>

// Only dedicated diagnostic executables define this symbol. A release or
// service executable cannot opt into a layout that failed the quality gate.
extern "C" void herd_cuda_turboquant_diagnostic() __attribute__((weak, visibility("hidden")));

#if defined(__MUSA_BUILD__)
// Wave M8-A (M6-C activation): Weak static binding avoids RTLD_DEFAULT returning nullptr
// when strata-poly is linked without -rdynamic (preserves 0 header coupling with grouped-moe!).
extern "C" __attribute__((weak)) bool herd_imma_qsa_mixed_prep_rN(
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
    void* stream) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_qsa_mixed_prep_rN_fmt(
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
    void* stream, int idx_fmt) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_can_perhead128_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept;
extern "C" __attribute__((weak)) void herd_imma_arm_pending_perhead128(
    const void* expected_x, void* q8_buf, int n_in, int rows, void* stream) noexcept;
#endif

namespace {
using namespace strata::poly;
using namespace herd::kv;
using herd::turbo_kv::Planes;
using herd::turbo3::KvCodec;

KvLayout layout;
#include "seams_cuda_p4_part1.inl"
#include "seams_cuda_p4_part2.inl"
#include "seams_cuda_p4_part3.inl"
bool plan_batch_graph(strata::poly::Engine& base, const strata::poly::Engine::Row* rows, int count, int slots,
                      std::vector<int>& key) {
    auto* q4 = dynamic_cast<strata::poly::Qwen4*>(&base);
    if (!q4 || !saw() || !providers[1] || !q4compressed(q4)) return false;
    static const auto base_cfg = bh::qh::parse_config_from_env();
    auto cfg = base_cfg;
    if (!cfg.enabled) return false;
    auto& e = *q4;
    if (!q4_prep5in1_heads_ok(e.n_head_, e.n_kv_) || e.head_dim_ != 256 || slots < 1 || slots > 8 ||
        count < slots || count > std::min(e.rows_, std::min(16, slots + 8))) return false;
    int groups = 0;
    for (int i = 0; i < count; ++groups) i += causal_rows(rows, i, count);
    if (groups != slots) return false;
    auto& state = bh::states()[&e];
    auto& graph = state.q4_batch_graph;
    if (!graph.host) {
        const size_t bytes = sizeof(bh::BatchAttnLayer) * size_t(e.n_attn_);
        graph.host = static_cast<bh::BatchAttnLayer*>(e.hmalloc(bytes, "Qwen4 cohort attention plans"));
        graph.device = static_cast<bh::BatchAttnLayer*>(e.dmalloc(bytes, "Qwen4 cohort attention plans"));
        graph.launch.resize(e.blocks_.size());
    }
    const size_t score_cells = e.score_floats_;
    graph.slots = slots;
    key.push_back(slots);
    int layers = 0;
    for (int il = e.lo_; il < e.hi_; ++il) {
        auto& b = e.blocks_[size_t(il)];
        if (!e.runs(il) || b.gdn) continue;
        auto& plan = graph.host[layers];
        auto& shape = graph.launch[size_t(il)];
        plan = {};
        shape = {};
        shape.plan_index = layers++;
        bh::qh::DecodeSlot sealed[8]{};
        int compact_count = 0, max_room = 0, sparse_slots = 0;
        size_t dense_cells = 0, largest = 0;
        herd::turbo3::Turbo3SeqsRow* wide = nullptr;
        for (int i = 0, s = 0, m; i < count; i += m, ++s) {
            const auto& r = rows[i];
            m = causal_rows(rows, i, count);
            if (!bh::images(e, unsigned(r.seq)).empty()) return false;
            const auto pos = e.pos_;
            e.pos_ = r.pos;
            const int launch_room = e.room(4);
            e.pos_ = pos;
            const int blk40_ring = q4_blk40_ring_rows(&e, il);
            const int blk40_win = q4_blk40_window_rows(&e, il);
            const int eff_launch_room = blk40_win > 0 ? std::min(launch_room, blk40_win) : launch_room;
            const bool slot_sparse = (blk40_ring == 0 && b.idx_block > 0 && launch_room > e.qsa_dense_limit(b.idx_block));
#if !defined(__MUSA_BUILD__)
            if (slot_sparse) return false;
#endif
            const auto kv = q4cache(&e, b, r.seq);
            for (int j = i; j < i + m; ++j) {
                plan.k.codes[j] = kv.k;
                plan.k.scales[j] = kv.ks;
                plan.v.codes[j] = kv.v;
                plan.v.scales[j] = kv.vs;
            }
#if defined(__MUSA_BUILD__)
            if (slot_sparse) {
                ++sparse_slots;
                continue;
            }
#endif
            const auto info = visit(&e, Model::qwen4, r.seq, il, 0, il);
            const auto sit = state.slots.find(bh::slot_key(info));
            const bh::qh::LayerState* bank = (blk40_ring == 0 && sit != state.slots.end() && sit->second.qwen_bank.sealed)
                ? &sit->second.qwen_bank : nullptr;
            auto& out = bank ? sealed[compact_count++].rows : plan.dense[s];
            out = {};
            const size_t hq = size_t(e.n_head_) * size_t(e.head_dim_);
            out.q = e.q_ + size_t(i) * hq;
            out.out = e.att_ + size_t(i) * hq;
            out.k_codes = kv.k;
            out.k_scales = kv.ks;
            out.v_blocks = reinterpret_cast<const uint8_t*>(kv.v);
            out.v_scales = kv.vs;
            out.at = e.at_ + 2 * i;
            out.tokens = m;
            e.pos_ = r.pos;
            saw_rooms(e, out, m);
            e.pos_ = pos;
            if (blk40_ring > 0) {
                out.keys = std::min(out.keys, blk40_win);
                if (out.second_room > 0) {
                    out.second_room = std::min(out.second_room, blk40_win);
                    if (out.second_room == out.keys) out.second_room = 0;
                }
                out.window = blk40_win;
                out.ring = blk40_ring;
            }
            out.codec = KvCodec::kSaw4K4V;
            if (bank) {
                sealed[compact_count - 1].seal = bank;
                continue;
            }
            if (out.keys <= 128) return false;
            const auto cells = q4_row_floats(&e, m, out.max_room());
            out.score_stride = int(cells / size_t(e.n_head_));
            dense_cells += cells;
            if (cells > largest) { largest = cells; wide = &out; }
            max_room = std::max(max_room, eff_launch_room);
        }
#if defined(__MUSA_BUILD__)
        if (sparse_slots > 0) {
            if (sparse_slots != slots || slots > herd::saw4::Q4QsaScoreSeqs::kMax ||
                !e.qsa_sel_ids_ || !e.qsa_sel_count_ || e.qsa_sel_cap_ <= 0 ||
                b.idx_block <= 0 || b.idx_block > 31 || e.idx_dim_ != 128) return false;
            const size_t sel_splits = size_t(herd::turbo3::saw_split_count(e.qsa_sel_cap_));
            const size_t att_need = size_t(count) * size_t(e.n_head_) * sel_splits * 258u;
            if (att_need > e.score_floats_) return false;
            size_t qsa_need = 0;
            for (int i2 = 0, m2; i2 < count; i2 += m2) {
                const auto& r2 = rows[i2];
                m2 = 1;
                while (i2 + m2 < count && rows[i2 + m2].seq == r2.seq) ++m2;
                if (!e.seq_buf(r2.seq, b.idx_pool)) return false;
                const auto saved_pos = e.pos_;
                e.pos_ = r2.pos;
                const int rm2 = e.room(m2);
                e.pos_ = saved_pos;
                qsa_need += size_t(m2) * size_t(std::max(1, rm2 / b.idx_block));
            }
            if (qsa_need > e.score_floats_) return false;
            shape.all_sparse = true;
            shape.dense_splits = 0;
            key.push_back(-1);
            continue;
        }
#endif
        if (dense_cells > score_cells) {
            const size_t stripe = size_t(wide->score_stride);
            const size_t tail = (dense_cells - score_cells + stripe - 1) / stripe;
            if (!state.q4_overflow_score || tail > size_t(e.n_head_) || tail * stripe > state.q4_overflow_floats)
                return false;
            wide->score_tail = state.q4_overflow_score;
            wide->tail_heads = int(tail);
        }
        float* score = e.score_;
        for (int s = 0; s < slots; ++s) {
            auto& row = plan.dense[s];
            if (!row.tokens) continue;
            row.score = score;
            score += size_t(e.n_head_ - row.tail_heads) * size_t(row.score_stride);
        }
        if (compact_count && !bh::qh::plan_decode_slots(sealed, compact_count, e.score_, score_cells,
                                                         e.st_, plan.compact, shape.compact, shape.compact_queries))
            return false;
        shape.dense_splits = max_room ? herd::turbo3::saw_split_count(max_room) : 0;
        key.push_back(shape.dense_splits);
        for (const int splits : shape.compact.splits) key.push_back(splits);
    }
    ck(cudaMemcpyAsync(graph.device, graph.host, sizeof(bh::BatchAttnLayer) * size_t(layers),
                       cudaMemcpyHostToDevice, cs(e.st_)), "Qwen4 cohort attention plan");
    bh::q4_batch_attn_graph = &graph;
    return true;
}

void clear_batch_graph() { bh::q4_batch_attn_graph = nullptr; }

bool multi_draft_active_v2(const strata::poly::Engine& base) {
    const auto* e = dynamic_cast<const strata::poly::Qwen4*>(&base);
    static const auto base_cfg = bh::qh::parse_config_from_env();
    return e && saw() && providers[1] && base_cfg.enabled && q4compressed(e) &&
        e->opt_.batch && e->rows_ >= 4 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) && e->head_dim_ == 256;
}

void prepare_batch_step_v2(strata::poly::Engine& engine, const int* slots, int count, uint32_t offers_packed) {
    auto* e = dynamic_cast<strata::poly::Qwen4*>(&engine);
    if (!e || !providers[1] || !q4compressed(e) || (e->n_kv_ != 1 && e->n_kv_ != 2) || e->recording_ || count <= 0) return;
    auto cfg = bh::q4_hachi_cfg();
    if (!cfg.enabled) return;
    if (count > std::min({8, e->rows_, e->sequences()}) || !e->step_seqs_.empty()) return;
    int rows = count;
    for (int i = 0; i < count; ++i) {
        const int slot = slots[i];
        const int m = 1 + int((offers_packed >> (2 * i)) & 3u);
        if (slot < 0 || slot >= e->sequences() || std::count(slots, slots + i, slot)) return;
        const int64_t pos = slot == e->bound() ? e->pos_ : e->seqs_[size_t(slot)].pos;
        if (pos < 0 || pos > e->opt_.max_context - m) return;
        rows += m - 1;
    }
    if (rows > std::min(16, e->rows_) || rows - count > 8) return;
    std::vector<int> seal_seqs;
    std::vector<int64_t> seal_ends;
    seal_seqs.reserve(size_t(count));
    seal_ends.reserve(size_t(count));
    auto& state = bh::states()[e];
    for (int i = 0; i < count; ++i) {
        const int seq = slots[i];
        const int64_t pos = seq == e->bound() ? e->pos_ : e->seqs_[size_t(seq)].pos;
        if (pos >= 16384) {
            state.prompts.erase(unsigned(seq));
            for (int il = 0; il < int(e->blocks_.size()); ++il) {
                const auto info = visit(e, Model::qwen4, seq, il, 0, il);
                if (auto sit = state.slots.find(bh::slot_key(info)); sit != state.slots.end())
                    sit->second.qwen_index.reset();
            }
        }
        if (pos < cfg.min_seal_keys) continue;
        seal_seqs.push_back(seq);
        seal_ends.push_back(pos);
    }
    if (!seal_seqs.empty()) seal_qwen4_slots_cuda(e, seal_seqs.data(), seal_ends.data(), int(seal_seqs.size()));
    if (e->opt_.graphs && state.q4_sealed_recordings_stale) {
        state.q4_sealed_recordings_stale = false;
        e->drop_recordings();
    }
}

void prepare_batch_step(strata::poly::Engine& engine, const int* slots, int count, const int32_t* guesses) {
    uint32_t offers = 0;
    if (count < 1 || count > 8 || (guesses && !engine.steps_guesses())) return;
    if (guesses) for (int i = 0; i < count; ++i)
        if (guesses[i] >= 0) offers |= 1u << (2 * i);
    prepare_batch_step_v2(engine, slots, count, offers);
}
} // namespace herd::hachi

extern "C" __attribute__((visibility("default"))) int herd_q4_idx_pool_fmt(const void* engine_ptr) noexcept {
    if (!engine_ptr) return 0;
    return int(q4_idx_pool_fmt(static_cast<const strata::poly::Qwen4*>(engine_ptr)));
}

extern "C" __attribute__((visibility("default"))) void herd_q4_idx_store_pool_quant(
    const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, void* idx_pool,
    int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
    int64_t pos, int64_t turn0, int rows, float eps, int idx_pool_fmt, void* stream,
    const long long* at, const int32_t* block_axes) noexcept {
    herd::saw4::q4_idx_store_pool_quant(
        idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot,
        theta_scale, sections, pos, turn0, rows, eps, idx_pool_fmt, stream, at, block_axes);
}

extern "C" __attribute__((visibility("default"))) void herd_q4_idx_store_pool_seqs_quant(
    const float* idx_kraw, const float* w_k_norm, float* const* raw_rings, void* const* pools,
    const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
    int sections, int rows, float eps, int idx_pool_fmt, void* stream) noexcept {
    herd::saw4::Q4IdxSeqsPtrs seqs{};
    const int m = std::min(rows, herd::saw4::Q4IdxSeqsPtrs::kMax);
    for (int i = 0; i < m; ++i) {
        seqs.raw_ring[i] = raw_rings[i];
        seqs.pool[i] = pools[i];
    }
    herd::saw4::q4_idx_store_pool_seqs_quant(
        idx_kraw, w_k_norm, seqs, at, idx_dim, idx_block, n_rot,
        theta_scale, sections, m, eps, idx_pool_fmt, stream);
}
HERD_MODULE(turboquant_kv,"turboquant-kv","Compressed Qwen35, Qwen4, 256-wide LFM2 and Inkling2 KV on CUDA",nullptr,false,
            preflight,register_seams,nullptr)
