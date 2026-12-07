// Native Qwen35 KV allocation for Leap's compact recurrent layout. Keep the
// pinned Qwen35::alloc_caches KV order (including the order on take_bound).
// Calling that allocator here would form native-stride pointers outside the
// compact allocation, even if those pointers were overwritten before a launch.
#include "runtime.hpp"
#include <herd_kv/qwen35_cache_binding.hpp>

#include <algorithm>
#include <cstdio>

namespace herd::leapquant {
namespace {
using namespace strata::poly;

void allocate_native_kv(Qwen35* e) {
    const int ring = e->kv_ring();
    const size_t width = size_t(e->n_kv_) * e->head_dim_;
    const size_t scales_row = width / 32 * sizeof(uint16_t);
    const size_t q4_row = width / 32 * sizeof(block_q4_0);
    const bool q8 = e->opt_.kv_format == KvFmt::kQ8_0;
    const bool q4 = e->opt_.kv_format == KvFmt::kQ4_0;
    const bool fresh = !e->axes_;
    if (fresh && ring)
        std::fprintf(stderr,
                     "strata-poly: KV resident: %d cells in VRAM, %d in pinned RAM (ping-pong streaming + GDN prefetch)\n",
                     ring, e->opt_.max_context);
    if (fresh && q8) std::fprintf(stderr, "strata-poly: q8_0 KV cache: %zu bytes a row\n", width + scales_row);
    if (fresh && q4) std::fprintf(stderr, "strata-poly: q4_0 KV cache: %zu bytes a row (%zu K + %zu V)\n",
                                  2 * q4_row, q4_row, q4_row);

    int8_t* codes = nullptr;
    uint16_t* scales = nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (q8 && !ring && e->n_attn_) {
        e->kv_rs_ = size_t(e->n_attn_) * 2 * width;
        codes = static_cast<int8_t*>(e->kv_alloc(e->kv_rs_, 1));
        scales = static_cast<uint16_t*>(e->kv_alloc(e->kv_rs_ / 32 * sizeof(uint16_t), 1));
    }
#endif
    const auto caches = [&](auto& c, auto&& alloc) {
        if (q8 || q4) {
            c.k_codes = static_cast<int8_t*>(alloc(width, "k_codes"));
            c.k_scales = static_cast<uint16_t*>(alloc(scales_row, "k_scales"));
            c.v_codes = static_cast<int8_t*>(alloc(width, "v_codes"));
            c.v_scales = static_cast<uint16_t*>(alloc(scales_row, "v_scales"));
        } else {
            c.keys = static_cast<uint16_t*>(alloc(width * sizeof(uint16_t), "keys"));
            c.vals = static_cast<uint16_t*>(alloc(width * sizeof(uint16_t), "vals"));
        }
    };
    int basin_layers = 0;
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        auto& b = e->blocks_[il];
        if (!e->runs(il) || b.gdn) continue;
        if (e->basinkv_on()) {
            b.basin_layer = basin_layers++;
        } else if (codes) {
            b.k_codes = codes;
            b.v_codes = codes + width;
            b.k_scales = scales;
            b.v_scales = scales + width / 32;
            codes += 2 * width;
            scales += 2 * (width / 32);
        } else {
            if (q4 && !ring) {
                b.k_q4 = static_cast<block_q4_0*>(e->kv_alloc(q4_row, 1));
                b.v_q4 = static_cast<block_q4_0*>(e->kv_alloc(q4_row, 1));
            }
            caches(b, [&](size_t row, const char*) { return e->kv_alloc(row, 1); });
            if (!ring || !fresh) continue;
            const size_t full = e->opt_.max_context;
            if (q4) {
                b.h_k_q4 = static_cast<block_q4_0*>(e->hmalloc(full * q4_row, "pinned RAM attention k_q4"));
                b.h_v_q4 = static_cast<block_q4_0*>(e->hmalloc(full * q4_row, "pinned RAM attention v_q4"));
            } else if (q8) {
                b.h_k_codes = static_cast<int8_t*>(e->hmalloc(full * width, "pinned RAM attention k_codes"));
                b.h_k_scales = static_cast<uint16_t*>(e->hmalloc(full * scales_row, "pinned RAM attention k_scales"));
                b.h_v_codes = static_cast<int8_t*>(e->hmalloc(full * width, "pinned RAM attention v_codes"));
                b.h_v_scales = static_cast<uint16_t*>(e->hmalloc(full * scales_row, "pinned RAM attention v_scales"));
            } else {
                b.h_keys = static_cast<uint16_t*>(e->hmalloc(full * width * sizeof(uint16_t), "pinned RAM attention keys"));
                b.h_vals = static_cast<uint16_t*>(e->hmalloc(full * width * sizeof(uint16_t), "pinned RAM attention vals"));
            }
        }
    }
    const size_t fewest = e->mask_ >= 0 ? std::min(e->opt_.window, e->rows_) : 1;
    e->chunk_ = int(std::clamp<size_t>((size_t(16) << 20) / (size_t(e->n_head_) * e->opt_.max_context), fewest, e->rows_));
    if (!fresh) return;

    if (basin_layers) {
        BasinKvConfig cfg;
        cfg.n_layers = basin_layers;
        cfg.n_head_q = e->n_head_;
        cfg.n_head_kv = e->n_kv_;
        cfg.head_dim = e->head_dim_;
        cfg.rope_dim = e->n_rot_;
        cfg.block_size = 16;
        basinkv_partition_window(e->opt_.basinkv_resident, cfg.block_size,
                                 cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
        cfg.max_seq_len = e->opt_.max_context;
        cfg.transfer_cap = e->opt_.basinkv_cap;
        cfg.quest_alpha = e->opt_.basinkv_alpha;
        cfg.host_quant = basinkv_parse_host_quant(e->opt_.basinkv_kv_quant);
        cfg.device_id = e->device_;
        e->basinkv_ = std::make_unique<BasinKvPool>();
        e->basinkv_->init(cfg);
        e->basin_stage_rows_ = std::min(e->opt_.max_context, std::max(4096, e->rows_));
        const size_t staging = size_t(e->basin_stage_rows_) * width * sizeof(uint16_t);
        e->basin_stage_k_ = static_cast<uint16_t*>(e->dmalloc(staging, "BasinKV prefill stage K"));
        e->basin_stage_v_ = static_cast<uint16_t*>(e->dmalloc(staging, "BasinKV prefill stage V"));
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    const auto scores = size_t(e->chunk_) * e->n_head_ * e->opt_.max_context;
    e->score_ = qwen35_cache::allocate_scores(*e, scores);
#endif
    if (ring) {
        const size_t rows = e->kv_stage_rows();
        e->q4_stage_srows_ = std::max(int(rows), e->opt_.prompt_batch > 0 ? e->opt_.prompt_batch : 2048);
        if (q4) {
            const size_t q4_bytes = size_t(e->q4_stage_srows_) * q4_row;
            e->q4_stage_k_ = static_cast<block_q4_0*>(e->dmalloc(q4_bytes, "KV Q4 write stage K"));
            e->q4_stage_v_ = static_cast<block_q4_0*>(e->dmalloc(q4_bytes, "KV Q4 write stage V"));
        }
        for (auto& s : e->kv_stage_) {
            if (q4) {
                s.k_q4 = static_cast<block_q4_0*>(e->dmalloc(rows * q4_row, "KV ping-pong k_q4"));
                s.v_q4 = static_cast<block_q4_0*>(e->dmalloc(rows * q4_row, "KV ping-pong v_q4"));
            }
            caches(s, [&](size_t row, const char* name) { return e->dmalloc(rows * row, name); });
        }
        cudaStream_t stream = nullptr;
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "kv_stream");
        e->kv_stream_ = stream;
        const auto event = [](void*& out, const char* name) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), name);
            out = ev;
        };
        for (int i = 0; i < 2; ++i) {
            event(e->kv_ev_[i], "kv_ev");
            event(e->kv_use_ev_[i], "kv_use_ev");
        }
        event(e->kv_store_ev_, "kv_store_ev");
        int next = -1;
        for (int il = (e->draft_ ? e->n_layer_ : e->n_layer_ - 1); il >= 0; --il) {
            if (!e->runs(il)) continue;
            auto& b = e->blocks_[il];
            b.next_attn = next;
            if (!b.gdn) next = il;
        }
    }
    e->axes_ = static_cast<int32_t*>(e->dmalloc(size_t(e->rows_) * 3 * sizeof(int32_t), "a call's rotary positions"));
    e->h_axes_.resize(size_t(e->rows_) * 3);
}
}  // namespace

int install_qwen35_cache_seam() {
    return qwen35_cache::register_allocator("leapquant-v3", "leapquant-v3.qwen35_alloc_caches", &allocate_native_kv, false);
}
}  // namespace herd::leapquant
