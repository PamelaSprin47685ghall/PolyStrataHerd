#pragma once

#include "rocm_tp3_pair_room.hpp"
#include "rocm_tp3_qsa_pair.hpp"
#include <limits>

namespace herd::grouped_moe {

// The device reads (position, turn) from the current upload on every replay.
// attn_rows uses the first turn in a pair plus the local row for Q and K.
// The four-row kernel reads each turn separately. Check the actual upload,
// including recycled anchor rows, before selecting a graph.
inline bool tp3_qsa_pair_coordinates(Tp3PairRoom room, const int64_t* pos, const long long* upload) {
    if (room.sparse_slots != 3) return false;
    for (int i : {0, 2}) {
        if (upload[2*i] != pos[i] || upload[2*i+2] != pos[i+1] ||
            upload[2*i+1] == std::numeric_limits<long long>::max() ||
            upload[2*i+3] != upload[2*i+1] + 1) return false;
    }
    return true;
}

struct Tp3QsaCache {
    float* raw;
    float* pool;
    uint16_t* keys;
    uint16_t* vals;
};

template<class Engine, class Block>
Tp3QsaCache tp3_qsa_cache(const Engine& e, const Block& b, int seq) {
    return {static_cast<float*>(e.seq_buf(seq, b.idx_raw_ring)),
            static_cast<float*>(e.seq_buf(seq, b.idx_pool)),
            static_cast<uint16_t*>(e.seq_buf(seq, b.keys)),
            static_cast<uint16_t*>(e.seq_buf(seq, b.vals))};
}

// These are reservations, not traffic estimates. Engine::cover has already
// made the rows in use resident. Distinct slots must not overlap even partly.
inline bool tp3_qsa_disjoint(const Tp3QsaCache& a, const Tp3QsaCache& b, int kv_heads) {
    constexpr size_t raw = 32 * 128 * sizeof(float), pool = 1024 * 128 * sizeof(float);
    const size_t kv = 4096 * 256 * sizeof(uint16_t) * kv_heads;
    struct Span { const void* ptr; size_t bytes; };
    const Span spans[] = {{a.raw,raw}, {a.pool,pool}, {a.keys,kv}, {a.vals,kv},
                          {b.raw,raw}, {b.pool,pool}, {b.keys,kv}, {b.vals,kv}};
    for (const auto& x : spans) {
        const auto start = reinterpret_cast<uintptr_t>(x.ptr);
        if (!start || (start & 15u) || start > UINTPTR_MAX - x.bytes) return false;
        for (auto y = spans; y != &x; ++y) {
            const auto prior = reinterpret_cast<uintptr_t>(y->ptr);
            if (start < prior + y->bytes && prior < start + x.bytes) return false;
        }
    }
    return true;
}

// Called only for a TP3 verify trio that passed tp3_pair_room. Each rank
// has its own KV mapping, scratch arena and head geometry.
template<class Qwen>
bool tp3_qsa_pair_rank(const Qwen& e, const int* seq) {
    if (!((e.n_head_ == 6 && e.n_kv_ == 1) || (e.n_head_ == 4 && e.n_kv_ == 2)) ||
        e.head_dim_ != 256 || e.idx_dim_ != 128 || e.idx_heads_ != 4 || e.qsa_sel_cap_ != 2051 ||
        e.buf_rows_ < 4 || e.opt_.batch != 2 || e.opt_.window < 4 || e.hi_ > e.n_layer_ ||
        e.score_floats_ < size_t(4 * e.n_head_ * 33 * 258) || !e.st_ || !e.xn_ || !e.xq_ || !e.q8_ ||
        !e.idx_kraw_ || !e.idx_qraw_ || !e.idx_q_ || !e.score_ || !e.qsa_sel_ids_ || !e.qsa_sel_count_ ||
        !e.qg_ || !e.q_ || !e.kraw_ || !e.k_ || !e.v_ || !e.att_ || !e.ao_) return false;
    if ((reinterpret_cast<uintptr_t>(e.idx_q_) | reinterpret_cast<uintptr_t>(e.k_) |
         reinterpret_cast<uintptr_t>(e.v_) | reinterpret_cast<uintptr_t>(e.q_) |
         reinterpret_cast<uintptr_t>(e.score_) | reinterpret_cast<uintptr_t>(e.att_)) & 15u) return false;
    for (int il = e.lo_; il < e.hi_; ++il) {
        const auto& b = e.blocks_[size_t(il)];
        if (b.gdn) continue;
        if (!b.idx_q_proj.p || !b.idx_k_proj.p || !b.idx_q_norm.p || !b.idx_k_norm.p ||
            !b.wq.p || !b.wk.p || !b.wv.p || !b.wo.p || !b.q_norm.p || !b.k_norm.p ||
            !b.idx_raw_ring || !b.idx_pool || !b.keys || !b.vals ||
            !tp3_qsa_disjoint(tp3_qsa_cache(e, b, seq[0]), tp3_qsa_cache(e, b, seq[2]), e.n_kv_)) return false;
    }
    return true;
}

} // namespace herd::grouped_moe
