#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace herd::grouped_moe {

// Qwen4::attn_rows sizes the sparse grid from room(2). The second row's
// room(1) already matches it. Keep the legacy per-row key for a dense peer.
struct Tp3PairRoom {
    unsigned sparse_slots = 0;

    int head_rows(int i) const noexcept {
        return ((i == 0 && (sparse_slots & 1u)) || (i == 2 && (sparse_slots & 2u))) ? 2 : 1;
    }

    int key_space() const noexcept {
        return sparse_slots ? 0x53545034 : 0x53545033; // STP4 or legacy STP3
    }
};

template<class Qwen>
Tp3PairRoom tp3_pair_room(const Qwen* a, const Qwen* b, const Qwen* c,
                          int n, const int* seq, const int* snap, const std::int64_t* at,
                          bool ple_outside, bool exact_at) noexcept {
    if (!ple_outside || exact_at || n != 4 || !snap || seq[0] == seq[2]) return {};
    constexpr int top_k = 2048;
    constexpr int context = 4096;
    Tp3PairRoom plan;
    for (int i : {0, 2}) {
        if (seq[i] < 1 || seq[i] > 2 || seq[i + 1] != seq[i] ||
            snap[i] != i / 2 || snap[i + 1] != -1 || at[i] < 0 ||
            at[i] > context - 2 || at[i + 1] != at[i] + 1) return {};
        if (at[i] + 2 > top_k) plan.sparse_slots |= 1u << (i / 2);
    }
    if (!plan.sparse_slots) return {};
    for (const auto* q : {a, b, c}) {
        if (q->opt_.max_context != context || q->idx_top_k_ != top_k ||
            q->opt_.kv_format != decltype(q->opt_.kv_format)::kFp16 ||
            q->kv_rs_ || q->kv_ring() || q->basinkv_on() || q->df2_ || q->opt_.dump ||
            !q->at_ || !q->step_snap_ || !q->rec_n_ || q->lo_ < 0 ||
            q->hi_ > int(q->blocks_.size())) return {};
        bool has_qsa = false;
        for (int il = q->lo_; il < q->hi_; ++il) {
            const auto& block = q->blocks_[std::size_t(il)];
            if (block.gdn) continue;
            if (block.idx_block != 4) return {};
            has_qsa = true;
        }
        if (!has_qsa) return {};
    }
    return plan;
}

} // namespace herd::grouped_moe
