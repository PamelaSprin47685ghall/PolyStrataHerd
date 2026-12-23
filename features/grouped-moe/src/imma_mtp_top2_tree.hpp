#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#ifndef HERD_MTP_TOP2_HD
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSA_ARCH__)
#define HERD_MTP_TOP2_HD __host__ __device__
#else
#define HERD_MTP_TOP2_HD
#endif
#endif

namespace herd::grouped_moe::mtp_top2 {

// Shared mode contract with seams.cpp: unset, "", "0" -> 0 (OFF); "1" -> 1 (Top-2, R=3);
// "2" -> 2 (Top-3, R=4); anything else -> stderr + std::abort().
inline int musa_mtp_top2_tree_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_MTP_TOP2_TREE");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) {
            return 0;
        }
        if (v[0] == '1' && v[1] == '\0') {
            return 1;
        }
        if (v[0] == '2' && v[1] == '\0') {
            return 2;
        }
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_MTP_TOP2_TREE='%s' (expected unset, '', '0', '1', or '2')\n",
                     v);
        std::abort();
    }();
    return mode;
}

// This header implements only the Top-2 topology; Top-3 mode is a valid shared
// switch value but does not enable these Top-2 helpers.
inline bool musa_mtp_top2_tree_enabled() noexcept {
    return musa_mtp_top2_tree_mode() == 1;
}

// Static sibling-tree topology contract: parent = {-1, 0, 0}.
inline constexpr int kMtpTop2TreeNodes = 3;
inline constexpr int kMtpTop2Parent[kMtpTop2TreeNodes] = {-1, 0, 0};

// Anchor 1: bi32k deterministic Top-2 selector (0-lock, 0-warp-exchange, host/device inline).
struct MtpTop2Result {
    float top1_val;
    int32_t top1_id;
    float top2_val;
    int32_t top2_id;
    bool has_top1;
    bool has_top2;
};

HERD_MTP_TOP2_HD inline bool mtp_top2_is_better(float cand_val, int32_t cand_id,
                                                float cur_val, int32_t cur_id) noexcept {
    if (std::isnan(cand_val)) return false;
    if (cand_val > cur_val) return true;
    if (cand_val == cur_val && cand_id < cur_id) return true;
    return false;
}

HERD_MTP_TOP2_HD inline MtpTop2Result mtp_top2_empty() noexcept {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    return MtpTop2Result{neg_inf, -1, neg_inf, -1, false, false};
}

HERD_MTP_TOP2_HD inline void mtp_top2_push(MtpTop2Result& acc,
                                           float cand_val,
                                           int32_t cand_id) noexcept {
    if (std::isnan(cand_val) || cand_id < 0) return;
    if (!acc.has_top1 || mtp_top2_is_better(cand_val, cand_id, acc.top1_val, acc.top1_id)) {
        if (acc.has_top1 && acc.top1_id != cand_id) {
            acc.top2_val = acc.top1_val;
            acc.top2_id = acc.top1_id;
            acc.has_top2 = true;
        }
        acc.top1_val = cand_val;
        acc.top1_id = cand_id;
        acc.has_top1 = true;
        return;
    }
    if (cand_id == acc.top1_id) return;
    if (!acc.has_top2 || mtp_top2_is_better(cand_val, cand_id, acc.top2_val, acc.top2_id)) {
        acc.top2_val = cand_val;
        acc.top2_id = cand_id;
        acc.has_top2 = true;
    }
}

HERD_MTP_TOP2_HD inline MtpTop2Result mtp_top2_merge(const MtpTop2Result& a,
                                                     const MtpTop2Result& b) noexcept {
    MtpTop2Result out = mtp_top2_empty();
    if (a.has_top1) mtp_top2_push(out, a.top1_val, a.top1_id);
    if (a.has_top2) mtp_top2_push(out, a.top2_val, a.top2_id);
    if (b.has_top1) mtp_top2_push(out, b.top1_val, b.top1_id);
    if (b.has_top2) mtp_top2_push(out, b.top2_val, b.top2_id);
    return out;
}

HERD_MTP_TOP2_HD inline MtpTop2Result mtp_top2_select(const float* vals,
                                                      int32_t n,
                                                      const int32_t* remap = nullptr,
                                                      int32_t remap_n = 0) noexcept {
    MtpTop2Result res = mtp_top2_empty();
    if (!vals || n <= 0) return res;
    for (int32_t i = 0; i < n; ++i) {
        int32_t mapped_id = i;
        if (remap) {
            if (i >= remap_n) continue;
            mapped_id = remap[i];
            if (mapped_id < 0) continue;
        }
        mtp_top2_push(res, vals[i], mapped_id);
    }
    return res;
}

// Anchor 2: RoPE position vs KV cache slot decoupling for parent = {-1, 0, 0}.
// Row 0 (root):     rope = base,     kv_slot = base
// Row 1 (sibling0): rope = base + 1, kv_slot = base + 1
// Row 2 (sibling1): rope = base + 1, kv_slot = base + 2
struct MtpTop2PosPair {
    int64_t rope_pos;
    int64_t kv_slot;
    bool valid;
};

HERD_MTP_TOP2_HD inline MtpTop2PosPair mtp_top2_pos_for_row(int row, int64_t base_pos) noexcept {
    if (base_pos < 0) return MtpTop2PosPair{-1, -1, false};
    switch (row) {
        case 0:
            return MtpTop2PosPair{base_pos, base_pos, true};
        case 1:
            return MtpTop2PosPair{base_pos + 1, base_pos + 1, true};
        case 2:
            return MtpTop2PosPair{base_pos + 1, base_pos + 2, true};
        default:
            return MtpTop2PosPair{-1, -1, false};
    }
}

HERD_MTP_TOP2_HD inline bool mtp_top2_compute_positions(int64_t base_pos,
                                                        int64_t rope_pos[kMtpTop2TreeNodes],
                                                        int64_t kv_slot[kMtpTop2TreeNodes]) noexcept {
    if (base_pos < 0 || !rope_pos || !kv_slot) return false;
    for (int r = 0; r < kMtpTop2TreeNodes; ++r) {
        const MtpTop2PosPair p = mtp_top2_pos_for_row(r, base_pos);
        if (!p.valid) return false;
        rope_pos[r] = p.rope_pos;
        kv_slot[r] = p.kv_slot;
    }
    return true;
}

// Anchor 3: QSA sibling attention mask for parent = {-1, 0, 0}.
// Row 0 attends to [0..base_pos].
// Row 1 attends to [0..base_pos] U {base_pos + 1}.
// Row 2 attends to [0..base_pos] U {base_pos + 2} (strictly excludes sibling base_pos + 1).
HERD_MTP_TOP2_HD inline bool mtp_top2_can_attend(int row,
                                                 int64_t key_slot,
                                                 int64_t base_pos) noexcept {
    if (base_pos < 0 || key_slot < 0) return false;
    switch (row) {
        case 0:
            return key_slot <= base_pos;
        case 1:
            return (key_slot <= base_pos) || (key_slot == base_pos + 1);
        case 2:
            return (key_slot <= base_pos) || (key_slot == base_pos + 2);
        default:
            return false;
    }
}

// Anchor 4: GDN linear-state branching contract for parent = {-1, 0, 0}.
// Row 0 starts from initial state and saves s_root.
// Row 1 and Row 2 both restore from s_root before stepping (zero sibling bleed).
enum class MtpTop2GdnStateSource : int {
    kInvalid = -1,
    kInitial = 0,
    kRootSnapshot = 1,
};

struct MtpTop2GdnBranchContract {
    MtpTop2GdnStateSource source;
    bool save_root_snapshot;
    bool restore_before_step;
};

HERD_MTP_TOP2_HD inline MtpTop2GdnStateSource mtp_top2_gdn_state_source(int row) noexcept {
    switch (row) {
        case 0:
            return MtpTop2GdnStateSource::kInitial;
        case 1:
        case 2:
            return MtpTop2GdnStateSource::kRootSnapshot;
        default:
            return MtpTop2GdnStateSource::kInvalid;
    }
}

HERD_MTP_TOP2_HD inline MtpTop2GdnBranchContract mtp_top2_gdn_branch_contract(int row) noexcept {
    switch (row) {
        case 0:
            return MtpTop2GdnBranchContract{MtpTop2GdnStateSource::kInitial, true, false};
        case 1:
        case 2:
            return MtpTop2GdnBranchContract{MtpTop2GdnStateSource::kRootSnapshot, false, true};
        default:
            return MtpTop2GdnBranchContract{MtpTop2GdnStateSource::kInvalid, false, false};
    }
}

}  // namespace herd::grouped_moe::mtp_top2
