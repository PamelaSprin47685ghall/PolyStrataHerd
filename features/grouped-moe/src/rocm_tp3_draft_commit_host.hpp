#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace herd::grouped_moe::tp3_dc {

enum class FlagParseStatus : uint8_t {
    kOff = 0,
    kOn = 1,
    kInvalid = 2,
};

inline constexpr const char* kEnvCommitGraph = "HERD_ROCM_TP3_COMMIT_GRAPH";
inline constexpr const char* kEnvDraftQsaPair = "HERD_ROCM_TP3_DRAFT_QSA_PAIR";
inline constexpr const char* kEnvDraftSkipDeadShared = "HERD_ROCM_TP3_DRAFT_SKIP_DEAD_SHARED";
inline constexpr const char* kEnvDraftParallelPrologue = "HERD_ROCM_TP3_DRAFT_PARALLEL_PROLOGUE";

inline FlagParseStatus parse_strict_bool_flag(const char* raw, bool default_on = true) noexcept {
    if (!raw || raw[0] == '\0') {
        return default_on ? FlagParseStatus::kOn : FlagParseStatus::kOff;
    }
    if (raw[0] == '0' && raw[1] == '\0') {
        return FlagParseStatus::kOff;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return FlagParseStatus::kOn;
    }
    return FlagParseStatus::kInvalid;
}

using FailClosedFn = void (*)(const char* env_name, const char* raw_val);

inline bool resolve_strict_bool_flag(const char* env_name, const char* raw,
                                     FailClosedFn on_invalid = nullptr,
                                     bool default_on = true) {
    const FlagParseStatus st = parse_strict_bool_flag(raw, default_on);
    if (st == FlagParseStatus::kOff) {
        return false;
    }
    if (st == FlagParseStatus::kOn) {
        return true;
    }
    if (on_invalid) {
        on_invalid(env_name ? env_name : "(null)", raw ? raw : "(null)");
        return false;
    }
    std::fprintf(stderr,
                 "[herd-sym-tp3] FATAL: invalid %s='%s' (expected unset, empty, '0', or '1')\n",
                 env_name ? env_name : "(null)", raw ? raw : "(null)");
    std::abort();
}

// ============================================================================
// DC-1: Graph-backed / Zero-H2D / Batched TP3 Commit Plan & Graph Key
// ============================================================================

inline constexpr int kCommitGraphNamespace = 0x53544333;  // 'STC3'

struct CommitSlotInput {
    int seq = -1;
    int kept = 0;
    int64_t p_start = -1;
    bool has_rec_state = true;
    bool has_hn = true;
};

struct CommitPlan {
    bool eligible = false;
    bool use_batched_hit_m2 = false;
    int hit_count = 0;
    int hit_slot_indices[2] = {-1, -1};
    int miss_count = 0;
    int miss_slot_indices[2] = {-1, -1};
    uint8_t pattern_mask = 0;
    int hit_cur_row_idx[2] = {-1, -1};
    int hit_r_row_idx[2] = {-1, -1};
    int hn_dst_r_row_idx[2] = {-1, -1};
    int64_t hit_pos[2] = {-1, -1};
    const char* reject_reason = nullptr;
};

inline CommitPlan plan_tp3_commit(const CommitSlotInput* slots, int m,
                                  bool cur_preserved_after_verify,
                                  bool block_layer_present,
                                  bool basinkv_on,
                                  bool df2_on) noexcept {
    CommitPlan plan{};
    if (!slots || (m != 1 && m != 2)) {
        plan.reject_reason = "invalid_slot_count";
        return plan;
    }
    if (basinkv_on || df2_on) {
        plan.reject_reason = "active_keep_hooks";
        return plan;
    }

    for (int i = 0; i < m; ++i) {
        const CommitSlotInput& s = slots[i];
        if (s.seq < 0) {
            plan.reject_reason = "invalid_seq";
            return plan;
        }
        if (s.p_start < 0) {
            plan.reject_reason = "invalid_p_start";
            return plan;
        }
        if (s.kept != 1 && s.kept != 2) {
            plan.reject_reason = "invalid_kept_value";
            return plan;
        }
        if (m == 2 && i == 1 && slots[0].seq == slots[1].seq) {
            plan.reject_reason = "duplicate_seq";
            return plan;
        }
        if (s.kept == 2) {
            const int h = plan.hit_count++;
            plan.hit_slot_indices[h] = i;
            plan.hit_cur_row_idx[h] = 2 * i + 1;
            plan.hit_r_row_idx[h] = 2 * i;
            plan.hit_pos[h] = s.p_start + 1;
            plan.hn_dst_r_row_idx[i] = 2 * i + 1;
            plan.pattern_mask = static_cast<uint8_t>(plan.pattern_mask | (1u << i));
        } else {
            const int ms = plan.miss_count++;
            plan.miss_slot_indices[ms] = i;
            plan.hn_dst_r_row_idx[i] = 2 * i;
        }
    }

    if (plan.hit_count > 0) {
        if (!cur_preserved_after_verify) {
            plan.reject_reason = "cur_not_preserved_after_verify";
            return plan;
        }
        if (!block_layer_present) {
            plan.reject_reason = "missing_block_layer";
            return plan;
        }
    }

    plan.use_batched_hit_m2 = (m == 2 && plan.hit_count == 2);
    plan.eligible = true;
    plan.reject_reason = nullptr;
    return plan;
}

inline void build_commit_graph_key(int rank, int m, uint8_t pattern_mask,
                                   const int* seqs, const int* head_keys,
                                   std::vector<int>& out_key) {
    out_key.clear();
    const int clamped_m = (m > 0) ? m : 0;
    const size_t need = static_cast<size_t>(4 + 2 * clamped_m);
    if (out_key.capacity() < need) {
        out_key.reserve(need);
    }
    out_key.push_back(kCommitGraphNamespace);
    out_key.push_back(rank);
    out_key.push_back(m);
    out_key.push_back(static_cast<int>(pattern_mask));
    for (int i = 0; i < clamped_m; ++i) {
        out_key.push_back(seqs ? seqs[i] : -1);
        out_key.push_back(head_keys ? head_keys[i] : -1);
    }
}

// ============================================================================
// DC-2: Draft Layer 40 QSA_PAIR Precheck & dkey Flag Isolation
// ============================================================================

inline constexpr int kDraftGraphNamespace = 0x53544433;  // 'STD3'
inline constexpr int kDraftKeyFlagQsaPair = 1 << 0;
inline constexpr int kDraftKeyFlagSkipDeadShared = 1 << 1;

struct DraftQsaPairQuery {
    int m = 0;
    bool graph_enabled = false;
    bool flag_enabled = false;
    bool qsa_topk_and_attend_ready = false;
    bool turboquant_active = false;
    bool all_three_ranks_ok = false;
    int64_t pos[2] = {-1, -1};
    int64_t turn[2] = {-1, -1};
    int seq[2] = {-1, -1};
    int64_t sparse_from = 2048;
    int64_t max_context = 4096;
};

struct DraftQsaPairDecision {
    bool eligible = false;
    const char* reject_reason = nullptr;
};

inline DraftQsaPairDecision check_draft_qsa_pair(const DraftQsaPairQuery& q) noexcept {
    if (!q.flag_enabled) {
        return {false, "flag_disabled"};
    }
    if (!q.graph_enabled) {
        return {false, "graph_disabled"};
    }
    if (q.m != 2) {
        return {false, "requires_two_slots"};
    }
    if (!q.qsa_topk_and_attend_ready) {
        return {false, "qsa_kernels_not_ready"};
    }
    if (q.turboquant_active) {
        return {false, "turboquant_active"};
    }
    if (!q.all_three_ranks_ok) {
        return {false, "rank_geometry_mismatch"};
    }
    if (q.seq[0] < 0 || q.seq[1] < 0 || q.seq[0] == q.seq[1]) {
        return {false, "invalid_or_duplicate_seq"};
    }
    if (q.sparse_from <= 0 || q.max_context <= q.sparse_from) {
        return {false, "invalid_context_bounds"};
    }
    for (int i = 0; i < 2; ++i) {
        if (q.pos[i] < 0 || q.turn[i] < 0) {
            return {false, "negative_pos_or_turn"};
        }
        if (q.pos[i] < q.sparse_from) {
            return {false, "dense_or_mixed_slot_rejected"};
        }
        if (q.pos[i] >= q.max_context) {
            return {false, "pos_out_of_context"};
        }
    }
    return {true, nullptr};
}

inline void build_draft_graph_key(int m, int dr, int dkey_flags, bool include_at,
                                  const int* seqs, const int64_t* pos_arr,
                                  const int* head_keys, std::vector<int>& out_key) {
    out_key.clear();
    const int clamped_m = (m > 0) ? m : 0;
    const size_t need = static_cast<size_t>(8 + 3 * clamped_m);
    if (out_key.capacity() < need) {
        out_key.reserve(need);
    }
    out_key.push_back(kDraftGraphNamespace);
    out_key.push_back(m);
    out_key.push_back(dr);
    if (dkey_flags != 0) {
        // Explicit namespace tag prevents collision with legacy 0-flag STD3 keys.
        out_key.push_back(0x464C4700 | (dkey_flags & 0xFF));
    }
    for (int i = 0; i < clamped_m; ++i) {
        out_key.push_back(seqs ? seqs[i] : -1);
        if (include_at) {
            out_key.push_back(pos_arr ? static_cast<int>(pos_arr[i]) : -1);
        }
        out_key.push_back(head_keys ? head_keys[i] : -1);
    }
}

// ============================================================================
// DC-3a: Draft Dead Shared Expert Skip + Mandatory fo_ Zeroing Guard
// ============================================================================

struct DraftSharedDecision {
    bool skip_shared_kernels = false;
    bool must_zero_fo = false;
};

inline DraftSharedDecision decide_draft_shared(int rank, bool flag_enabled,
                                               bool rank_runs_shared) noexcept {
    if (rank < 0 || rank >= 3 || !flag_enabled || rank_runs_shared) {
        return {false, false};
    }
    // Skipping moe_shared without zeroing fo_ would leak stale buffers into
    // sym_tp3_moe_sum_local_skip_neg and AllReduce.
    return {true, true};
}

}  // namespace herd::grouped_moe::tp3_dc
