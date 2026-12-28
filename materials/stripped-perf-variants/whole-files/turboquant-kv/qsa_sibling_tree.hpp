#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef HERD_QSA_SIBLING_TREE_HD
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSA_ARCH__)
#define HERD_QSA_SIBLING_TREE_HD __host__ __device__
#else
#define HERD_QSA_SIBLING_TREE_HD
#endif
#endif

namespace herd::qsa_fp16 {

// 1-Step Sibling-Tree MTP topology contract:
//   - rows == 3 (Top-2 sibling tree): parent = {-1, 0, 0}
//   - rows == 4 (Top-3 sibling tree): parent = {-1, 0, 0, 0}
inline constexpr int kQsaSiblingTreeMinRows = 3;
inline constexpr int kQsaSiblingTreeMaxRows = 4;

// Default OFF + fail-closed opt-in switch for QSA FP16 sibling-tree attention/prep/store.
// Accepted values: unset, "", "0" -> false; "1" -> true; anything else -> stderr + std::abort().
inline bool qsa_sibling_tree_env_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_SIBLING_TREE");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) {
            return false;
        }
        if (v[0] == '1' && v[1] == '\0') {
            return true;
        }
        std::fprintf(stderr,
                     "turboquant-kv: invalid HERD_MUSA_QSA_SIBLING_TREE='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return enabled;
}

HERD_QSA_SIBLING_TREE_HD inline bool qsa_sibling_tree_rows_valid(int rows) noexcept {
    return rows == 3 || rows == 4;
}

HERD_QSA_SIBLING_TREE_HD inline int qsa_sibling_tree_parent_for_row(int row, int rows) noexcept {
    if (!qsa_sibling_tree_rows_valid(rows) || row < 0 || row >= rows) {
        return -2;
    }
    return (row == 0) ? -1 : 0;
}

// Decoupled RoPE position (turn_pos) vs KV cache write slot (kv_slot):
//   - Row 0 (root):      rope_pos = base_turn,     kv_slot = base_pos
//   - Row r (1..rows-1): rope_pos = base_turn + 1, kv_slot = base_pos + r
struct QsaSiblingTreePos {
    int64_t rope_pos;
    int64_t kv_slot;
    bool valid;
};

HERD_QSA_SIBLING_TREE_HD inline QsaSiblingTreePos qsa_sibling_tree_pos_for_row(
    int row, int rows, int64_t base_pos, int64_t base_turn) noexcept {
    if (!qsa_sibling_tree_rows_valid(rows) || row < 0 || row >= rows ||
        base_pos < 0 || base_turn < 0) {
        return QsaSiblingTreePos{-1, -1, false};
    }
    if (row == 0) {
        return QsaSiblingTreePos{base_turn, base_pos, true};
    }
    return QsaSiblingTreePos{base_turn + 1, base_pos + int64_t(row), true};
}

// Sibling attention mask contract for 1-step sibling tree (rows == 3 or rows == 4):
//   - Row 0 attends to [0..base_pos]
//   - Row r (1 <= r < rows) attends to [0..base_pos] U {base_pos + r},
//     strictly masking out every other sibling slot base_pos + s (1 <= s < rows, s != r).
HERD_QSA_SIBLING_TREE_HD inline bool qsa_sibling_tree_can_attend(
    int row, int rows, int64_t key_slot, int64_t base_pos) noexcept {
    if (!qsa_sibling_tree_rows_valid(rows) || row < 0 || row >= rows ||
        base_pos < 0 || key_slot < 0) {
        return false;
    }
    if (row == 0) {
        return key_slot <= base_pos;
    }
    return (key_slot <= base_pos) || (key_slot == base_pos + int64_t(row));
}

}  // namespace herd::qsa_fp16
