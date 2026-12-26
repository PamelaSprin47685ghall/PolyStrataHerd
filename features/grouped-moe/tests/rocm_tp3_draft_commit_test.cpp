// Pure-CPU C++20 adversarial test suite for ROCm TP3 Draft + Commit host contracts (T239).
// Directly includes ../src/rocm_tp3_draft_commit_host.hpp with zero GPU/HIP dependency.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       features/grouped-moe/tests/rocm_tp3_draft_commit_test.cpp
//       -o /tmp/rocm_tp3_draft_commit_test && /tmp/rocm_tp3_draft_commit_test

#include "../src/rocm_tp3_draft_commit_host.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

namespace tp3_dc = herd::grouped_moe::tp3_dc;

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// ============================================================================
// Axis 1: 5 new env flags default OFF + strict fail-closed matrix
// ============================================================================

struct InvalidReport {
    int count = 0;
    std::string last_env;
    std::string last_raw;
};

InvalidReport g_invalid_report{};

void record_invalid_flag(const char* env_name, const char* raw_val) {
    ++g_invalid_report.count;
    g_invalid_report.last_env = env_name ? env_name : "(null)";
    g_invalid_report.last_raw = raw_val ? raw_val : "(null)";
}

bool verify_abort_on_invalid_flag(const char* env_name, const char* raw_val) {
    const pid_t pid = ::fork();
    if (pid < 0) {
        return false;
    }
    if (pid == 0) {
        // Silence expected FATAL stderr in child so test output stays clean.
        std::FILE* devnull = std::freopen("/dev/null", "w", stderr);
        (void)devnull;
        (void)tp3_dc::resolve_strict_bool_flag(env_name, raw_val, nullptr);
        ::_exit(0);
    }
    int status = 0;
    if (::waitpid(pid, &status, 0) < 0) {
        return false;
    }
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

void test_axis1_flags_default_off_and_fail_closed() {
    const char* kFlags[5] = {
        tp3_dc::kEnvCommitGraph,
        tp3_dc::kEnvDraftQsaPair,
        tp3_dc::kEnvDraftSkipDeadShared,
        tp3_dc::kEnvDraftParallelPrologue,
        tp3_dc::kEnvMissRollbackAuxStream,
    };

    CHECK(std::strcmp(kFlags[0], "HERD_ROCM_TP3_COMMIT_GRAPH") == 0);
    CHECK(std::strcmp(kFlags[1], "HERD_ROCM_TP3_DRAFT_QSA_PAIR") == 0);
    CHECK(std::strcmp(kFlags[2], "HERD_ROCM_TP3_DRAFT_SKIP_DEAD_SHARED") == 0);
    CHECK(std::strcmp(kFlags[3], "HERD_ROCM_TP3_DRAFT_PARALLEL_PROLOGUE") == 0);
    CHECK(std::strcmp(kFlags[4], "HERD_ROCM_TP3_MISS_ROLLBACK_AUX_STREAM") == 0);

    struct FlagCase {
        const char* raw;
        tp3_dc::FlagParseStatus expected;
        bool expect_invalid;
    };

    const FlagCase kCases[] = {
        {nullptr, tp3_dc::FlagParseStatus::kOff, false},
        {"", tp3_dc::FlagParseStatus::kOff, false},
        {"0", tp3_dc::FlagParseStatus::kOff, false},
        {"1", tp3_dc::FlagParseStatus::kOn, false},
        {"2", tp3_dc::FlagParseStatus::kInvalid, true},
        {"-1", tp3_dc::FlagParseStatus::kInvalid, true},
        {"true", tp3_dc::FlagParseStatus::kInvalid, true},
        {"false", tp3_dc::FlagParseStatus::kInvalid, true},
        {"01", tp3_dc::FlagParseStatus::kInvalid, true},
        {"1 ", tp3_dc::FlagParseStatus::kInvalid, true},
        {" 1", tp3_dc::FlagParseStatus::kInvalid, true},
        {"0 ", tp3_dc::FlagParseStatus::kInvalid, true},
        {"on", tp3_dc::FlagParseStatus::kInvalid, true},
        {"yes", tp3_dc::FlagParseStatus::kInvalid, true},
    };

    for (const char* name : kFlags) {
        for (const FlagCase& tc : kCases) {
            const tp3_dc::FlagParseStatus st = tp3_dc::parse_strict_bool_flag(tc.raw);
            CHECK(st == tc.expected);

            g_invalid_report = {};
            const bool resolved =
                tp3_dc::resolve_strict_bool_flag(name, tc.raw, &record_invalid_flag);
            if (tc.expect_invalid) {
                CHECK(!resolved);
                CHECK(g_invalid_report.count == 1);
                CHECK(g_invalid_report.last_env == name);
                CHECK(g_invalid_report.last_raw == (tc.raw ? tc.raw : "(null)"));
            } else {
                CHECK(g_invalid_report.count == 0);
                CHECK(resolved == (tc.expected == tp3_dc::FlagParseStatus::kOn));
            }
        }
    }

    // Verify default fail-closed (on_invalid == nullptr) aborts on invalid value.
    CHECK(verify_abort_on_invalid_flag(tp3_dc::kEnvCommitGraph, "2"));
    CHECK(verify_abort_on_invalid_flag(tp3_dc::kEnvDraftQsaPair, "true"));
}

// ============================================================================
// Axis 2: DC-1 Commit Graph Planner full matrix + residual row indices + key isolation
// ============================================================================

void test_axis2_dc1_commit_graph_planner() {
    // 2.1: m=2 all 4 (kept0, kept1) in {1,2} x {1,2} combinations.
    const int kPairs[4][2] = {{1, 1}, {1, 2}, {2, 1}, {2, 2}};
    for (int idx = 0; idx < 4; ++idx) {
        const int k0 = kPairs[idx][0];
        const int k1 = kPairs[idx][1];
        const tp3_dc::CommitSlotInput slots[2] = {
            {0, k0, 2046, true, true},
            {1, k1, 2050, true, true},
        };

        for (bool aux : {false, true}) {
            const auto plan = tp3_dc::plan_tp3_commit(
                slots, 2,
                /*cur_preserved_after_verify=*/true,
                /*block_layer_present=*/true,
                /*basinkv_on=*/false,
                /*df2_on=*/false,
                /*aux_stream_miss_rollback=*/aux);

            const int expect_hits = (k0 == 2 ? 1 : 0) + (k1 == 2 ? 1 : 0);
            const int expect_misses = 2 - expect_hits;
            const uint8_t expect_mask =
                static_cast<uint8_t>((k0 == 2 ? 1u : 0u) | (k1 == 2 ? 2u : 0u));

            CHECK(plan.eligible);
            CHECK(plan.reject_reason == nullptr);
            CHECK(plan.hit_count == expect_hits);
            CHECK(plan.miss_count == expect_misses);
            CHECK(plan.pattern_mask == expect_mask);
            CHECK(plan.use_batched_hit_m2 == (k0 == 2 && k1 == 2));
            CHECK(plan.use_aux_stream_for_miss_state == (aux && expect_misses > 0));

            // Residual row reuse & hn_dst_r_row_idx invariants.
            CHECK(plan.hn_dst_r_row_idx[0] == (k0 == 2 ? 1 : 0));
            CHECK(plan.hn_dst_r_row_idx[1] == (k1 == 2 ? 3 : 2));

            int h_pos = 0;
            int m_pos = 0;
            for (int i = 0; i < 2; ++i) {
                if (slots[i].kept == 2) {
                    CHECK(plan.hit_slot_indices[h_pos] == i);
                    CHECK(plan.hit_cur_row_idx[h_pos] == 2 * i + 1);
                    CHECK(plan.hit_r_row_idx[h_pos] == 2 * i);
                    CHECK(plan.hit_pos[h_pos] == slots[i].p_start + 1);
                    ++h_pos;
                } else {
                    CHECK(plan.miss_slot_indices[m_pos] == i);
                    ++m_pos;
                }
            }
            CHECK(h_pos == expect_hits);
            CHECK(m_pos == expect_misses);
        }
    }

    // 2.2: m=1 tail combinations (kept=1, kept=2).
    for (int k0 : {1, 2}) {
        const tp3_dc::CommitSlotInput slot[1] = {{0, k0, 3000, true, true}};
        for (bool aux : {false, true}) {
            const auto plan = tp3_dc::plan_tp3_commit(slot, 1, true, true, false, false, aux);
            CHECK(plan.eligible);
            CHECK(!plan.use_batched_hit_m2);
            CHECK(plan.hit_count == (k0 == 2 ? 1 : 0));
            CHECK(plan.miss_count == (k0 == 1 ? 1 : 0));
            CHECK(plan.pattern_mask == static_cast<uint8_t>(k0 == 2 ? 1u : 0u));
            CHECK(plan.hn_dst_r_row_idx[0] == (k0 == 2 ? 1 : 0));
            CHECK(plan.use_aux_stream_for_miss_state == (aux && k0 == 1));
            if (k0 == 2) {
                CHECK(plan.hit_slot_indices[0] == 0);
                CHECK(plan.hit_cur_row_idx[0] == 1);
                CHECK(plan.hit_r_row_idx[0] == 0);
                CHECK(plan.hit_pos[0] == 3001);
            } else {
                CHECK(plan.miss_slot_indices[0] == 0);
            }
        }
    }

    // 2.3: All-miss with cur_preserved_after_verify=false or block_layer_present=false is allowed.
    {
        const tp3_dc::CommitSlotInput all_miss[2] = {
            {0, 1, 100, true, true},
            {1, 1, 200, true, true},
        };
        const auto p1 = tp3_dc::plan_tp3_commit(all_miss, 2, false, true, false, false, true);
        const auto p2 = tp3_dc::plan_tp3_commit(all_miss, 2, true, false, false, false, true);
        CHECK(p1.eligible && p1.hit_count == 0 && p1.miss_count == 2);
        CHECK(p2.eligible && p2.hit_count == 0 && p2.miss_count == 2);
    }

    // 2.4: Destructive negative cases.
    {
        const tp3_dc::CommitSlotInput ok2[2] = {
            {0, 2, 2048, true, true},
            {1, 2, 2049, true, true},
        };
        // Null slots / invalid m
        CHECK(!tp3_dc::plan_tp3_commit(nullptr, 2, true, true, false, false, false).eligible);
        CHECK(!tp3_dc::plan_tp3_commit(ok2, 0, true, true, false, false, false).eligible);
        CHECK(!tp3_dc::plan_tp3_commit(ok2, -1, true, true, false, false, false).eligible);
        CHECK(!tp3_dc::plan_tp3_commit(ok2, 3, true, true, false, false, false).eligible);

        // Active keep hooks (basinkv / df2)
        CHECK(!tp3_dc::plan_tp3_commit(ok2, 2, true, true, true, false, false).eligible);
        CHECK(!tp3_dc::plan_tp3_commit(ok2, 2, true, true, false, true, false).eligible);

        // Hit requires cur_preserved_after_verify and block_layer_present
        CHECK(!tp3_dc::plan_tp3_commit(ok2, 2, false, true, false, false, false).eligible);
        CHECK(!tp3_dc::plan_tp3_commit(ok2, 2, true, false, false, false, false).eligible);

        // Single hit also requires cur_preserved_after_verify and block_layer_present
        const tp3_dc::CommitSlotInput one_hit[2] = {
            {0, 1, 2048, true, true},
            {1, 2, 2049, true, true},
        };
        CHECK(!tp3_dc::plan_tp3_commit(one_hit, 2, false, true, false, false, false).eligible);
        CHECK(!tp3_dc::plan_tp3_commit(one_hit, 2, true, false, false, false, false).eligible);

        // Invalid seq, duplicate seq, invalid p_start, invalid kept
        const tp3_dc::CommitSlotInput bad_seq[2] = {{-1, 2, 10, true, true}, {1, 2, 10, true, true}};
        const tp3_dc::CommitSlotInput dup_seq[2] = {{3, 2, 10, true, true}, {3, 1, 10, true, true}};
        const tp3_dc::CommitSlotInput bad_pos[2] = {{0, 2, -1, true, true}, {1, 1, 10, true, true}};
        CHECK(!tp3_dc::plan_tp3_commit(bad_seq, 2, true, true, false, false, false).eligible);
        CHECK(!tp3_dc::plan_tp3_commit(dup_seq, 2, true, true, false, false, false).eligible);
        CHECK(!tp3_dc::plan_tp3_commit(bad_pos, 2, true, true, false, false, false).eligible);

        for (int bad_k : {-1, 0, 3, 4}) {
            const tp3_dc::CommitSlotInput bk0[2] = {{0, bad_k, 10, true, true}, {1, 1, 10, true, true}};
            const tp3_dc::CommitSlotInput bk1[2] = {{0, 1, 10, true, true}, {1, bad_k, 10, true, true}};
            CHECK(!tp3_dc::plan_tp3_commit(bk0, 2, true, true, false, false, false).eligible);
            CHECK(!tp3_dc::plan_tp3_commit(bk1, 2, true, true, false, false, false).eligible);
        }
    }

    // 2.5: build_commit_graph_key collision resistance across rank, m, pattern_mask,
    //      seqs, head_keys (crossing 2048 dense->sparse boundary), and aux_miss_split.
    {
        std::set<std::vector<int>> seen_keys;
        int expected_total = 0;

        // m=2 across rank in {0,1,2}, mask in 0..3, aux in {false,true}, head_keys across 2048 boundary
        const int head_pairs[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        const int seq_pairs[2][2] = {{0, 1}, {1, 0}};
        std::vector<int> key = {999, 888, 777};  // dirty initial contents to test clear()

        for (int rank = 0; rank < 3; ++rank) {
            for (uint8_t mask = 0; mask < 4; ++mask) {
                for (bool aux : {false, true}) {
                    for (const auto& sp : seq_pairs) {
                        for (const auto& hp : head_pairs) {
                            tp3_dc::build_commit_graph_key(rank, 2, mask, sp, hp, aux, key);
                            CHECK(!key.empty() && key[0] == tp3_dc::kCommitGraphNamespace);
                            CHECK(key.size() == 9u);
                            const bool inserted = seen_keys.insert(key).second;
                            CHECK(inserted);
                            ++expected_total;
                        }
                    }
                }
            }
        }
        // Also m=1 keys must never collide with m=2 keys.
        for (int rank = 0; rank < 3; ++rank) {
            for (uint8_t mask = 0; mask < 2; ++mask) {
                for (bool aux : {false, true}) {
                    for (int s0 : {0, 1}) {
                        for (int h0 : {0, 1}) {
                            tp3_dc::build_commit_graph_key(rank, 1, mask, &s0, &h0, aux, key);
                            CHECK(key.size() == 7u);
                            CHECK(seen_keys.insert(key).second);
                            ++expected_total;
                        }
                    }
                }
            }
        }
        CHECK(static_cast<int>(seen_keys.size()) == expected_total);

        // Determinism check.
        const int s[2] = {0, 1};
        const int h[2] = {0, 1};
        std::vector<int> k_a{1, 2, 3}, k_b;
        tp3_dc::build_commit_graph_key(2, 2, 0b11, s, h, true, k_a);
        tp3_dc::build_commit_graph_key(2, 2, 0b11, s, h, true, k_b);
        CHECK(k_a == k_b);
    }
}

// ============================================================================
// Axis 3: DC-2 Draft Layer 40 QSA_PAIR combinatorial matrix + dkey isolation
// ============================================================================

tp3_dc::DraftQsaPairQuery make_valid_draft_qsa_query() {
    tp3_dc::DraftQsaPairQuery q{};
    q.m = 2;
    q.graph_enabled = true;
    q.flag_enabled = true;
    q.qsa_topk_and_attend_ready = true;
    q.turboquant_active = false;
    q.all_three_ranks_ok = true;
    q.pos[0] = 2048;
    q.pos[1] = 2048;
    q.turn[0] = 10;
    q.turn[1] = 12;
    q.seq[0] = 0;
    q.seq[1] = 1;
    q.sparse_from = 2048;
    q.max_context = 4096;
    return q;
}

void test_axis3_dc2_draft_qsa_pair() {
    // 3.1: Valid boundary cases.
    {
        auto q = make_valid_draft_qsa_query();
        const auto d = tp3_dc::check_draft_qsa_pair(q);
        CHECK(d.eligible && d.reject_reason == nullptr);

        q.pos[0] = 2048;
        q.pos[1] = 4095;
        CHECK(tp3_dc::check_draft_qsa_pair(q).eligible);

        q.pos[0] = 4095;
        q.pos[1] = 2048;
        q.turn[0] = 0;
        q.turn[1] = 0;
        CHECK(tp3_dc::check_draft_qsa_pair(q).eligible);
    }

    // 3.2: Dense / mixed (2047 vs 2048) and out-of-context (4096) rejection.
    {
        const int64_t kBadPosPairs[][2] = {
            {2047, 2047},  // both dense
            {2047, 2048},  // dense + sparse mixed
            {2048, 2047},  // sparse + dense mixed
            {0, 2048},
            {2048, 0},
            {-1, 2048},
            {2048, -1},
            {4096, 2048},  // at max_context
            {2048, 4096},
            {5000, 5000},
        };
        for (const auto& pp : kBadPosPairs) {
            auto q = make_valid_draft_qsa_query();
            q.pos[0] = pp[0];
            q.pos[1] = pp[1];
            const auto d = tp3_dc::check_draft_qsa_pair(q);
            CHECK(!d.eligible && d.reject_reason != nullptr);
        }
    }

    // 3.3: Single-factor gate rejections.
    {
        auto q = make_valid_draft_qsa_query();
        q.flag_enabled = false;
        CHECK(!tp3_dc::check_draft_qsa_pair(q).eligible);

        q = make_valid_draft_qsa_query();
        q.graph_enabled = false;
        CHECK(!tp3_dc::check_draft_qsa_pair(q).eligible);

        for (int bad_m : {-1, 0, 1, 3}) {
            q = make_valid_draft_qsa_query();
            q.m = bad_m;
            CHECK(!tp3_dc::check_draft_qsa_pair(q).eligible);
        }

        q = make_valid_draft_qsa_query();
        q.qsa_topk_and_attend_ready = false;
        CHECK(!tp3_dc::check_draft_qsa_pair(q).eligible);

        q = make_valid_draft_qsa_query();
        q.turboquant_active = true;
        CHECK(!tp3_dc::check_draft_qsa_pair(q).eligible);

        q = make_valid_draft_qsa_query();
        q.all_three_ranks_ok = false;
        CHECK(!tp3_dc::check_draft_qsa_pair(q).eligible);

        // Duplicate or negative seq
        const int kBadSeqs[][2] = {{0, 0}, {1, 1}, {-1, 1}, {0, -1}};
        for (const auto& sp : kBadSeqs) {
            q = make_valid_draft_qsa_query();
            q.seq[0] = sp[0];
            q.seq[1] = sp[1];
            CHECK(!tp3_dc::check_draft_qsa_pair(q).eligible);
        }

        // Negative turn
        q = make_valid_draft_qsa_query();
        q.turn[0] = -1;
        CHECK(!tp3_dc::check_draft_qsa_pair(q).eligible);
        q = make_valid_draft_qsa_query();
        q.turn[1] = -1;
        CHECK(!tp3_dc::check_draft_qsa_pair(q).eligible);

        // Invalid context bounds
        q = make_valid_draft_qsa_query();
        q.sparse_from = 0;
        CHECK(!tp3_dc::check_draft_qsa_pair(q).eligible);
        q = make_valid_draft_qsa_query();
        q.max_context = 2048;  // max_context <= sparse_from
        CHECK(!tp3_dc::check_draft_qsa_pair(q).eligible);
    }

    // 3.4: build_draft_graph_key dkey bit isolation + legacy 0-flag non-collision + namespace isolation.
    {
        const int seqs[2] = {0, 1};
        const int64_t pos_dense[2] = {2047, 2048};
        const int64_t pos_sparse[2] = {2048, 2048};
        const int hk_mixed[2] = {0, 1};
        const int hk_sparse[2] = {1, 1};

        const int kFlagCombos[4] = {
            0,
            tp3_dc::kDraftKeyFlagQsaPair,
            tp3_dc::kDraftKeyFlagSkipDeadShared,
            tp3_dc::kDraftKeyFlagQsaPair | tp3_dc::kDraftKeyFlagSkipDeadShared,
        };

        std::set<std::vector<int>> keys;
        int expected = 0;
        for (int flags : kFlagCombos) {
            for (bool include_at : {false, true}) {
                std::vector<int> k1, k2;
                tp3_dc::build_draft_graph_key(2, 1, flags, include_at, seqs, pos_dense, hk_mixed, k1);
                tp3_dc::build_draft_graph_key(2, 1, flags, include_at, seqs, pos_sparse, hk_sparse, k2);
                CHECK(!k1.empty() && k1[0] == tp3_dc::kDraftGraphNamespace);
                CHECK(keys.insert(k1).second);
                CHECK(keys.insert(k2).second);
                expected += 2;
            }
        }
        CHECK(static_cast<int>(keys.size()) == expected);

        // Adversarial collision test: legacy 0-flag key whose seqs[0] equals the flag tag word
        // must still NOT collide with a flagged key.
        const int adv_seqs[2] = {0x464C4700 | tp3_dc::kDraftKeyFlagQsaPair, 1};
        std::vector<int> k_legacy_adv, k_flagged;
        tp3_dc::build_draft_graph_key(2, 1, 0, false, adv_seqs, pos_sparse, hk_sparse, k_legacy_adv);
        tp3_dc::build_draft_graph_key(2, 1, tp3_dc::kDraftKeyFlagQsaPair, false, seqs, pos_sparse, hk_sparse, k_flagged);
        CHECK(k_legacy_adv != k_flagged);
        CHECK(k_legacy_adv.size() + 1u == k_flagged.size());

        // Commit vs Draft graph key namespace must never collide.
        std::vector<int> k_commit, k_draft;
        tp3_dc::build_commit_graph_key(0, 2, 0b11, seqs, hk_sparse, false, k_commit);
        tp3_dc::build_draft_graph_key(2, 1, 0, false, seqs, pos_sparse, hk_sparse, k_draft);
        CHECK(k_commit != k_draft);
        CHECK(tp3_dc::kCommitGraphNamespace != tp3_dc::kDraftGraphNamespace);
    }
}

// ============================================================================
// Axis 4: DC-3a Draft Rank2 Dead Shared Guard + fo_ Poison Zeroing 0-ULP Proof
// ============================================================================

void test_axis4_dc3a_dead_shared_guard_and_zero_ulp() {
    // 4.1: Exhaustive truth table over rank x flag_enabled x rank_runs_shared.
    for (int rank : {-1, 0, 1, 2, 3}) {
        for (bool flag : {false, true}) {
            for (bool runs_shared : {false, true}) {
                const auto dec = tp3_dc::decide_draft_shared(rank, flag, runs_shared);
                const bool valid_rank = (rank >= 0 && rank < 3);
                const bool expect_skip = valid_rank && flag && !runs_shared;
                CHECK(dec.skip_shared_kernels == expect_skip);
                CHECK(dec.must_zero_fo == expect_skip);
                // Poka-Yoke invariant: never skip shared kernels without zeroing fo_.
                CHECK(!dec.skip_shared_kernels || dec.must_zero_fo);
            }
        }
    }

    // 4.2: 0-ULP bitwise proof with poisoned fo_ (NaN, +/-Inf, 1e9, -1e9, subnormal).
    constexpr size_t kDim = 16;
    const float routed_r0[kDim] = {
        1.25f, -0.5f, 0.125f, 3.0f, -2.5f, 0.0f, 4.75f, -1.125f,
        0.0625f, 2.25f, -3.5f, 1.5f, -0.75f, 0.5f, 6.0f, -0.25f,
    };
    const float routed_r1[kDim] = {
        -0.75f, 1.5f, 0.25f, -1.0f, 0.5f, 2.0f, -0.75f, 0.125f,
        1.0f, -0.25f, 0.5f, -0.5f, 1.75f, -1.5f, -2.0f, 0.75f,
    };
    const float routed_r2[kDim] = {
        0.5f, -1.0f, 0.625f, 0.25f, 1.0f, -2.0f, 0.0f, 1.0f,
        -0.0625f, 0.5f, 3.0f, -1.0f, 0.25f, 1.0f, -4.0f, -0.5f,
    };
    const float shared_r0[kDim] = {
        0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f,
        0.9f, -1.0f, 1.1f, -1.2f, 1.3f, -1.4f, 1.5f, -1.6f,
    };
    const float shared_r1[kDim] = {
        -0.05f, 0.15f, -0.25f, 0.35f, -0.45f, 0.55f, -0.65f, 0.75f,
        -0.85f, 0.95f, -1.05f, 1.15f, -1.25f, 1.35f, -1.45f, 1.55f,
    };

    // Baseline: rank2 runs dead shared kernel which produces exact +0.0f in fo_.
    std::vector<float> baseline_out(kDim, 0.0f);
    for (size_t i = 0; i < kDim; ++i) {
        const float p0 = routed_r0[i] + shared_r0[i];
        const float p1 = routed_r1[i] + shared_r1[i];
        const float p2 = routed_r2[i] + 0.0f;
        baseline_out[i] = (p0 + p1) + p2;
    }

    // Poisoned fo_ buffer on rank 2.
    std::vector<float> fo_r2(kDim);
    fo_r2[0] = std::numeric_limits<float>::quiet_NaN();
    fo_r2[1] = std::numeric_limits<float>::infinity();
    fo_r2[2] = -std::numeric_limits<float>::infinity();
    fo_r2[3] = 1e9f;
    fo_r2[4] = -1e9f;
    fo_r2[5] = std::numeric_limits<float>::denorm_min();
    for (size_t i = 6; i < kDim; ++i) {
        fo_r2[i] = (i % 2 == 0) ? 1e9f : std::numeric_limits<float>::quiet_NaN();
    }

    // Counterfactual without zeroing must corrupt output.
    std::vector<float> unzeroed_out(kDim, 0.0f);
    for (size_t i = 0; i < kDim; ++i) {
        const float p0 = routed_r0[i] + shared_r0[i];
        const float p1 = routed_r1[i] + shared_r1[i];
        const float p2 = routed_r2[i] + fo_r2[i];
        unzeroed_out[i] = (p0 + p1) + p2;
    }
    CHECK(std::isnan(unzeroed_out[0]));
    CHECK(std::isinf(unzeroed_out[1]));
    CHECK(std::memcmp(baseline_out.data(), unzeroed_out.data(), kDim * sizeof(float)) != 0);

    // Guarded path on rank 2 (runs_shared == false, flag == true).
    const auto r2_dec = tp3_dc::decide_draft_shared(2, true, false);
    CHECK(r2_dec.skip_shared_kernels && r2_dec.must_zero_fo);
    if (r2_dec.must_zero_fo) {
        std::memset(fo_r2.data(), 0, fo_r2.size() * sizeof(float));
    }

    std::vector<float> guarded_out(kDim, 0.0f);
    for (size_t i = 0; i < kDim; ++i) {
        const float p0 = routed_r0[i] + shared_r0[i];
        const float p1 = routed_r1[i] + shared_r1[i];
        const float p2 = routed_r2[i] + fo_r2[i];
        guarded_out[i] = (p0 + p1) + p2;
    }
    CHECK(std::memcmp(baseline_out.data(), guarded_out.data(), kDim * sizeof(float)) == 0);
}

// ============================================================================
// Axis 5: DC-4c Aux Stream Miss GDN Rollback Poka-Yoke State Machine + RAII
// ============================================================================

struct DrainLog {
    std::vector<std::pair<int, uint64_t>> events;
};

void record_drain(int rank, uint64_t token, void* ctx) {
    auto* log = static_cast<DrainLog*>(ctx);
    log->events.emplace_back(rank, token);
}

void test_axis5_dc4c_aux_rollback_state_machine() {
    tp3_dc::AuxRollbackFenceTracker tracker;

    // 5.1: 20-beat alternating traversal (hit-only, partial-rank miss, all-rank miss).
    for (uint64_t beat = 1; beat <= 20; ++beat) {
        const uint32_t mask = static_cast<uint32_t>((beat % 4 == 0) ? 0u : ((beat % 7) + 1u)) & 0x7u;
        for (int r = 0; r < 3; ++r) {
            CHECK(!tracker.has_pending(r));
            CHECK(tracker.pending_event_token(r) == 0);
            CHECK(tracker.assert_safe_to_touch_state_or_snap(r) == tp3_dc::RollbackHazard::kNone);
            CHECK(tracker.assert_safe_to_overwrite_snap(r) == tp3_dc::RollbackHazard::kNone);
        }

        for (int r = 0; r < 3; ++r) {
            if ((mask & (1u << r)) != 0u) {
                const uint64_t tok = beat * 100u + static_cast<uint64_t>(r + 1);
                CHECK(tracker.issue_miss_state_copy(r, beat, tok) == tp3_dc::RollbackHazard::kNone);
                CHECK(tracker.has_pending(r));
                CHECK(tracker.pending_event_token(r) == tok);
                // Hazards must trigger while pending.
                CHECK(tracker.assert_safe_to_touch_state_or_snap(r) ==
                      tp3_dc::RollbackHazard::kMissingWaitBeforeVerify);
                CHECK(tracker.assert_safe_to_overwrite_snap(r) ==
                      tp3_dc::RollbackHazard::kSnapOverwriteWhilePending);
                // Double issue without drain must be rejected without clobbering original token.
                CHECK(tracker.issue_miss_state_copy(r, beat, tok + 999u) ==
                      tp3_dc::RollbackHazard::kDoubleIssueWithoutDrain);
                CHECK(tracker.pending_event_token(r) == tok);
            } else {
                // Unaffected rank remains safe (cross-rank isolation).
                CHECK(!tracker.has_pending(r));
                CHECK(tracker.assert_safe_to_touch_state_or_snap(r) == tp3_dc::RollbackHazard::kNone);
                CHECK(tracker.assert_safe_to_overwrite_snap(r) == tp3_dc::RollbackHazard::kNone);
            }
        }

        // Consume wait before next verify.
        for (int r = 0; r < 3; ++r) {
            uint64_t consumed = 0xDEADBEEFu;
            CHECK(tracker.consume_wait_before_verify(r, &consumed) == tp3_dc::RollbackHazard::kNone);
            if ((mask & (1u << r)) != 0u) {
                CHECK(consumed == beat * 100u + static_cast<uint64_t>(r + 1));
            } else {
                CHECK(consumed == 0u);
            }
            CHECK(!tracker.has_pending(r));
            CHECK(tracker.assert_safe_to_touch_state_or_snap(r) == tp3_dc::RollbackHazard::kNone);
            CHECK(tracker.assert_safe_to_overwrite_snap(r) == tp3_dc::RollbackHazard::kNone);
        }
    }

    // 5.2: Invalid rank negative checks.
    for (int bad_r : {-1, 3, 99}) {
        uint64_t out_tok = 42u;
        CHECK(tracker.issue_miss_state_copy(bad_r, 1, 1) == tp3_dc::RollbackHazard::kInvalidRank);
        CHECK(!tracker.has_pending(bad_r));
        CHECK(tracker.pending_event_token(bad_r) == 0u);
        CHECK(tracker.consume_wait_before_verify(bad_r, &out_tok) == tp3_dc::RollbackHazard::kInvalidRank);
        CHECK(out_tok == 0u);
        CHECK(tracker.assert_safe_to_touch_state_or_snap(bad_r) == tp3_dc::RollbackHazard::kInvalidRank);
        CHECK(tracker.assert_safe_to_overwrite_snap(bad_r) == tp3_dc::RollbackHazard::kInvalidRank);
    }

    // 5.3: RAII ScopedVerifyRollbackDrain across normal exit, early return, and exception unwind.
    // (a) Normal exit: drains both pre-existing pending on ctor and newly issued pending on dtor.
    {
        tracker.reset();
        DrainLog log;
        CHECK(tracker.issue_miss_state_copy(0, 10, 1001) == tp3_dc::RollbackHazard::kNone);
        CHECK(tracker.issue_miss_state_copy(2, 10, 1003) == tp3_dc::RollbackHazard::kNone);
        {
            tp3_dc::ScopedVerifyRollbackDrain guard(tracker, &record_drain, &log);
            // Ctor must have drained ranks 0 and 2 immediately.
            CHECK(!tracker.has_pending(0));
            CHECK(!tracker.has_pending(2));
            CHECK(log.events.size() == 2u);
            CHECK(log.events[0].first == 0 && log.events[0].second == 1001u);
            CHECK(log.events[1].first == 2 && log.events[1].second == 1003u);

            // Issue new pending inside scope; dtor must drain it on normal exit.
            CHECK(tracker.issue_miss_state_copy(1, 11, 2002) == tp3_dc::RollbackHazard::kNone);
        }
        CHECK(!tracker.has_pending(1));
        CHECK(log.events.size() == 3u);
        CHECK(log.events[2].first == 1 && log.events[2].second == 2002u);
    }

    // (b) Early return path.
    {
        tracker.reset();
        DrainLog log;
        auto run_early_return = [&]() -> int {
            tp3_dc::ScopedVerifyRollbackDrain guard(tracker, &record_drain, &log);
            CHECK(tracker.issue_miss_state_copy(0, 20, 3001) == tp3_dc::RollbackHazard::kNone);
            CHECK(tracker.issue_miss_state_copy(1, 20, 3002) == tp3_dc::RollbackHazard::kNone);
            return 7;
        };
        CHECK(run_early_return() == 7);
        CHECK(!tracker.has_pending(0) && !tracker.has_pending(1) && !tracker.has_pending(2));
        CHECK(log.events.size() == 2u);
        CHECK(log.events[0].first == 0 && log.events[0].second == 3001u);
        CHECK(log.events[1].first == 1 && log.events[1].second == 3002u);
    }

    // (c) Exception unwind path.
    {
        tracker.reset();
        DrainLog log;
        bool caught = false;
        try {
            tp3_dc::ScopedVerifyRollbackDrain guard(tracker, &record_drain, &log);
            CHECK(tracker.issue_miss_state_copy(2, 30, 4003) == tp3_dc::RollbackHazard::kNone);
            throw std::runtime_error("simulated verify failure");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
        CHECK(!tracker.has_pending(0) && !tracker.has_pending(1) && !tracker.has_pending(2));
        CHECK(tracker.assert_safe_to_touch_state_or_snap(2) == tp3_dc::RollbackHazard::kNone);
        CHECK(tracker.assert_safe_to_overwrite_snap(2) == tp3_dc::RollbackHazard::kNone);
        CHECK(log.events.size() == 1u);
        CHECK(log.events[0].first == 2 && log.events[0].second == 4003u);
    }
}

}  // namespace

int main() {
    test_axis1_flags_default_off_and_fail_closed();
    test_axis2_dc1_commit_graph_planner();
    test_axis3_dc2_draft_qsa_pair();
    test_axis4_dc3a_dead_shared_guard_and_zero_ulp();
    test_axis5_dc4c_aux_rollback_state_machine();

    if (g_failures != 0) {
        std::fprintf(stderr, "rocm_tp3_draft_commit_test: FAILED (%d/%d checks failed)\n",
                     g_failures, g_checks);
        return 1;
    }
    std::printf("rocm_tp3_draft_commit_test: PASS (%d checks)\n", g_checks);
    return 0;
}
