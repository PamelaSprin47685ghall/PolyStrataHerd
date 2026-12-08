#include "../src/policy.hpp"

#include <algorithm>
#include <cstdlib>
#include <vector>

using namespace herd::batch_copy;

namespace {
void require(bool ok) { if (!ok) std::abort(); }

void test_co_prefix_planning() {
    auto make_seq = [](int seed, int len, int diverge_at = -1, int diverge_tag = 0) {
        std::vector<int32_t> v(size_t(std::max(0, len)));
        for (int i = 0; i < len; ++i) {
            v[size_t(i)] = (diverge_at >= 0 && i >= diverge_at)
                ? (100000 + diverge_tag * 1000 + i)
                : (1000 + seed * 100 + i);
        }
        return v;
    };

    // Execution-equivalence oracle mirroring seams.cpp:355-382.
    auto simulate_and_verify = [](const CoPrefixPlan& plan,
                                  const std::vector<std::vector<int32_t>>& seqs,
                                  const std::vector<int>& lengths,
                                  int expected_reads) {
        const size_t n = seqs.size();
        require(plan.tail_offset.size() == n);
        require(plan.copy_targets.size() == plan.base_splits.size());
        if (n == 0 || lengths[0] <= 0) {
            require(plan.base_splits.empty());
            return;
        }
        std::vector<std::vector<int32_t>> kv(n);
        std::vector<int> copy_count(n, 0);
        int read_pos = 0, total_reads = 0;
        for (size_t s = 0; s < plan.base_splits.size(); ++s) {
            const int split_end = plan.base_splits[s];
            require(split_end > read_pos && split_end <= lengths[0]);
            kv[0].insert(kv[0].end(), seqs[0].begin() + read_pos, seqs[0].begin() + split_end);
            total_reads += (split_end - read_pos);
            read_pos = split_end;
            for (const size_t k : plan.copy_targets[s]) {
                require(k >= 1 && k < n);
                require(++copy_count[k] == 1);
                kv[k] = kv[0];
                require(plan.tail_offset[k] == read_pos);
            }
        }
        require(read_pos == lengths[0]);
        for (size_t k = 1; k < n; ++k) {
            const int off = plan.tail_offset[k];
            require(off >= 0 && off <= lengths[k]);
            if (copy_count[k] == 0) require(off == 0);
            if (off < lengths[k]) {
                kv[k].insert(kv[k].end(), seqs[k].begin() + off, seqs[k].begin() + lengths[k]);
                total_reads += (lengths[k] - off);
            }
        }
        require(total_reads == expected_reads);
        for (size_t i = 0; i < n; ++i) {
            if (lengths[i] > 0) require(kv[i] == seqs[i]);
        }
    };

    // Compact table-driven Constrained Combinatorial Testing (2^N meaningful subsets, error-prone first):
    // Features: [reversed_splits, multi_way_tie, exact_or_short_base, boundary_lcp_or_degenerate]
    struct Case {
        const char* name;
        int min_prefix;
        std::vector<std::vector<int32_t>> seqs;
        std::vector<int> expected_splits;
        std::vector<std::vector<size_t>> expected_targets;
        std::vector<int> expected_offsets;
        int expected_reads;
    };

    const Case cases[] = {
        // 1. Reversed split order + exact prefix + longer follower + near-miss threshold (63 vs 64)
        {
            "reversed_ladder_exact_and_nearmiss",
            64,
            {
                make_seq(1, 160),                  // base [0..160)
                make_seq(1, 200, 128, 1),          // LCP=128 (longer, comes first -> tests sorting!)
                make_seq(1, 64),                   // LCP=64 == len (exact prefix, zero tail)
                make_seq(1, 100, 63, 3),           // LCP=63 == min_prefix - 1 (must NOT copy!)
                make_seq(1, 128),                  // LCP=128 == len (tie with k=1 at split 128)
            },
            {64, 128, 160},
            {{2}, {1, 4}, {}},
            {160, 128, 64, 0, 128},
            160 + (200 - 128) + 0 + 100 + 0,
        },
        // 2. Base shorter than all followers (exact full-base copy at base_len)
        {
            "short_base_full_copy",
            64,
            {
                make_seq(2, 80),                   // base [0..80)
                make_seq(2, 150),                  // LCP=80 == base_len, tail [80..150)
                make_seq(2, 80),                   // LCP=80 == base_len, exact copy
                make_seq(2, 90, 79, 2),            // LCP=79, diverged 1 before base_len
            },
            {79, 80},
            {{3}, {1, 2}},
            {80, 80, 80, 79},
            80 + (150 - 80) + 0 + (90 - 79),
        },
        // 3. No common prefix >= min_prefix across any pair
        {
            "no_shared_prefix",
            64,
            {
                make_seq(3, 96),
                make_seq(4, 96),
                make_seq(3, 96, 0, 9),
            },
            {96},
            {{}},
            {96, 0, 0},
            96 + 96 + 96,
        },
        // 4. min_prefix <= 0 disables prefix sharing safely
        {
            "min_prefix_disabled",
            0,
            {
                make_seq(5, 100),
                make_seq(5, 100),
            },
            {100},
            {{}},
            {100, 0},
            200,
        },
        // 5. Degenerate single sequence (count=1)
        {
            "single_sequence",
            64,
            {make_seq(6, 72)},
            {72},
            {{}},
            {72},
            72,
        },
        // 6. Follower empty (len=0) alongside valid base and match
        {
            "empty_follower_skipped",
            64,
            {
                make_seq(7, 100),
                {},
                make_seq(7, 120),
            },
            {100},
            {{2}},
            {100, 0, 100},
            100 + 0 + 20,
        },
        // 7. Base shorter than min_prefix (63 < 64) even with longer identical follower
        {
            "base_shorter_than_min_prefix_blocks_match",
            64,
            {
                make_seq(17, 63),
                make_seq(17, 120),
            },
            {63},
            {{}},
            {63, 0},
            63 + 120,
        },
        // 8. Minimum boundary min_prefix=1 with 1-token base and longer exact superset
        {
            "min_prefix_1_single_token_and_superset",
            1,
            {
                make_seq(18, 1),
                make_seq(18, 1),
                make_seq(18, 4),
            },
            {1},
            {{1, 2}},
            {1, 1, 1},
            1 + 0 + 3,
        },
        // 9. Mid-split tie + exact base_len tie with strictly longer follower (dedup & ordering)
        {
            "multi_way_tie_at_mid_and_base_len_with_longer_follower",
            64,
            {
                make_seq(19, 200),
                make_seq(19, 200, 64, 1),
                make_seq(19, 250),
                make_seq(19, 200),
                make_seq(19, 180, 64, 2),
            },
            {64, 200},
            {{1, 4}, {2, 3}},
            {200, 64, 200, 200, 64},
            200 + (200 - 64) + (250 - 200) + 0 + (180 - 64),
        },
    };

    for (const auto& c : cases) {
        std::vector<const int32_t*> ptrs;
        std::vector<int> lens;
        ptrs.reserve(c.seqs.size());
        lens.reserve(c.seqs.size());
        for (const auto& s : c.seqs) {
            ptrs.push_back(s.empty() ? nullptr : s.data());
            lens.push_back(int(s.size()));
        }
        const auto plan = plan_co_prefix(ptrs.data(), lens.data(), c.seqs.size(), c.min_prefix);
        require(plan.base_splits == c.expected_splits);
        require(plan.copy_targets == c.expected_targets);
        require(plan.tail_offset == c.expected_offsets);
        simulate_and_verify(plan, c.seqs, lens, c.expected_reads);
    }

    // Count=0 and null/zero base edge cases
    {
        const auto empty_plan = plan_co_prefix(nullptr, nullptr, 0, 64);
        require(empty_plan.base_splits.empty() && empty_plan.copy_targets.empty() && empty_plan.tail_offset.empty());

        const int bad_lens[] = {0, 100};
        const auto s1 = make_seq(8, 100);
        const int32_t* bad_ptrs[] = {nullptr, s1.data()};
        const auto zbase = plan_co_prefix(bad_ptrs, bad_lens, 2, 64);
        require(zbase.base_splits.empty() && zbase.tail_offset == (std::vector<int>{0, 0}));
    }
}

void test_co_prefix_with_home_planning() {
    auto make_seq = [](int seed, int len, int diverge_at = -1, int diverge_tag = 0) {
        std::vector<int32_t> v(size_t(std::max(0, len)));
        for (int i = 0; i < len; ++i) {
            v[size_t(i)] = (diverge_at >= 0 && i >= diverge_at)
                ? (100000 + diverge_tag * 1000 + i)
                : (1000 + seed * 100 + i);
        }
        return v;
    };

    // Execution-equivalence oracle mirroring seams.cpp:365-425.
    auto simulate_with_home = [](const CoPrefixWithHomePlan& plan,
                                 const std::vector<int32_t>& home,
                                 int min_prefix,
                                 const std::vector<std::vector<int32_t>>& reqs,
                                 const std::vector<int>& lengths,
                                 int expected_reads) {
        const size_t n = reqs.size();
        require(plan.tail_offset.size() == n);
        require(plan.home_copy_targets.size() == plan.home_tail_splits.size());
        require(plan.home_indices.size() + plan.fresh_indices.size() == n);

        std::vector<int> seen(n, 0);
        for (size_t idx : plan.home_indices) {
            require(idx < n && ++seen[idx] == 1);
            require(!home.empty() && int(home.size()) >= min_prefix && min_prefix >= 1);
            require(lengths[idx] >= int(home.size()));
            require(std::equal(home.begin(), home.end(), reqs[idx].begin()));
        }
        for (size_t idx : plan.fresh_indices) {
            require(idx < n && ++seen[idx] == 1);
        }
        for (size_t k = 0; k < n; ++k) require(seen[k] == 1);

        std::vector<std::vector<int32_t>> kv(n);
        std::vector<int> copy_count(n, 0);
        int total_reads = 0;

        if (!plan.home_indices.empty()) {
            const size_t base_idx = plan.home_indices[0];
            kv[base_idx] = home;
            ++copy_count[base_idx];
            int read_pos = int(home.size());
            if (lengths[base_idx] > int(home.size())) {
                require(!plan.home_tail_splits.empty());
                for (size_t s = 0; s < plan.home_tail_splits.size(); ++s) {
                    const int split_end = plan.home_tail_splits[s];
                    require(split_end > read_pos && split_end <= lengths[base_idx]);
                    kv[base_idx].insert(kv[base_idx].end(),
                                        reqs[base_idx].begin() + read_pos,
                                        reqs[base_idx].begin() + split_end);
                    total_reads += (split_end - read_pos);
                    read_pos = split_end;
                    for (const size_t k : plan.home_copy_targets[s]) {
                        require(k != base_idx && k < n);
                        require(++copy_count[k] == 1);
                        kv[k] = kv[base_idx];
                        require(plan.tail_offset[k] == read_pos);
                    }
                }
                require(read_pos == lengths[base_idx]);
                require(plan.tail_offset[base_idx] == lengths[base_idx]);
            } else {
                require(plan.home_tail_splits.empty());
                require(plan.tail_offset[base_idx] == int(home.size()));
            }
            for (size_t m = 1; m < plan.home_indices.size(); ++m) {
                const size_t idx = plan.home_indices[m];
                if (copy_count[idx] == 0) {
                    ++copy_count[idx];
                    kv[idx] = home;
                    require(plan.tail_offset[idx] == int(home.size()));
                }
                const int off = plan.tail_offset[idx];
                require(off >= int(home.size()) && off <= lengths[idx]);
                if (off < lengths[idx]) {
                    kv[idx].insert(kv[idx].end(), reqs[idx].begin() + off, reqs[idx].begin() + lengths[idx]);
                    total_reads += (lengths[idx] - off);
                }
            }
        }

        if (!plan.fresh_indices.empty()) {
            const size_t fn = plan.fresh_indices.size();
            require(plan.fresh_plan.tail_offset.size() == fn);
            require(plan.fresh_plan.copy_targets.size() == plan.fresh_plan.base_splits.size());
            if (!plan.fresh_plan.base_splits.empty()) {
                const size_t base_idx = plan.fresh_indices[0];
                int read_pos = 0;
                for (size_t s = 0; s < plan.fresh_plan.base_splits.size(); ++s) {
                    const int split_end = plan.fresh_plan.base_splits[s];
                    require(split_end > read_pos && split_end <= lengths[base_idx]);
                    kv[base_idx].insert(kv[base_idx].end(),
                                        reqs[base_idx].begin() + read_pos,
                                        reqs[base_idx].begin() + split_end);
                    total_reads += (split_end - read_pos);
                    read_pos = split_end;
                    for (const size_t local_k : plan.fresh_plan.copy_targets[s]) {
                        require(local_k >= 1 && local_k < fn);
                        const size_t k = plan.fresh_indices[local_k];
                        require(++copy_count[k] == 1);
                        kv[k] = kv[base_idx];
                        require(plan.tail_offset[k] == read_pos);
                    }
                }
                require(read_pos == lengths[base_idx]);
                require(plan.tail_offset[base_idx] == lengths[base_idx]);
                for (size_t m = 1; m < fn; ++m) {
                    const size_t idx = plan.fresh_indices[m];
                    const int off = plan.tail_offset[idx];
                    require(off >= 0 && off <= std::max(0, lengths[idx]));
                    if (copy_count[idx] == 0) require(off == 0);
                    if (off < lengths[idx]) {
                        kv[idx].insert(kv[idx].end(), reqs[idx].begin() + off, reqs[idx].begin() + lengths[idx]);
                        total_reads += (lengths[idx] - off);
                    }
                }
            } else {
                for (const size_t idx : plan.fresh_indices) {
                    require(plan.tail_offset[idx] == 0);
                    if (lengths[idx] > 0) {
                        kv[idx].insert(kv[idx].end(), reqs[idx].begin(), reqs[idx].begin() + lengths[idx]);
                        total_reads += lengths[idx];
                    }
                }
            }
        }

        require(total_reads == expected_reads);
        for (size_t k = 0; k < n; ++k) {
            if (lengths[k] > 0) require(kv[k] == reqs[k]);
            else require(kv[k].empty());
        }
    };

    // Constrained Combinatorial Testing (6 physical dims -> meaningful 2^N subsets, error-prone first):
    // [home_eligible, has_home_match, exact_before_longer, tail_ladder_reversed, has_fresh_mixed, boundary_or_disabled]
    struct Case {
        const char* name;
        int min_prefix;
        std::vector<int32_t> home;
        std::vector<std::vector<int32_t>> reqs;
        std::vector<size_t> expected_home_indices;
        std::vector<int> expected_home_splits;
        std::vector<std::vector<size_t>> expected_home_targets;
        std::vector<size_t> expected_fresh_indices;
        std::vector<int> expected_offsets;
        int expected_reads;
    };

    const Case cases[] = {
        // 1. Exact match before longer base (rotate), reversed tail ladder (128, 64, 63 near-miss), + fresh sharing
        {
            "rotated_home_tail_ladder_and_fresh_mix",
            64,
            make_seq(1, 80),
            {
                make_seq(1, 80),                   // 0: exact == home_len (must NOT stay base when 1 is longer)
                make_seq(1, 240),                  // 1: rotated to base_idx, tail [80..240)
                make_seq(1, 280, 208, 2),          // 2: tail LCP=128 (longer comes before 3 -> tests sorting)
                make_seq(1, 180, 144, 3),          // 3: tail LCP=64 == min_prefix (exact boundary copy)
                make_seq(1, 150, 143, 4),          // 4: tail LCP=63 == min_prefix - 1 (must copy home only)
                make_seq(1, 110, 79, 5),           // 5: diverges at home_len - 1 -> fresh[0]
                make_seq(1, 140, 79, 5),           // 6: matches req[5] for 110 tokens -> fresh[1] shares!
            },
            {1, 0, 2, 3, 4},
            {144, 208, 240},
            {{3}, {2}, {}},
            {5, 6},
            {80, 240, 208, 144, 80, 110, 110},
            (240 - 80) + (280 - 208) + (180 - 144) + (150 - 80) + 110 + (140 - 110),
        },
        // 2. Single BCO (count=1) at exact home_len == min_prefix boundary
        {
            "single_bco_at_exact_min_prefix_home",
            64,
            make_seq(2, 64),
            {make_seq(2, 110)},
            {0},
            {110},
            {{}},
            {},
            {110},
            110 - 64,
        },
        // 3. home_len == min_prefix - 1 falls back cleanly to fresh sharing
        {
            "home_below_min_prefix_falls_to_fresh",
            64,
            make_seq(3, 63),
            {
                make_seq(3, 140),
                make_seq(3, 160),
            },
            {},
            {},
            {},
            {0, 1},
            {140, 140},
            140 + (160 - 140),
        },
        // 4. All BCOs exact length == home_len (zero tail splits, zero reads!)
        {
            "all_exact_home_zero_reads",
            64,
            make_seq(4, 96),
            {
                make_seq(4, 96),
                make_seq(4, 96),
                make_seq(4, 96),
            },
            {0, 1, 2},
            {},
            {},
            {},
            {96, 96, 96},
            0,
        },
        // 5. Shorter-than-home (len = home_len - 1) and last-token mismatch routed to fresh sharing
        {
            "shorter_and_last_token_mismatch_into_fresh",
            64,
            make_seq(5, 100),
            {
                make_seq(5, 99),                   // 0: 1 shorter than home -> fresh[0]
                make_seq(5, 100, 99, 7),           // 1: differs at last home token 99 -> fresh[1]
                make_seq(5, 130, 99, 8),           // 2: matches req[0] [0..99) -> fresh[2]
                make_seq(5, 100),                  // 3: exact home match
            },
            {3},
            {},
            {},
            {0, 1, 2},
            {99, 99, 99, 100},
            99 + (100 - 99) + (130 - 99) + 0,
        },
        // 6. Mixed home + fresh containing empty follower
        {
            "mixed_home_and_fresh_with_empty_follower",
            64,
            make_seq(6, 80),
            {
                make_seq(6, 80),
                make_seq(7, 100),
                {},
                make_seq(7, 125),
            },
            {0},
            {},
            {},
            {1, 2, 3},
            {80, 100, 0, 100},
            0 + 100 + 0 + 25,
        },
        // 7. min_prefix <= 0 disables both home and fresh prefix sharing
        {
            "min_prefix_disabled_home_and_fresh",
            0,
            make_seq(8, 100),
            {
                make_seq(8, 120),
                make_seq(8, 140),
            },
            {},
            {},
            {},
            {0, 1},
            {120, 0},
            120 + 140,
        },
        // 8. Multiple exact-home items before two longer tail-sharing items (multi-step rotate + index remap)
        {
            "multi_exact_before_longer_rotate",
            64,
            make_seq(11, 80),
            {
                make_seq(11, 80),                  // 0: exact == home_len
                make_seq(11, 80),                  // 1: exact == home_len
                make_seq(11, 220),                 // 2: first longer -> rotated to front of home_indices
                make_seq(11, 260, 160, 12),        // 3: matches 2's tail [80..160) = 80 >= 64
            },
            {2, 0, 1, 3},
            {160, 220},
            {{3}, {}},
            {},
            {80, 80, 220, 160},
            (220 - 80) + (260 - 160),
        },
        // 9. Empty/null home and leading empty fresh fallback (no UB/corrupted KV)
        {
            "empty_home_and_leading_empty_fresh",
            64,
            {},
            {
                {},
                make_seq(9, 100),
                make_seq(9, 120),
            },
            {},
            {},
            {},
            {0, 1, 2},
            {0, 0, 0},
            100 + 120,
        },
        // 10. First longer home member has tail < min_prefix (63 < 64): blocks tail-sharing with longer sibling
        {
            "first_longer_below_min_prefix_blocks_tail_share",
            64,
            make_seq(21, 64),
            {
                make_seq(21, 64),
                make_seq(21, 64 + 63),
                make_seq(21, 64 + 100),
            },
            {1, 0, 2},
            {64 + 63},
            {{}},
            {},
            {64, 64 + 63, 64},
            63 + 100,
        },
        // 11. First longer home member tail == min_prefix (64): multi-way tie at exact sub_base_len
        {
            "first_longer_exact_min_prefix_tail_tie_at_base_len",
            64,
            make_seq(22, 64),
            {
                make_seq(22, 64),
                make_seq(22, 128),
                make_seq(22, 128),
                make_seq(22, 184),
            },
            {1, 0, 2, 3},
            {128},
            {{2, 3}},
            {},
            {64, 128, 128, 128},
            64 + 0 + (184 - 128),
        },
        // 12. min_prefix=1 mixed with valid home(1) and leading empty fresh suppressing fresh sibling share
        {
            "min_prefix_1_home_with_empty_leading_fresh_suppresses_fresh_share",
            1,
            make_seq(23, 1),
            {
                make_seq(23, 1),
                make_seq(23, 3),
                {},
                make_seq(24, 5),
                make_seq(24, 5),
            },
            {1, 0},
            {3},
            {{}},
            {2, 3, 4},
            {1, 3, 0, 0, 0},
            (3 - 1) + 0 + 5 + 5,
        },
    };

    for (const auto& c : cases) {
        std::vector<const int32_t*> ptrs;
        std::vector<int> lens;
        ptrs.reserve(c.reqs.size());
        lens.reserve(c.reqs.size());
        for (const auto& s : c.reqs) {
            ptrs.push_back(s.empty() ? nullptr : s.data());
            lens.push_back(int(s.size()));
        }
        const auto plan = plan_co_prefix_with_home(
            c.home.empty() ? nullptr : c.home.data(), int(c.home.size()),
            ptrs.data(), lens.data(), c.reqs.size(), c.min_prefix);
        require(plan.home_indices == c.expected_home_indices);
        require(plan.home_tail_splits == c.expected_home_splits);
        require(plan.home_copy_targets == c.expected_home_targets);
        require(plan.fresh_indices == c.expected_fresh_indices);
        require(plan.tail_offset == c.expected_offsets);
        simulate_with_home(plan, c.home, c.min_prefix, c.reqs, lens, c.expected_reads);
    }

    // Degenerate bounds: count=0, negative home_len, null req arrays, negative follower length
    {
        const auto home = make_seq(10, 90);
        const auto empty_count = plan_co_prefix_with_home(home.data(), 90, nullptr, nullptr, 0, 64);
        require(empty_count.home_indices.empty() && empty_count.fresh_indices.empty() &&
                empty_count.tail_offset.empty());

        const auto null_reqs = plan_co_prefix_with_home(home.data(), 90, nullptr, nullptr, 2, 64);
        require(null_reqs.home_indices.empty() &&
                null_reqs.fresh_indices == (std::vector<size_t>{0, 1}) &&
                null_reqs.tail_offset == (std::vector<int>{0, 0}));

        const auto s1 = make_seq(10, 90);
        const int32_t* mixed_ptrs[] = {s1.data(), nullptr};
        const int mixed_lens[] = {90, -3};
        const auto neg_len = plan_co_prefix_with_home(home.data(), 90, mixed_ptrs, mixed_lens, 2, 64);
        require(neg_len.home_indices == (std::vector<size_t>{0}) &&
                neg_len.fresh_indices == (std::vector<size_t>{1}) &&
                neg_len.tail_offset == (std::vector<int>{90, 0}));
    }
}

void preserve_full_cohort_bonus() {
    // All four requests are still active. The only proposal belongs to the
    // leading slot, but it matches the verifier and yields three bonus tokens.
    int available[] = {3, 0, 0, 0}, assigned[4];
    const long long produced[] = {442, 392, 392, 392};
    const long long remaining[] = {70, 120, 120, 120};
    schedule_cohort_drafts(available, produced, remaining, 4, 8, true, true, assigned);

    Proposal proposal{{11, 12, 13}, 0, 3};
    std::vector<int32_t> emitted, committed;
    const int kept = accept_chain(proposal, assigned[0], [](int j) { return 11 + j; },
        [&](int32_t token) { emitted.push_back(token); return true; },
        [&](int32_t token) { committed.push_back(token); });
    require(kept == 3 && emitted == std::vector<int32_t>{11, 12, 13, 14} &&
            committed == std::vector<int32_t>{11, 12, 13});
}

void replay_k092_drain() {
    // K-092 trace excerpts: first changed round in each drain. The leading
    // proposal was rejected; the other slots had no real proposals. Medians
    // are same-run stderr round intervals, in microseconds (simulation only).
    struct Sample {
        std::array<long long, 3> left;
        int slots, capacity, anchors_us, leader_only_us;
    };
    for (const Sample s : {Sample{{67, 120, 0}, 2, 10, 12045, 15247},
                           Sample{{67, 126, 0}, 2, 14, 12063, 15363},
                           Sample{{67, 128, 27}, 3, 16, 13444, 16567}}) {
        long long emitted[3];
        int available[] = {3, 0, 0}, assigned[3];
        for (int i = 0; i < s.slots; ++i) emitted[i] = 512 - s.left[i];
        schedule_cohort_drafts(available, emitted, s.left.data(), s.slots,
                               s.capacity - s.slots, true, true, assigned, true);
        int proposed_us = s.anchors_us;
        for (int i = 0; i < s.slots; ++i) {
            // Replaying the rejected prefix advances each slot by exactly one
            // token with either schedule. Charge the trace shape actually used.
            require(assigned[i] >= 0 && assigned[i] <= available[i]);
            Proposal proposal{{42, 43, 44}, 0, available[i]};
            int tokens = 0;
            const int kept = accept_chain(proposal, assigned[i], [](int) { return 11; },
                [&](int32_t) { ++tokens; return true; }, [](int32_t) { std::abort(); });
            require(tokens == 1 && kept == 0);
            if (assigned[i]) proposed_us = s.leader_only_us;
        }
        require(proposed_us < s.leader_only_us);
    }
}
void test_capacity_and_multi_matrix() {
    // Constrained Combinatorial Testing: [batch, hachi_v2, hachi_active, leap_v2, leap_active, rows, step_rows, gpu_rows]
    struct CapCase {
        int batch;
        bool hachi_v2, hachi_active, leap_v2, leap_active;
        int rows, step_rows, gpu_rows;
        bool want_multi;
        int want_cap;
    };
    const CapCase cases[] = {
        {2,  true,  true,  true,  true,  32, 32, 32, true,  10},
        {4,  true,  true,  true,  true,  32, 32, 32, true,  12},
        {8,  true,  true,  true,  true,  32, 32, 32, true,  16},
        {10, true,  true,  true,  true,  32, 32, 32, true,  16},  // capped at 16
        {1,  true,  true,  true,  true,  32, 32, 32, false,  2},  // batch=1 disables multi
        {4,  false, true,  true,  true,  32, 32, 32, false,  8},
        {4,  true,  false, true,  true,  32, 32, 32, false,  8},
        {4,  true,  true,  false, true,  32, 32, 32, false,  8},
        {4,  true,  true,  true,  false, 32, 32, 32, false,  8},
        {4,  true,  true,  true,  true,  10, 32, 32, true,  10},  // rows bottleneck
        {4,  true,  true,  true,  true,  32,  9, 32, true,   9},  // step_rows bottleneck
        {4,  true,  true,  true,  true,  32, 32,  7, true,   7},  // gpu_rows bottleneck
        {4,  true,  true,  true,  true,  32, 32,  0, true,   0},  // zero gpu_rows fail-closed
        {0,  true,  true,  true,  true,  32, 32, 32, false,  0},  // zero batch
    };
    for (const auto& c : cases) {
        const bool multi = multi_draft_enabled(c.batch, c.hachi_v2, c.hachi_active, c.leap_v2, c.leap_active);
        require(multi == c.want_multi);
        require(draft_row_capacity(c.batch, c.rows, c.step_rows, c.gpu_rows, multi) == c.want_cap);
    }
}

void test_schedule_combinatorial_matrix() {
    // Constrained Combinatorial Testing: [multi, graphs, draining, furthest_band, short_gate_256, fallback/clamp]
    struct SchedCase {
        const char* name;
        int slots, room;
        bool multi, graphs, draining;
        std::array<int, 4> avail;
        std::array<long long, 4> produced, remaining;
        std::array<int, 4> want_assigned;
        std::array<int, 4> want_avail_after;
    };
    const SchedCase cases[] = {
        // 1. compress=true && paced_count==0 && raw_count>=3 MUST refuse rescue (unlike compress=false).
        {"compress_no_rescue_when_paced_zero", 4, 8, true, true, true,
         {3, 0, 0, 0}, {250, 300, 300, 300}, {60, 120, 120, 120}, {0, 0, 0, 0}, {3, 0, 0, 0}},
        // 2. Identical geometry with draining=false (compress=false) MUST rescue 3 rows.
        {"non_drain_rescues_when_paced_zero", 4, 8, true, true, false,
         {3, 0, 0, 0}, {250, 300, 300, 300}, {60, 120, 120, 120}, {3, 0, 0, 0}, {3, 0, 0, 0}},
        // 3. short_request_limit exact boundary: total=256 blocks compress -> rescues; 257 enables -> blocks.
        {"short_gate_256_blocks_compress", 4, 8, true, true, true,
         {3, 0, 0, 0}, {196, 300, 300, 300}, {60, 120, 120, 120}, {3, 0, 0, 0}, {3, 0, 0, 0}},
        {"short_gate_257_enables_compress", 4, 8, true, true, true,
         {3, 0, 0, 0}, {197, 300, 300, 300}, {60, 120, 120, 120}, {0, 0, 0, 0}, {3, 0, 0, 0}},
        // 4. compress=true && paced_count>0 triggers rescue using finish_progress (-remaining), NOT produced!
        {"compress_rescue_orders_by_finish_progress", 4, 3, true, true, true,
         {3, 2, 0, 0}, {200, 400, 400, 400}, {60, 120, 120, 120}, {1, 2, 0, 0}, {3, 2, 0, 0}},
        // 5. graphs=false boundary: furthest<=512 && diff>=48 clamps available[i] in-place to 1; 47 or 513 does not.
        {"nographs_clamps_at_512_diff_48", 4, 8, true, false, false,
         {3, 3, 0, 0}, {10, 10, 10, 10}, {464, 512, 512, 512}, {1, 3, 0, 0}, {1, 3, 0, 0}},
        {"nographs_no_clamp_at_512_diff_47", 4, 8, true, false, false,
         {3, 3, 0, 0}, {10, 10, 10, 10}, {465, 512, 512, 512}, {3, 3, 0, 0}, {3, 3, 0, 0}},
        {"nographs_no_clamp_at_513_diff_48", 4, 8, true, false, false,
         {3, 3, 0, 0}, {10, 10, 10, 10}, {465, 513, 513, 513}, {3, 3, 0, 0}, {3, 3, 0, 0}},
        // 6. room=2 gate: multi+graphs+slots>1 drops below bucket(3)->0; nographs or !multi or single-slot allocates.
        {"room2_multi_graphs_drops_to_zero", 4, 2, true, true, false,
         {3, 3, 0, 0}, {10, 10, 10, 10}, {100, 100, 100, 100}, {0, 0, 0, 0}, {3, 3, 0, 0}},
        {"room2_multi_nographs_allocates", 4, 2, true, false, false,
         {3, 3, 0, 0}, {10, 10, 10, 10}, {100, 100, 100, 100}, {1, 1, 0, 0}, {3, 3, 0, 0}},
        {"room2_v1_graphs_allocates", 4, 2, false, true, false,
         {3, 3, 0, 0}, {10, 10, 10, 10}, {100, 100, 100, 100}, {1, 1, 0, 0}, {3, 3, 0, 0}},
        // 7. available > 3 (width=7) clamped to per_slot (3 for multi, 1 for !multi).
        {"width7_clamped_single_slot_multi", 1, 8, true, true, false,
         {7, 0, 0, 0}, {10, 0, 0, 0}, {100, 0, 0, 0}, {3, 0, 0, 0}, {7, 0, 0, 0}},
        {"width7_clamped_v1_per_slot_1", 2, 8, false, true, false,
         {7, 7, 0, 0}, {10, 10, 0, 0}, {100, 100, 0, 0}, {1, 1, 0, 0}, {7, 7, 0, 0}},
    };
    for (const auto& c : cases) {
        (void)c.name;
        auto avail = c.avail;
        int assigned[4]{};
        schedule_cohort_drafts(avail.data(), c.produced.data(), c.remaining.data(),
                               c.slots, c.room, c.multi, c.graphs, assigned, c.draining);
        for (int i = 0; i < c.slots; ++i) {
            require(assigned[i] == c.want_assigned[size_t(i)]);
            require(avail[size_t(i)] == c.want_avail_after[size_t(i)]);
        }
    }
}

void test_co_prefix_with_home_adversarial() {
    auto make_seq = [](int seed, int len, int diverge_at = -1, int diverge_tag = 0) {
        std::vector<int32_t> v(size_t(std::max(0, len)));
        for (int i = 0; i < len; ++i) {
            v[size_t(i)] = (diverge_at >= 0 && i >= diverge_at)
                ? (100000 + diverge_tag * 1000 + i)
                : (1000 + seed * 100 + i);
        }
        return v;
    };
    // Mixed cohort: home_len=65, 2 fresh siblings diverging from home at index 64 (LCP=64==min_prefix),
    // exact home member (65), and 2-split home tail ladder (65+80, 65+160, 65+160).
    const int home_len = 65;
    const auto home = make_seq(30, home_len);
    auto f1 = make_seq(30, 100, 64, 1);
    auto f2 = f1;
    f2.push_back(777777); // shares [0..100) with f1, still misses home at index 64
    const std::vector<std::vector<int32_t>> reqs = {
        f1,                       // 0: fresh base (misses home at 64)
        make_seq(30, home_len),   // 1: exact home match
        make_seq(30, 65 + 160),   // 2: first longer home -> rotated to home_indices[0]
        make_seq(30, 65 + 80),    // 3: home tail split at 65+80
        f2,                       // 4: fresh sibling sharing 100 tokens with f1
        make_seq(30, 65 + 160),   // 5: tie at 65+160
        {},                       // 6: empty fresh
    };
    std::vector<const int32_t*> ptrs;
    std::vector<int> lens;
    for (const auto& s : reqs) {
        ptrs.push_back(s.empty() ? nullptr : s.data());
        lens.push_back(int(s.size()));
    }
    const auto plan = plan_co_prefix_with_home(home.data(), home_len, ptrs.data(), lens.data(), reqs.size(), 64);
    require(plan.home_indices == (std::vector<size_t>{2, 1, 3, 5}));
    require(plan.home_tail_splits == (std::vector<int>{65 + 80, 65 + 160}));
    require(plan.home_copy_targets == (std::vector<std::vector<size_t>>{{3}, {5}}));
    require(plan.fresh_indices == (std::vector<size_t>{0, 4, 6}));
    require(plan.fresh_plan.base_splits == (std::vector<int>{100}));
    require(plan.fresh_plan.copy_targets == (std::vector<std::vector<size_t>>{{1}}));
    require(plan.tail_offset == (std::vector<int>{100, 65, 225, 145, 100, 225, 0}));
}

void test_multi_round_chain_and_power2_boundaries() {
    // Power-of-two attention room boundaries across 2^10..2^20 (1M Qwen4 context).
    struct RoomCase { std::size_t next, ctx; int avail; bool want_fit; int want_room; };
    const RoomCase room_cases[] = {
        {1022, 1048576, 3, true,  1},
        {1023, 1048576, 3, false, 0},
        {1024, 1048576, 3, true,  3},
        {2047, 1048576, 3, false, 0},
        {524287, 1048576, 3, false, 0},
        {1048574, 1048576, 3, true, 1},
        {1048575, 1048576, 3, false, 0},
        {1048576, 1048576, 3, false, 0},
    };
    for (const auto& c : room_cases) {
        require(pair_fits(c.next, c.ctx) == c.want_fit);
        require(draft_room(c.next, c.ctx, c.avail) == c.want_room);
    }

    // Multi-round Proposal residual across 1020 -> 1022 -> 1023 boundary.
    Proposal p{{101, 102, 103}, 0, 3};
    std::vector<int32_t> held(1020, 7);
    long long remaining = 6;
    // Round 1: only 1 draft assigned out of 3 pending; anchor+draft+tail all match -> 1 residual left.
    const int room1 = draft_room(held.size(), 1048576, p.end - p.begin);
    require(room1 == 3);
    int emitted1 = 0;
    const int kept1 = accept_chain(p, 1, [](int j) { return 101 + j; },
        [&](int32_t) { ++emitted1; --remaining; return true; },
        [&](int32_t tok) { held.push_back(tok); });
    held.push_back(999); // next anchor at pos 1021 -> held.size() becomes 1022
    require(kept1 == 1 && emitted1 == 2 && p.pending() && p.front() == 103 && remaining == 4);
    // Round 2 at held.size()=1022: draft_room clamps to 1 (1023 hits 1024 boundary).
    const int room2 = draft_room(held.size(), 1048576, p.end - p.begin);
    require(room2 == 1);
    const int kept2 = accept_chain(p, room2, [](int j) { return 103 + j; },
        [&](int32_t) { --remaining; return true; },
        [&](int32_t tok) { held.push_back(tok); });
    require(kept2 == 1 && !p.pending() && held.size() == 1023 && !pair_fits(held.size(), 1048576));
}
}

int main() {
    test_co_prefix_planning();
    test_co_prefix_with_home_planning();
    test_co_prefix_with_home_adversarial();
    test_capacity_and_multi_matrix();
    test_schedule_combinatorial_matrix();
    test_multi_round_chain_and_power2_boundaries();
    preserve_full_cohort_bonus();
    replay_k092_drain();
    require(compatible_model(false) && !compatible_model(true));
    const int32_t text[] = {1, 0, 7}, image[] = {1, -1, 7};
    require(text_only(text, 3) && !text_only(image, 3) && text_only(nullptr, 0));
    require(width(3, 8) == 3 && width(3, 2) == 1 && width(0, 8) == 0 && width(3, 1) == 0);
    require(draft_row_capacity(2, 8, 16, 16, true) == 8 &&
            draft_row_capacity(2, 16, 6, 16, true) == 6 &&
            draft_row_capacity(2, 16, 16, 6, false) == 4);
    require(multi_draft_enabled(2, true, true, true, true));
    require(!multi_draft_enabled(1, true, true, true, true));
    require(!multi_draft_enabled(2, false, true, true, true));
    require(!multi_draft_enabled(2, true, false, true, true));
    require(!multi_draft_enabled(2, true, true, false, true));
    require(!multi_draft_enabled(2, true, true, true, false));
    Proposal a{{11, 12, 13}, 0, 3}, b{{21, 22, 23}, 0, 3}, c{{31}, 0, 1};
    require(a.check(11) && a.check(12) && a.pending() && a.front() == 13);
    require(b.check(21) && !b.check(99) && !b.pending());
    require(!c.check(99) && !c.pending());
    require(a.check(13) && !a.pending());

    // Different slots in one round can straddle the trained YaRN range.
    // The slot just short of the room edge can pair; another slot's boundary
    // must not suppress or widen it. The serving limit is independently hard.
    constexpr std::size_t trained = 262144, served = 524288;
    require(pair_fits(trained - 2, served));
    require(!pair_fits(trained - 1, served));
    require(pair_fits(trained, served) && !pair_fits(trained, trained));
    require(pair_fits(served - 2, served));
    require(!pair_fits(served - 1, served) && !pair_fits(served, served));
    require(draft_room(1021, served, 3) == 2 && draft_room(1022, served, 3) == 1 &&
            draft_room(1023, served, 3) == 0 && draft_room(1024, served, 3) == 3 &&
            draft_room(served - 2, served, 3) == 1);

    const int available[] = {3, 3, 3, 0};
    const long long produced[] = {10, 4, 4, 0};
    int assigned[4];
    allocate_drafts(available, produced, 4, 5, 3, assigned);
    require(assigned[0] == 0 && assigned[1] == 3 && assigned[2] == 2 && assigned[3] == 0);
    allocate_drafts(available, produced, 4, 2, 1, assigned);
    require(assigned[0] == 0 && assigned[1] == 1 && assigned[2] == 1 && assigned[3] == 0);
    allocate_drafts(available, produced, 4, 20, 1, assigned);
    require(assigned[0] == 1 && assigned[1] == 1 && assigned[2] == 1 && assigned[3] == 0);

    // A long C4 request can offer from all four slots in the same round.
    // Keep k=3 possible without exceeding the native GPU route scratch.
    constexpr int offers[] = {3, 3, 3, 3};
    constexpr long long lag[] = {0, 3, 6, 9};
    const int c4 = draft_row_capacity(4, 1024, 31, 10, true);
    allocate_drafts(offers, lag, 4, c4 - 4, 3, assigned);
    require(assigned[0] == 3 && assigned[1] == 3 && assigned[2] == 0 && assigned[3] == 0);
    require(draft_row_capacity(6, 1024, 31, 14, true) == 14 &&
            draft_row_capacity(8, 1024, 31, 18, true) == 16);

    // Saturated eight-slot cohorts keep the same eight-record / 16-row cap.
    const int full[] = {3, 3, 3, 3, 3, 3, 3, 3};
    const long long skew[] = {20, 20, 20, 20, 20, 20, 0, 0};
    int allocated[8];
    allocate_drafts(full, skew, 8, 8, 3, allocated);
    require(allocated[0] == 1 && allocated[1] == 1 && allocated[2] == 0 && allocated[3] == 0 &&
            allocated[4] == 0 && allocated[5] == 0 && allocated[6] == 3 && allocated[7] == 3);

    // Exercise the production scheduler with real per-slot proposal limits.
    // Never round up, including when a short slot or route scratch lowers D.
    constexpr int nominal_caps[] = {12, 14, 16};
    for (int n : {4, 6, 8}) {
        const int cap = nominal_caps[(n - 4) / 2];
        const int capacity = draft_row_capacity(n, 1024, 31, 32, true);
        for (int d = 0; d <= 9; ++d) {
            int available[8]{};
            long long produced[8]{}, remaining[8];
            for (int i = 0; i < n; ++i) {
                available[i] = std::clamp(d - 3 * i, 0, 3);
                remaining[i] = 100;
            }
            schedule_cohort_drafts(available, produced, remaining, n, capacity - n, true, true, allocated);
            int rows = n;
            for (int i = 0; i < n; ++i) {
                require(allocated[i] <= available[i]);
                rows += allocated[i];
            }
            constexpr int buckets[] = {0, 0, 0, 3, 3, 3, 6, 6, 8, 8};
            require(rows == n + buckets[std::min(d, cap - n)] && rows <= cap);
            if (n == 4) {
                // The retained A4 run had only ten GPU verifier rows.
                const int scratch = draft_row_capacity(n, 1024, 31, 10, true);
                schedule_cohort_drafts(available, produced, remaining, n, scratch - n, true, true, allocated);
                int scratch_rows = n;
                for (int i = 0; i < n; ++i) scratch_rows += allocated[i];
                require(scratch_rows == n + buckets[std::min(d, 6)]);
            }
        }
    }
    // A lower absolute output count can still be closest to finishing.
    const long long progress[] = {10, 100, 100, 100};
    long long remaining[] = {70, 128, 128, 128};
    int candidates[] = {3, 3, 2, 0};
    schedule_cohort_drafts(candidates, progress, remaining, 4, 6, true, true, assigned);
    require(assigned[0] == 0 && assigned[1] == 2 && assigned[2] == 1 && assigned[3] == 0);
    remaining[3] = 193;
    schedule_cohort_drafts(candidates, progress, remaining, 4, 6, true, true, assigned);
    require(assigned[0] == 3 && assigned[1] == 2 && assigned[2] == 1 && assigned[3] == 0);

    // Pacing can leave two real rows, but must not erase the viable bucket.
    // The fallback still respects both the actual proposal and route room.
    remaining[3] = 128;
    int sparse[] = {2, 2, 0, 0};
    schedule_cohort_drafts(sparse, progress, remaining, 4, 6, true, true, assigned);
    require(assigned[0] == 2 && assigned[1] == 1 && assigned[2] == 0 && assigned[3] == 0);
    schedule_cohort_drafts(sparse, progress, remaining, 4, 2, true, true, assigned);
    require(assigned[0] == 0 && assigned[1] == 0 && assigned[2] == 0 && assigned[3] == 0);
    schedule_cohort_drafts(sparse, progress, remaining, 4, 6, true, false, assigned);
    require(assigned[0] == 1 && assigned[1] == 2 && assigned[2] == 0 && assigned[3] == 0);

    require(draft_output_room(0, 3) == 0 && draft_output_room(1, 3) == 0 &&
            draft_output_room(2, 3) == 1 && draft_output_room(3, 3) == 2);
    int near_end[] = {draft_output_room(2, 3), draft_output_room(1, 3)};
    schedule_cohort_drafts(near_end, progress, remaining, 2, 8, true, true, assigned);
    require(assigned[0] == 0 && assigned[1] == 0);
    schedule_cohort_drafts(near_end, progress, remaining, 2, 8, true, false, assigned);
    require(assigned[0] == 1 && assigned[1] == 0);
    schedule_cohort_drafts(near_end, progress, remaining, 2, 8, false, true, assigned);
    require(assigned[0] == 1 && assigned[1] == 0);
    schedule_cohort_drafts(near_end, progress, remaining, 1, 8, true, true, assigned);
    require(assigned[0] == 1);

    // A longer request with more emitted tokens can still be the laggard.
    // Two equal laggards split a constrained bucket in cohort order.
    {
        int offered[] = {3, 3, 3, 0};
        const long long emitted[] = {300, 410, 410, 410};
        const long long left[] = {72, 120, 120, 120};
        schedule_cohort_drafts(offered, emitted, left, 4, 3, true, true, assigned, true);
        require(std::equal(assigned, assigned + 4, std::array{0, 2, 1, 0}.begin()));

        // A sparse laggard still gets its row; a leader fills the bucket.
        offered[1] = 1;
        offered[2] = 0;
        schedule_cohort_drafts(offered, emitted, left, 4, 6, true, true, assigned, true);
        require(std::equal(assigned, assigned + 4, std::array{2, 1, 0, 0}.begin()));

        // The same spread does not throttle leaders in a short/mixed cohort.
        const long long mixed[] = {184, 410, 410, 410};
        offered[1] = offered[2] = 3;
        schedule_cohort_drafts(offered, mixed, left, 4, 8, true, true, assigned, true);
        require(std::equal(assigned, assigned + 4, std::array{3, 3, 2, 0}.begin()));
    }

    // A clipped chain emits the same greedy picks. A subsequent EOS is not
    // committed even when it matches the next real proposal row.
    Proposal clipped{{11, 12, 13}, 0, 3};
    std::vector<int32_t> picked, committed;
    const auto emit = [&](int32_t t) { picked.push_back(t); return t != 13; };
    const auto commit = [&](int32_t t) { committed.push_back(t); };
    require(accept_chain(clipped, 1, [](int j) { return 11 + j; }, emit, commit) == 1);
    require(clipped.pending() && clipped.front() == 13);
    require(accept_chain(clipped, 1, [](int j) { return 13 + j; }, emit, commit) == 0);
    require(!clipped.pending() && picked == std::vector<int32_t>{11, 12, 13} &&
            committed == std::vector<int32_t>{11});

    for (int offered = 0; offered <= 3; ++offered) {
        for (int matched = 0; matched <= offered; ++matched) {
            Proposal p{{11, 12, 13}, 0, offered};
            int32_t picks[] = {11, 12, 13, 14};
            if (matched < offered) picks[matched] = 90;
            std::vector<int32_t> emitted, committed;
            const int kept = accept_chain(p, offered, [&](int j) { return picks[j]; },
                [&](int32_t t) { emitted.push_back(t); return true; },
                [&](int32_t t) { committed.push_back(t); });
            require(kept == matched && int(committed.size()) == matched &&
                    int(emitted.size()) == matched + 1);
            for (int j = 0; j < matched; ++j) require(committed[j] == 11 + j);
            require(emitted.back() == (matched < offered ? 90 : 11 + offered));
        }
        for (int stop = 0; stop <= offered; ++stop) {
            Proposal p{{11, 12, 13}, 0, offered};
            int emitted = 0, committed = 0;
            const int kept = accept_chain(p, offered, [](int j) { return 11 + j; },
                [&](int32_t) { return emitted++ != stop; },
                [&](int32_t) { ++committed; });
            require(emitted == stop + 1 && kept == stop && committed == stop && !p.pending());
        }
    }
}
