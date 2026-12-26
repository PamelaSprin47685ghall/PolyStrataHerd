// Independent CPU C++20 adversarial test suite for TP3 direct-VRAM Tik-Tok protocol.
// Covers Axes 1-7: fail-closed env parsing, strict cross-request Tik-Tok partial order,
// PP all-80 fixed 64-row geometry & boundary semantics, Decode R4 physical guardrails,
// P2P zero-silent-fallback, borrowed peer-edge teardown ownership, and 0-ULP + VRAM budget.

#include "../src/rocm_tp3_direct_vram_protocol.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace herd::grouped_moe::tp3_dv;

int g_checks = 0;

void fail_at(const char* expr, int line) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    std::abort();
}

#define CHECK(expr)                            \
    do {                                       \
        ++g_checks;                            \
        if (!(expr)) fail_at(#expr, __LINE__); \
    } while (0)

uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// ============================================================================
// Axis 1: Default OFF + invalid values fail-closed
// ============================================================================
void test_axis1_env_fail_closed() {
    struct PpCase {
        const char* raw;
        bool expect_ok;
        PpDirectMode expect_mode;
    };
    const PpCase pp_cases[] = {
        {nullptr, true, PpDirectMode::kOff},
        {"", true, PpDirectMode::kOff},
        {"0", true, PpDirectMode::kOff},
        {"m", true, PpDirectMode::kMoeOnly},
        {"1", true, PpDirectMode::kMoeOnly},
        {"am", true, PpDirectMode::kAll80},
        {"2", true, PpDirectMode::kAll80},
        // Invalid: case mismatch, whitespace, out-of-range, aliases
        {"M", false, PpDirectMode::kOff},
        {"AM", false, PpDirectMode::kOff},
        {"Am", false, PpDirectMode::kOff},
        {"aM", false, PpDirectMode::kOff},
        {" 0", false, PpDirectMode::kOff},
        {"0 ", false, PpDirectMode::kOff},
        {" 1", false, PpDirectMode::kOff},
        {"am ", false, PpDirectMode::kOff},
        {" am", false, PpDirectMode::kOff},
        {"-1", false, PpDirectMode::kOff},
        {"3", false, PpDirectMode::kOff},
        {"00", false, PpDirectMode::kOff},
        {"01", false, PpDirectMode::kOff},
        {"a", false, PpDirectMode::kOff},
        {"all80", false, PpDirectMode::kOff},
        {"true", false, PpDirectMode::kOff},
        {"false", false, PpDirectMode::kOff},
    };
    for (const auto& tc : pp_cases) {
        PpDirectMode got = PpDirectMode::kAll80;
        const bool ok = parse_pp_direct_mode(tc.raw, got);
        CHECK(ok == tc.expect_ok);
        if (tc.expect_ok) {
            CHECK(got == tc.expect_mode);
        } else {
            CHECK(got == PpDirectMode::kOff);
        }
    }

    struct R4Case {
        const char* raw;
        bool expect_ok;
        R4DirectMode expect_mode;
    };
    const R4Case r4_cases[] = {
        {nullptr, true, R4DirectMode::kOff},
        {"", true, R4DirectMode::kOff},
        {"0", true, R4DirectMode::kOff},
        {"1", true, R4DirectMode::kM38FourStep},
        {"2", true, R4DirectMode::kM38AndA40Direct},
        {"3", true, R4DirectMode::kM38AndGdnSplitAAndQsaDirect},
        {"4", true, R4DirectMode::kAll78SingleStep},
        // Invalid: case mismatch, whitespace, out-of-range, garbage
        {" 0", false, R4DirectMode::kOff},
        {"0 ", false, R4DirectMode::kOff},
        {" 1", false, R4DirectMode::kOff},
        {"2 ", false, R4DirectMode::kOff},
        {"-1", false, R4DirectMode::kOff},
        {"5", false, R4DirectMode::kOff},
        {"9", false, R4DirectMode::kOff},
        {"01", false, R4DirectMode::kOff},
        {"1a", false, R4DirectMode::kOff},
        {"DIRECT", false, R4DirectMode::kOff},
        {"gdn", false, R4DirectMode::kOff},
        {"true", false, R4DirectMode::kOff},
        {"on", false, R4DirectMode::kOff},
    };
    for (const auto& tc : r4_cases) {
        R4DirectMode got = R4DirectMode::kAll78SingleStep;
        const bool ok = parse_r4_direct_mode(tc.raw, got);
        CHECK(ok == tc.expect_ok);
        if (tc.expect_ok) {
            CHECK(got == tc.expect_mode);
        } else {
            CHECK(got == R4DirectMode::kOff);
        }
    }

    // vkey_flags isolation: 0 when OFF, distinct non-zero bits for active modes
    CHECK(r4_vkey_flags_bits(R4DirectMode::kOff) == 0);
    CHECK(r4_vkey_flags_bits(R4DirectMode::kM38FourStep) != 0);
    CHECK(r4_vkey_flags_bits(R4DirectMode::kM38AndA40Direct) != r4_vkey_flags_bits(R4DirectMode::kM38FourStep));
    CHECK(r4_vkey_flags_bits(R4DirectMode::kM38AndGdnSplitAAndQsaDirect) != r4_vkey_flags_bits(R4DirectMode::kM38AndA40Direct));
    CHECK(r4_vkey_flags_bits(R4DirectMode::kAll78SingleStep) != r4_vkey_flags_bits(R4DirectMode::kM38AndGdnSplitAAndQsaDirect));
}

// ============================================================================
// Axis 2: Strict cross-request Tik-Tok partial order & anti-cheat rejections
// ============================================================================
void test_axis2_strict_tiktok_partial_order() {
    // Positive: full 2 chunks x 40 layers x (A phase + M phase) = 160 complete cycles.
    StrictTikTokOrderGuard sm{};
    CHECK(sm.phase == TikTokPhase::kNeedCompute0);
    CHECK(!sm.faulted);
    for (int chunk = 0; chunk < 2; ++chunk) {
        for (int layer = 0; layer < 40; ++layer) {
            for (int is_moe = 0; is_moe < 2; ++is_moe) {
                CHECK(sm.on_compute(0));
                CHECK(sm.on_push(0));
                CHECK(sm.on_compute(1));
                CHECK(sm.on_push(1));
                CHECK(sm.on_wait(0, true));
                CHECK(sm.on_wait(1, true));
                CHECK(sm.phase == TikTokPhase::kNeedCompute0);
                CHECK(!sm.faulted);
            }
        }
    }
    CHECK(sm.seq == 161u);

    // Negative 1: Double-buffering (push0 -> push1 without comp1)
    {
        StrictTikTokOrderGuard v{};
        CHECK(v.on_compute(0));
        CHECK(v.on_push(0));
        CHECK(!v.on_push(1));
        CHECK(v.faulted);
    }

    // Negative 2: Immediate wait degeneration (push0 -> wait0 without comp1)
    {
        StrictTikTokOrderGuard v{};
        CHECK(v.on_compute(0));
        CHECK(v.on_push(0));
        CHECK(!v.on_wait(0, true));
        CHECK(v.faulted);
    }

    // Negative 3: Missing ACK / bank reuse before wait1 retires
    {
        StrictTikTokOrderGuard v{};
        CHECK(v.on_compute(0));
        CHECK(v.on_push(0));
        CHECK(v.on_compute(1));
        CHECK(v.on_push(1));
        CHECK(v.on_wait(0, true));
        CHECK(!v.on_compute(0));
        CHECK(v.faulted);
    }

    // Negative 4: wait1 without ACK received
    {
        StrictTikTokOrderGuard v{};
        CHECK(v.on_compute(0));
        CHECK(v.on_push(0));
        CHECK(v.on_compute(1));
        CHECK(v.on_push(1));
        CHECK(v.on_wait(0, true));
        CHECK(!v.on_wait(1, false));
        CHECK(v.faulted);
    }

    // Negative 5: Batched-request impersonation
    {
        StrictTikTokOrderGuard v{};
        CHECK(!v.on_compute(0, /*is_batched_both=*/true));
        CHECK(v.faulted);
    }

    // Timestamp partial-order witness
    CHECK(verify_same_stream_partial_order(100, 100, 200, 200, 250, 250, 260));
    CHECK(!verify_same_stream_partial_order(100, 99, 200, 200, 250, 250, 260));
    CHECK(!verify_same_stream_partial_order(100, 100, 100, 200, 250, 250, 260));
    CHECK(!verify_same_stream_partial_order(0, 100, 200, 200, 250, 250, 260));

    // Schedule helper & poll_flag
    CHECK(schedule_step(true, 0) == Step::kPush0);
    CHECK(schedule_step(true, 1) == Step::kPush1);
    CHECK(schedule_step(true, 2) == Step::kWait0);
    CHECK(schedule_step(true, 3) == Step::kWait1);
    CHECK(schedule_step(false, 1) == Step::kWait0);
    CHECK(schedule_step(false, 2) == Step::kPush1);
    CHECK(poll_flag(5, 5, 0, 10) == PollStatus::kMatch);
    CHECK(poll_flag(6, 5, 0, 10) == PollStatus::kAhead);
    CHECK(poll_flag(4, 5, 9, 10) == PollStatus::kPending);
    CHECK(poll_flag(4, 5, 10, 10) == PollStatus::kTimeout);
}

// ============================================================================
// Axis 3: PP all-80 fixed 64-row geometry & boundary semantics
// ============================================================================
void test_axis3_pp_all80_geometry_and_boundaries() {
    auto verify_cover = [](int total_rows, int expect_last_count) {
        std::vector<int> hits(static_cast<size_t>(total_rows), 0);
        int covered = 0;
        for (int cta = 0; cta < kPpStripes; ++cta) {
            const int beg = pp_stripe_begin(cta);
            const int end = pp_stripe_end(cta, total_rows);
            const int cnt = pp_stripe_count(cta, total_rows);
            CHECK(beg == cta * kPpStripeRows);
            CHECK(cnt == end - beg);
            if (cta < 15 && (cta + 1) * 64 <= total_rows) {
                CHECK(cnt == 64);
            }
            if (cta == 15) {
                CHECK(cnt == expect_last_count);
            }
            for (int r = beg; r < end; ++r) {
                CHECK(r >= 0 && r < total_rows);
                hits[static_cast<size_t>(r)] += 1;
                ++covered;
            }
        }
        CHECK(covered == total_rows);
        for (int r = 0; r < total_rows; ++r) {
            CHECK(hits[static_cast<size_t>(r)] == 1);
        }
    };

    verify_cover(1024, 64);
    verify_cover(991, 31);

    // Non-64-multiple edge chunks
    {
        CHECK(pp_stripe_begin(0) == 0 && pp_stripe_count(0, 65) == 64);
        CHECK(pp_stripe_begin(1) == 64 && pp_stripe_count(1, 65) == 1);
        CHECK(pp_stripe_count(2, 65) == 0);
        CHECK(pp_stripe_count(-1, 991) == 0 || pp_stripe_begin(-1) == 0);
        CHECK(pp_stripe_count(16, 991) == 0);
    }

    // Falsify variable-length ceil(991/16) = 62 slicing ownership migration (240 rows change owner)
    {
        int migrated = 0;
        for (int r = 0; r < 991; ++r) {
            const int fixed_owner = r / 64;
            const int var62_owner = (r / 62 < 16) ? (r / 62) : 15;
            if (fixed_owner != var62_owner) ++migrated;
        }
        CHECK(migrated == 240);
    }

    // Consumer kind: 40A all kGrNorm; 40M only layer 0 & 39 are kFoOnly, 1..38 are kGrNorm
    for (int layer = 0; layer < 40; ++layer) {
        CHECK(pp_consumer_kind(ReductionDomain::kAttn, layer) == ConsumerKind::kGrNorm);
        const auto expect_m = (layer == 0 || layer == 39) ? ConsumerKind::kFoOnly
                                                          : ConsumerKind::kGrNorm;
        CHECK(pp_consumer_kind(ReductionDomain::kMoe, layer) == expect_m);
    }

    // Pair alignability gate: positive + single-factor rejections
    CHECK(pp_valid_rows(1) && pp_valid_rows(1024));
    CHECK(!pp_valid_rows(0) && !pp_valid_rows(1025));
    CHECK(pp_pair_alignable(1024, 1024, false, false, 0, 0));
    CHECK(!pp_pair_alignable(1024, 991, false, false, 0, 0));
    CHECK(!pp_pair_alignable(1024, 1024, true, false, 0, 0));
    CHECK(!pp_pair_alignable(1024, 1024, false, true, 0, 0));
    CHECK(!pp_pair_alignable(1024, 1024, false, false, 1, 0));
    CHECK(!pp_pair_alignable(1024, 1024, false, false, 0, 1));
    CHECK(!pp_pair_alignable(0, 0, false, false, 0, 0));
    CHECK(!pp_pair_alignable(1025, 1025, false, false, 0, 0));
}

// ============================================================================
// Axis 4: Decode R4 physical guardrails & routing invariants
// ============================================================================
void test_axis4_decode_r4_physical_guardrails() {
    const R4DirectMode modes[] = {
        R4DirectMode::kOff,
        R4DirectMode::kM38FourStep,
        R4DirectMode::kM38AndA40Direct,
        R4DirectMode::kM38AndGdnSplitAAndQsaDirect,
        R4DirectMode::kAll78SingleStep,
    };
    int gdn_count = 0;
    int qsa_count = 0;
    for (int layer = 0; layer < 40; ++layer) {
        const LayerKind kind = qwen4_layer_kind(layer);
        if (kind == LayerKind::kQsa) ++qsa_count;
        else ++gdn_count;
        const bool m_fusible = (layer >= 1 && layer <= 38);

        for (R4DirectMode mode : modes) {
            for (bool qsa_pair_active : {false, true}) {
                const auto plan = plan_r4_layer(mode, layer, kind, qsa_pair_active);
                // Hard physical invariant: NEVER split joint R4 MoE GU/DOWN projection (+29.0338% penalty)
                CHECK(plan.keep_joint_moe_gu_down == true);
                CHECK(plan.keep_qsa_pair == (kind == LayerKind::kQsa ? qsa_pair_active : false));

                if (mode == R4DirectMode::kM38AndGdnSplitAAndQsaDirect) {
                    if (kind == LayerKind::kGdn) {
                        CHECK(plan.keep_gdn_wqkv_batched == true);
                        CHECK(plan.split_gdn_conv_state_wo_tiktok == true);
                    }
                }
                if (mode == R4DirectMode::kAll78SingleStep) {
                    CHECK(plan.extra_launches_per_rank == 0);
                    CHECK(plan.direct_a == true);
                    CHECK(plan.direct_m == m_fusible);
                }
            }
        }
    }
    CHECK(gdn_count == 30);
    CHECK(qsa_count == 10);
}

// ============================================================================
// Axis 5: P2P zero silent fallback across all 6 directed off-diagonal edges
// ============================================================================
void test_axis5_p2p_zero_silent_fallback() {
    const int edges[6][2] = {{0, 1}, {0, 2}, {1, 0}, {1, 2}, {2, 0}, {2, 1}};
    for (int e = 0; e < 6; ++e) {
        const int fsrc = edges[e][0];
        const int fdst = edges[e][1];

        // Case A: can_access != 1 on one edge
        {
            int can_access[kWorld][kWorld] = {{0, 1, 1}, {1, 0, 1}, {1, 1, 0}};
            PeerEnableOutcome oc[kWorld][kWorld] = {
                {PeerEnableOutcome::kFailed, PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kEnabledNow},
                {PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kFailed, PeerEnableOutcome::kEnabledNow},
                {PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kFailed},
            };
            can_access[fsrc][fdst] = 0;
            PeerEdgeState st{};
            CHECK(!init_peer_edges_strict(can_access, oc, st));
            CHECK(!st.active);
        }

        // Case B: enable failed on one edge
        {
            const int can_access[kWorld][kWorld] = {{0, 1, 1}, {1, 0, 1}, {1, 1, 0}};
            PeerEnableOutcome oc[kWorld][kWorld] = {
                {PeerEnableOutcome::kFailed, PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kEnabledNow},
                {PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kFailed, PeerEnableOutcome::kEnabledNow},
                {PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kFailed},
            };
            oc[fsrc][fdst] = PeerEnableOutcome::kFailed;
            PeerEdgeState st{};
            CHECK(!init_peer_edges_strict(can_access, oc, st));
            CHECK(!st.active);
        }
    }
}

// ============================================================================
// Axis 6: Borrowed peer-edge teardown ownership (all 2^6 = 64 combinations)
// ============================================================================
void test_axis6_borrowed_peer_edge_teardown_64() {
    const int edges[6][2] = {{0, 1}, {0, 2}, {1, 0}, {1, 2}, {2, 0}, {2, 1}};
    const int can_access[kWorld][kWorld] = {{0, 1, 1}, {1, 0, 1}, {1, 1, 0}};
    for (uint32_t mask = 0; mask < 64u; ++mask) {
        PeerEnableOutcome oc[kWorld][kWorld] = {
            {PeerEnableOutcome::kFailed, PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kEnabledNow},
            {PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kFailed, PeerEnableOutcome::kEnabledNow},
            {PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kEnabledNow, PeerEnableOutcome::kFailed},
        };
        int expect_disable_cnt = 0;
        for (int i = 0; i < 6; ++i) {
            const bool ours = ((mask >> i) & 1u) != 0;
            oc[edges[i][0]][edges[i][1]] = ours ? PeerEnableOutcome::kEnabledNow
                                                : PeerEnableOutcome::kAlreadyEnabled;
            if (ours) ++expect_disable_cnt;
        }

        PeerEdgeState st{};
        CHECK(init_peer_edges_strict(can_access, oc, st));
        CHECK(st.active);

        bool disable_mask[kWorld][kWorld]{};
        const int cnt = collect_teardown_disable_edges(st, disable_mask);
        CHECK(cnt == expect_disable_cnt);
        for (int i = 0; i < 6; ++i) {
            const int s = edges[i][0];
            const int d = edges[i][1];
            const bool ours = ((mask >> i) & 1u) != 0;
            CHECK(disable_mask[s][d] == ours);
        }
        for (int r = 0; r < kWorld; ++r) {
            CHECK(!disable_mask[r][r]);
        }
    }
}

// ============================================================================
// Axis 7: 0-ULP fixed-order reduction (v0+v1)+v2 & VRAM budget
// ============================================================================
void test_axis7_fixed_order_0ulp_and_vram_budget() {
    struct Triplet {
        float v0;
        float v1;
        float v2;
    };
    const Triplet triplets[] = {
        {16777216.0f, -16777216.0f, 1.0f},
        {16777216.0f, 1.0f, -16777216.0f},
        {-16777216.0f, 16777216.0f, 1.0f},
        {-16777216.0f, 1.0f, 16777216.0f},
        {1.0f, 16777216.0f, -16777216.0f},
        {1.0f, -16777216.0f, 16777216.0f},
        {65504.0f, -65504.0f, 0.0009765625f},
        {65504.0f, 0.0009765625f, -65504.0f},
        {-0.0f, -0.0f, -0.0f},
    };
    // Verify all 3 ranks produce bit-identical (v0+v1)+v2 results
    for (const auto& t : triplets) {
        const float expected = (t.v0 + t.v1) + t.v2;
        const float r0 = ordered_sum3_f32(0, t.v0, t.v1, t.v2);
        const float r1 = ordered_sum3_f32(1, t.v1, t.v2, t.v0);
        const float r2 = ordered_sum3_f32(2, t.v2, t.v0, t.v1);
        CHECK(f32_bits(r0) == f32_bits(expected));
        CHECK(f32_bits(r1) == f32_bits(expected));
        CHECK(f32_bits(r2) == f32_bits(expected));
    }

    // Prove order sensitivity: (16777216 + -16777216) + 1 = 1 vs (16777216 + 1) + -16777216 = 0
    CHECK(f32_bits(ordered_sum3_f32(0, 16777216.0f, -16777216.0f, 1.0f)) == f32_bits(1.0f));
    CHECK(f32_bits(ordered_sum3_f32(0, 16777216.0f, 1.0f, -16777216.0f)) == f32_bits(0.0f));

    // VRAM budget checks: shared dual-bank mailbox (~48 MiB) vs split A/M domains (~96 MiB)
    const auto b = compute_vram_budget();
    constexpr size_t kMiB = 1024ull * 1024ull;
    constexpr size_t kFreeVramBytes = 8264ull * kMiB;

    CHECK(b.pp_mailbox_shared_bytes >= 48ull * kMiB && b.pp_mailbox_shared_bytes < 49ull * kMiB);
    CHECK(b.pp_mailbox_split_bytes == b.pp_mailbox_shared_bytes * 2ull);
    CHECK(b.pp_mailbox_split_bytes >= 96ull * kMiB && b.pp_mailbox_split_bytes < 98ull * kMiB);
    CHECK(b.pp_mailbox_split_bytes + b.r4_mailbox_both_bytes < 512ull * kMiB);
    CHECK(b.pp_mailbox_split_bytes + b.r4_mailbox_both_bytes < kFreeVramBytes);
}

}  // namespace

int main() {
    test_axis1_env_fail_closed();
    test_axis2_strict_tiktok_partial_order();
    test_axis3_pp_all80_geometry_and_boundaries();
    test_axis4_decode_r4_physical_guardrails();
    test_axis5_p2p_zero_silent_fallback();
    test_axis6_borrowed_peer_edge_teardown_64();
    test_axis7_fixed_order_0ulp_and_vram_budget();
    std::printf("PASS rocm_tp3_direct_vram_test (%d checks)\n", g_checks);
    return 0;
}
