#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

#ifdef __HIPCC__
#define TP3_DV_HD __host__ __device__
#else
#define TP3_DV_HD
#endif

namespace herd::grouped_moe::tp3_dv {

constexpr int kWorld = 3;
constexpr int kDim = 2048;
constexpr int kHc = 4;
constexpr int kLayers = 40;
constexpr int kPpStripes = 16;
constexpr int kPpMaxRows = 1024;
constexpr int kPpStripeRows = kPpMaxRows / kPpStripes;  // 64 physical rows per stripe
constexpr int kR4Rows = 4;
constexpr int kR4SlotRows = 2;
constexpr int kR4Lanes = 2;
constexpr int kThreads = 256;
constexpr uint64_t kDefaultTimeoutTicks = 500000000ULL;

// ---------------------------------------------------------------------------
// 1. Default-OFF + Fail-Closed Environment Flag Parsers
// ---------------------------------------------------------------------------

enum class PpDirectMode : uint8_t {
    kOff = 0,
    kMoeOnly = 1,  // '1' or 'm': 40M paired direct-VRAM Tik-Tok
    kAll80 = 2,    // '2' or 'am': 40A + 40M all-80 paired direct-VRAM Tik-Tok
};

enum class R4DirectMode : uint8_t {
    kOff = 0,
    kM38FourStep = 1,                 // '1': M1..38 4-step direct toss (post-projection)
    kM38AndA40Direct = 2,             // '2': M1..38 + 40A direct, QSA_PAIR preserved
    kM38AndGdnSplitAAndQsaDirect = 3, // '3': M1..38 + 30L GDN strict per-slot A-Tik-Tok + 10L QSA direct
    kAll78SingleStep = 4,             // '4': all 78-point 1-step 0-extra-launch direct-VRAM control
};

inline bool parse_pp_direct_mode(const char* raw, PpDirectMode& out) noexcept {
    out = PpDirectMode::kOff;
    if (!raw || raw[0] == '\0' || (raw[0] == '0' && raw[1] == '\0')) {
        return true;
    }
    if ((raw[0] == '1' || raw[0] == 'm') && raw[1] == '\0') {
        out = PpDirectMode::kMoeOnly;
        return true;
    }
    if ((raw[0] == '2' && raw[1] == '\0') ||
        (raw[0] == 'a' && raw[1] == 'm' && raw[2] == '\0')) {
        out = PpDirectMode::kAll80;
        return true;
    }
    return false;
}

inline bool parse_r4_direct_mode(const char* raw, R4DirectMode& out) noexcept {
    out = R4DirectMode::kOff;
    if (!raw || raw[0] == '\0' || (raw[0] == '0' && raw[1] == '\0')) {
        return true;
    }
    if (raw[1] != '\0') return false;
    switch (raw[0]) {
        case '1': out = R4DirectMode::kM38FourStep; return true;
        case '2': out = R4DirectMode::kM38AndA40Direct; return true;
        case '3': out = R4DirectMode::kM38AndGdnSplitAAndQsaDirect; return true;
        case '4': out = R4DirectMode::kAll78SingleStep; return true;
        default: return false;
    }
}

inline PpDirectMode pp_direct_mode_from_env() noexcept {
    static const PpDirectMode mode = []() {
        const char* v = std::getenv("HERD_ROCM_TP3_PP_DIRECT_TIKTOK");
        PpDirectMode m = PpDirectMode::kOff;
        if (!parse_pp_direct_mode(v, m)) {
            std::fprintf(stderr,
                         "[herd-tp3-dv] FATAL: invalid HERD_ROCM_TP3_PP_DIRECT_TIKTOK='%s' "
                         "(expected unset, empty, 0, 1, m, 2, or am)\n",
                         v ? v : "");
            std::abort();
        }
        return m;
    }();
    return mode;
}

inline R4DirectMode r4_direct_mode_from_env() noexcept {
    static const R4DirectMode mode = []() {
        const char* v = std::getenv("HERD_ROCM_TP3_R4_DIRECT_TOSS");
        R4DirectMode m = R4DirectMode::kOff;
        if (!parse_r4_direct_mode(v, m)) {
            std::fprintf(stderr,
                         "[herd-tp3-dv] FATAL: invalid HERD_ROCM_TP3_R4_DIRECT_TOSS='%s' "
                         "(expected unset, empty, 0, 1, 2, 3, or 4)\n",
                         v ? v : "");
            std::abort();
        }
        return m;
    }();
    return mode;
}

inline bool any_direct_mode_enabled_from_env() noexcept {
    return pp_direct_mode_from_env() != PpDirectMode::kOff ||
           r4_direct_mode_from_env() != R4DirectMode::kOff;
}

// Encoded into fill_tp3_vkey vkey_flags (bits 4..6) so graph cache never aliases across R4 modes.
// Returns 0 when kOff to preserve exact baseline vkey_flags.
TP3_DV_HD constexpr int r4_vkey_flags_bits(R4DirectMode m) noexcept {
    return (static_cast<int>(m) & 0x7) << 4;
}

// ---------------------------------------------------------------------------
// 2. PP All-80 (40A + 40M) Fixed 64-Row Physical Stripe Geometry & Consumer Kind
// ---------------------------------------------------------------------------

enum class ReductionDomain : uint8_t {
    kAttn = 0,
    kMoe = 1,
};

enum class ConsumerKind : uint8_t {
    kGrNorm = 0,
    kFoOnly = 1,
};

TP3_DV_HD constexpr int pp_stripe_begin(int lane) noexcept {
    return (lane < 0 ? 0 : (lane > kPpStripes ? kPpStripes : lane)) * kPpStripeRows;
}

TP3_DV_HD constexpr int pp_stripe_end(int lane, int rows) noexcept {
    const int beg = pp_stripe_begin(lane);
    if (rows <= beg) return beg;
    const int next = beg + kPpStripeRows;
    return next < rows ? next : rows;
}

TP3_DV_HD constexpr int pp_stripe_count(int lane, int rows) noexcept {
    const int beg = pp_stripe_begin(lane);
    const int end = pp_stripe_end(lane, rows);
    return end > beg ? (end - beg) : 0;
}

// 40A has zero boundary exceptions (all 40 layers fuse GR_norm).
// 40M has boundary M0 (followed by PLE) and M39 (output GR) as fo_-only, M1..38 as GR_norm.
TP3_DV_HD constexpr ConsumerKind pp_consumer_kind(ReductionDomain domain, int layer) noexcept {
    if (domain == ReductionDomain::kAttn) {
        return ConsumerKind::kGrNorm;
    }
    return (layer == 0 || layer == (kLayers - 1)) ? ConsumerKind::kFoOnly : ConsumerKind::kGrNorm;
}

TP3_DV_HD constexpr bool pp_valid_rows(int rows) noexcept {
    return rows >= 1 && rows <= kPpMaxRows;
}

TP3_DV_HD constexpr bool pp_pair_alignable(int rows0, int rows1,
                                           bool has_images0, bool has_images1,
                                           int n_marks0, int n_marks1,
                                           int max_rows = kPpMaxRows) noexcept {
    if (max_rows < 1 || max_rows > kPpMaxRows) return false;
    if (has_images0 || has_images1) return false;
    if (n_marks0 != 0 || n_marks1 != 0) return false;
    return rows0 >= 1 && rows0 <= max_rows && rows0 == rows1;
}

// ---------------------------------------------------------------------------
// 3. Ring<Lanes> Protocol & Strict Cross-Request Tik-Tok Ordering Guard
// ---------------------------------------------------------------------------

struct Epoch {
    uint32_t done;
    uint32_t pushed;
    uint32_t consumed;
    uint32_t error;
};

struct Receipt {
    uint32_t seq;
    uint32_t error;
};

enum class Step : uint8_t {
    kPush0 = 0,
    kPush1 = 1,
    kWait0 = 2,
    kWait1 = 3,
};

enum class PollStatus : uint8_t {
    kPending = 0,
    kMatch = 1,
    kAhead = 2,
    kTimeout = 3,
};

TP3_DV_HD constexpr int bank_of(uint32_t seq) noexcept {
    return static_cast<int>((seq - 1u) & 1u);
}

TP3_DV_HD constexpr uint32_t prior_seq(uint32_t seq) noexcept {
    return seq > 2u ? (seq - 2u) : 0u;
}

TP3_DV_HD constexpr PollStatus poll_flag(uint32_t seen, uint32_t expected,
                                         uint64_t elapsed, uint64_t limit) noexcept {
    if (seen == expected) return PollStatus::kMatch;
    if (seen > expected) return PollStatus::kAhead;
    return elapsed >= limit ? PollStatus::kTimeout : PollStatus::kPending;
}

// Strict overlap=true schedule: push0 -> push1 -> wait0 -> wait1.
// Non-overlap control (overlap=false): push0 -> wait0 -> push1 -> wait1.
TP3_DV_HD constexpr Step schedule_step(bool strict_overlap, int stage_index) noexcept {
    int idx = stage_index;
    if (!strict_overlap && (idx == 1 || idx == 2)) idx = 3 - idx;
    return static_cast<Step>(idx);
}

TP3_DV_HD constexpr bool epoch_allowed(const Epoch& e, Step op, uint32_t seq) noexcept {
    if (e.error != 0u || seq == 0u || seq != e.done + 1u) return false;
    switch (op) {
        case Step::kPush0: return e.pushed == 0u && e.consumed == 0u;
        case Step::kPush1: return e.pushed == 1u && e.consumed <= 1u;
        case Step::kWait0: return (e.pushed == 1u || e.pushed == 3u) && e.consumed == 0u;
        case Step::kWait1: return e.pushed == 3u && e.consumed == 1u;
    }
    return false;
}

TP3_DV_HD constexpr bool epoch_finish(Epoch& e, Step op, uint32_t seq, uint32_t error) noexcept {
    if (e.error != 0u) return false;
    if (error != 0u || !epoch_allowed(e, op, seq)) {
        e.error = error != 0u ? error : UINT32_MAX;
        return false;
    }
    switch (op) {
        case Step::kPush0: e.pushed = 1u; break;
        case Step::kPush1: e.pushed = 3u; break;
        case Step::kWait0: e.consumed = 1u; break;
        case Step::kWait1: e = Epoch{seq, 0u, 0u, 0u}; break;
    }
    return true;
}

template <int Lanes>
struct Ring {
    static_assert(Lanes > 0, "Ring requires positive lane count");
    Epoch lane[Lanes];
    Receipt retired[4][Lanes];

    TP3_DV_HD constexpr void retire(int stage, int row, Step op, uint32_t seq, uint32_t error) noexcept {
        Epoch& e = lane[row];
        epoch_finish(e, op, seq, error);
        retired[stage][row] = Receipt{seq, e.error};
    }

    TP3_DV_HD constexpr uint32_t begin(int stage, int row, Step op) noexcept {
        const Epoch& e = lane[row];
        const uint32_t seq = e.done + 1u;
        if (seq == 0u || !epoch_allowed(e, op, seq)) {
            retire(stage, row, op, seq, 16u);  // bad epoch, wrap-to-0, or phase
            return 0u;
        }
        const uint32_t expected = stage != 0 ? seq : e.done;
        const int prev_stage = (stage + 3) & 3;
        for (int i = 0; i < Lanes; ++i) {
            const Receipt& r = retired[prev_stage][i];
            if (r.error != 0u || r.seq != expected) {
                retire(stage, row, op, seq, 32u);  // incomplete or failed predecessor
                return 0u;
            }
        }
        return seq;
    }
};

using PpRing = Ring<kPpStripes>;
using R4Ring = Ring<kR4Lanes>;

// Host/protocol-level state machine that physically rejects:
//   - double-buffering / back-to-back push0+push1 without full req1 compute in between;
//   - immediate-wait degeneration (wait0 before req1 compute);
//   - batched-request impersonation;
//   - reusing a bank before prior generation's ACK was retired.
enum class TikTokPhase : uint8_t {
    kNeedCompute0 = 0,
    kNeedPush0 = 1,
    kNeedCompute1 = 2,
    kNeedPush1 = 3,
    kNeedWait0 = 4,
    kNeedWait1 = 5,
};

struct StrictTikTokOrderGuard {
    TikTokPhase phase = TikTokPhase::kNeedCompute0;
    uint32_t seq = 1u;
    uint32_t acked_seq[2][2] = {{0u, 0u}, {0u, 0u}};  // [bank][req]
    bool faulted = false;

    constexpr bool fail() noexcept {
        faulted = true;
        return false;
    }

    constexpr bool on_compute(int req, bool is_batched_both = false) noexcept {
        if (faulted || is_batched_both) return fail();
        if (req == 0 && phase == TikTokPhase::kNeedCompute0) {
            phase = TikTokPhase::kNeedPush0;
            return true;
        }
        if (req == 1 && phase == TikTokPhase::kNeedCompute1) {
            phase = TikTokPhase::kNeedPush1;
            return true;
        }
        return fail();
    }

    constexpr bool on_push(int req) noexcept {
        if (faulted || seq == 0u) return fail();
        const int b = bank_of(seq);
        const uint32_t need_ack = prior_seq(seq);
        if (req == 0 && phase == TikTokPhase::kNeedPush0) {
            if (acked_seq[b][0] != need_ack) return fail();
            phase = TikTokPhase::kNeedCompute1;
            return true;
        }
        if (req == 1 && phase == TikTokPhase::kNeedPush1) {
            if (acked_seq[b][1] != need_ack) return fail();
            phase = TikTokPhase::kNeedWait0;
            return true;
        }
        return fail();
    }

    constexpr bool on_wait(int req, bool ack_received = true) noexcept {
        if (faulted || !ack_received || seq == 0u) return fail();
        const int b = bank_of(seq);
        if (req == 0 && phase == TikTokPhase::kNeedWait0) {
            acked_seq[b][0] = seq;
            phase = TikTokPhase::kNeedWait1;
            return true;
        }
        if (req == 1 && phase == TikTokPhase::kNeedWait1) {
            acked_seq[b][1] = seq;
            if (seq == UINT32_MAX) return fail();  // reject wrap to 0
            ++seq;
            phase = TikTokPhase::kNeedCompute0;
            return true;
        }
        return fail();
    }
};

// Same-rank single-stream partial-order timestamp witness:
//   push0.stop <= req1_compute.start < req1_compute.stop <= push1.start
//   push1.stop <= wait0.start && wait0.start <= wait1.start
// Never infers hidden latency from retries==0 alone.
TP3_DV_HD constexpr bool verify_same_stream_partial_order(uint64_t push0_stop,
                                                          uint64_t comp1_start,
                                                          uint64_t comp1_stop,
                                                          uint64_t push1_start,
                                                          uint64_t push1_stop,
                                                          uint64_t wait0_start,
                                                          uint64_t wait1_start) noexcept {
    auto valid_ts = [](uint64_t t) noexcept { return t != 0ULL && t != UINT64_MAX; };
    if (!valid_ts(push0_stop) || !valid_ts(comp1_start) || !valid_ts(comp1_stop) ||
        !valid_ts(push1_start) || !valid_ts(push1_stop) ||
        !valid_ts(wait0_start) || !valid_ts(wait1_start)) {
        return false;
    }
    return (push0_stop <= comp1_start) &&
           (comp1_start < comp1_stop) &&
           (comp1_stop <= push1_start) &&
           (push1_start < push1_stop) &&
           (push1_stop <= wait0_start) &&
           (wait0_start <= wait1_start);
}

// ---------------------------------------------------------------------------
// 4. Decode R4 Layer Scheduler (Preserves Joint MoE GU/DOWN & QSA_PAIR)
// ---------------------------------------------------------------------------

enum class LayerKind : uint8_t {
    kGdn = 0,
    kQsa = 1,
};

TP3_DV_HD constexpr LayerKind qwen4_layer_kind(int layer) noexcept {
    return ((layer & 3) == 3) ? LayerKind::kQsa : LayerKind::kGdn;
}

struct R4LayerPlan {
    bool keep_joint_moe_gu_down;
    bool keep_qsa_pair;
    bool keep_gdn_wqkv_batched;
    bool split_gdn_conv_state_wo_tiktok;
    bool direct_a;
    bool direct_m;
    bool m_four_step;
    int extra_launches_per_rank;
};

TP3_DV_HD constexpr R4LayerPlan plan_r4_layer(R4DirectMode mode, int layer,
                                              LayerKind kind, bool qsa_pair_enabled) noexcept {
    const bool m_fusible = (layer >= 1 && layer <= (kLayers - 2));  // M1..38 only
    R4LayerPlan p{
        /*keep_joint_moe_gu_down=*/true,
        /*keep_qsa_pair=*/(kind == LayerKind::kQsa) ? qsa_pair_enabled : false,
        /*keep_gdn_wqkv_batched=*/(kind == LayerKind::kGdn),
        /*split_gdn_conv_state_wo_tiktok=*/false,
        /*direct_a=*/false,
        /*direct_m=*/false,
        /*m_four_step=*/false,
        /*extra_launches_per_rank=*/0,
    };
    switch (mode) {
        case R4DirectMode::kOff:
            break;
        case R4DirectMode::kM38FourStep:
            p.direct_m = m_fusible;
            p.m_four_step = m_fusible;
            p.extra_launches_per_rank = m_fusible ? 3 : 0;
            break;
        case R4DirectMode::kM38AndA40Direct:
            p.direct_a = true;
            p.direct_m = m_fusible;
            p.m_four_step = m_fusible;
            p.extra_launches_per_rank = m_fusible ? 3 : 0;
            break;
        case R4DirectMode::kM38AndGdnSplitAAndQsaDirect:
            p.direct_a = true;
            p.direct_m = m_fusible;
            p.m_four_step = m_fusible;
            if (kind == LayerKind::kGdn) {
                p.split_gdn_conv_state_wo_tiktok = true;
                p.extra_launches_per_rank += 4;
            }
            if (m_fusible) p.extra_launches_per_rank += 3;
            break;
        case R4DirectMode::kAll78SingleStep:
            p.direct_a = true;
            p.direct_m = m_fusible;
            p.m_four_step = false;
            p.extra_launches_per_rank = 0;  // strict 0-extra-launch control arm
            break;
    }
    return p;
}

// ---------------------------------------------------------------------------
// 5. Strict P2P Initialization & Borrowed Peer-Edge Ownership
// ---------------------------------------------------------------------------

enum class PeerEnableOutcome : uint8_t {
    kEnabledNow = 0,
    kAlreadyEnabled = 1,
    kFailed = 2,
};

struct PeerEdgeState {
    bool owned[kWorld][kWorld]{};
    bool borrowed[kWorld][kWorld]{};
    bool active = false;
};

// Strict P2P setup: requires all 6 directed edges can_access==1 and enable succeeded
// (either EnabledNow or AlreadyEnabled). NEVER silently falls back to Coherent-Host.
// Records owned vs borrowed separately so teardown never disables borrowed host edges.
inline bool init_peer_edges_strict(const int can_access[kWorld][kWorld],
                                   const PeerEnableOutcome enable_outcomes[kWorld][kWorld],
                                   PeerEdgeState& out) noexcept {
    out = PeerEdgeState{};
    for (int src = 0; src < kWorld; ++src) {
        for (int dst = 0; dst < kWorld; ++dst) {
            if (src == dst) continue;
            if (can_access[src][dst] != 1) return false;
        }
    }
    for (int src = 0; src < kWorld; ++src) {
        for (int dst = 0; dst < kWorld; ++dst) {
            if (src == dst) continue;
            const PeerEnableOutcome oc = enable_outcomes[src][dst];
            if (oc == PeerEnableOutcome::kEnabledNow) {
                out.owned[src][dst] = true;
            } else if (oc == PeerEnableOutcome::kAlreadyEnabled) {
                out.borrowed[src][dst] = true;
            } else {
                out.active = false;
                return false;
            }
        }
    }
    out.active = true;
    return true;
}

inline int collect_teardown_disable_edges(const PeerEdgeState& st,
                                          bool disable_mask[kWorld][kWorld]) noexcept {
    int count = 0;
    for (int src = 0; src < kWorld; ++src) {
        for (int dst = 0; dst < kWorld; ++dst) {
            const bool should_disable = (src != dst) && st.owned[src][dst] && !st.borrowed[src][dst];
            disable_mask[src][dst] = should_disable;
            if (should_disable) ++count;
        }
    }
    return count;
}

// ---------------------------------------------------------------------------
// 6. 0-ULP Fixed-Order 3-Rank Reduction: (v0 + v1) + v2
// ---------------------------------------------------------------------------

TP3_DV_HD inline float ordered_sum3_f32(int rank, float mine, float peer_a, float peer_b) noexcept {
    // peer_a = (rank + 1) % 3, peer_b = (rank + 2) % 3
    if (rank == 0) return (mine + peer_a) + peer_b;
    if (rank == 1) return (peer_b + mine) + peer_a;
    return (peer_a + peer_b) + mine;
}

// ---------------------------------------------------------------------------
// 7. Mailbox Layout & VRAM Budget Accounting
// ---------------------------------------------------------------------------

struct alignas(64) FlagLine {
    uint32_t value;
};
static_assert(sizeof(FlagLine) == 64, "FlagLine must occupy one cache line");

struct PpBoxFlags {
    FlagLine ready[2][2][kPpStripes];  // [bank][req][stripe]
    FlagLine ack[2][2][kPpStripes];    // [bank][req][stripe]
};

struct alignas(64) PpMailboxLayout {
    PpBoxFlags flags;
    unsigned char head_guard[256];
    uint32_t data_u32[2][2][kPpMaxRows * kThreads * 4];  // uint4 = 4x uint32_t (8 fp16/thread)
    unsigned char tail_guard[256];
};

struct R4InboxFlags {
    FlagLine ready[2][kR4Rows];
    FlagLine ack[2][kR4Rows];
};

struct alignas(64) R4MailboxLayout {
    R4InboxFlags flags;
    unsigned char head_guard[64];
    uint32_t data_u32[2][kR4Rows * kThreads * 4];
    unsigned char tail_guard[64];
};

struct VramBudget {
    size_t pp_box_bytes;
    size_t pp_mailbox_shared_bytes;
    size_t pp_mailbox_split_bytes;
    size_t pp_control_bytes;
    size_t r4_inbox_bytes;
    size_t r4_mailbox_both_bytes;
    size_t r4_control_bytes;
};

constexpr VramBudget compute_vram_budget() noexcept {
    constexpr size_t pp_box = sizeof(PpMailboxLayout);
    constexpr size_t r4_box = sizeof(R4MailboxLayout);
    return VramBudget{
        /*pp_box_bytes=*/pp_box,
        /*pp_mailbox_shared_bytes=*/size_t(kWorld) * pp_box,
        /*pp_mailbox_split_bytes=*/size_t(2 * kWorld) * pp_box,
        /*pp_control_bytes=*/sizeof(PpRing),
        /*r4_inbox_bytes=*/r4_box,
        /*r4_mailbox_both_bytes=*/size_t(2 * kWorld) * r4_box,
        /*r4_control_bytes=*/sizeof(R4Ring),
    };
}

}  // namespace herd::grouped_moe::tp3_dv

#undef TP3_DV_HD
