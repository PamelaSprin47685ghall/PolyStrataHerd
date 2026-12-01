#pragma once

#include <cstddef>
#include <cstdint>

namespace herd::leapquant {

// Compact LeapQuant V5 head state stored at native compact stride (41,024 bytes/head
// instead of upstream's 65,536-byte 128x128 FP32 matrix -> 37.4% real physical VRAM
// reduction across every GDN layer, sequence slot, and speculative snapshot).
//
// LQV5HEAD = clean break from LQV4HEAD (45,136 B, W=16).  Preserves group-4 INT8
// residuals (32 FP16 scales per 128-wide row, 1 scale per packed uint32 word) and
// rank-4 low-rank outer-product compensation with a W=12 deferred journal (the W=8
// variant drifted the materialized state to 2.77e-3, above the 2.5e-3 quality bar;
// W=12 restores proven accuracy while still saving 24,512 B/head vs the native slot).
inline constexpr std::uint64_t kPackMagic = 0x4C51563548454144ull;  // "LQV5HEAD"
inline constexpr int kHeadDim = 128;
inline constexpr int kMaxRank = 4;
inline constexpr int kMaxWindow = 12;
inline constexpr int kGroupDim = 4;
inline constexpr int kGroupsPerRow = kHeadDim / kGroupDim;  // 32

// Uncompressed native FP32 head state geometry (for materialize / upgrade_from_fp32).
inline constexpr std::size_t kFp32HeadFloats = std::size_t(kHeadDim) * std::size_t(kHeadDim);
inline constexpr std::size_t kFp32HeadBytes = kFp32HeadFloats * sizeof(float);

// FP16 bit pattern for a NaN, stored in the codec so a corrupt or non-finite
// input group is observable instead of being silently zeroed.
inline constexpr std::uint16_t kHalfNanBits = 0x7e00u;

struct alignas(8) PackedHeadHeader {
    std::uint64_t magic;
    std::uint32_t j_count;
    std::uint32_t rank;
};

struct PackedJournalEntry {
    float decay;
    float k[kHeadDim];
    float d[kHeadDim];
};

// residual[j][i] holds the INT8 code of element (j, i).  group_scale[j][g] is the
// IEEE-754 half bit pattern of the scale that decodes columns [4g, 4g+4) of row
// j: value = scale * int8_code.  A non-finite scale (kHalfNanBits) marks a group
// that received non-finite input; readers propagate NaN instead of clipping.
struct PackedHead {
    PackedHeadHeader hdr;
    std::int8_t residual[kHeadDim][kHeadDim];
    std::uint16_t group_scale[kHeadDim][kGroupsPerRow];
    float comp_u[kMaxRank][kHeadDim];
    float comp_v[kMaxRank][kHeadDim];
    PackedJournalEntry journal[kMaxWindow];
};

inline constexpr std::size_t kPackedHeadBytes = sizeof(PackedHead);
inline constexpr std::size_t kPackedHeadFloats = kPackedHeadBytes / sizeof(float);

static_assert(sizeof(PackedHeadHeader) == 16, "PackedHeadHeader must be 16 bytes");
static_assert(sizeof(PackedJournalEntry) == 1028, "PackedJournalEntry must be 1028 bytes");
static_assert(sizeof(PackedHead::group_scale) == std::size_t(kHeadDim) * kGroupsPerRow * 2,
              "group_scale must be 2 bytes per (row, group)");
static_assert(offsetof(PackedHead, hdr) == 0, "hdr offset mismatch");
static_assert(offsetof(PackedHead, residual) == 16, "residual offset mismatch");
static_assert(offsetof(PackedHead, group_scale) == 16400, "group_scale offset mismatch");
static_assert(offsetof(PackedHead, comp_u) == 24592, "comp_u offset mismatch");
static_assert(offsetof(PackedHead, comp_v) == 26640, "comp_v offset mismatch");
static_assert(offsetof(PackedHead, journal) == 28688, "journal offset mismatch");
static_assert(kPackedHeadBytes == 41024, "PackedHead size must be exactly 41,024 bytes");
static_assert(kPackedHeadBytes % 16 == 0, "PackedHead must be 16-byte aligned");
static_assert(kPackedHeadFloats == 10256, "PackedHead float stride must be 10,256");
static_assert(kPackedHeadBytes <= kFp32HeadBytes, "PackedHead must fit inside native FP32 slot");

struct Config {
    bool enabled = false;
    int window = kMaxWindow;  // [1, kMaxWindow]
    int rank = kMaxRank;      // [0, kMaxRank]
};

// Parse HERD_LEAP (unset/""/"0"/"off"/"none" => disabled; "1"/"on" => enabled; else fail-closed abort),
// plus optional HERD_LEAP_WINDOW ([1,12]) and HERD_LEAP_RANK ([0,4]).
Config parse_config_from_env();

// Mirrors strata::poly::SeqStates layout without requiring upstream headers.
struct SeqBatch {
    static constexpr int kMax = 32;
    int n = 0;
    int first[kMax] = {};
    int rows[kMax] = {};
    float* state[kMax] = {};
    float* snap[kMax] = {};
};

// Compact-stride compressed-state replacement for strata::poly::gdn_step (dim == 128).
// Each head slot occupies kPackedHeadFloats floats (41,024 B).  Zero-initialized slots
// upgrade in place to LQV5HEAD without reading past kPackedHeadFloats; non-zero slots
// lacking kPackMagic fail-closed by poisoning outputs with NaN.
void leap_gdn_step(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    float* s,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    float* snap,
    std::size_t stride,
    unsigned snaps,
    const Config& cfg);

// Compact-stride compressed-state replacement for strata::poly::gdn_step_seqs (dim == 128).
void leap_gdn_step_seqs(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    const Config& cfg);

// Decompress compact [v_heads][kPackedHeadFloats] LQV5HEAD state into separate
// [v_heads][128][128] FP32 buffer dst_fp32.  src_compact and dst_fp32 must not alias.
void leap_gdn_materialize(
    const float* src_compact,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream);

// Compress full [v_heads][128][128] FP32 state src_fp32 into separate compact
// [v_heads][kPackedHeadFloats] LQV5HEAD buffer dst_compact.  src_fp32 and dst_compact
// must not alias.
void leap_gdn_upgrade_from_fp32(
    const float* src_fp32,
    float* dst_compact,
    int v_heads,
    int dim,
    const Config& cfg,
    void* stream);

// Spinlock-guarded persistent 2 MiB (v_heads * 65,536 B) FP32 device scratch buffer
// used by Qwen35::gdn_block_pass so compact B.s never overflows during upstream FP32 calls.
bool leap_gdn_stream_is_capturing(void* stream);
float* leap_gdn_fp32_scratch_acquire(int v_heads, int dim, void* stream = nullptr);
void leap_gdn_fp32_scratch_release(void* stream);

// Stream-ordered Device-to-Host memcpy helper (keeps seams.cpp free of HIP headers).
void leap_gdn_d2h_async(void* dst_host, const void* src_dev, std::size_t bytes, void* stream);

// Block until the stream completes; fail-closed if called while the stream is capturing
// (HIP graph capture forbids synchronization). Exists so seams.cpp stays HIP-header free.
void leap_gdn_stream_sync(void* stream);

}  // namespace herd::leapquant
