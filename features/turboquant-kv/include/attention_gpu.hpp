#pragma once

#include <cstddef>
#include <cstdint>

namespace herd::bfla { struct DevicePlan; struct GroupPlan; }

namespace herd::turbo3 {

// Q and output are [tokens, heads, dim]. Each K row has kv_heads*dim
// int8 codes followed by kv_heads*dim/32 FP16 scales; normally V is
// [key position, kv_heads, dim / 128, 50 bytes]. In diagnostic builds,
// q8_values selects the same Q8 row layout for V and skips inverse WHT.
// dim must be 256 and heads must be divisible by kv_heads. score provides
// chunk * heads * score_stride floats; score_stride is the cache capacity.
// The production Turbo3 path may use each row as split-K records of 258
// floats (max, sum, and 256 rotated value sums), reusing it across chunks;
// short contexts and Q8 diagnostics use the score/softmax/value path instead.
// When at is not
// null it points to a device-resident first position and max_keys bounds the
// cache; otherwise pos supplies the first position. The call is asynchronous.
void attend(const float* query, const void* keys, const void* values,
            float* output, int dim, int heads, int kv_heads, int64_t pos,
            int tokens, bool whole, const long long* at, int max_keys,
            float scale, void* stream, bool q8_values, float* score, int chunk, int score_stride);

// Chunk K/V contain key_count local rows beginning at global key_first.
// ml is [tokens, heads, 2] (running maximum, exponential sum). Between
// chunks out holds the unnormalized weighted sum in the V basis (original
// coordinates for q8_values, rotated otherwise). first initializes this state;
// last normalizes and, for Turbo3, inverse-rotates out.
// Chunks for the same state must be submitted in order on the same stream.
void attend_chunk(const float* q, const void* k, const void* v, float* out,
                  float* ml, int dim, int heads, int kv_heads, int64_t pos,
                  int tokens, bool whole, int64_t key_first, int key_count,
                  bool first, bool last, float scale, void* stream, bool q8_values = false);

// ---- Overhaul API: split Q8_0 K + Turbo3 V ---------------------------------
//
// K is two allocations exactly as upstream allocates them: k_codes holds width
// int8 codes per row with row stride width, k_scales holds width/32 FP16 scales
// per row with row stride width/32. That pair is what store_q8_at writes and
// what Kvq8{codes, scales, 0, 0} reads, so the GEMM paths see rs = ss = 0 and
// are neither strided nor forced through the dequantise-then-multiply route.
//
// V is [key position, kv_heads, dim/128, 50 bytes]. Nothing here inverse-rotates
// per key: the forward rotation is orthogonal and the softmax weights are
// per-key scalars, so a weighted sum in the rotated basis inverse-rotates once
// per output row instead of once per key.

// One sequence of a batched decode. q and out are [tokens, heads, dim];
// keys is the visible cache length of this sequence and at, when not null,
// points on the device at the first position (null makes pos the first
// position, as in attend()). score and wt may be null; when non-null, score
// holds chunk * heads * score_stride floats of split-K records.
enum class KvCodec : int {
    kTurbo3V = 0,
    kTurbo4K3V = 1,
    kSaw4K4V = 2,
};

struct KeySpan {
    int k0;
    int m;
};

inline constexpr KvCodec effective_codec(KvCodec codec, bool k_turbo4) noexcept {
    return (codec == KvCodec::kTurbo3V && k_turbo4) ? KvCodec::kTurbo4K3V : codec;
}

struct Turbo3SeqsRow {
    const float* q;
    float* out;
    const int8_t* k_codes;
    const uint16_t* k_scales;
    const uint8_t* v_blocks;
    const long long* at;
    int keys;
    int tokens;
    float* score;
    float* wt;
    // Floats of score the row owns, divided by heads: the capacity the short-context
    // fast path tests before it stages its two score planes.  The split path ignores it.
    int score_stride = 0;
    // K rows are Turbo4 blocks (width / 128 * 66 bytes, 4-bit indices in the
    // rotated basis) when set: k_codes then holds them and k_scales is
    // ignored, so a null k_scales is legal only in this mode.
    bool k_turbo4 = false;
    // Zero retains the consecutive chain convention; otherwise at[i * at_stride]
    // is the absolute position of query i.
    uint8_t at_stride = 0;
    // Per-128-dim half-head FP16 V scales (row stride kv_heads * 2) for SAW-K4V4 v2; null otherwise.
    // K scales in SAW-K4V4 v2 likewise use row stride kv_heads * 2 (both K and V are in the
    // 128-pt Rademacher WHT rotated domain).
    const uint16_t* v_scales = nullptr;
    KvCodec codec = KvCodec::kTurbo3V;
    // The short consecutive chain can cross at most one room boundary.
    int second_room = 0;

#if defined(__HIP__) || defined(__CUDACC__)
    __host__ __device__
#endif
    int room(int row) const {
        return second_room && row >= room_change ? second_room : keys;
    }
#if defined(__HIP__) || defined(__CUDACC__)
    __host__ __device__
#endif
    int max_room() const { return room(tokens - 1); }
    // Optional disjoint scratch for the last tail_heads query heads, packed
    // by query then head, with the same record stride as score.
    float* score_tail = nullptr;
    int tail_heads = 0;
    int room_change = 1;
    // Optional sliding window and power-of-two ring wrap for SAW4 decode.
    int window = 0;
    int ring = 0;
};

struct Turbo3Seqs {
    static constexpr int kMax = 32;
    int n = 0;
    Turbo3SeqsRow row[kMax];
};

// Host submission of a strided-batched FP16-input, FP32-output GEMM. The
// caller supplies its existing BLAS handle, already bound to the stream.
using PrefillHalfGemm = void (*)(void* blas, bool transpose_a, int m, int n, int k,
    float alpha, const void* a, int lda, int64_t stride_a, const void* b, int ldb,
    int64_t stride_b, float beta, float* c, int ldc, int64_t stride_c, int batches);

// Scratch partition for the FP32 prefill path. The remaining arena holds
// at least four score cells per head; small arenas can use split-K instead.
inline constexpr size_t prefill_reserve_floats(int heads, int dim) {
    const size_t query = size_t(16) * heads * dim;
    return query > (size_t(8) << 20) ? query : size_t(8) << 20;
}

// Prefill. The causal and window semantics of attend() apply: token t sees the
// keys below pos + (whole ? rows : t + 1), clipped to the window when window is
// positive; ring wraps key positions modulo ring as attend_batch does.
//
// Normally compressed K/V are read directly by the FP32 GEMMs. A SAW4
// device plan can use half_gemm for its exact-size retained prefix; its FP16
// staging and the FP32 score/output tiles reuse the caller's score arena.
//
// Nonempty spans must be sorted, disjoint, and used with ring == 0. For each
// query chunk they select ranges relative to its first visible key (absolute
// positions when window == 0); the per-query causal mask still applies. A
// chunk with no intersecting ranges falls back to dense attention.
void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
                           const uint16_t* k_scales, const uint8_t* v_blocks,
                           float* output, int dim, int heads, int kv_heads,
                           int64_t pos, int rows, bool whole, float scale,
                           int window, int ring, bool use_blas, void* blas,
                           float* score, size_t score_floats, void* work,
                           size_t work_halves, void* stream, bool k_turbo4 = false,
                           const uint16_t* v_scales = nullptr,
                           KvCodec codec = KvCodec::kTurbo3V,
                           const KeySpan* spans = nullptr, int num_spans = 0,
                           const bfla::DevicePlan* device_plan = nullptr,
                           PrefillHalfGemm half_gemm = nullptr,
                           const bfla::GroupPlan* group_plan = nullptr);

// Floats of split-K records one head of a keys-long sequence needs, i.e. the
// size of one Turbo3Seqs row's score buffer divided by heads. A caller sizes
// its per-row scratch with this function instead of repeating the formula.
int split_record_floats(int keys);
// Per-head records preserving the unpacked/packed skinny SAW split geometry.
int saw_record_floats(int room);

// Batched decode over up to kMax sequences in one launch family, so two
// concurrent streams read the cache once per layer instead of once per stream.
// The rows must share dim, heads and kv_heads; everything else is per row.
void attend_seqs_turbo3(const Turbo3Seqs& seqs, int dim, int heads,
                        int kv_heads, float scale, void* stream);

// SAW4 graph nodes for fixed slot and split bounds. Device descriptors may
// change width, positions and scratch on replay; tokens=0 skips a dense slot.
void attend_saw4_device(const Turbo3SeqsRow* rows, int slots, int width, int splits,
                        int kv_heads, float scale, void* stream);
int saw_split_count(int room);

// Single-sequence decode that keeps split-K records per kv head in score
// (chunk * heads * score_stride floats, 258 per split: maximum, exponential
// sum, 256 rotated value sums), so the value stage adds no block-wide
// reduction and inverse-rotates once per output row. q8_values keeps the
// diagnostic Q8 V layout and skips the rotation, as attend() does for the
// existing tests. at and max_keys keep attend()'s meaning: a non-null at points
// on the device at the first position and max_keys bounds the visible cache, so
// a recorded graph never needs the position on the host; with at null the call
// falls back to pos and treats max_keys <= 0 as pos + tokens. On MUSA SAW4
// builds, non-null hot_k/hot_v routes to the zero-in-loop-branch two-segment
// hybrid scan (cold SAW4 [0, n & ~63) + hot 128-slot H128-FP16 [n & ~63, n)).
void attend_split_k_decode(const float* query, const int8_t* k_codes,
                           const uint16_t* k_scales, const uint8_t* v_blocks,
                           float* output, int dim, int heads, int kv_heads,
                           int64_t pos, int tokens, bool whole, float scale,
                           void* stream, bool q8_values, float* score,
                           int chunk, int score_stride,
                           const long long* at = nullptr, int max_keys = 0,
                           bool k_turbo4 = false,
                           const uint16_t* v_scales = nullptr,
                           KvCodec codec = KvCodec::kTurbo3V,
                           bool exact_saw = false,
                           const uint16_t* hot_k = nullptr,
                           const uint16_t* hot_v = nullptr,
                           int window = 0,
                           int ring = 0);

// Sparse split-K over per-query device-selected key IDs. Q is already in
// the key codec's basis. IDs are [tokens, capacity], with a count per row;
// score is stream-local scratch, reusable as soon as the merge is enqueued.
void attend_selected_turbo3(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                            const uint8_t* v_blocks, const uint16_t* v_scales, KvCodec codec,
                            const int32_t* ids, const int32_t* counts, int capacity,
                            float* output, int heads, int kv_heads, int tokens, float scale,
                            float* score, size_t score_floats, void* stream,
                            int split_room_hint = -1);

#if defined(__MUSA_BUILD__)
// Batched multi-sequence sparse SAW4 attention on MUSA (up to 8 slots, fused qg_gate + ph128_out).
struct Saw4SelectedSeqsRow {
    const float* q = nullptr;
    float* out = nullptr;
    const int8_t* k_codes = nullptr;
    const uint16_t* k_scales = nullptr;
    const uint8_t* v_blocks = nullptr;
    const uint16_t* v_scales = nullptr;
    const int32_t* ids = nullptr;
    const int32_t* counts = nullptr;
    float* score = nullptr;
    const float* qg_gate = nullptr;
    int capacity = 0;
    int tokens = 0;
    int score_stride = 0;
    int row_base = 0;
};
struct Saw4SelectedSeqs {
    static constexpr int kMax = 8;
    int n = 0;
    Saw4SelectedSeqsRow row[kMax];
};

void attend_saw4_selected_seqs_musa(const Saw4SelectedSeqs& seqs, int heads, int kv_heads,
                                    float scale, void* stream,
                                    void* ph128_out = nullptr, int ph128_total_rows = 0,
                                    bool* out_ph128_done = nullptr);
#endif

}  // namespace herd::turbo3
