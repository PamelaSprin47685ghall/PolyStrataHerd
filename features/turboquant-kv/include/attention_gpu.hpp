#pragma once

#include <cstddef>
#include <cstdint>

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
    // Per-128-dim half-head FP16 V scales (row stride kv_heads * 2) for SAW-K4V4 v2; null otherwise.
    // K scales in SAW-K4V4 v2 likewise use row stride kv_heads * 2 (both K and V are in the
    // 128-pt Rademacher WHT rotated domain).
    const uint16_t* v_scales = nullptr;
    KvCodec codec = KvCodec::kTurbo3V;
};

struct Turbo3Seqs {
    static constexpr int kMax = 32;
    int n = 0;
    Turbo3SeqsRow row[kMax];
};

// Prefill. The causal and window semantics of attend() apply: token t sees the
// keys below pos + (whole ? rows : t + 1), clipped to the window when window is
// positive; ring wraps key positions modulo ring as attend_batch does.
//
// use_blas false accumulates in FP32 through the header-only gemm_q8 shape and
// needs no work buffer. use_blas true takes the half GEMM backend and stages
// rows in work, whose work_halves halves split into the K half and the V half
// (2048 rows of width values each is the upstream size). score carries the
// upstream split of score_floats floats: two thirds of the cells for scores,
// one third for the FP16 weights, plus the grouped-query area. blas is the
// opaque handle attend_batch takes and may be null with either backend: a null
// handle means "create and keep one here", so a caller never has to own the
// engine's handle to ask for the half backend.
//
// When spans is non-null and num_spans > 0, only the key ranges [lo0 + span.k0,
// lo0 + span.k0 + span.m) are evaluated (sub-chunked to scratch capacity), with
// ring == 0 required. When spans is null or num_spans == 0, the dense full loop runs.
void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
                           const uint16_t* k_scales, const uint8_t* v_blocks,
                           float* output, int dim, int heads, int kv_heads,
                           int64_t pos, int rows, bool whole, float scale,
                           int window, int ring, bool use_blas, void* blas,
                           float* score, size_t score_floats, void* work,
                           size_t work_halves, void* stream, bool k_turbo4 = false,
                           const uint16_t* v_scales = nullptr,
                           KvCodec codec = KvCodec::kTurbo3V,
                           const KeySpan* spans = nullptr, int num_spans = 0);

// Floats of split-K records one head of a keys-long sequence needs, i.e. the
// size of one Turbo3Seqs row's score buffer divided by heads. A caller sizes
// its per-row scratch with this function instead of repeating the formula.
int split_record_floats(int keys);

// Batched decode over up to kMax sequences in one launch family, so two
// concurrent streams read the cache once per layer instead of once per stream.
// The rows must share dim, heads and kv_heads; everything else is per row.
void attend_seqs_turbo3(const Turbo3Seqs& seqs, int dim, int heads,
                        int kv_heads, float scale, void* stream);

// Single-sequence decode that keeps split-K records per kv head in score
// (chunk * heads * score_stride floats, 258 per split: maximum, exponential
// sum, 256 rotated value sums), so the value stage adds no block-wide
// reduction and inverse-rotates once per output row. q8_values keeps the
// diagnostic Q8 V layout and skips the rotation, as attend() does for the
// existing tests. at and max_keys keep attend()'s meaning: a non-null at points
// on the device at the first position and max_keys bounds the visible cache, so
// a recorded graph never needs the position on the host; with at null the call
// falls back to pos and treats max_keys <= 0 as pos + tokens.
void attend_split_k_decode(const float* query, const int8_t* k_codes,
                           const uint16_t* k_scales, const uint8_t* v_blocks,
                           float* output, int dim, int heads, int kv_heads,
                           int64_t pos, int tokens, bool whole, float scale,
                           void* stream, bool q8_values, float* score,
                           int chunk, int score_stride,
                           const long long* at = nullptr, int max_keys = 0,
                           bool k_turbo4 = false,
                           const uint16_t* v_scales = nullptr,
                           KvCodec codec = KvCodec::kTurbo3V);

}  // namespace herd::turbo3
