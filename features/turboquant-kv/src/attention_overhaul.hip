// The overhaul's attention entry points. attention.hip keeps the resident kernels
// the existing tests exercise; this translation unit adds the three shapes the
// redesign needs and touches nothing there, so it cannot regress it.
//
//   attend_prefill_turbo3   upstream attend_batch's own block loop, with the value
//                           product's A operand read as Turbo3 blocks in the
//                           rotated basis and one inverse rotation per output row.
//   attend_split_k_decode   split-K records per kv head: the value stage adds no
//                           block-wide reduction of the key loop, and each V row
//                           decodes once for every query head of its kv head.
//   attend_seqs_turbo3      the same path for every sequence of a batched step.

#include "attention_gpu.hpp"
#include "bfla_prefill.hpp"
#include "turbo3_gpu.hpp"

#include <herd_gpu/runtime.hpp>
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"
#endif

// After the HIP headers: the header-only GEMM spells __half and the launch macros.
#if defined(__CUDACC__) && !defined(__HIPCC__)
// nvcc defers #pragma unroll's argument until after preprocessing; declare
// constexpr KUNROLL before the .cuh headers so it is visible at template
// definition time and suppress hip_prefill_gemm.cuh's macro fallback.
constexpr int KUNROLL = 2;
#define KUNROLL KUNROLL
#endif
#include "gemm_saw4.cuh"
#if defined(STRATA_HIP_ARCHS) && HIP_VERSION_MAJOR == 7 && HIP_VERSION_MINOR == 17
#include "saw4_prefill_gemm.cuh"
#endif
#include "gemm_turbo3.cuh"
#include "gemm_turbo4.cuh"
#include "saw4_gpu.hpp"
#include "turbo4_gpu.hpp"

#if defined(__CUDACC__) && !defined(__HIPCC__)
#undef KUNROLL
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <herd/env.hpp>

#if defined(__MUSA_BUILD__) && defined(__CUDACC__) && !defined(__HIPCC__)
#ifndef hipStreamIsCapturing
using hipStreamCaptureStatus = cudaStreamCaptureStatus;
constexpr auto hipStreamCaptureStatusNone = cudaStreamCaptureStatusNone;
#define hipStreamIsCapturing cudaStreamIsCapturing
#endif
#ifndef hipSetDevice
#define hipSetDevice cudaSetDevice
#endif
#endif

namespace herd::turbo3 {
namespace {

#include "attention_overhaul_p4_part1.cuh"
#include "attention_overhaul_p4_part2.cuh"
#include "attention_overhaul_p4_part3.cuh"
                        int kv_heads, float scale, void* stream) {
    if (seqs.n < 1 || seqs.n > Turbo3Seqs::kMax || heads <= 0 || kv_heads <= 0 ||
        dim != 256 || heads % kv_heads != 0 || heads / kv_heads < 1 ||
        heads / kv_heads > kHeadsPerKvMax) {
        std::fprintf(stderr, "herd::turbo3::attend_seqs_turbo3: unsupported shape or invalid arguments\n");
        std::abort();
    }
    int max_saw_splits = 0, saw_rows = 1;
    bool saw = heads == kv_heads * 8;
    for (int r = 0; r < seqs.n && saw; ++r) {
        const auto& row = seqs.row[r];
        if (row.tokens <= 0 || row.keys <= 0) continue;
        saw = row.codec == KvCodec::kSaw4K4V && row.keys > 128 && row.at && row.tokens <= 4 &&
              row.score_stride >= row.tokens * kRecord;
        if (!saw) break;
        saw_rows = std::max(saw_rows, row.tokens);
        max_saw_splits = std::max(max_saw_splits, saw_splits(row.max_room(),
                                                           row.score_stride / (row.tokens * kRecord)));
    }
    if (saw && max_saw_splits) {
        ov_launch_saw_seqs(seqs, seqs.n, saw_rows, max_saw_splits, kv_heads, scale,
                           reinterpret_cast<hipStream_t>(stream));
        ov_check("attend_seqs_turbo3 SAW4");
        return;
    }
    bool fast = seqs.n > 0;
    for (int r = 0; r < seqs.n && fast; ++r) {
        const Turbo3SeqsRow& row = seqs.row[r];
        if (row.tokens <= 0 || row.keys <= 0) continue;
        const KvCodec eff = ov_effective_codec(row.codec, row.k_turbo4);
        if ((row.keys > 4096 && eff != KvCodec::kSaw4K4V &&
             eff != KvCodec::kTurbo3V && eff != KvCodec::kTurbo4K3V) ||
            row.score_stride <= 0 || row.at == nullptr) fast = false;
    }
    if (fast) {
        for (int r = 0; r < seqs.n; ++r) {
            const Turbo3SeqsRow& row = seqs.row[r];
            if (row.tokens <= 0 || row.keys <= 0) continue;
            const KvCodec eff = ov_effective_codec(row.codec, row.k_turbo4);
            // BGEN verification adds a causal row without changing the target's
            // attention arithmetic. SAW4's skinny kernel packs the query and
            // partitions the keys differently from its multi-row kernel.
            if (eff == KvCodec::kSaw4K4V && row.tokens > 1) {
                // The public adapter accepts a single device position for the
                // whole sequence. Apply the causal offset on that same base.
                for (int t = 0; t < row.tokens; ++t) {
                    // Shift the query and output through `first`, not the
                    // device position pointer or its recorded graph argument.
                    const int room = t < 4 ? row.room(t) : row.keys;
                    ov_launch_split(row.q, row.k_codes, row.k_scales, row.v_blocks,
                                    row.out, heads, kv_heads, int64_t(room) - row.tokens,
                                    1, false, scale, stream, false, row.score,
                                    std::max(kRecord, row.score_stride / row.tokens),
                                    row.at, room, 0, t, row.v_scales, eff, false, row.window, row.ring);
                }
                continue;
            }
            ov_launch_split(row.q, row.k_codes, row.k_scales, row.v_blocks, row.out, heads,
                            kv_heads, int64_t(row.keys) - int64_t(row.tokens), row.tokens, false,
                            scale, stream, false, row.score, row.score_stride, row.at, row.keys,
                            0, 0, row.v_scales, eff, false, row.window, row.ring);
        }
        return;
    }
    int max_splits = 1, max_tokens = 1;
    for (int r = 0; r < seqs.n; ++r) {
        const Turbo3SeqsRow& row = seqs.row[r];
        const KvCodec eff = ov_effective_codec(row.codec, row.k_turbo4);
        const bool is_saw4 = (eff == KvCodec::kSaw4K4V);
        const bool is_turbo4 = (eff == KvCodec::kTurbo4K3V);
        if (!row.q || !row.out || !row.k_codes || (!is_turbo4 && !row.k_scales) || !row.v_blocks ||
            (is_saw4 && !row.v_scales) || row.tokens <= 0 || row.keys <= 0) {
            continue;   // an empty row of the batch is not an error
        }
        if (!row.score) {
            std::fprintf(stderr, "herd::turbo3::attend_seqs_turbo3: row %d needs its score records\n", r);
            std::abort();
        }
        const int splits = ov_splits_for(row.keys);
        if (splits > max_splits) max_splits = splits;
        if (row.tokens > max_tokens) max_tokens = row.tokens;
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    ov_split_seqs<<<dim3(unsigned(max_splits), unsigned(kv_heads) * unsigned(max_tokens),
                         unsigned(seqs.n)), dim3(256), 0, s>>>(seqs, heads, kv_heads, scale);
    ov_check("attend_seqs_turbo3");
    ov_merge_seqs<<<dim3(unsigned(heads), unsigned(max_tokens), unsigned(seqs.n)),
                    dim3(256), 0, s>>>(seqs, heads);
    ov_check("attend_seqs_turbo3");
}

#include "attention_overhaul_musa_tail.cuh"

}  // namespace herd::turbo3

#if defined(__MUSA_BUILD__)
namespace herd::saw4 {

void attend_saw4_hot_tail_musa(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                               const uint8_t* v_blocks, const uint16_t* v_scales,
                               const uint16_t* hot_k, const uint16_t* hot_v,
                               float* output, int heads, int kv_heads,
                               int64_t pos, int tokens, bool whole, float scale, void* stream,
                               float* score, int score_stride,
                               const long long* at, int max_keys, bool exact_saw,
                               const float* qg_gate, void* ph128_out,
                               bool* out_ph128_done) {
    herd::turbo3::ov_launch_saw4_hot_tail_musa(
        query, k_codes, k_scales, v_blocks, v_scales, hot_k, hot_v,
        output, heads, kv_heads, pos, tokens, whole, scale, stream,
        score, score_stride, at, max_keys, exact_saw,
        qg_gate, ph128_out, out_ph128_done);
}

void attend_saw4_selected_hot_tail_musa(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                                        const uint8_t* v_blocks, const uint16_t* v_scales,
                                        const uint16_t* hot_k, const uint16_t* hot_v,
                                        const int32_t* ids, const int32_t* counts, int capacity,
                                        int64_t total_pos, int total_rows, const long long* at,
                                        float* output, int heads, int kv_heads, int tokens, float scale,
                                        float* score, size_t score_floats, void* stream,
                                        const float* qg_gate, void* ph128_out,
                                        bool* out_ph128_done, int split_room_hint) {
    herd::turbo3::ov_launch_saw4_selected_hot_tail_musa(
        query, k_codes, k_scales, v_blocks, v_scales, hot_k, hot_v,
        ids, counts, capacity, total_pos, total_rows, at,
        output, heads, kv_heads, tokens, scale, score, score_floats, stream,
        qg_gate, ph128_out, out_ph128_done, split_room_hint);
}

}  // namespace herd::saw4
#endif
