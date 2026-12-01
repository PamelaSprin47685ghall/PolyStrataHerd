#pragma once

#include <strata/poly/kernels.hpp>
#include <hip/hip_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace herd::kv::p1 {

// Read-only view of externally written, native-domain PolyStrata Q8_0.
// Layout per array: codes [row][2 heads][256], scale bits
// [row][2 heads][8 FP16 groups]. All pointers are device pointers.
// The caller attests exact native writer bytes and the available prefix;
// this adapter never calls a cache writer or adopts engine cache pointers.
struct NativeSageQ8Cache {
    const std::int8_t* key_codes = nullptr;
    const std::uint16_t* key_scales = nullptr;
    const std::int8_t* value_codes = nullptr;
    const std::uint16_t* value_scales = nullptr;
    std::size_t committed_rows = 0; // all bytes ready to read, including a provisional append
};

// Mixed diagnostic view: native-domain FP16 K after unpack/inverse
// Hadamard, [row][2 physical heads][256], and exact native Q8_0 V.
// Scale layout on V is unchanged. K is never quantized to Q8 here.
struct NativeSageF16KQ8VCache {
    const std::uint16_t* key_half_bits = nullptr;
    const std::int8_t* value_codes = nullptr;
    const std::uint16_t* value_scales = nullptr;
    std::size_t committed_rows = 0;
};

// Borrow Sage Qwen35's original scratch for its exact native dispatch:
// score = score_, stage_work = awork_, q8_work = q8w_ cast to uint16_t*,
// work_halves = work_halves_ (one side, not both), blas = blas_,
// chunk = chunk_, max_context = opt_.max_context. A staged call uses
// awork_ and the appropriate half workspace(s) once, in the same native
// attend_batch invocation. The mixed reader uses only the original V half. Score and work must be exclusive to
// this engine evaluation on its ordinary compute stream.
struct NativeSageQ8Scratch {
    float* score = nullptr;
    float* stage_work = nullptr;
    std::uint16_t* q8_work = nullptr;
    std::size_t work_halves = 0;
    void* blas = nullptr;
    int chunk = 0;
    int max_context = 0;
};

enum class NativeSageQ8Route { short_attend, staged_attend_batch };

namespace native_q8_detail {
inline constexpr int dim = 256, query_heads = 16, kv_heads = 2;
inline constexpr int code_stride = kv_heads * dim, scale_stride = code_stride / 32;
inline constexpr int stage_rows = 32; // runtime.hpp::kStageRows at pinned upstream.
inline constexpr int max_rows = 128; // deliberately constrained quality image
inline constexpr float inv_sqrt_dim = 1.f / 16.f;
struct Range { std::uintptr_t begin, end; };

inline void hip_check(hipError_t status, const char* what) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string("kv-p1 native-q8 reader ") + what + ": " +
                                 hipGetErrorString(status));
}

// If upstream throws partway through enqueueing work, fence the borrowed
// workspace before unwinding. The caller still rejects the entire append.
struct FenceOnThrow {
    hipStream_t stream;
    bool needed = true;
    ~FenceOnThrow() { if (needed) (void)hipStreamSynchronize(stream); }
};

class Ranges {
    std::array<Range, 9> ranges_{};
    std::size_t count_ = 0;

public:
    template<class T> void add(const T* ptr, std::size_t elements, std::size_t alignment = alignof(T)) {
        const auto begin = reinterpret_cast<std::uintptr_t>(ptr);
        constexpr auto last = std::numeric_limits<std::uintptr_t>::max();
        if (!ptr || !elements || begin % alignment || elements > (last - begin) / sizeof(T) ||
            count_ == ranges_.size())
            throw std::invalid_argument("kv-p1 native-q8 reader invalid pointer, alignment, or length");
        const auto end = begin + elements * sizeof(T);
        for (std::size_t i = 0; i < count_; ++i)
            if (begin < ranges_[i].end && ranges_[i].begin < end)
                throw std::invalid_argument("kv-p1 native-q8 reader buffers overlap");
        ranges_[count_++] = {begin, end};
    }
};

}  // namespace native_q8_detail

// Pinned upstream d62dfac Qwen35::attn's native causal resident HIP branch,
// independently callable with exact Q8 K/V bytes. Call only from the
// dedicated one-sequence Sage logits driver after enforcing no pictures,
// graphs, ring/window, splitting, draft, alternate fattn_/fdec_ routes, or
// concurrent scratch reuse. Pass post-RoPE Q, before mul_sigmoid/wo.
// The caller owns backing capacity/residency and transaction state; host
// overlap checks cannot attest HIP allocation bounds.
//
// Pre-gate differential outline:
// 1. Append exact Q8 into external K/V on this stream; check write status
//    and keep this batch provisional. Preserve projected Q, K/V and pos.
// 2. Run this native reader into an independent native output (or enqueue
//    a same-stream copy before reuse). The function returns only after
//    the borrowed native scratch is released by the stream fence.
// 3. Run the same-CTA Q8/Q8 reader on that exact Q/K/V byte prefix, same
//    position and row count; independent output/status, no native
//    scratch shared concurrently. Fence, check every status and finite
//    vector, then compare FP64 metrics pre-gate; report the native route.
// 4. Commit/publish only if validation and explicit policy allow it; do
//    not silently use the alternate output on a fault.
namespace native_q8_detail {
template<class Cache>
inline NativeSageQ8Route attend_external(
    const float* q, const Cache& cache, std::int64_t pos, int rows,
    const NativeSageQ8Scratch& scratch, float* out, hipStream_t stream) {
    constexpr bool half_key = std::is_same_v<Cache, NativeSageF16KQ8VCache>;
    static_assert(half_key || std::is_same_v<Cache, NativeSageQ8Cache>);
    if (!stream || scratch.max_context < 1 || scratch.max_context > max_rows ||
        scratch.chunk < 1 || scratch.chunk > max_rows || rows < 1 ||
        pos < 0 || pos > scratch.max_context || rows > scratch.max_context - pos ||
        cache.committed_rows != static_cast<std::size_t>(pos + rows))
        throw std::invalid_argument("kv-p1 native-q8 reader invalid causal prefix or scratch plan");
    const bool staged = rows >= stage_rows;
    const auto rows_u = static_cast<std::size_t>(rows);
    const auto query_floats = rows_u * query_heads * dim;
    // Exact upstream score capacity, including optional HIP partial sums.
    const auto score_floats = static_cast<std::size_t>(scratch.chunk) * query_heads * scratch.max_context;
    Ranges ranges;
    ranges.add(q, query_floats, 16);
    ranges.add(out, query_floats, 16);
    const std::uint16_t* dense_k = nullptr;
    strata::poly::Kvq8 k{};
    if constexpr (half_key) {
        dense_k = cache.key_half_bits;
        // Native attend() reads four binary16 values in one aligned load.
        ranges.add(dense_k, cache.committed_rows * code_stride, 8);
    } else {
        ranges.add(cache.key_codes, cache.committed_rows * code_stride);
        ranges.add(cache.key_scales, cache.committed_rows * scale_stride);
        k = {cache.key_codes, cache.key_scales, 0, 0};
    }
    ranges.add(cache.value_codes, cache.committed_rows * code_stride);
    ranges.add(cache.value_scales, cache.committed_rows * scale_stride);
    ranges.add(scratch.score, score_floats, 16);
    if (staged) {
        if (!scratch.blas || scratch.work_halves < static_cast<std::size_t>(code_stride) ||
            scratch.work_halves > std::numeric_limits<std::size_t>::max() / 2)
            throw std::invalid_argument("kv-p1 native-q8 reader missing staged BLAS or Q8 work");
        const auto stage_floats = rows_u * query_heads * (dim + dim / 2 + 3) + 1;
        ranges.add(scratch.stage_work, stage_floats, 16);
        ranges.add(scratch.q8_work, 2 * scratch.work_halves);
    }
    hipStreamCaptureStatus capturing = hipStreamCaptureStatusNone;
    hip_check(hipStreamIsCapturing(stream, &capturing), "checking capture state");
    if (capturing != hipStreamCaptureStatusNone)
        throw std::runtime_error("kv-p1 native-q8 reader refuses graph capture");
    hip_check(hipPeekAtLastError(), "prior launch");
    const strata::poly::Kvq8 v{cache.value_codes, cache.value_scales, 0, 0};
    // Native HIP kv_rs_=0: effective row strides 512 codes and 16 scales.
    // Passing explicit Kvq8 rs=512 would change attend_batch's strided
    // dispatch when STRATA_HIP_PREFILL_FP32 is set, despite the same layout.
    FenceOnThrow fence{stream};
    if (staged) {
        auto* kw = half_key ? nullptr : scratch.q8_work;
        auto* vw = scratch.q8_work + scratch.work_halves;
        strata::poly::attend_batch(scratch.blas, q, dense_k, nullptr, pos, rows,
            scratch.score, score_floats, scratch.stage_work, out, dim, query_heads, kv_heads,
            inv_sqrt_dim, stream, 0, 0, false, k, v, kw, vw, scratch.work_halves);
    } else {
        strata::poly::attend(q, dense_k, nullptr, pos, rows, scratch.score, scratch.chunk,
            out, dim, query_heads, kv_heads, inv_sqrt_dim, stream, 0, 0, false, nullptr,
            0, /*score_floats*/ 0, k, v, nullptr, /*part_floats*/ score_floats);
    }
    const auto launch = hipPeekAtLastError();
    const auto complete = hipStreamSynchronize(stream);
    fence.needed = false;
    hip_check(launch, "launch");
    hip_check(complete, "completion");
    return staged ? NativeSageQ8Route::staged_attend_batch : NativeSageQ8Route::short_attend;
}
}  // namespace native_q8_detail

inline NativeSageQ8Route attend_native_sage_q8_external(
    const float* q, const NativeSageQ8Cache& cache, std::int64_t pos, int rows,
    const NativeSageQ8Scratch& scratch, float* out, hipStream_t stream) {
    return native_q8_detail::attend_external(q, cache, pos, rows, scratch, out, stream);
}

// Same pinned two-stage dispatch and scratch, but with native half K.
// The short read has the native half-key score kernel and Q8 value kernel;
// the staged read takes half K directly and dequantizes V only. K and V
// write paths are deliberately absent. The producer must check unpack
// status and finite FP16 K and fence on this stream before calling;
// a staged native reader must not share borrowed scratch with another
// outstanding native reader. This is not an asserted bitwise equivalence
// to a short Q8-K kernel or the G64 rotated Q/K reduction.
inline NativeSageQ8Route attend_native_sage_f16k_q8v_external(
    const float* q, const NativeSageF16KQ8VCache& cache, std::int64_t pos, int rows,
    const NativeSageQ8Scratch& scratch, float* out, hipStream_t stream) {
    return native_q8_detail::attend_external(q, cache, pos, rows, scratch, out, stream);
}
}  // namespace herd::kv::p1
