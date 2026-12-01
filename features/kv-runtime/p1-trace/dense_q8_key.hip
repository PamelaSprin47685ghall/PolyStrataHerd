#include "dense_q8_key.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <limits>

namespace herd::kv::p1 {
namespace {

using herd::saw::gpu::Status;
constexpr unsigned threads = 256;
static_assert(dense_q8_key_width == 2 * threads);

enum Fault : unsigned { malformed = 1u, nonfinite = 2u, overflow = 4u };

__global__ void dense_q8_key_kernel(const std::int8_t* codes, const std::uint16_t* scales,
    std::size_t start, std::uint16_t* out, Status* statuses) {
    __shared__ unsigned failures;
    const unsigned lane = threadIdx.x;
    const auto row = start + static_cast<std::size_t>(blockIdx.x);
    const auto* const src = codes + row * dense_q8_key_width;
    const auto* const ss = scales + row * dense_q8_key_scale_width;
    std::uint16_t packed[2]{};
    unsigned fault = 0;
    if (!lane) failures = 0;
    __syncthreads();

#pragma unroll
    for (unsigned part = 0; part < 2; ++part) {
        const auto channel = lane + part * threads;
        const auto scale_bits = ss[channel / 32];
        if ((scale_bits & 0x7c00u) == 0x7c00u) {
            fault |= malformed;
            continue;
        }
        const float scale = __half2float(__ushort_as_half(scale_bits));
        // Preserve native FP32 signed multiply before half RNE narrowing.
        const float product = static_cast<float>(src[channel]) * scale;
        if (!isfinite(product)) {
            fault |= nonfinite;
            continue;
        }
        const auto bits = __half_as_ushort(__float2half_rn(product));
        if ((bits & 0x7c00u) == 0x7c00u) fault |= overflow;
        packed[part] = bits;
    }

    if (fault) atomicOr(&failures, fault);
    __syncthreads();
    if (failures) {
        if (!lane) statuses[blockIdx.x] =
            (failures & malformed) ? Status::invalid_packed :
            (failures & nonfinite) ? Status::nonfinite_input : Status::scale_overflow;
        return;
    }
    auto* const dest = out + row * dense_q8_key_width;
    dest[lane] = packed[0];
    dest[lane+threads] = packed[1];
    if (!lane) statuses[blockIdx.x] = Status::ok;
}

struct Range { std::uintptr_t begin, end; };

template<class T>
bool checked_range(const T* ptr, std::size_t n, Range& out) {
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    constexpr auto max = std::numeric_limits<std::uintptr_t>::max();
    if (!ptr || addr % alignof(T) || n > (max - addr) / sizeof(T)) return false;
    out = {addr, addr+n*sizeof(T)};
    return true;
}

bool overlaps(Range a, Range b) {
    return a.begin < b.end && b.begin < a.end;
}

}  // namespace

hipError_t decode_native_q8_key_dense_f16(const std::int8_t* codes, const std::uint16_t* scales,
    std::size_t source_rows, std::size_t start, std::size_t count, std::uint16_t* native_k,
    Status* statuses, hipStream_t stream) {
    if (!source_rows || source_rows > dense_q8_key_max_rows || start >= source_rows ||
        !count || count > source_rows - start) return hipErrorInvalidValue;
    Range r[4];
    // Include the entire declared source backing so a write cannot corrupt
    // either an earlier or future packed row reserved by the caller.
    if (!checked_range(codes,source_rows*dense_q8_key_width,r[0]) ||
        !checked_range(scales,source_rows*dense_q8_key_scale_width,r[1]) ||
        !checked_range(native_k,(start+count)*dense_q8_key_width,r[2]) ||
        !checked_range(statuses,count,r[3])) return hipErrorInvalidValue;
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned j = 0; j < i; ++j)
            if (overlaps(r[i],r[j])) return hipErrorInvalidValue;

    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    auto result = hipStreamIsCapturing(stream,&capture);
    if (result != hipSuccess) return result;
    if (capture != hipStreamCaptureStatusNone) return hipErrorInvalidValue;
    // Fail before enqueueing on a previously faulted caller stream.
    result = hipPeekAtLastError();
    if (result != hipSuccess) return result;
    hipLaunchKernelGGL(dense_q8_key_kernel,dim3(static_cast<unsigned>(count)),dim3(threads),
                       0,stream,codes,scales,start,native_k,statuses);
    return hipGetLastError();
}

}  // namespace herd::kv::p1
