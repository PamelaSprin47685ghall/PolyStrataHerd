#include "saw/fine_key_gpu.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <limits>

namespace herd::saw::gpu {
namespace {
// These private numeric primitives mirror the checked S4/v1 primitives in
// gpu.hip. This bounded ablation is a separate TU and changes no existing
// provider; any future refactor must retain differential code/scale tests.
constexpr unsigned width = static_cast<unsigned>(channels);

__device__ float hadamard16(float x, float* shared) {
    const unsigned i = threadIdx.x;
    shared[i] = x;
    __syncthreads();
    for (unsigned s = 1; s < 16; s *= 2) {
        const float y = shared[i ^ s];
        const float z = (i & s) ? y - x : x + y;
        __syncthreads();
        shared[i] = z;
        x = z;
        __syncthreads();
    }
    return x * .25f;
}

__device__ float reduce(float x, float* shared, bool largest) {
    const unsigned i = threadIdx.x;
    shared[i] = x;
    __syncthreads();
    for (unsigned s = width / 2; s > 0; s /= 2) {
        if (i < s)
            shared[i] = largest ? fmaxf(shared[i], shared[i + s]) : shared[i] + shared[i + s];
        __syncthreads();
    }
    const float out = shared[0];
    __syncthreads();
    return out;
}

__device__ bool any_bad(bool bad, unsigned* flag) {
    if (threadIdx.x == 0) *flag = 0;
    __syncthreads();
    if (bad) atomicOr(flag, 1u);
    __syncthreads();
    const bool any = *flag != 0;
    __syncthreads();
    return any;
}

__device__ int nibble(const std::uint8_t* codes, unsigned i) {
    const int v = (codes[i / 2] >> (4u * (i % 2))) & 15;
    return v < 8 ? v : v - 16;
}

__device__ float stored_scale(std::uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// Seed from the native conversion; correct a possible FP32 double-rounding
// near a binary16 midpoint by comparing the original peak. The midpoint
// between adjacent half values times seven is exactly representable in FP32.
__device__ std::uint16_t peak_to_scale(float peak) {
    if (peak == 0.f) return 0x3c00u;
    constexpr std::uint16_t largest = 0x7bffu, overflow = 0x7c00u;
    constexpr float overflow_peak = 65520.f * 7.f;
    if (peak >= overflow_peak) return overflow;
    std::uint16_t bits = __half_as_ushort(__float2half_rn(peak / 7.f));
    if (bits == 0) return 1;
    if (bits == overflow) return largest;
    const float stored = stored_scale(bits);
    if (bits > 1) {
        const float lower = (stored_scale(bits - 1) + stored) * 3.5f;
        if (peak < lower || (peak == lower && (bits & 1u))) return bits - 1;
    }
    if (bits < largest) {
        const float upper = (stored_scale(bits + 1) + stored) * 3.5f;
        if (peak > upper || (peak == upper && (bits & 1u))) return bits + 1;
    }
    return bits;
}

// The quotient proposes a code only. Recheck exact half-integer
// boundaries against the original FP32 channel and stored half scale.
// A float division rounded to n+0.5 must not manufacture a tie.
__device__ int quantize(float x, float scale) {
    const float mag = fabsf(x);
    int code = __float2int_rn(fminf(7.f, mag / scale));
    const float lower = (static_cast<float>(code) - .5f) * scale;
    const float upper = (static_cast<float>(code) + .5f) * scale;
    const bool odd = (code & 1) != 0;
    if (code > 0 && (mag < lower || (mag == lower && odd))) --code;
    else if (code < 7 && (mag > upper || (mag == upper && odd))) ++code;
    return x < 0.f ? -code : code;
}

__global__ void encode_fine_key_kernel(const float* source, FineKeyRows dest, Status* status) {
    const auto row = static_cast<std::size_t>(blockIdx.x);
    const unsigned i = threadIdx.x;
    __shared__ float scratch[width];
    __shared__ int codes[width];
    __shared__ unsigned bad;
    float x = source[row * width + i];
    if (any_bad(!isfinite(x), &bad)) {
        if (i == 0) status[row] = Status::nonfinite_input;
        return;
    }
    x = hadamard16(x, scratch);
    if (any_bad(!isfinite(x), &bad)) {
        if (i == 0) status[row] = Status::nonfinite_input;
        return;
    }

    scratch[i] = fabsf(x);
    __syncthreads();
    const unsigned lane = i % fine_key_group_width;
    const unsigned group = i / fine_key_group_width;
    for (unsigned stride = fine_key_group_width / 2; stride > 0; stride /= 2) {
        if (lane < stride) scratch[i] = fmaxf(scratch[i],scratch[i+stride]);
        __syncthreads();
    }
    const auto bits = peak_to_scale(scratch[group * fine_key_group_width]);
    if (any_bad(bits >= 0x7c00u, &bad)) {
        if (i == 0) status[row] = Status::scale_overflow;
        return;
    }

    codes[i] = quantize(x,stored_scale(bits));
    __syncthreads();
    if (i % 2 == 0) {
        const auto packed = (static_cast<unsigned>(codes[i]) & 15u) |
            ((static_cast<unsigned>(codes[i+1]) & 15u) << 4u);
        dest.codes[row * code_bytes + i / 2] = static_cast<std::uint8_t>(packed);
    }
    if (lane == 0) dest.scales[row * fine_key_scale_words + group] = bits;
    if (i == 0) status[row] = Status::ok;
}

__global__ void decode_fine_key_native_f16_kernel(ConstFineKeyRows source, std::size_t start,
    std::uint16_t* output, std::size_t stride, Status* statuses) {
    const auto t = static_cast<std::size_t>(blockIdx.x), row = start + t;
    const unsigned i = threadIdx.x;
    __shared__ float scratch[width];
    __shared__ unsigned bad;
    const auto bits = source.scales[row * fine_key_scale_words + i / fine_key_group_width];
    const auto code = nibble(source.codes + row * code_bytes,i);
    if (any_bad(code == -8 || bits == 0 || bits >= 0x7c00u,&bad)) {
        if (i == 0) statuses[t] = Status::invalid_packed;
        return;
    }
    const float rotated = stored_scale(bits) * static_cast<float>(code);
    // H16 is self-inverse. Each butterfly stays within a single G64
    // group, so with these code/scale bounds its intermediate integer
    // multiples of the group's FP16 scale are exact in FP32.
    const float native = hadamard16(rotated,scratch);
    if (any_bad(!isfinite(native),&bad)) {
        if (i == 0) statuses[t] = Status::nonfinite_input;
        return;
    }
    const auto encoded = __half_as_ushort(__float2half_rn(native));
    if (any_bad((encoded & 0x7c00u) == 0x7c00u,&bad)) {
        if (i == 0) statuses[t] = Status::scale_overflow;
        return;
    }
    output[row*stride + i] = encoded;
    if (i == 0) statuses[t] = Status::ok;
}

struct FineHeads {
    ConstFineKeyRows keys[attend_span_max_kv_heads];
    diagnostic::PolyQ8ValueHead values[attend_span_max_kv_heads];
};

__global__ void attend_fine_key_kernel(const float* queries, FineHeads heads, unsigned query_heads,
    unsigned group, std::size_t start, float* output, Status* statuses) {
    __shared__ float scratch[width];
    __shared__ unsigned bad;
    const unsigned i = threadIdx.x, index = blockIdx.x;
    const unsigned head = (index % query_heads) / group;
    const std::size_t offset = static_cast<std::size_t>(index) * width;
    const std::size_t visible = start + index / query_heads + 1;
    const auto keys = heads.keys[head];
    const auto values = heads.values[head];
    const float q = hadamard16(queries[offset+i],scratch);
    if (any_bad(!isfinite(q), &bad)) {
        if (i == 0) statuses[index] = Status::nonfinite_input;
        return;
    }
    float m = -INFINITY, l = 0.f, acc = 0.f;
    for (std::size_t row = 0; row < visible; ++row) {
        const auto bits = keys.scales[row * fine_key_scale_words + i / fine_key_group_width];
        const int k = nibble(keys.codes + row * code_bytes, i);
        const auto v = diagnostic::load_poly_q8_value(values,row,i);
        if (any_bad(k == -8 || bits == 0 || bits >= 0x7c00u || !v.valid, &bad)) {
            if (i == 0) statuses[index] = Status::invalid_packed;
            return;
        }
        // Apply the per-channel group's scale before reducing over all 256
        // channels. The whole-head attention scale is still 1/sqrt(256).
        const float score = reduce(q * (stored_scale(bits) * static_cast<float>(k)),scratch,false) / 16.f;
        if (!isfinite(score)) {
            if (i == 0) statuses[index] = Status::nonfinite_input;
            return;
        }
        const float next = fmaxf(m,score);
        const float carry = l == 0.f ? 0.f : expf(m-next);
        const float weight = expf(score-next);
        l = l * carry + weight;
        acc = acc * carry + weight * v.value;
        m = next;
    }
    output[offset+i] = acc / l;
    if (i == 0) statuses[index] = Status::ok;
}

bool valid_count(std::size_t count) {
    // HIP grid.x guaranteed limit for these kernels.
    return count && count <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
        count <= std::numeric_limits<std::size_t>::max() / channels;
}
struct ByteRange {
    std::uintptr_t first = 0, end = 0;
};
template<class T> bool checked_range(const T* p, std::size_t count, ByteRange& range) {
    const auto first = reinterpret_cast<std::uintptr_t>(p);
    constexpr auto limit = std::numeric_limits<std::uintptr_t>::max();
    if (!p || first % alignof(T) || count > (limit - first) / sizeof(T)) return false;
    range = {first, first + count * sizeof(T)};
    return true;
}
bool overlap(ByteRange a, ByteRange b) { return a.first < b.end && b.first < a.end; }

bool strided_extent(std::size_t rows, std::size_t stride, std::size_t width,
                    std::size_t& count) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (!rows || stride < width || rows - 1 > (limit - width) / stride) return false;
    count = (rows - 1) * stride + width;
    return true;
}

 }  // namespace

hipError_t encode_fine_key_g64(const float* post_rope_k, FineKeyRows dest,
                               Status* statuses, hipStream_t stream) {
    ByteRange src,codes,scales,st;
    const auto n = dest.rows;
    if (!valid_count(n) || !checked_range(post_rope_k,n * channels,src) ||
        !checked_range(dest.codes,n * code_bytes,codes) ||
        !checked_range(dest.scales,n * fine_key_scale_words,scales) ||
        !checked_range(statuses,n,st) ||
        overlap(src,codes) || overlap(src,scales) || overlap(src,st) ||
        overlap(codes,scales) || overlap(codes,st) || overlap(scales,st))
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(encode_fine_key_kernel,dim3(static_cast<unsigned>(n)),dim3(width),0,stream,
                       post_rope_k,dest,statuses);
    return hipGetLastError();
}

hipError_t decode_fine_key_g64_native_f16(ConstFineKeyRows source, std::size_t start,
    std::size_t count, std::uint16_t* native_k, std::size_t native_row_stride,
    Status* statuses, hipStream_t stream) {
    if (!valid_count(count) || count > std::numeric_limits<std::size_t>::max() - start)
        return hipErrorInvalidValue;
    const auto end = start + count;
    ByteRange codes,scales,dst,st;
    std::size_t native_extent = 0;
    if (end > source.rows || end > std::numeric_limits<std::size_t>::max() / code_bytes ||
        !strided_extent(end,native_row_stride,channels,native_extent) ||
        !checked_range(source.codes,end*code_bytes,codes) ||
        !checked_range(source.scales,end*fine_key_scale_words,scales) ||
        !checked_range(native_k,native_extent,dst) ||
        !checked_range(statuses,count,st))
        return hipErrorInvalidValue;
    // Refine the checked absolute row extents to just this window. The
    // addresses stay integer here; invalid descriptors are never dereferenced.
    codes.first += start * code_bytes;
    scales.first += start * fine_key_scale_words * sizeof(std::uint16_t);
    dst.first += start * native_row_stride * sizeof(std::uint16_t);
    if (overlap(codes,scales) || overlap(codes,dst) || overlap(scales,dst) ||
        overlap(codes,st) || overlap(scales,st) || overlap(dst,st))
        return hipErrorInvalidValue;

    hipLaunchKernelGGL(decode_fine_key_native_f16_kernel,dim3(static_cast<unsigned>(count)),dim3(width),
                       0,stream,source,start,native_k,native_row_stride,statuses);
    return hipGetLastError();
}

hipError_t attend_span_fine_key_g64_q8_v(const float* queries, const ConstFineKeyRows* keys_by_head,
    const diagnostic::PolyQ8ValueHead* values_by_head, std::size_t kv_heads, std::size_t query_heads,
    std::size_t start, std::size_t tokens, float* output, Status* statuses, hipStream_t stream) {
    constexpr auto max_grid = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (!keys_by_head || !values_by_head || !kv_heads || kv_heads > attend_span_max_kv_heads ||
        !query_heads || query_heads % kv_heads || !tokens || tokens > max_grid / query_heads ||
        tokens > std::numeric_limits<std::size_t>::max() - start)
        return hipErrorInvalidValue;
    const auto blocks = tokens * query_heads, prefix = start + tokens;
    ByteRange qr,out,st;
    if (!valid_count(blocks) || !valid_count(prefix) ||
        !checked_range(queries,blocks * channels,qr) || !checked_range(output,blocks * channels,out) ||
        !checked_range(statuses,blocks,st) || overlap(qr,out) || overlap(qr,st) || overlap(out,st))
        return hipErrorInvalidValue;
    FineHeads heads{};
    const auto readable = [&](ByteRange codes,ByteRange scales) {
        return !overlap(out,codes) && !overlap(out,scales) &&
            !overlap(st,codes) && !overlap(st,scales);
    };
    for (std::size_t h=0; h<kv_heads; ++h) {
        const auto& k = keys_by_head[h];
        const auto& v = values_by_head[h];
        ByteRange kc,ks,vc,vs;
        std::size_t code_extent = 0, scale_extent = 0;
        if (k.rows < prefix || v.rows < prefix ||
            !checked_range(k.codes,prefix * code_bytes,kc) ||
            !checked_range(k.scales,prefix * fine_key_scale_words,ks) ||
            !strided_extent(prefix,v.code_row_stride,channels,code_extent) ||
            !strided_extent(prefix,v.scale_row_stride,channels/32,scale_extent) ||
            !checked_range(v.codes,code_extent,vc) || !checked_range(v.scale_bits,scale_extent,vs) ||
            !readable(kc,ks) || !readable(vc,vs))
            return hipErrorInvalidValue;
        heads.keys[h] = k;
        heads.values[h] = v;
    }
    hipLaunchKernelGGL(attend_fine_key_kernel,dim3(static_cast<unsigned>(blocks)),dim3(width),0,stream,
                       queries,heads,static_cast<unsigned>(query_heads),static_cast<unsigned>(query_heads/kv_heads),
                       start,output,statuses);
    return hipGetLastError();
}

}  // namespace herd::saw::gpu
