#include "saw/gpu.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <limits>
#include <type_traits>

namespace herd::saw::gpu {
namespace {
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

__global__ void encode_kernel(const float* source, Rows dest, bool rotate, Status* status) {
    const std::size_t row = blockIdx.x;
    const unsigned i = threadIdx.x;
    __shared__ float scratch[width];
    __shared__ int codes[width];
    __shared__ unsigned bad;
    float x = source[row * width + i];
    if (any_bad(!isfinite(x), &bad)) {
        if (i == 0) status[row] = Status::nonfinite_input;
        return;
    }
    if (rotate) x = hadamard16(x, scratch);
    if (any_bad(!isfinite(x), &bad)) {
        if (i == 0) status[row] = Status::nonfinite_input;
        return;
    }
    const float peak = reduce(fabsf(x), scratch, true);
    const auto bits = peak_to_scale(peak);
    if (bits >= 0x7c00u) {
        if (i == 0) status[row] = Status::scale_overflow;
        return;
    }
    const float stored = stored_scale(bits);
    codes[i] = quantize(x, stored);
    __syncthreads();
    if ((i % 2u) == 0) {
        const auto packed = (static_cast<unsigned>(codes[i]) & 15u)
            | ((static_cast<unsigned>(codes[i + 1]) & 15u) << 4u);
        dest.codes[row * code_bytes + i / 2] = static_cast<std::uint8_t>(packed);
    }
    if (i == 0) {
        dest.scales[row] = bits;
        status[row] = Status::ok;
    }
}

__global__ void decode_kernel(ConstRows source, float* dest, bool inverse_rotate, Status* status) {
    const std::size_t row = blockIdx.x;
    const unsigned i = threadIdx.x;
    __shared__ float scratch[width];
    __shared__ unsigned bad;
    const auto bits = source.scales[row];
    const int n = nibble(source.codes + row * code_bytes, i);
    if (any_bad(n == -8 || bits == 0 || bits >= 0x7c00u, &bad)) {
        if (i == 0) status[row] = Status::invalid_packed;
        return;
    }
    float x = stored_scale(bits) * static_cast<float>(n);
    if (inverse_rotate) x = hadamard16(x, scratch);
    dest[row * width + i] = x;
    if (i == 0) status[row] = Status::ok;
}

template<class Keys, class Values>
__device__ __forceinline__ void attend_cta(const float* query, Keys keys, Values values,
                                          std::size_t visible, bool rotated, float* output, Status* status,
                                          float* scratch, unsigned* bad) {
    const unsigned i = threadIdx.x;
    if (visible == 0) {
        if (i == 0) *status = Status::no_visible_key;
        return;
    }
    constexpr bool q8_k = std::is_same_v<Keys, diagnostic::PolyQ8Head>;
    constexpr bool q8_v = std::is_same_v<Values, diagnostic::PolyQ8Head>;
    const float q = q8_k ? query[i] : hadamard16(query[i], scratch);
    if (any_bad(!isfinite(q), bad)) {
        if (i == 0) *status = Status::nonfinite_input;
        return;
    }
    float m = -INFINITY, l = 0.f, acc = 0.f;
    for (std::size_t row = 0; row < visible; ++row) {
        std::uint16_t skb = 0;
        int k = 0;
        diagnostic::ValueLane q8_key{0.f, true};
        if constexpr (q8_k) {
            q8_key = diagnostic::load_poly_q8_value(keys, row, i);
        } else {
            skb = keys.scales[row];
            k = nibble(keys.codes + row * code_bytes, i);
        }
        std::uint16_t svb = 0;
        int v = 0;
        diagnostic::ValueLane q8{0.f, true};
        if constexpr (q8_v) {
            q8 = diagnostic::load_poly_q8_value(values, row, i);
        } else {
            svb = values.scales[row];
            v = nibble(values.codes + row * code_bytes, i);
        }
        const bool bad_v = q8_v ? !q8.valid : (v == -8 || svb == 0 || svb >= 0x7c00u);
        const bool bad_k = q8_k ? !q8_key.valid : (k == -8 || skb == 0 || skb >= 0x7c00u);
        if (any_bad(bad_k || bad_v, bad)) {
            if (i == 0) *status = Status::invalid_packed;
            return;
        }
        float score;
        if constexpr (q8_k)
            score = reduce(q * q8_key.value, scratch, false) * (1.f / 16.f);
        else
            score = reduce(q * static_cast<float>(k), scratch, false) *
                (stored_scale(skb) / 16.f);
        if (!isfinite(score)) {
            if (i == 0) *status = Status::nonfinite_input;
            return;
        }
        const float next = fmaxf(m, score);
        const float carry = l == 0.f ? 0.f : expf(m - next);
        const float weight = expf(score - next);
        l = l * carry + weight;
        if constexpr (q8_v)
            acc = acc * carry + weight * q8.value;
        else
            acc = acc * carry + (weight * stored_scale(svb)) * static_cast<float>(v);
        m = next;
    }
    const float raw = acc / l;
    output[i] = rotated ? hadamard16(raw, scratch) : raw;
    if (i == 0) *status = Status::ok;
}

__global__ void attend_kernel(const float* query, ConstRows keys, ConstRows values,
                              std::size_t visible, bool rotated, float* output, Status* status) {
    __shared__ float scratch[width];
    __shared__ unsigned bad;
    attend_cta(query, keys, values, visible, rotated, output, status, scratch, &bad);
}

template<class Keys, class Values> struct Heads {
    Keys keys[attend_span_max_kv_heads];
    Values values[attend_span_max_kv_heads];
};

template<class Keys, class Values>
__global__ void attend_span_kernel(const float* queries, Heads<Keys, Values> heads, unsigned query_heads,
                                   unsigned group, std::size_t start, bool rotated,
                                   float* output, Status* status) {
    __shared__ float scratch[width];
    __shared__ unsigned bad;
    const unsigned index = blockIdx.x, head = (index % query_heads) / group;
    const auto offset = static_cast<std::size_t>(index) * width;
    const auto visible = start + index / query_heads + 1;
    attend_cta(queries + offset, heads.keys[head], heads.values[head], visible, rotated,
               output + offset, status + index, scratch, &bad);
}

__global__ void validate_finite_rows_kernel(const float* source, std::size_t row_width,
                                            Status* statuses) {
    __shared__ unsigned bad;
    const auto row = static_cast<std::size_t>(blockIdx.x);
    const float* src = source + row * row_width;
    bool lane_bad = false;
    for (std::size_t i = threadIdx.x; i < row_width; i += width)
        lane_bad |= !isfinite(src[i]);
    const bool failed = any_bad(lane_bad, &bad);
    if (threadIdx.x == 0) statuses[row] = failed ? Status::nonfinite_input : Status::ok;
}

bool valid_count(std::size_t count) {
    // HIP grid.x guaranteed limit for these kernels.
    return count && count <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
        count <= std::numeric_limits<std::size_t>::max() / channels;
}
template<class T> bool valid_rows(T rows) {
    return rows.codes && rows.scales && valid_count(rows.count) &&
        reinterpret_cast<std::uintptr_t>(rows.scales) % alignof(std::uint16_t) == 0;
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

template<class Keys, class Values>
hipError_t launch_span(const float* queries, const Keys* keys_by_head, const Values* values_by_head,
                        std::size_t kv_heads, std::size_t query_heads, std::size_t start,
                        std::size_t tokens, bool rotated_values, float* output, Status* statuses,
                        hipStream_t stream) {
    constexpr auto max_grid = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (!keys_by_head || !values_by_head || !kv_heads || kv_heads > attend_span_max_kv_heads ||
        !query_heads || query_heads % kv_heads != 0 || !tokens || tokens > max_grid / query_heads ||
        tokens > std::numeric_limits<std::size_t>::max() - start)
        return hipErrorInvalidValue;
    const auto blocks = tokens * query_heads, prefix = start + tokens;
    ByteRange qr, out, st;
    if (!valid_count(blocks) || !valid_count(prefix) ||
        !checked_range(queries, blocks * channels, qr) || !checked_range(output, blocks * channels, out) ||
        !checked_range(statuses, blocks, st) || overlap(qr, out) || overlap(qr, st) || overlap(out, st))
        return hipErrorInvalidValue;
    Heads<Keys, Values> heads{};
    const auto read_ranges = [&](ByteRange codes, ByteRange scales) {
        return !overlap(out, codes) && !overlap(out, scales) &&
               !overlap(st, codes) && !overlap(st, scales);
    };
    const auto check_head = [&](auto cache) {
        ByteRange codes, scales;
        if constexpr (std::is_same_v<decltype(cache), diagnostic::PolyQ8Head>) {
            std::size_t code_extent = 0, scale_extent = 0;
            return cache.rows >= prefix &&
                strided_extent(prefix, cache.code_row_stride, channels, code_extent) &&
                strided_extent(prefix, cache.scale_row_stride, channels / 32, scale_extent) &&
                checked_range(cache.codes, code_extent, codes) &&
                checked_range(cache.scale_bits, scale_extent, scales) && read_ranges(codes, scales);
        } else {
            return valid_rows(cache) && cache.count >= prefix &&
                checked_range(cache.codes, prefix * code_bytes, codes) &&
                checked_range(cache.scales, prefix, scales) && read_ranges(codes, scales);
        }
    };
    for (std::size_t h = 0; h < kv_heads; ++h) {
        if (!check_head(keys_by_head[h]) || !check_head(values_by_head[h]))
            return hipErrorInvalidValue;
        heads.keys[h] = keys_by_head[h];
        heads.values[h] = values_by_head[h];
    }
    hipLaunchKernelGGL((attend_span_kernel<Keys, Values>), dim3(static_cast<unsigned>(blocks)), dim3(width), 0, stream,
                       queries, heads, static_cast<unsigned>(query_heads), static_cast<unsigned>(query_heads / kv_heads),
                       start, rotated_values, output, statuses);
    return hipGetLastError();
}
}  // namespace

hipError_t encode(const float* source, Rows dest, bool rotate, Status* status, hipStream_t stream) {
    if (!source || !valid_rows(dest) || !status) return hipErrorInvalidValue;
    hipLaunchKernelGGL(encode_kernel, dim3(static_cast<unsigned>(dest.count)), dim3(width),
                       0, stream, source, dest, rotate, status);
    return hipGetLastError();
}

hipError_t decode(ConstRows source, float* dest, bool rotate, Status* status, hipStream_t stream) {
    if (!dest || !valid_rows(source) || !status) return hipErrorInvalidValue;
    hipLaunchKernelGGL(decode_kernel, dim3(static_cast<unsigned>(source.count)), dim3(width),
                       0, stream, source, dest, rotate, status);
    return hipGetLastError();
}

hipError_t attend(const float* query, ConstRows keys, ConstRows values, std::size_t visible,
                   bool rotated, float* dest, Status* status, hipStream_t stream) {
    if (!query || !dest || !status || !valid_rows(keys) || !valid_rows(values) ||
        visible > keys.count || visible > values.count)
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(attend_kernel, dim3(1), dim3(width), 0, stream,
                       query, keys, values, visible, rotated, dest, status);
    return hipGetLastError();
}
hipError_t attend_span(const float* queries, const ConstRows* keys_by_head, const ConstRows* values_by_head,
                       std::size_t kv_heads, std::size_t query_heads, std::size_t start, std::size_t tokens,
                       bool rotated_values, float* output, Status* statuses, hipStream_t stream) {
    return launch_span(queries, keys_by_head, values_by_head, kv_heads, query_heads,
                       start, tokens, rotated_values, output, statuses, stream);
}

hipError_t validate_finite_rows(const float* source, std::size_t rows, std::size_t row_width,
                                Status* statuses, hipStream_t stream) {
    ByteRange src, dst;
    if (!valid_count(rows) || !row_width || row_width > std::numeric_limits<std::size_t>::max() / rows ||
        !checked_range(source, rows * row_width, src) || !checked_range(statuses, rows, dst) ||
        overlap(src, dst)) return hipErrorInvalidValue;
    hipLaunchKernelGGL(validate_finite_rows_kernel, dim3(static_cast<unsigned>(rows)), dim3(width),
                       0, stream, source, row_width, statuses);
    return hipGetLastError();
}

hipError_t attend_span_s4_q8_v(const float* queries, const ConstRows* keys_by_head,
                              const diagnostic::PolyQ8ValueHead* values_by_head,
                              std::size_t kv_heads, std::size_t query_heads, std::size_t start,
                              std::size_t tokens, float* output, Status* statuses, hipStream_t stream) {
    return launch_span(queries, keys_by_head, values_by_head, kv_heads, query_heads,
                       start, tokens, false, output, statuses, stream);
}

hipError_t attend_span_q8_q8(const float* queries, const diagnostic::PolyQ8Head* keys_by_head,
                              const diagnostic::PolyQ8Head* values_by_head,
                              std::size_t kv_heads, std::size_t query_heads, std::size_t start,
                              std::size_t tokens, float* output, Status* statuses, hipStream_t stream) {
    return launch_span(queries, keys_by_head, values_by_head, kv_heads, query_heads,
                       start, tokens, false, output, statuses, stream);
}
}  // namespace herd::saw::gpu
