inline hipStream_t as_stream(void* stream) noexcept {
    return reinterpret_cast<hipStream_t>(stream);
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
__device__ __forceinline__ uint32_t leap_ds_swizzle_xor32_u32(uint32_t u, int offset) {
    if (offset == 1)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (1  << 10) | 0x1f));
    if (offset == 2)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (2  << 10) | 0x1f));
    if (offset == 4)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (4  << 10) | 0x1f));
    if (offset == 8)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (8  << 10) | 0x1f));
    if (offset == 16) return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (16 << 10) | 0x1f));
    return __shfl_xor(u, offset, 32);
}
#endif

// Unified wave32 shuffle helpers: exact 32-lane subwarp width on HIP (wave32 & wave64 safe),
// bit-identical 0xffffffffu warp-sync shuffles on MUSA, and active-lane masks on pure CUDA
// so sm_70+ ITS divergent subwarps cannot deadlock.
__device__ __forceinline__ float leap_shfl_xor32(float v, int offset) {
#if defined(__MUSA_BUILD__)
    return __shfl_xor_sync(0xffffffffu, v, offset);
#elif defined(__CUDACC__)
    return __shfl_xor_sync(__activemask(), v, offset);
#else
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if (__builtin_constant_p(offset) &&
        (offset == 1 || offset == 2 || offset == 4 || offset == 8 || offset == 16)) {
        uint32_t u = 0u;
        __builtin_memcpy(&u, &v, sizeof(u));
        const uint32_t r = leap_ds_swizzle_xor32_u32(u, offset);
        float out = 0.0f;
        __builtin_memcpy(&out, &r, sizeof(out));
        return out;
    }
#endif
    return __shfl_xor(v, offset, 32);
#endif
}

__device__ __forceinline__ unsigned long long leap_shfl_xor32_u64(unsigned long long v, int offset) {
#if defined(__MUSA_BUILD__)
    return __shfl_xor_sync(0xffffffffu, v, offset);
#elif defined(__CUDACC__)
    return __shfl_xor_sync(__activemask(), v, offset);
#else
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if (__builtin_constant_p(offset) &&
        (offset == 1 || offset == 2 || offset == 4 || offset == 8 || offset == 16)) {
        const uint32_t rlo = leap_ds_swizzle_xor32_u32(static_cast<uint32_t>(v), offset);
        const uint32_t rhi = leap_ds_swizzle_xor32_u32(static_cast<uint32_t>(v >> 32), offset);
        return (static_cast<unsigned long long>(rhi) << 32) | static_cast<unsigned long long>(rlo);
    }
#endif
    return __shfl_xor(v, offset, 32);
#endif
}

__device__ __forceinline__ float leap_shfl_down32(float v, int offset) {
#if defined(__MUSA_BUILD__)
    return __shfl_down_sync(0xffffffffu, v, offset);
#elif defined(__CUDACC__)
    return __shfl_down_sync(__activemask(), v, offset);
#else
    return __shfl_down(v, offset, 32);
#endif
}

// Fail-closed on every HIP error.  Nothing in this file throws: the patched
// upstream Qwen35::gdn / gdn_block_pass / save_layer / recurrent_floats do not catch
// exceptions, so a throw here would reach std::terminate through an upstream ABI.
inline void check_hip(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "leapquant %s: %s\n", what, hipGetErrorString(err));
        std::abort();
    }
}

inline void require_arg(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "leapquant: %s\n", what);
        std::abort();
    }
}

inline unsigned grid_div(int n, int block) noexcept {
    return static_cast<unsigned>((n + block - 1) / block);
}

bool parse_int_env(const char* name, int lo, int hi, int& out) {
    if (!herd::env_str(name)) return false;
    out = herd::parse_strict_int_getenv("leapquant", name, out, lo, hi);
    return true;
}

__device__ __forceinline__ float dev_half_bits(std::uint16_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ std::uint16_t dev_bits_half(float v) {
    return static_cast<std::uint16_t>(__half_as_ushort(__float2half_rn(v)));
}

__device__ __forceinline__ float dev_sigmoid(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::sigmoidf_fast(x);
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float dev_output_gate(float x, bool sigmoid_gate) {
    return sigmoid_gate ? dev_sigmoid(x) : x * dev_sigmoid(x);
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float musa_fold_sum128_lane(const float* squares, int lane) {
    return ((squares[lane] + squares[lane + 16]) + (squares[lane + 32] + squares[lane + 48])) +
           ((squares[lane + 64] + squares[lane + 80]) + (squares[lane + 96] + squares[lane + 112]));
}
#endif

__device__ __forceinline__ float block_sum_128(float v, float* part) {
#if defined(__MUSA_BUILD__)
    (void) part;
    // Wave 18: 8-way/16-way folded SMEM sum with dedicated broadcast slot 128
    // (cuts 8 -> 3 barriers per call and stays race-free across consecutive calls).
    __shared__ float s_sum[kHeadDim + 1];
    const int tid = int(threadIdx.x);
    s_sum[tid] = v;
    __syncthreads();
    if (tid < 16) {
        const float lo = (s_sum[tid] + s_sum[tid + 16]) + (s_sum[tid + 32] + s_sum[tid + 48]);
        asm volatile("" ::: "memory");
        s_sum[tid] = lo + ((s_sum[tid + 64] + s_sum[tid + 80]) + (s_sum[tid + 96] + s_sum[tid + 112]));
    }
    __syncthreads();
    if (tid == 0) {
        const float q0 = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]);
        asm volatile("" ::: "memory");
        const float q1 = (s_sum[4] + s_sum[5]) + (s_sum[6] + s_sum[7]);
        const float s0 = q0 + q1;
        asm volatile("" ::: "memory");
        const float q2 = (s_sum[8] + s_sum[9]) + (s_sum[10] + s_sum[11]);
        asm volatile("" ::: "memory");
        const float q3 = (s_sum[12] + s_sum[13]) + (s_sum[14] + s_sum[15]);
        s_sum[kHeadDim] = s0 + (q2 + q3);
    }
    __syncthreads();
    return s_sum[kHeadDim];
#else
    const int lane = threadIdx.x & (LEAP_WARP_SIZE - 1);
    const int warp = threadIdx.x / LEAP_WARP_SIZE;
    const int nwarps = kHeadDim / LEAP_WARP_SIZE;
    if (LEAP_WARP_SIZE == 32) {
        v += leap_shfl_xor32(v, 16);
        v += leap_shfl_xor32(v, 8);
        v += leap_shfl_xor32(v, 4);
        v += leap_shfl_xor32(v, 2);
        v += leap_shfl_xor32(v, 1);
    } else {
        for (int off = LEAP_WARP_SIZE >> 1; off > 0; off >>= 1) {
            v += __shfl_xor(v, off, LEAP_WARP_SIZE);
        }
    }
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float ans = 0.0f;
    if (LEAP_WARP_SIZE == 32) {
        ans = (part[0] + part[2]) + (part[1] + part[3]);
    } else {
        for (int i = 0; i < nwarps; ++i) ans += part[i];
    }
    __syncthreads();
    return ans;
#endif
}

// Wave X12-A: Address-space-preserving snapshot predicate & element offset helpers.
// Keeping snap base pointer separate from nullptr avoids MTGPU LLVM InferAddressSpaces
// degrading addrspace(1) -> addrspace(0) generic 8-BB scalar ST_B32 dispatch trees.
__device__ __forceinline__ bool leap_snap_hit(unsigned snaps, int row) {
    return row < 32 && ((snaps >> row) & 1u);
}

__device__ __forceinline__ std::size_t leap_snap_off(std::size_t stride, unsigned snaps, int row) {
    return std::size_t(__popc(snaps & ((1u << row) - 1u))) * stride;
}

// Mirrors upstream kernels.cu:2910 snap_of verbatim.
__device__ __forceinline__ float* leap_snap_of(float* snap, std::size_t stride, unsigned snaps, int row) {
    return row < 32 && ((snaps >> row) & 1u)
               ? snap + std::size_t(__popc(snaps & ((1u << row) - 1u))) * stride
               : nullptr;
}

// Wave X65 D2: Compute snapshot bitmask for rows in {2, 3, 4} d_parity ping-pong.
// - When snap_stride > 0 (caller allocated >= rows - 1 slots per bank), sets bits [0, rows - 2]
//   so leap_snap_off places each intermediate step in its own distinct slot without overwrite.
// - When snap_stride == 0 (single alt_base bank), sets only bit (rows - 2) to capture the last
//   pre-commit step without redundant writes to alt_base.
__device__ __forceinline__ unsigned leap_dparity_r34_snaps(int rows, bool has_alt, std::size_t snap_stride) {
    if (!has_alt) return 0u;
    if (rows == 2) return 1u;
    if (rows == 3 || rows == 4) {
        return (snap_stride > 0u) ? ((1u << (rows - 1)) - 1u) : (1u << (rows - 2));
    }
    return 0u;
}

__device__ __forceinline__ void leap_gdn_gate(float* alpha, float* beta, const float* dt, const float* a,
                                              int h, std::size_t at) {
    const float g = alpha[at] + dt[h];
#if defined(__MUSA_BUILD__)
    alpha[at] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a[h]);
#else
    alpha[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
#endif
    beta[at] = dev_sigmoid(beta[at]);
}

__device__ __forceinline__ void leap_gdn_gate_from(float* alpha_out, float* beta_out,
                                                   const float* alpha_in, const float* beta_in,
                                                   const float* dt, const float* a,
                                                   int h, std::size_t dst_at, std::size_t src_at) {
    const float g = alpha_in[src_at] + dt[h];
#if defined(__MUSA_BUILD__)
    alpha_out[dst_at] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a[h]);
#else
    alpha_out[dst_at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
#endif
    beta_out[dst_at] = dev_sigmoid(beta_in[src_at]);
}

// Keep upstream's normalization order. Verify also prepares its gates in
// the same launch, without changing the order of the recurrence and snaps.
template <bool Gates = false>
__global__ void leap_gdn_norm_kernel(float* __restrict__ qkv, int k_heads, std::size_t row_n, float norm_eps,
                                      float* alpha = nullptr, float* beta = nullptr, const float* dt = nullptr,
                                      const float* a = nullptr, int heads = 0) {
    __shared__ float part[4];
    const int hk = blockIdx.x % k_heads;
    const int j = threadIdx.x;
    float* x = qkv + std::size_t(blockIdx.x / k_heads) * row_n;
    float* qp = x + std::size_t(hk) * kHeadDim + j;
    float* kp = x + std::size_t(kHeadDim) * k_heads + std::size_t(hk) * kHeadDim + j;
    const float q = *qp;
    const float k = *kp;
    const float qs = block_sum_128(q * q, part);
    const float ks = block_sum_128(k * k, part);
    *qp = q / sqrtf(qs + norm_eps) * (1.0f / sqrtf(float(kHeadDim)));
    *kp = k / sqrtf(ks + norm_eps);
    if constexpr (Gates) {
        const std::size_t row = blockIdx.x / k_heads;
        for (int h = hk + j * k_heads; h < heads; h += kHeadDim * k_heads)
            leap_gdn_gate(alpha, beta, dt, a, h, row * heads + h);
    }
}

// Mirrors upstream gdn_gates_kernel verbatim.
__global__ void leap_gdn_gates_kernel(float* __restrict__ alpha, float* __restrict__ beta,
                                      const float* __restrict__ dt, const float* __restrict__ a,
                                      int n_head, int n) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    leap_gdn_gate(alpha, beta, dt, a, at % n_head, at);
}

// Mirrors upstream gdn_out_kernel verbatim (dim == 128).
struct alignas(4) LeapQ8Block {
    std::uint16_t d;
    std::uint16_t s;
    std::int8_t qs[32];
};
static_assert(sizeof(LeapQ8Block) == 36, "LeapQ8Block must match native Q8_1 block");

__device__ __forceinline__ void leap_q8_put(LeapQ8Block* __restrict__ blocks, int elem, float xi) {
    float amax = fabsf(xi);
    float sum = xi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float other_max = leap_shfl_xor32(amax, off);
        amax = fmaxf(amax, other_max);
        sum += leap_shfl_xor32(sum, off);
    }
#if defined(__CUDACC__)
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const std::int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    const float fd = d;
    const float fs = strata::kernels::q8_1_finite(sum);
#else
    constexpr float kHalfMax = 65504.0f;
    const auto clamp_half = [](float v) { return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v; };
    const float d = clamp_half(amax / 127.0f);
    std::int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(xi / d);
        q = static_cast<std::int8_t>(qf > 127.0f ? 127.0f : qf < -127.0f ? -127.0f : qf);
    }
    const float fd = d;
    const float fs = clamp_half(sum);
#endif
    const int b = elem >> 5;
    blocks[b].qs[elem & 31] = q;
    if ((elem & 31) == 0) {
        blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fd)));
        blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
    }
}

#if defined(__MUSA_BUILD__)
// Wave 18: 4-way/8-way folded zero-shfl 128-thread SMEM Q8_1 quantizer (3 barriers, was 6).
__device__ __forceinline__ void leap_q8_put_128_musa(LeapQ8Block* __restrict__ blocks, int elem, float xi) {
    __shared__ float s_abs[kHeadDim];
    __shared__ float s_val[kHeadDim];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int rbase = tid - lane;
    s_abs[tid] = fabsf(xi);
    s_val[tid] = xi;
    __syncthreads();
    if (lane < 8) {
        s_abs[rbase + lane] = fmaxf(fmaxf(s_abs[rbase + lane], s_abs[rbase + lane + 8]),
                                    fmaxf(s_abs[rbase + lane + 16], s_abs[rbase + lane + 24]));
        s_val[rbase + lane] = (s_val[rbase + lane] + s_val[rbase + lane + 8]) +
                              (s_val[rbase + lane + 16] + s_val[rbase + lane + 24]);
    }
    __syncthreads();
    if (lane == 0) {
        const float* a = s_abs + rbase;
        const float* v = s_val + rbase;
        s_abs[rbase] = fmaxf(fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])),
                             fmaxf(fmaxf(a[4], a[5]), fmaxf(a[6], a[7])));
        s_val[rbase] = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
    }
    __syncthreads();
    const float amax = s_abs[rbase];
    const float sum = s_val[rbase];
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const std::int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    const float fs = strata::kernels::q8_1_finite(sum);
    const int b = elem >> 5;
    blocks[b].qs[elem & 31] = q;
    if ((elem & 31) == 0) {
        blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d)));
        blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
    }
}
#endif

__device__ __forceinline__ void poison_q8_elem(LeapQ8Block* __restrict__ head_blocks, int elem) {
    if (!head_blocks) return;
    const int b = elem >> 5;
    head_blocks[b].qs[elem & 31] = 0;
    if ((elem & 31) == 0) {
        head_blocks[b].d = 0x7e00u;
        head_blocks[b].s = 0x7e00u;
    }
}

__global__ void leap_gdn_out_kernel(float* __restrict__ out, const float* __restrict__ z,
                                    const float* __restrict__ o_norm, float norm_eps, bool output_sigmoid,
                                    void* __restrict__ out_q8 = nullptr) {
    __shared__ float part[4];
    const std::size_t at = std::size_t(blockIdx.x) * kHeadDim + threadIdx.x;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float gate = z[at];
    const float val = o / sqrtf(os / float(kHeadDim) + norm_eps) * o_norm[threadIdx.x] * dev_output_gate(gate, output_sigmoid);
    out[at] = val;
#if defined(__MUSA_BUILD__)
    if (out_q8) leap_q8_put_128_musa(static_cast<LeapQ8Block*>(out_q8) + std::size_t(blockIdx.x) * (kHeadDim / 32), threadIdx.x, val);
#else
    if (out_q8) leap_q8_put(static_cast<LeapQ8Block*>(out_q8) + std::size_t(blockIdx.x) * (kHeadDim / 32), threadIdx.x, val);
#endif
}

// Eight adjacent lanes own one value row. Each lane holds sixteen keys in
// registers and reads one aligned INT8 vector and one FP16 scale pair.
constexpr int kTileKeys = 16;
constexpr int kRowLanes = kHeadDim / kTileKeys;
constexpr int kStateThreads = kHeadDim * kRowLanes;
constexpr int kDecodeThreads = kDecodeRows * kRowLanes;

template <int Lanes = kRowLanes>
__device__ __forceinline__ float tile_sum(float x) {
    static_assert(Lanes > 0 && Lanes <= 32 && (Lanes & (Lanes - 1)) == 0,
                  "tile_sum Lanes must be a power of two <= 32");
#if defined(__CUDACC__) && !defined(__MUSA_BUILD__)
    unsigned mask = 0xffffffffu;
    if constexpr (Lanes < 32) {
        const unsigned subwarp_mask = (1u << Lanes) - 1u;
        mask = subwarp_mask << ((threadIdx.x & 31u) & ~(unsigned(Lanes) - 1u));
    }
#pragma unroll
    for (int off = Lanes / 2; off; off /= 2) x += __shfl_xor_sync(mask, x, off, Lanes);
    return x;
#else
#pragma unroll
    for (int off = Lanes / 2; off; off /= 2) x += leap_shfl_xor32(x, off);
    return x;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1030__)
constexpr int dpp8_xor(int offset) {
    int control = 0;
    for (int lane = 0; lane < 8; ++lane) control |= (lane ^ offset) << (3 * lane);
    return control;
}
#endif

// Keep the same XOR butterfly as tile_sum; gfx1030 can exchange the values
// within each aligned row of eight lanes without routing through LDS.
template<bool Verify>
__device__ __forceinline__ float skinny_row_sum(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1030__)
    static_assert(kRowLanes == 8);
    if constexpr (Verify) {
        x += __int_as_float(__builtin_amdgcn_mov_dpp8(__float_as_int(x), dpp8_xor(4)));
        x += __int_as_float(__builtin_amdgcn_mov_dpp8(__float_as_int(x), dpp8_xor(2)));
        return x + __int_as_float(__builtin_amdgcn_mov_dpp8(__float_as_int(x), dpp8_xor(1)));
    }
#endif
    return tile_sum(x);
}

__device__ __forceinline__ float unpack_code(std::uint32_t word, int byte, unsigned signs, int key) {
    const int low = (word >> (8 * byte)) & 0xffu;
    return float(low - int(((signs >> key) & 1u) << 8));
}

// Four consecutive wave partials for a column are contiguous. Swizzling
// the column makes the eight writer lanes use different LDS banks.
__device__ __forceinline__ int partial_column(int column) {
    return column ^ (column / kTileKeys);
}

// Shared storage is reused across factors and commits.
struct CommitTile {
    PackedHeadHeader header;
    float u[kMaxRank][kHeadDim];
    float v[kMaxRank][kHeadDim];
    float vec[kHeadDim];
    float norms[kHeadDim];
    alignas(16) float partial[kStateThreads / (32 * 4)][kHeadDim][4];
    int start;
};

// Select the highest finite norm, then the lowest row on ties.
__device__ __forceinline__ void commit_start(CommitTile& t) {
    const unsigned row = threadIdx.x;
    auto score = [&](unsigned j) {
        return (static_cast<unsigned long long>(__float_as_uint(t.norms[j])) << 32) | (kHeadDim - 1 - j);
    };
    if (row < 32) {
        auto best = score(row);
        for (unsigned j = row + 32; j < kHeadDim; j += 32) {
            const auto candidate = score(j);
            if (candidate > best) best = candidate;
        }
#pragma unroll
        for (int off = 16; off; off /= 2) {
            const auto candidate = leap_shfl_xor32_u64(best, off);
            if (candidate > best) best = candidate;
        }
        if (row == 0) t.start = (best >> 32) ? kHeadDim - 1 - int(std::uint32_t(best)) : -1;
    }
}

template <bool Resume>
__device__ __forceinline__ void commit_window(PackedHead* ph, float (&c)[kTileKeys],
                                               int rank, CommitTile& t) {
    // All waves must finish consuming the old bank before it can be overwritten.
    __syncthreads();
    constexpr int lanes = kRowLanes;
    const int tid = threadIdx.x;
    const int j = tid / lanes, g = tid % lanes, i0 = g * kTileKeys;
    constexpr int groups = kTileKeys / kGroupDim;

    for (int r = 0; r < rank; ++r) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) ss = fmaf(c[i], c[i], ss);
        ss = tile_sum<lanes>(ss);
        if (g == 0) t.norms[j] = isfinite(ss) && ss > 1e-24f ? ss : 0.0f;
        __syncthreads();
        commit_start(t);
        __syncthreads();
        if (t.start < 0) {
            if (tid < kHeadDim) t.u[r][tid] = t.v[r][tid] = 0.0f;
            continue;
        }
        const float inv = rsqrtf(t.norms[t.start]);
        if (j == t.start) {
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) t.vec[i0 + i] = c[i] * inv;
        }
        __syncthreads();
        // RᵀR / max_row_norm² has spectral radius in [1,128]. Scaling
        // each transpose product this way avoids overflow before the final
        // normalization. Refine both dominant and weaker factors before
        // quantizing the residual from an arbitrary FP32 input.
        for (int iter = 0; iter < 3; ++iter) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i)
                dot = fmaf(isfinite(c[i]) ? c[i] : 0.0f, t.vec[i0 + i], dot);
            dot = tile_sum<lanes>(dot) * inv;
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                float v = isfinite(c[i]) ? dot * (c[i] * inv) : 0.0f;
                if (LEAP_WARP_SIZE == 32 && lanes == 8) {
                    v += leap_shfl_xor32(v, 8);
                    v += leap_shfl_xor32(v, 16);
                } else {
                    for (int off = lanes; off < LEAP_WARP_SIZE; off *= 2)
                        v += __shfl_xor(v, off, LEAP_WARP_SIZE);
                }
                if ((tid & (LEAP_WARP_SIZE - 1)) < lanes)
                    t.partial[tid / (LEAP_WARP_SIZE * 4)][partial_column(i0 + i)][(tid / LEAP_WARP_SIZE) % 4] = v;
            }
            __syncthreads();
            if (tid < kHeadDim) {
                // Keep the original f32 summation order for the codec.
                const int column = partial_column(tid);
                float sum = 0.0f;
                for (int wave = 0; wave < kStateThreads / (LEAP_WARP_SIZE * 4); ++wave) {
                    float4 p;
                    __builtin_memcpy(&p, t.partial[wave][column], sizeof(p));
                    sum += p.x;
                    sum += p.y;
                    sum += p.z;
                    sum += p.w;
                }
                t.vec[tid] = sum;
            }
            __syncthreads();
        }
        if (tid < kHeadDim) {
            float v = t.vec[tid] * t.vec[tid];
            if (LEAP_WARP_SIZE == 32) {
                v += leap_shfl_xor32(v, 16);
                v += leap_shfl_xor32(v, 8);
                v += leap_shfl_xor32(v, 4);
                v += leap_shfl_xor32(v, 2);
                v += leap_shfl_xor32(v, 1);
            } else {
                for (int off = LEAP_WARP_SIZE / 2; off; off /= 2) v += __shfl_xor(v, off, LEAP_WARP_SIZE);
            }
            if (tid % LEAP_WARP_SIZE == 0) t.norms[tid / LEAP_WARP_SIZE] = v;
        }
        __syncthreads();
        if (tid < kHeadDim) {
            float sum = 0.0f;
            for (int i = 0; i < kHeadDim / LEAP_WARP_SIZE; ++i) sum += t.norms[i];
            t.vec[tid] *= sum > 1e-24f && isfinite(sum) ? rsqrtf(sum) : 0.0f;
        }
        __syncthreads();
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i)
            dot = fmaf(isfinite(c[i]) ? c[i] : 0.0f, t.vec[i0 + i], dot);
        const float projected = tile_sum<lanes>(dot);
        const float u = isfinite(projected) ? projected : 0.0f;
        if (g == 0) t.u[r][j] = u;
        if (tid < kHeadDim) t.v[r][tid] = t.vec[tid];
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) c[i] = fmaf(-u, t.vec[i0 + i], c[i]);
        // t.vec is reused for the next factor; all lanes must finish reading.
        __syncthreads();
    }
    // Degenerate factors can skip the barriers at the end of the loop.
    // Publish their zero factors before any wave reconstructs the tile.
    __syncthreads();

    // Reduce each slice independently so prefill and journal commits use the
    // same scale geometry. Non-finite elements only poison their own groups.
    // Reuse t.partial storage after reduction to save 4 KiB SMEM (fits 28 KiB mp_21).
    static_assert(sizeof(t.partial) >= 2 * sizeof(float) * kDecodeSlices * kHeadDim);
    auto* smooth = reinterpret_cast<float (*)[kHeadDim]>(&t.partial[0][0][0]);
    auto* inv_smooth = reinterpret_cast<float (*)[kHeadDim]>(&t.partial[1][0][0]);
    const int slice = j / kDecodeRows;
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) {
        float a = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
        a += leap_shfl_xor32(a, 8);
        a += leap_shfl_xor32(a, 16);
        if (tid % 32 < kRowLanes) t.partial[tid / 128][i0 + i][(tid / 32) % 4] = a;
    }
    __syncthreads();
    float smooth_val = 0.0f, inv_smooth_val = 0.0f;
    if (tid < kDecodeSlices * kHeadDim) {
        const int s = tid / kHeadDim, i = tid % kHeadDim;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += t.partial[2 * s + w / 4][i][w % 4];
        const auto bits = dev_bits_half(sqrtf(sum / kDecodeRows + 1e-12f));
        ph->smooth[s][i] = bits;
        smooth_val = dev_half_bits(bits);
        inv_smooth_val = 1.0f / smooth_val;
    }
    __syncthreads();
    if (tid < kDecodeSlices * kHeadDim) {
        const int s = tid / kHeadDim, i = tid % kHeadDim;
        smooth[s][i] = smooth_val;
        inv_smooth[s][i] = inv_smooth_val;
    }
    __syncthreads();

    std::uint16_t sign = 0u;
    auto* codes = ph->residual[j] + i0;
    auto* scales = ph->group_scale[j] + g * groups;
#pragma unroll
    for (int group = 0; group < groups; ++group) {
        float amax = 0.0f;
        bool finite = true;
#pragma unroll
        for (int b = 0; b < kGroupDim; ++b) {
            const int i = group * kGroupDim + b;
            c[i] *= inv_smooth[slice][i0 + i];
            const float x = c[i];
            finite &= isfinite(x);
            amax = fmaxf(amax, fabsf(x));
        }
        // Fit the scalar to the initial absmax codes before rounding it to
        // FP16. This minimizes squared reconstruction error for those codes.
        float step = amax > 0.0f ? amax / 255.0f : 1.0f;
        if (finite && amax > 0.0f) {
            float xq = 0.0f, qq = 0.0f;
            const float inv = 1.0f / step;
#pragma unroll
            for (int b = 0; b < kGroupDim; ++b) {
                const float x = c[group * kGroupDim + b];
                const float q = rintf(x * inv);
                xq = fmaf(x, q, xq);
                qq = fmaf(q, q, qq);
            }
            step = xq / qq;
        }
        std::uint16_t bits = finite ? dev_bits_half(step) : kHalfNanBits;
        if (bits == 0u) bits = 1u;  // Preserve representable tiny residuals (K-012).
        const float sc = dev_half_bits(bits);
        const float inv = __fdividef(1.0f, sc);
#pragma unroll
        for (int b = 0; b < kGroupDim; ++b) {
            const int i = group * kGroupDim + b;
            const int q = finite ? int(fminf(255.0f, fmaxf(-255.0f, rintf(c[i] * inv)))) : 0;
            codes[i] = static_cast<std::uint8_t>(q);
            sign |= std::uint16_t(q < 0) << i;
            if constexpr (Resume) c[i] = (sc * float(q)) * smooth[slice][i0 + i];
        }
        scales[group] = bits;
    }
    ph->residual_sign[j][g] = sign;
    for (int r = 0; r < rank; ++r) {
        if (tid < kHeadDim) {
            ph->comp_u[r][tid] = t.u[r][tid];
            ph->comp_v[r][tid] = t.v[r][tid];
        }
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) {
            if constexpr (Resume) c[i] = fmaf(t.u[r][j], t.v[r][i0 + i], c[i]);
        }
    }
    if (tid < kHeadDim) {
        for (int r = rank; r < kMaxRank; ++r) ph->comp_u[r][tid] = ph->comp_v[r][tid] = 0.0f;
    }
    if (tid == 0) ph->hdr.rank = static_cast<std::uint32_t>(rank);
    // A following commit may reuse journal[0] and the shared factor tile.
    __syncthreads();
}

__device__ __forceinline__ void update_tile(float (&c)[kTileKeys], const float* k, float dc, float d) {
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) c[i] = fmaf(k[i], d, dc * c[i]);
}

// All threads in a head agree on whether a blank header needs this scan.
__device__ __forceinline__ bool zero_slot(const float* slot) {
    const auto* words = reinterpret_cast<const std::uint32_t*>(slot);
    bool nz = false;
    for (int i = threadIdx.x; i < int(kPackedHeadFloats); i += blockDim.x) nz |= words[i] != 0u;
    return !__syncthreads_or(nz);
}

__device__ __forceinline__ uint4 load_codes(const std::uint8_t* src) {
    if ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0)
        return *reinterpret_cast<const uint4*>(src);
    uint4 codes;
    __builtin_memcpy(&codes, src, sizeof(codes));
    return codes;
}

template <bool VectorJournal = false>
__device__ __forceinline__ void load_boundary(const PackedHead* ph, float (&c)[kTileKeys],
                                            int rank, int m, int j) {
    const int i0 = threadIdx.x % kRowLanes * kTileKeys;
    const uint4 bytes = load_codes(ph->residual[j] + i0);
    const unsigned sign = ph->residual_sign[j][i0 / kTileKeys];
    std::uint64_t halves;
    __builtin_memcpy(&halves, ph->group_scale[j] + i0 / kGroupDim, sizeof(halves));
    const std::uint32_t words[] = {bytes.x, bytes.y, bytes.z, bytes.w};
    uint4 factors[2];
    __builtin_memcpy(&factors, ph->smooth[j / kDecodeRows] + i0, sizeof(factors));
    const std::uint32_t smooth[] = {factors[0].x, factors[0].y, factors[0].z, factors[0].w,
                                   factors[1].x, factors[1].y, factors[1].z, factors[1].w};
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) {
        const float sc = dev_half_bits(std::uint16_t(halves >> (16 * (i / kGroupDim))));
        const float ci = dev_half_bits(std::uint16_t(smooth[i / 2] >> (16 * (i % 2))));
        c[i] = (sc * unpack_code(words[i / 4], i % 4, sign, i)) * ci;
    }
    for (int r = 0; r < rank; ++r) {
        const float u = ph->comp_u[r][j];
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) c[i] = fmaf(u, ph->comp_v[r][i0 + i], c[i]);
    }
    for (int r = 0; r < m; ++r) {
        const auto& entry = ph->journal[r];
        const float d = dev_half_bits(entry.d[j]);
        const float dc = ph->decay[r];
        if constexpr (VectorJournal) {
            uint4 v[2];
            __builtin_memcpy(v, entry.k + i0, sizeof(v));
            const std::uint32_t pair[] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i)
                c[i] = fmaf(dev_half_bits(std::uint16_t(pair[i / 2] >> (16 * (i % 2)))), d, dc * c[i]);
        } else {
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i)
                c[i] = fmaf(dev_half_bits(entry.k[i0 + i]), d, dc * c[i]);
        }
    }
}

template <bool Resume, int Unroll = 2, int TileKeys = kTileKeys>
__device__ __forceinline__ std::uint16_t leap_quantize_slice(PackedHead* ph, float (&c)[TileKeys],
                                                   const float* inv, const float* smooth, int j, int i0) {
    std::uint16_t sign = 0u;
#pragma unroll Unroll
    for (int group = 0; group < TileKeys / kGroupDim; ++group) {
        float amax = 0.0f;
        bool finite = true;
#pragma unroll
        for (int b = 0; b < kGroupDim; ++b) {
            const int i = group * kGroupDim + b;
            c[i] *= inv[i0 + i];
            finite &= isfinite(c[i]);
            amax = fmaxf(amax, fabsf(c[i]));
        }
        auto bits = finite ? dev_bits_half(amax > 0.0f ? amax / 255.0f : 1.0f) : kHalfNanBits;
        if (bits == 0u) bits = 1u;
        const float scale = dev_half_bits(bits);
        const float inv_scale = __fdividef(1.0f, scale);
        std::uint32_t codes = 0u;
#pragma unroll
        for (int b = 0; b < kGroupDim; ++b) {
            const int i = group * kGroupDim + b;
#if defined(__MUSA_BUILD__)
            const auto code = finite ? __float2int_rn(fminf(255.0f, fmaxf(-255.0f, c[i] * inv_scale))) : 0;
#else
            const auto code = finite ? int(fminf(255.0f, fmaxf(-255.0f, rintf(c[i] * inv_scale)))) : 0;
#endif
            codes |= (static_cast<std::uint32_t>(code) & 0xffu) << (b * 8);
            sign |= std::uint16_t(code < 0) << i;
            if constexpr (Resume) c[i] = (scale * float(code)) * smooth[i0 + i];
        }
        __builtin_memcpy(ph->residual[j] + i0 + group * kGroupDim, &codes, sizeof(codes));
        ph->group_scale[j][i0 / kGroupDim + group] = bits;
    }
    if constexpr (TileKeys == kTileKeys) ph->residual_sign[j][i0 / kTileKeys] = sign;
    return sign;
}

// The sequential verification walk uses the same slice-local codec as skinny
// decode. All output rows have a resident tile, but each group of 32 rows
// uses its own Eq.7 reduction. Shared conversion from arbitrary FP32 still
// uses the head-wide power fit.
__device__ __forceinline__ void leap_commit_recent(PackedHead* ph, float (&c)[kTileKeys],
    const float* k, float d, float dc, int m, int rank, CommitTile& tile, bool resume) {
    constexpr int rows = kDecodeRows;
    const int tid = threadIdx.x, lane = tid % kRowLanes, i0 = lane * kTileKeys;
    const int j = tid / kRowLanes, slice = j / rows;
    const int recent = min(rank, m + 1);
    // Capture older factors and journal rows before overwriting any of them.
    __syncthreads();
    for (int r = 0; r < recent; ++r) {
        const int at = m - recent + 1 + r;
        float weight = at == m ? 1.0f : dc;
        for (int i = at + 1; i < m; ++i) weight *= ph->decay[i];
        const float u = weight * (at == m ? d : dev_half_bits(ph->journal[at].d[j]));
        if (lane == 0) tile.u[r][j] = u;
        if (tid < kHeadDim) tile.v[r][tid] = at == m ? k[tid] : dev_half_bits(ph->journal[at].k[tid]);
    }
    __syncthreads();
    for (int r = 0; r < recent; ++r) {
        const float u = tile.u[r][j];
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) c[i] = fmaf(-u, tile.v[r][i0 + i], c[i]);
    }
    static_assert(sizeof(tile.partial) >= 2 * sizeof(float) * kDecodeSlices * kHeadDim);
    auto* smooth = reinterpret_cast<float (*)[kHeadDim]>(&tile.partial[0][0][0]);
    auto* inv = reinterpret_cast<float (*)[kHeadDim]>(&tile.partial[1][0][0]);
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) {
        float a = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
        a += leap_shfl_xor32(a, 8);
        a += leap_shfl_xor32(a, 16);
        if (tid % 32 < kRowLanes) tile.partial[tid / 128][i0 + i][(tid / 32) % 4] = a;
    }
    __syncthreads();
    float smooth_val = 0.0f, inv_val = 0.0f;
    if (tid < kDecodeSlices * kHeadDim) {
        const int s = tid / kHeadDim, i = tid % kHeadDim;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += tile.partial[2 * s + w / 4][i][w % 4];
        const auto bits = dev_bits_half(sqrtf(sum / rows + 1e-12f));
        ph->smooth[s][i] = bits;
        smooth_val = dev_half_bits(bits);
        inv_val = 1.0f / smooth_val;
    }
    __syncthreads();
    if (tid < kDecodeSlices * kHeadDim) {
        const int s = tid / kHeadDim, i = tid % kHeadDim;
        smooth[s][i] = smooth_val;
        inv[s][i] = inv_val;
    }
    __syncthreads();
    if (resume) leap_quantize_slice<true>(ph, c, inv[slice], smooth[slice], j, i0);
    else leap_quantize_slice<false>(ph, c, inv[slice], nullptr, j, i0);
    for (int r = 0; r < recent; ++r) {
        if (tid < kHeadDim) { ph->comp_u[r][tid] = tile.u[r][tid]; ph->comp_v[r][tid] = tile.v[r][tid]; }
        if (resume) {
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) c[i] = fmaf(tile.u[r][j], tile.v[r][i0 + i], c[i]);
        }
    }
    if (tid < kHeadDim) for (int r = recent; r < kMaxRank; ++r) ph->comp_u[r][tid] = ph->comp_v[r][tid] = 0.0f;
    if (tid == 0) ph->hdr.rank = recent;
    __syncthreads();
}

// One deferred draft record. A boundary retains its FP32 delta; otherwise
// the record holds the same half-rounded delta as a live journal append.
struct alignas(16) VerifyHead {
    float k[kHeadDim];
    float d[kHeadDim];
    float decay;
    unsigned anchor_count;
};
static_assert(sizeof(VerifyHead) == 1040);

// A virtual journal extends the live prefix with staged drafts. The base
// may be zero just after a virtual boundary, when no live entries apply.
struct ChainJournal {
    const VerifyHead* first;
    std::size_t stride;  // in floats
    int base;

    __device__ const VerifyHead& at(int entry) const {
        return *reinterpret_cast<const VerifyHead*>(reinterpret_cast<const float*>(first) +
                                                    (entry - base) * stride);
    }
    __device__ float key(const PackedHead* ph, int entry, int i) const {
        if (entry < base) return dev_half_bits(ph->journal[entry].k[i]);
        return dev_half_bits(dev_bits_half(at(entry).k[i]));
    }
    __device__ float delta(const PackedHead* ph, int entry, int row) const {
        return entry < base ? dev_half_bits(ph->journal[entry].d[row]) : at(entry).d[row];
    }
    __device__ float decay(const PackedHead* ph, int entry) const {
        return entry < base ? ph->decay[entry] : at(entry).decay;
    }
};

__device__ __forceinline__ void leap_gdn_finish_output(float value, float* row,
    const float* z, const float* norm, float eps, float* lds, bool output_sigmoid,
    LeapQ8Block* row_q8 = nullptr) {
    const int tid = threadIdx.x;
    if (tid % kRowLanes == 0) lds[tid / kRowLanes] = value;
    __syncthreads();
    float o = 0.0f;
    if (tid < kHeadDim) {
        o = lds[tid];
        const float sq = tile_sum<32>(o * o);
        if (tid % 32 == 0) lds[kHeadDim + tid / 32] = sq;
    }
    __syncthreads();
    if (tid < kHeadDim) {
        const float sq = (lds[kHeadDim] + lds[kHeadDim + 2]) + (lds[kHeadDim + 1] + lds[kHeadDim + 3]);
        const float gate = z[tid];
        const float val = o / sqrtf(sq / float(kHeadDim) + eps) * norm[tid] * dev_output_gate(gate, output_sigmoid);
        row[tid] = val;
        if (row_q8) leap_q8_put(row_q8, tid, val);
    }
    __syncthreads();
}

template <bool Batched = false, bool Verify = false>
__device__ __forceinline__ void leap_gdn_state_head_body(const float* __restrict__ qkv,
                                         const float* __restrict__ decay,
                                         const float* __restrict__ share,
                                         float* __restrict__ s_layer,
                                         float* __restrict__ out,
                                         int h, int n_head, int k_heads, int rows,
                                         float* __restrict__ snap, std::size_t stride, unsigned snaps,
                                         int window, int target_rank, CommitTile& tile,
                                         const float* z = nullptr, const float* o_norm = nullptr,
                                         float eps = 0.0f, VerifyHead* draft = nullptr,
                                         bool output_sigmoid = false,
                                         LeapQ8Block* __restrict__ out_q8 = nullptr,
                                         std::size_t z_stride = 0) {
    __shared__ float output_tile[Batched ? kHeadDim + 4 : 1];
    constexpr int lanes = kRowLanes, tile_keys = kTileKeys;
    const int tid = threadIdx.x;
    const int j = tid / lanes, g = tid % lanes, i0 = g * tile_keys;
    const std::size_t keys = std::size_t(kHeadDim) * k_heads;
    const std::size_t inner = std::size_t(kHeadDim) * n_head;
    const std::size_t row_n = 2 * keys + inner;
    float* slot = s_layer + std::size_t(h) * kPackedHeadFloats;
    auto* ph = reinterpret_cast<PackedHead*>(slot);

    if (tid == 0) tile.header = ph->hdr;
    __syncthreads();
    const PackedHeadHeader header = tile.header;
    const bool fresh = header.magic != kPackMagic;
    bool invalid = false;
    if (fresh) {
        invalid = !zero_slot(slot);
    } else {
        invalid = header.j_count >= kMaxWindow || header.rank > kMaxRank;
    }
    if (invalid) {
        if (g == 0) for (int row = 0; row < rows; ++row) {
            const std::size_t at = std::size_t(row) * inner + std::size_t(h) * kHeadDim;
            out[at + j] = __int_as_float(0x7fc00000);
            if (out_q8) poison_q8_elem(out_q8 + at / 32, j);
        }
        return;
    }

    int m = fresh ? 0 : int(header.j_count);
    const int rank = fresh ? target_rank : int(header.rank);
    float c[tile_keys]{};
    if (fresh) {
        if (tid == 0) { ph->hdr.magic = kPackMagic; ph->hdr.rank = rank; }
        if (tid < kHeadDim) for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
#pragma unroll
        for (int group = 0; group < tile_keys / kGroupDim; ++group)
            ph->group_scale[j][i0 / kGroupDim + group] = dev_bits_half(1.0f);
    } else {
        load_boundary<Batched>(ph, c, rank, m, j);
        if (m >= window) {
            commit_window<true>(ph, c, target_rank, tile);
            m = 0;
        }
    }

    const int hk = h % k_heads;
    for (int row = 0; row < rows; ++row) {
        const float* x = qkv + std::size_t(row) * row_n;
        const float* q = x + hk * kHeadDim + i0;
        const float* k = q + keys;
        const float v = x[2 * keys + h * kHeadDim + j];
        const float dc = decay[std::size_t(row) * n_head + h];
        const float be = share[std::size_t(row) * n_head + h];
        float sk = 0.0f;
#pragma unroll
        for (int i = 0; i < tile_keys; ++i) sk = fmaf(dc * c[i], k[i], sk);
        const bool boundary = m + 1 == window;
        const float raw_delta = (v - tile_sum<lanes>(sk)) * be;
        const auto half_delta = boundary ? 0u : dev_bits_half(raw_delta);
        const float d = boundary ? raw_delta : dev_half_bits(half_delta);
#pragma unroll
        for (int i = 0; i < tile_keys; ++i) {
            const float key = boundary ? k[i] : dev_half_bits(dev_bits_half(k[i]));
            c[i] = fmaf(key, d, dc * c[i]);
        }
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < tile_keys; ++i) o = fmaf(c[i], q[i], o);
        o = tile_sum<lanes>(o);

        const std::size_t at = std::size_t(row) * inner + h * kHeadDim;
        const std::size_t z_at = std::size_t(row) * (z_stride ? z_stride : inner) + h * kHeadDim;
        if constexpr (Batched)
            leap_gdn_finish_output(o, out + at, z + z_at, o_norm, eps, output_tile, output_sigmoid,
                out_q8 ? out_q8 + at / 32 : nullptr);
        else if (g == 0) out[at + j] = o;
        if constexpr (Verify) {
            if (row == 1) {
                if (g == 0) draft->d[j] = d;
                if (tid < kHeadDim) draft->k[tid] = x[keys + hk * kHeadDim + tid];
                if (tid == 0) draft->decay = dc;
                break;
            }
        }
        if (boundary) {
            // The resident tile already includes this row; there is no need
            // to publish a journal entry that the commit immediately retires.
            leap_commit_recent(ph, c, k - i0, d, dc, m, target_rank, tile, row + 1 < rows);
            m = 0;
        } else {
            auto& entry = ph->journal[m];
            if (g == 0) entry.d[j] = half_delta;
            if (tid < kHeadDim) entry.k[tid] = dev_bits_half(x[keys + hk * kHeadDim + tid]);
            if (tid == 0) ph->decay[m] = dc;
            // Later iterations and boundary commits consume journal rows written
            // by other warps; CTA-wide publication is required on CUDA.
            __syncthreads();
            ++m;
        }

        if constexpr (!Verify) if (float* mirror = leap_snap_of(snap, stride, snaps, row)) {
            if (tid == 0) ph->hdr.j_count = m;
            __syncthreads();
            auto* dst = reinterpret_cast<std::uint32_t*>(mirror + std::size_t(h) * kPackedHeadFloats);
            const auto* src = reinterpret_cast<const std::uint32_t*>(slot);
            for (int at = tid; at < int(kPackedHeadFloats); at += kStateThreads) dst[at] = src[at];
            __syncthreads();
        }
    }
    if (tid == 0) ph->hdr.j_count = m;
}

__global__ void __launch_bounds__(kStateThreads) leap_gdn_state_kernel(const float* __restrict__ qkv,
                                      const float* __restrict__ decay,
                                      const float* __restrict__ share,
                                      float* __restrict__ s,
                                      float* __restrict__ out,
                                      int n_head, int k_heads, int rows,
                                      float* __restrict__ snap, std::size_t stride, unsigned snaps,
                                      int window, int target_rank, bool output_sigmoid) {
    const int h = blockIdx.x;
    if (h >= n_head) return;
    __shared__ CommitTile tile;
    leap_gdn_state_head_body(qkv, decay, share, s, out, h, n_head, k_heads, rows,
                             snap, stride, snaps, window, target_rank, tile, nullptr, nullptr, 0.0f, nullptr,
                             output_sigmoid);
}

struct SliceResidual {
    uint4 codes;
    unsigned signs;
    uint2 scales;
};

__device__ __forceinline__ SliceResidual slice_residual(const PackedHead* ph, int row, int col) {
    uint2 scales;
    __builtin_memcpy(&scales, ph->group_scale[row] + col / kGroupDim, sizeof(scales));
    return {load_codes(ph->residual[row] + col), ph->residual_sign[row][col / kTileKeys], scales};
}

// Each slice writes disjoint value rows. A release/acquire arrival chain
// elects the last CTA to normalize the head and retire or publish its journal.
// No CTA waits for another CTA to become resident.
template <bool Verify = false, bool Chain = false, class Journal = ChainJournal>
__device__ __forceinline__ void leap_skinny_slice(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    PackedHead* ph, PackedHeadHeader header, float* __restrict__ out, int h, int k_heads, int window,
    float* boundary_delta, const std::uint16_t* anchor_key = nullptr, float anchor_decay = 0.0f,
    float* draft_delta = nullptr, const float (*committed_v)[kHeadDim] = nullptr,
    Journal* journal = nullptr, const SliceResidual* cached = nullptr) {
    __shared__ float factor_k[kMaxRank + kMaxWindow - 1], factor_q[kMaxRank + kMaxWindow - 1];
    __shared__ float decay_suffix[kMaxWindow];
    alignas(16) __shared__ float sq_key[kHeadDim];
    alignas(16) __shared__ float sk_key[kHeadDim];
    __shared__ float kq_sum;
    const int g = threadIdx.x % kRowLanes, i0 = g * kTileKeys;
    const int j = (blockIdx.x % kDecodeSlices) * (kDecodeThreads / kRowLanes) + threadIdx.x / kRowLanes;
    const int hk = h % k_heads;
    const float* q = qkv + hk * kHeadDim + i0;
    const float* k = q + k_heads * kHeadDim;
    const float dc = decay[h];
    // Project each right vector once per slice, rather than replaying every
    // journal entry for every value row of the dense tile.
    if (threadIdx.x < kHeadDim) {
        const int i = threadIdx.x;
        const auto smooth = [&] {
            if constexpr (Chain) return journal->smooth[i];
            else return ph->smooth[blockIdx.x % kDecodeSlices][i];
        }();
        const float ci = dev_half_bits(smooth);
        const int col = Verify ? (i % kTileKeys / kGroupDim * kRowLanes + i / kTileKeys) * kGroupDim + i % kGroupDim
                               : partial_column(i);
        sq_key[col] = ci * qkv[hk * kHeadDim + i];
        sk_key[col] = ci * qkv[(hk + k_heads) * kHeadDim + i];
    }
    const int r = threadIdx.x / kRowLanes;
    const int m = header.j_count, rank = header.rank;
#if defined(__MUSA_BUILD__)
    // Zero extra SMEM, zero extra barrier: single-thread suffix product avoids 4x __shfl_down.
    if (threadIdx.x == 0) {
        float acc_d = 1.0f;
        decay_suffix[m] = 1.0f;
        for (int i = m - 1; i >= 0; --i) {
            float di;
            if constexpr (Chain) di = journal->decay(ph, i);
            else di = ph->decay[i];
            if constexpr (Verify) if (anchor_key && i == m - 1) di = anchor_decay;
            acc_d *= di;
            decay_suffix[i] = acc_d;
        }
    }
#else
    if (threadIdx.x < 32 && m != 0) {
        const int lane = threadIdx.x;
        float x = 1.0f;
        if (lane < m) {
            if constexpr (Chain) x = journal->decay(ph, lane);
            else x = ph->decay[lane];
        }
        if constexpr (Verify) if (anchor_key && lane == m - 1) x = anchor_decay;
#pragma unroll
        for (int step = 1; step < kMaxWindow; step *= 2) {
            const float y = leap_shfl_down32(x, step);
            if (lane + step < 32) x *= y;
        }
        if (lane <= m) decay_suffix[lane] = x;
    } else if (threadIdx.x == 0) decay_suffix[0] = 1.0f;
#endif
    if (r < rank + m) {
        float sk = 0.0f, sq = 0.0f;
        if (r < rank) {
            const float* rhs = (Verify && committed_v ? committed_v[r] : ph->comp_v[r]) + i0;
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                sk = fmaf(rhs[i], k[i], sk);
                sq = fmaf(rhs[i], q[i], sq);
            }
        } else {
            const auto* rhs = [&] {
                if constexpr (Chain) return journal->packed_key(ph, r - rank);
                else return Verify && anchor_key && r == rank + m - 1 ? anchor_key : ph->journal[r - rank].k;
            }();
            uint4 v[2];
            __builtin_memcpy(v, rhs + i0, sizeof(v));
            const std::uint32_t pair[] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                const float val = dev_half_bits(std::uint16_t(pair[i / 2] >> (16 * (i % 2))));
                sk = fmaf(val, k[i], sk);
                sq = fmaf(val, q[i], sq);
            }
        }
        sk = skinny_row_sum<Verify>(sk);
        sq = skinny_row_sum<Verify>(sq);
        if (g == 0) {
            factor_k[r] = sk;
            factor_q[r] = sq;
        }
    }
    const bool boundary = m + 1 == window;
    // Leave the first wave to project the earliest factors. The last
    // wave has no rank/journal work, even at the fullest live prefix.
    static_assert(kMaxRank + kMaxWindow - 1 < kDecodeRows - 32 / kRowLanes);
    if (r == (Verify ? kDecodeRows - 1 : 0)) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) {
            const float key = boundary ? k[i] : dev_half_bits(dev_bits_half(k[i]));
            dot = fmaf(key, q[i], dot);
        }
        dot = skinny_row_sum<Verify>(dot);
        if (g == 0) kq_sum = dot;
    }
    SliceResidual residual;
    if constexpr (Chain) residual = slice_residual(ph, j, i0);
    else if constexpr (Verify) residual = *cached;
    else {
        residual.codes = load_codes(ph->residual[j] + i0);
        residual.signs = ph->residual_sign[j][g];
    }
    const std::uint32_t words[] = {residual.codes.x, residual.codes.y, residual.codes.z, residual.codes.w};
    __syncthreads();
    float sk = 0.0f, o = 0.0f;
    auto accumulate_group = [&](int group) {
        float skg = 0.0f, og = 0.0f;
        if constexpr (Verify) {
            // Eight lanes read adjacent 16-byte tiles; other rows in the
            // wave use the same addresses (LDS broadcast).
            const int col = (group * kRowLanes + g) * kGroupDim;
            alignas(16) float sk[4], sq[4];
            __builtin_memcpy(sk, sk_key + col, sizeof(sk));
            __builtin_memcpy(sq, sq_key + col, sizeof(sq));
#pragma unroll
            for (int i = 0; i < kGroupDim; ++i) {
                const float low = float((words[group] >> (8 * i)) & 0xffu);
                const float high = (residual.signs & (1u << (group * kGroupDim + i))) ? 256.0f : 0.0f;
                const float c = low - high;
                skg = fmaf(c, sk[i], skg);
                og = fmaf(c, sq[i], og);
            }
        } else {
#pragma unroll
            for (int i = group * kGroupDim; i < (group + 1) * kGroupDim; ++i) {
                const float c = unpack_code(words[i / 4], i % 4, residual.signs, i);
                const int col = partial_column(i0 + i);
                skg = fmaf(c, sk_key[col], skg);
                og = fmaf(c, sq_key[col], og);
            }
        }
        const auto scale_bits = [&] {
            if constexpr (!Verify) return ph->group_scale[j][i0 / kGroupDim + group];
            const unsigned scales = group < 2 ? residual.scales.x : residual.scales.y;
            return std::uint16_t(scales >> (16 * (group % 2)));
        }();
        const float scale = dev_half_bits(scale_bits);
        sk = fmaf(scale, skg, sk);
        o = fmaf(scale, og, o);
    };
#pragma unroll
    for (int group = 0; group < kTileKeys / kGroupDim; ++group) accumulate_group(group);
    sk *= decay_suffix[0];
    o *= decay_suffix[0];
    if (g < rank) {
        const float u = ph->comp_u[g][j] * decay_suffix[0];
        sk = fmaf(u, factor_k[g], sk);
        o = fmaf(u, factor_q[g], o);
    }
    const auto apply_delta = [&](int i) {
        const float d = Chain ? journal->delta(ph, i, j) : dev_half_bits(ph->journal[i].d[j]);
        const float dj = decay_suffix[i + 1] * d;
        sk = fmaf(dj, factor_k[rank + i], sk);
        o = fmaf(dj, factor_q[rank + i], o);
    };
    if constexpr (Verify) {
        static_assert(kMaxWindow <= 2 * kRowLanes);
        if (g < m) apply_delta(g);
        if (g + kRowLanes < m) apply_delta(g + kRowLanes);
    } else for (int i = g; i < m; i += kRowLanes) apply_delta(i);
    sk = skinny_row_sum<Verify>(sk);
    o = skinny_row_sum<Verify>(o);
    if (g == 0) {
        const float v = qkv[(2 * k_heads + h) * kHeadDim + j];
        const float projected = Verify ? fmaf(-dc, sk, v) : v - dc * sk;
        const float raw_delta = projected * share[h];
        const auto half_delta = boundary ? 0u : dev_bits_half(raw_delta);
        const float d = boundary ? raw_delta : dev_half_bits(half_delta);
        out[h * kHeadDim + j] = fmaf(d, kq_sum, dc * o);
        if constexpr (Chain) {
            const int row = threadIdx.x / kRowLanes;
            if (draft_delta) draft_delta[j] = d;
            if (boundary) boundary_delta[row] = d;
            else {
                journal->deltas[m][row] = half_delta;
                if (!draft_delta) ph->journal[m].d[j] = half_delta;
            }
        } else if constexpr (Verify) {
            if (draft_delta) draft_delta[j] = d;
            else if (boundary) boundary_delta[threadIdx.x / kRowLanes] = d;
            else ph->journal[m].d[j] = half_delta;
        } else if (boundary) boundary_delta[threadIdx.x / kRowLanes] = d;
        else {
            ph->journal[m].d[j] = half_delta;
            ph->journal[m].k[j] = dev_bits_half(qkv[(hk + k_heads) * kHeadDim + j]);
        }
    }
}

// The recent key directions are already known at a journal boundary.
// Each CTA owns complete value rows, including their packed residuals.
template<bool Virtual = false, bool Verify = false>
