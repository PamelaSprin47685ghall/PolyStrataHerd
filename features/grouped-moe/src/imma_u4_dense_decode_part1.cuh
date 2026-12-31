__device__ __forceinline__ uint32_t u4_pack4_u8(float4 v, float inv, uint32_t& lsum) {
    int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
    const uint32_t u0 = uint32_t(q0 + 128);
    const uint32_t u1 = uint32_t(q1 + 128);
    const uint32_t u2 = uint32_t(q2 + 128);
    const uint32_t u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

template <int THREADS, bool USE_SX>
__global__ void __launch_bounds__(THREADS, THREADS == 256 ? 4 : 8)
imma_u4_c64_fw_r1_kernel(const uint4* __restrict__ w_u4,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         int n_in, int logical_n_out, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    constexpr int kRowsPerCta = THREADS / 4; // 32 or 64

    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;

    int b64, lane_off;
    if constexpr (THREADS == 256) {
        b64 = int(blockIdx.x);
        lane_off = tid;
    } else {
        const int b32 = int(blockIdx.x);
        b64 = b32 >> 1;
        lane_off = (b32 & 1) * 128 + tid;
    }
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);

    __shared__ uint32_t sx[USE_SX ? 1024 : 1];
    if constexpr (USE_SX) {
        for (int i = tid; i < k_u32; i += THREADS) sx[i] = x_u32[i];
        __syncthreads();
    }

    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        const uint32_t* xp = USE_SX ? (sx + ko) : (x_u32 + ko);
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    // Wave H3/H6: 4-lane warp-shuffle epilogue (0 sred SMEM, 0 end barrier!).
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const uint32_t bias_k = uint32_t(n_in) << 10;
            const int32_t sdot = int32_t(acc - (w_sums[row] << 7) - (x_sums[0] << 3) + bias_k);
            y[row] = float(sdot) * (w_scales[row] * out_scale * x_scales[0]);
        }
    }
}

// Wave F5/H6 + Wave R7: Full-Width 128T/256T Contig64 U4 Multi-Row Decode (R in {2, 4, 8, 16}).
// Loads each uint4 weight ONCE and unpacks nibbles ONCE across all R rows + 4-lane shfl epilogue (0 LMEM!).
// SX_STRIDE defaults to 1024 for MUSA compatibility; HIP uses compact SX_STRIDE=512 when n_in<=2048 so R=8 (16 KiB)
// and R=16 (32 KiB) fit comfortably inside RDNA2 64 KiB LDS/CU with 0 register spill.
template <int THREADS, bool USE_SX, int R, int SX_STRIDE = 1024, bool VEC_LOAD = false>
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(THREADS, THREADS == 128 && R == 8 ? 4 : R >= 8 ? 2 : THREADS == 256 ? 3 : 6)
#else
__global__ void __launch_bounds__(THREADS, R >= 8 ? 2 : THREADS == 256 ? 3 : 6)
#endif
imma_u4_c64_fw_rN_kernel(const uint4* __restrict__ w_u4,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512 || SX_STRIDE == 1024);
    constexpr int kRowsPerCta = THREADS / 4;

    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;

    int b64, lane_off;
    if constexpr (THREADS == 256) {
        b64 = int(blockIdx.x);
        lane_off = tid;
    } else {
        const int b32 = int(blockIdx.x);
        b64 = b32 >> 1;
        lane_off = (b32 & 1) * 128 + tid;
    }
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);

    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    __shared__ unsigned int smem[USE_SX ? (R * SX_STRIDE) : 1];
    if constexpr (USE_SX) {
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (VEC_LOAD && THREADS == 256 && R == 4 && SX_STRIDE == 512) {
            // 256 threads copy 4 rows x 512 u32 (8 KiB) in 2 coalesced uint4 loads/stores!
            const int pair = tid >> 7; // 0..1
            const int col  = tid & 127; // 0..127
            const int ri0 = (row_base + pair < rows) ? (row_base + pair) : row_base;
            const int ri1 = (row_base + pair + 2 < rows) ? (row_base + pair + 2) : row_base;
            const uint4* xr0 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri0) * 512u);
            const uint4* xr1 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri1) * 512u);
            uint4* sr0 = reinterpret_cast<uint4*>(smem + pair * 512);
            uint4* sr1 = reinterpret_cast<uint4*>(smem + (pair + 2) * 512);
            sr0[col] = xr0[col];
            sr1[col] = xr1[col];
        } else {
#pragma unroll 1
        for (int r = 0; r < R; ++r) {
            const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
            const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
            for (int i = tid; i < k_u32; i += THREADS) {
                smem[r * SX_STRIDE + i] = xr[i];
            }
        }
        }
#else
        for (int r = 0; r < R; ++r) {
            const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
            const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
            for (int i = tid; i < k_u32; i += THREADS) {
                smem[r * SX_STRIDE + i] = xr[i];
            }
        }
#endif
        __syncthreads();
    }

    unsigned int acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0u;

    uint4 w_cur = wp[0];
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#pragma unroll 1
#endif
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        auto dp_word = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            auto dp_1 = [&](int r) {
                const uint32_t* xp = USE_SX
                    ? (smem + r * SX_STRIDE + ko + off)
                    : (x_u32 + size_t((row_base + r < rows) ? (row_base + r) : row_base) * size_t(k_u32) + ko + off);
                acc[r] = __dp4a(lo, xp[0], acc[r]);
                acc[r] = __dp4a(hi, xp[4], acc[r]);
            };
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            if constexpr (R == 16) {
                // Wave R20-2A: 4-row scheduling slices keep R=16 <= 64 VGPR (0 spill) on gfx1030.
                dp_1(0); dp_1(1); dp_1(2); dp_1(3);
                __builtin_amdgcn_sched_barrier(0);
                dp_1(4); dp_1(5); dp_1(6); dp_1(7);
                __builtin_amdgcn_sched_barrier(0);
                dp_1(8); dp_1(9); dp_1(10); dp_1(11);
                __builtin_amdgcn_sched_barrier(0);
                dp_1(12); dp_1(13); dp_1(14); dp_1(15);
                __builtin_amdgcn_sched_barrier(0);
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) dp_1(r);
            }
#else
#pragma unroll
            for (int r = 0; r < R; ++r) dp_1(r);
#endif
        };
        dp_word(w_cur.x, 0);
        dp_word(w_cur.y, 8);
        dp_word(w_cur.z, 16);
        dp_word(w_cur.w, 24);
        w_cur = w_nxt;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
    }
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t bias_k = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);

            float* y_base = y + size_t(row_base) * ldo;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int ri = row_base + r;
                if (r == 0 || ri < rows) {
                    y_base[size_t(r) * ldo + size_t(row)] =
                        float(int32_t(acc[r] - wsu7 - (x_sums[ri] << 3) + bias_k)) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

#if !defined(__MUSA_BUILD__)
// Wave R7 (HIP/ROCm): Compact-LDS multi-row U4 dense dispatcher shared by decode & prefill,
// calibrated on RX 6800 (60 CU + 128 MiB Infinity Cache) 384 MiB cold-HBM sweeps:
//   - R=16 (32 KiB LDS) needs >= 256 blocks_x (n_pad >= 16384) to avoid CU underfill / VALU stall.
//   - R=8  (16 KiB LDS) beats R=4 on wide outputs (n_pad >= 6144, rows >= 16: 36.23 vs 36.62 us).
//   - R=4  with compact SX_STRIDE=512 (8 KiB LDS) dominates n_pad <= 4096 (14.15 vs 27.77 us at n_out=2048).
// Never uses SX_STRIDE=512 when n_in>2048 and never instantiates (USE_SX=true, R=16, SX_STRIDE=1024).
static inline void launch_u4_c64_fw_rocm(const uint4* w_u4, const float* w_scales, const uint32_t* w_sums,
                                         const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                                         float* y, int n_in, int n_out, int n_pad, int rows,
                                         float out_scale, cudaStream_t st) noexcept {
    if (rows >= 9 && n_in <= 2048 && n_pad >= 16384 && (n_pad / 64) >= 256) {
        const dim3 grid(unsigned(n_pad / 64), unsigned((rows + 15) / 16));
        imma_u4_c64_fw_rN_kernel<256, true, 16, 512><<<grid, 256, 0, st>>>(
            w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        return;
    }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int r8_npad_min = 2048;
#else
    constexpr int r8_npad_min = 6144;
#endif
    if (rows >= 16 && n_pad >= r8_npad_min) {
        const unsigned y_blocks = unsigned((rows + 7) / 8);
        const dim3 grid(unsigned(n_pad / 64), y_blocks);
        if (n_in <= 2048) {
            imma_u4_c64_fw_rN_kernel<256, true, 8, 512><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else if (n_in <= 4096) {
            imma_u4_c64_fw_rN_kernel<256, true, 8, 1024><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw_rN_kernel<256, false, 8, 1024><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        }
        return;
    }
    const unsigned y_blocks = unsigned((rows + 3) / 4);
    if (n_pad >= 2048) {
        const dim3 grid(unsigned(n_pad / 64), y_blocks);
        if (n_in <= 2048) {
            constexpr bool u4_fw_vecload = false;
            if (u4_fw_vecload && n_in == 2048 && ((reinterpret_cast<uintptr_t>(x_u32) & 15u) == 0u)) {
                imma_u4_c64_fw_rN_kernel<256, true, 4, 512, true><<<grid, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
            } else {
                imma_u4_c64_fw_rN_kernel<256, true, 4, 512, false><<<grid, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
            }
        } else if (n_in <= 4096) {
            imma_u4_c64_fw_rN_kernel<256, true, 4, 1024><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw_rN_kernel<256, false, 4, 1024><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        }
    } else {
        const dim3 grid(unsigned(n_pad / 32), y_blocks);
        if (n_in <= 2048) {
            imma_u4_c64_fw_rN_kernel<128, true, 4, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else if (n_in <= 4096) {
            imma_u4_c64_fw_rN_kernel<128, true, 4, 1024><<<grid, 128, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw_rN_kernel<128, false, 4, 1024><<<grid, 128, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        }
    }
}
#endif

// Inline 2 KiB K=512 FP32 quantization + Full-Width 256T Contig64 U4 Decode (sh_down 512->2048!)
// Eliminates 40x standalone fast_quant_compact_u8 launches per token!
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_fw256_inline_q512_r1_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ w_sums,
                                        const float* __restrict__ x_f32,
                                        float* __restrict__ y,
                                        int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sx[128];
    __shared__ float s_max[128];
    __shared__ uint32_t s_sum[128];
    __shared__ float s_xsc;
    __shared__ uint32_t s_xsu;

    // First 128 threads each load 1 float4 = 4 floats -> total 512 floats (2 KiB, L1 hot!)
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < 128) {
        v0 = reinterpret_cast<const float4*>(x_f32)[tid];
        s_max[tid] = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    }
    __syncthreads();
    if (tid < 8) {
        float m = s_max[tid * 16];
#pragma unroll
        for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
        s_max[tid] = m;
    }
    __syncthreads();
    if (tid < 128) {
        float row_amax = s_max[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) row_amax = fmaxf(row_amax, s_max[i]);
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            sx[tid] = u4_pack4_u8(v0, inv, lsum);
        } else {
            sx[tid] = 0x80808080u;
            lsum = 4u * 128u;
        }
        s_sum[tid] = lsum;
        if (tid == 0) s_xsc = sc;
    }
    __syncthreads();
    if (tid < 8) {
        uint32_t a = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
        s_sum[tid] = a;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t tot = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_xsu = tot;
    }

    const uint4* wp = w_u4 + size_t(b64) * 4u * 256u + size_t(tid);
    unsigned int acc = 0u;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 wv = wp[size_t(kt) * 256u];
        const uint32_t* xp = sx + kt * 32 + k4;
        acc = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
    }

    __shared__ unsigned int sred[256];
    sred[tid] = acc;
    __syncthreads();
    if (tid < 64) {
        const int row = b64 * 64 + tid;
        if (row < logical_n_out) {
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            const int32_t sdot = int32_t(dot_u - (w_sums[row] << 7) - (s_xsu << 3) + (512u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * s_xsc);
        }
    }
}

// Wave CDM-10B: 1-Launch 64-CTA x 128T Inline-Quant K=256 U4 Decode for half-width sh_down (rows in 1..4)!
// Eliminates 40x fast_quant launches & slow 32-CTA direct_decode fallback; SMEM <= 1.2 KiB, 0 LMEM, <=32 VGPR.
template <int R>
__global__ void __launch_bounds__(128, 8)
imma_u4_c64_fw128_inline_q256_rN_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ w_sums,
                                        const float* __restrict__ x_f32,
                                        float* __restrict__ y,
                                        int logical_n_out, int rows, float out_scale) {
    static_assert(R == 1 || R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k4 = tid & 3;
    const int lane32 = tid & 31;
    const int wid = tid >> 5;

    __shared__ uint32_t sx[R * 64];
    __shared__ float s_xsc[R];
    __shared__ uint32_t s_xsu[R];
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];

#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const int r_src = (ri < rows) ? ri : 0;
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float am = 0.0f;
        if (tid < 64) {
            v0 = reinterpret_cast<const float4*>(x_f32 + size_t(r_src) * 256u)[tid];
            am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        if (lane32 == 0) s_wmax[wid] = am;
        __syncthreads();
        const float row_amax = fmaxf(s_wmax[0], s_wmax[1]);
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (tid < 64) {
            if (row_amax > 0.0f) {
                sx[ri * 64 + tid] = u4_pack4_u8(v0, inv, lsum);
            } else {
                sx[ri * 64 + tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        if (lane32 == 0) s_wsum[wid] = lsum;
        __syncthreads();
        if (tid == 0) {
            s_xsc[ri] = sc;
            s_xsu[ri] = s_wsum[0] + s_wsum[1];
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * 2u * 256u + size_t(lane_off);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const uint4 wv = wp[size_t(kt) * 256u];
        const uint32_t l0 = wv.x & 0x0F0F0F0Fu, h0 = (wv.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t l1 = wv.y & 0x0F0F0F0Fu, h1 = (wv.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t l2 = wv.z & 0x0F0F0F0Fu, h2 = (wv.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t l3 = wv.w & 0x0F0F0F0Fu, h3 = (wv.w >> 4) & 0x0F0F0F0Fu;
        const int ko = kt * 32 + k4;
        const uint32_t* xp0 = sx + ko;
        acc0 = __dp4a(l0, xp0[0],  acc0); acc0 = __dp4a(h0, xp0[4],  acc0);
        acc0 = __dp4a(l1, xp0[8],  acc0); acc0 = __dp4a(h1, xp0[12], acc0);
        acc0 = __dp4a(l2, xp0[16], acc0); acc0 = __dp4a(h2, xp0[20], acc0);
        acc0 = __dp4a(l3, xp0[24], acc0); acc0 = __dp4a(h3, xp0[28], acc0);
        if constexpr (R >= 2) {
            const uint32_t* xp1 = sx + 64 + ko;
            acc1 = __dp4a(l0, xp1[0],  acc1); acc1 = __dp4a(h0, xp1[4],  acc1);
            acc1 = __dp4a(l1, xp1[8],  acc1); acc1 = __dp4a(h1, xp1[12], acc1);
            acc1 = __dp4a(l2, xp1[16], acc1); acc1 = __dp4a(h2, xp1[20], acc1);
            acc1 = __dp4a(l3, xp1[24], acc1); acc1 = __dp4a(h3, xp1[28], acc1);
        }
        if constexpr (R == 4) {
            const uint32_t* xp2 = sx + 128 + ko;
            acc2 = __dp4a(l0, xp2[0],  acc2); acc2 = __dp4a(h0, xp2[4],  acc2);
            acc2 = __dp4a(l1, xp2[8],  acc2); acc2 = __dp4a(h1, xp2[12], acc2);
            acc2 = __dp4a(l2, xp2[16], acc2); acc2 = __dp4a(h2, xp2[20], acc2);
            acc2 = __dp4a(l3, xp2[24], acc2); acc2 = __dp4a(h3, xp2[28], acc2);
            const uint32_t* xp3 = sx + 192 + ko;
            acc3 = __dp4a(l0, xp3[0],  acc3); acc3 = __dp4a(h0, xp3[4],  acc3);
            acc3 = __dp4a(l1, xp3[8],  acc3); acc3 = __dp4a(h1, xp3[12], acc3);
            acc3 = __dp4a(l2, xp3[16], acc3); acc3 = __dp4a(h2, xp3[20], acc3);
            acc3 = __dp4a(l3, xp3[24], acc3); acc3 = __dp4a(h3, xp3[28], acc3);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    if constexpr (R >= 2) {
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    }
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    if (k4 == 0) {
        const int row = b32 * 32 + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            constexpr uint32_t kBias = 256u << 10;
            const size_t ldo = size_t(logical_n_out);
            y[row] = float(int32_t(acc0 - wsu7 - (s_xsu[0] << 3) + kBias)) * (ws * s_xsc[0]);
            if constexpr (R >= 2) {
                if (1 < rows) y[ldo + size_t(row)] = float(int32_t(acc1 - wsu7 - (s_xsu[1] << 3) + kBias)) * (ws * s_xsc[1]);
            }
            if constexpr (R == 4) {
                if (2 < rows) y[2u * ldo + size_t(row)] = float(int32_t(acc2 - wsu7 - (s_xsu[2] << 3) + kBias)) * (ws * s_xsc[2]);
                if (3 < rows) y[3u * ldo + size_t(row)] = float(int32_t(acc3 - wsu7 - (s_xsu[3] << 3) + kBias)) * (ws * s_xsc[3]);
            }
        }
    }
}

// Wave G3: 32x512T Split-K=2 Inline Q8_1 (K=4096) & Inline Mul-Sigmoid (16x256=4096) U4 Decode!
// Breaks out of the 8,192-thread (32x256T) 261 GB/s bandwidth trough on mp_21 into 16,384 threads (407 GB/s)
// while eliminating 16-way bank-conflicted reductions and fusing QSA q4_mul_sigmoid_q8_1 into attn_output!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_q81_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const block_q8_1* __restrict__ xb,
                                                float* __restrict__ y,
                                                int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ uint32_t sx[1024];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    // 512 threads x 8 int8s = 4096 elements = 128 block_q8_1s
    const block_q8_1& blk = xb[tid >> 2];
    const float d = __half2float(__low2half(blk.ds));
    const int8_t* qp = blk.qs + ((tid & 3) << 3);
    const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
    const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);

    auto word_max_abs = [](uint32_t w) -> int {
        const int a0 = abs(int(int8_t(w & 0xFFu)));
        const int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        const int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        const int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };
    const float row_amax = u4_block_max_512_shfl(float(max(word_max_abs(q0), word_max_abs(q1))) * fabsf(d), s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float ratio = (row_amax > 0.0f) ? (d * (127.0f / row_amax)) : 0.0f;

    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        auto requant4 = [&](uint32_t w) -> uint32_t {
            const uint32_t u0 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t(w & 0xFFu)) * ratio))) + 128);
            const uint32_t u1 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 8) & 0xFFu)) * ratio))) + 128);
            const uint32_t u2 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 16) & 0xFFu)) * ratio))) + 128);
            const uint32_t u3 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 24) & 0xFFu)) * ratio))) + 128);
            lsum += u0 + u1 + u2 + u3;
            return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        };
        sx[tid * 2 + 0] = requant4(q0);
        sx[tid * 2 + 1] = requant4(q1);
    } else {
        sx[tid * 2 + 0] = 0x80808080u;
        sx[tid * 2 + 1] = 0x80808080u;
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, s_wsum);

    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 16) * 256u + size_t(l256);
    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < 16; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < 16) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = sx + (half * 16 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    __shared__ unsigned int sp[64];
    if (half == 1 && k4 == 0) sp[l256 >> 2] = acc;
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const uint32_t dot_u = acc + sp[col];
            const int32_t sdot = int32_t(dot_u - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

struct HerdQRow2v { float sc; uint32_t su; };
static_assert(sizeof(HerdQRow2v) == 8, "HerdQRow2v must be 8B by-value return (no hidden ptr)");

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_q81_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const block_q8_1* __restrict__ xb,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ uint32_t sx[2048];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    auto word_max_abs = [](uint32_t w) -> int {
        const int a0 = abs(int(int8_t(w & 0xFFu)));
        const int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        const int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        const int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    auto quant_row = [&](int r_slot) -> HerdQRow2v {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const block_q8_1& blk = xb[size_t(r_src) * 128u + size_t(tid >> 2)];
        const float d = __half2float(__low2half(blk.ds));
        const int8_t* qp = blk.qs + ((tid & 3) << 3);
        const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
        const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);
        const float row_amax = u4_block_max_512_shfl(float(max(word_max_abs(q0), word_max_abs(q1))) * fabsf(d), s_wmax);
        const float os_c = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float ratio = (row_amax > 0.0f) ? (d * (127.0f / row_amax)) : 0.0f;
        uint32_t* dst = sx + r_slot * 1024;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            auto requant4 = [&](uint32_t w) -> uint32_t {
                const uint32_t u0 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t(w & 0xFFu)) * ratio))) + 128);
                const uint32_t u1 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 8) & 0xFFu)) * ratio))) + 128);
                const uint32_t u2 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 16) & 0xFFu)) * ratio))) + 128);
                const uint32_t u3 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 24) & 0xFFu)) * ratio))) + 128);
                lsum += u0 + u1 + u2 + u3;
                return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
            };
            dst[tid * 2 + 0] = requant4(q0);
            dst[tid * 2 + 1] = requant4(q1);
        } else {
            dst[tid * 2 + 0] = 0x80808080u;
            dst[tid * 2 + 1] = 0x80808080u;
            lsum = 8u * 128u;
        }
        const uint32_t os_u = u4_block_sum_512_shfl(lsum, s_wsum);
        return {os_c, os_u};
    };
    const auto qr0 = quant_row(0); xsc0 = qr0.sc; xsu0 = qr0.su;
    const auto qr1 = quant_row(1); xsc1 = qr1.sc; xsu1 = qr1.su;

    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 16) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < 16; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < 16) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
        const int ko = (half * 16 + kt) * 32 + k4;

        const uint32_t* xp0 = sx + ko;
        acc0 = __dp4a(l0, xp0[0],  acc0); acc0 = __dp4a(h0, xp0[4],  acc0);
        acc0 = __dp4a(l1, xp0[8],  acc0); acc0 = __dp4a(h1, xp0[12], acc0);
        acc0 = __dp4a(l2, xp0[16], acc0); acc0 = __dp4a(h2, xp0[20], acc0);
        acc0 = __dp4a(l3, xp0[24], acc0); acc0 = __dp4a(h3, xp0[28], acc0);

        const uint32_t* xp1 = sx + 1024 + ko;
        acc1 = __dp4a(l0, xp1[0],  acc1); acc1 = __dp4a(h0, xp1[4],  acc1);
        acc1 = __dp4a(l1, xp1[8],  acc1); acc1 = __dp4a(h1, xp1[12], acc1);
        acc1 = __dp4a(l2, xp1[16], acc1); acc1 = __dp4a(h2, xp1[20], acc1);
        acc1 = __dp4a(l3, xp1[24], acc1); acc1 = __dp4a(h3, xp1[28], acc1);
        w_cur = w_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __shared__ unsigned int sp0[64], sp1[64];
    if (half == 1 && k4 == 0) { sp0[l256 >> 2] = acc0; sp1[l256 >> 2] = acc1; }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            y[row] = float(int32_t((acc0 + sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t((acc1 + sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

// Wave M3 (O-09e): 64x512T Split-K=4 Inline FP32 (K=4096) U4 Decode for GDN ssm_out
// Two-pass sx[512] union cuts static SMEM from 4,608 B -> 2,048 B (<= 3 KiB S80 cliff -> full 64 CTAs / 2.00 waves!),
// keeping a single full-row row_amax/xsc, 0 extra GDDR6 reads, 0 atomicAdd, 0 B LMEM, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        unsigned int sp[96];
    } sm;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4 v0 = x4[tid];
    const float4 v1 = x4[512 + tid];
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
    __syncthreads();
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    uint32_t q0 = 0x80808080u;
    uint32_t q1 = 0x80808080u;
    if (row_amax > 0.0f) {
        q0 = u4_pack4_u8(v0, inv, lsum);
        q1 = u4_pack4_u8(v1, inv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, sm.s_wsum);
    __syncthreads();

    const uint4* wp0 = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub * 4) * 256u + size_t(lane256);
    const uint4* wp1 = wp0 + 16u * 256u;
    unsigned int acc = 0u;

    // Pass 0: elements [0..2047] (tiles 0..15, 4 tiles per k_sub) in sm.sx[0..511] (2,048 B)
    sm.sx[tid] = q0;
    __syncthreads();
    uint4 w_cur = wp0[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 w_nxt = (kt + 1 < 4) ? wp0[size_t(kt + 1) * 256u] : wp1[0];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    // Pass 1: elements [2048..4095] (tiles 16..31) reusing sm.sx[0..511] (double barrier prevents warp overwrite)
    __syncthreads();
    sm.sx[tid] = q1;
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 4) w_nxt = wp1[size_t(kt + 1) * 256u];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) sm.sp[(k_sub - 1) * 32 + (l128 >> 2)] = acc;
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const uint32_t tot = acc + sm.sp[col] + sm.sp[32 + col] + sm.sp[64 + col];
            const int32_t sdot = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

// Wave M5-A2 + Wave M10-P1: 64x512T Split-K=4 Four-Pass sx[2*256] union (matching Wave L4A r1 concurrency!):
//   - Doubles active threads 32x512T (1 CTA/MP) -> 64x512T (2.00 full waves / 32 warps/MP on 32-MP S80)
//   - Keeps static SMEM strictly 2,048 B (ELF ~2,580 B <= 3 KiB 4-Cluster cliff, sp0[96]+sp1[96]=768 B in union)
//   - Replaces 8-VGPR l0..h3 mask hoarding & dual xp0/xp1 pointers with in-place nibble unpack & single xp ptr
//   - 0 extra GDDR6 reads, 0 B LMEM, 0 atomicAdd, cross-pass 2-deep prefetch, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[512 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 2) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads(); // Convergent WAR barrier before overwriting sm.sx!
        if ((tid >> 8) == (pass & 1)) {
            const int idx = tid & 255;
            sm.sx[idx] = (pass >= 2) ? q01 : q00;
            sm.sx[256 + idx] = (pass >= 2) ? q11 : q10;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 8 + k_sub * 2) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp_p[256u];
            else if (pass + 1 < 4) w_nxt = wp_base[size_t((pass + 1) * 8 + k_sub * 2) * 256u];
            const int ko = (k_sub * 2 + kt) * 32 + k4;
            const uint32_t* xp = sm.sx + ko;
            auto step_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp[off],           acc0);
                acc0 = __dp4a(hi, xp[off + 4],       acc0);
                acc1 = __dp4a(lo, xp[256 + off],     acc1);
                acc1 = __dp4a(hi, xp[256 + off + 4], acc1);
            };
            step_w(w_cur.x, 0);
            step_w(w_cur.y, 8);
            step_w(w_cur.z, 16);
            step_w(w_cur.w, 24);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int sp_idx = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[sp_idx] = acc0;
        sm.sp.sp1[sp_idx] = acc1;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

// Wave M3 (O-09e): Four-pass sx[4*256] union cuts r4 static SMEM from 17,536 B -> 4,096 B (5-6x S80 concurrency!),
// Wave M10-A4: 8-Pass sx[512] (2,048 B -> ~2,580 B ELF <= 3,072 B S80 4-Cluster cliff!),
// keeping 0 extra GDDR6 reads, 0 B LMEM, 0 atomicAdd, 2-deep prefetch, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[64];
            unsigned int sp1[64];
            unsigned int sp2[64];
            unsigned int sp3[64];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    uint32_t q20 = 0x80808080u, q21 = 0x80808080u;
    uint32_t q30 = 0x80808080u, q31 = 0x80808080u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[512 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* w_base = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 2) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    auto dp_row = [&](const uint32_t* xp, uint32_t l0, uint32_t h0, uint32_t l1, uint32_t h1,
                      uint32_t l2, uint32_t h2, uint32_t l3, uint32_t h3, unsigned int a) -> unsigned int {
        a = __dp4a(l0, xp[0],  a); a = __dp4a(h0, xp[4],  a);
        a = __dp4a(l1, xp[8],  a); a = __dp4a(h1, xp[12], a);
        a = __dp4a(l2, xp[16], a); a = __dp4a(h2, xp[20], a);
        a = __dp4a(l3, xp[24], a); a = __dp4a(h3, xp[28], a);
        return a;
    };

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        const int want_q = pass & 3;
        const bool use_q1 = (pass >= 4);
        if ((tid >> 7) == want_q) {
            const int i = tid & 127;
            sm.sx[0 * 128 + i] = use_q1 ? q01 : q00;
            sm.sx[1 * 128 + i] = use_q1 ? q11 : q10;
            sm.sx[2 * 128 + i] = use_q1 ? q21 : q20;
            sm.sx[3 * 128 + i] = use_q1 ? q31 : q30;
        }
        __syncthreads();
        const uint4* wp = w_base + size_t(pass * 4) * 256u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = (half * 2 + kt) * 32 + k4;
            acc0 = dp_row(sm.sx + 0 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc0);
            acc1 = dp_row(sm.sx + 1 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc1);
            acc2 = dp_row(sm.sx + 2 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc2);
            acc3 = dp_row(sm.sx + 3 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc3);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (half == 1 && k4 == 0) {
        const int c = l256 >> 2;
        sm.sp.sp0[c] = acc0; sm.sp.sp1[c] = acc1; sm.sp.sp2[c] = acc2; sm.sp.sp3[c] = acc3;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) y[ldo * 1u + size_t(row)] = float(int32_t((acc1 + sm.sp.sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            if (2 < rows) y[ldo * 2u + size_t(row)] = float(int32_t((acc2 + sm.sp.sp2[col]) - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            if (3 < rows) y[ldo * 3u + size_t(row)] = float(int32_t((acc3 + sm.sp.sp3[col]) - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
        }
    }
}

// Wave M10-S4C: 64x512T Split-K=4 8-Pass sx[512] (2,048 B -> ~2,580 B ELF <= 3 KiB) inline FP32 wo r3/r4 kernel.
// Doubles CTA concurrency 32x512T (1 CTA/MP) -> 64x512T (2.00 full waves / 32 warps/MP), uses in-place nibble
// unpack (-6 VGPR) + cross-pass 2-deep weight prefetch, 0 B LMEM, 0 atomicAdd, 0-ULP bit-identical!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
            unsigned int sp2[96];
            unsigned int sp3[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    uint32_t q20 = 0x80808080u, q21 = 0x80808080u;
    uint32_t q30 = 0x80808080u, q31 = 0x80808080u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[512 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub) * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp_base[0];

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        const int want_q = pass & 3;
        const bool use_q1 = (pass >= 4);
        if ((tid >> 7) == want_q) {
            const int i = tid & 127;
            sm.sx[0 * 128 + i] = use_q1 ? q01 : q00;
            sm.sx[1 * 128 + i] = use_q1 ? q11 : q10;
            sm.sx[2 * 128 + i] = use_q1 ? q21 : q20;
            sm.sx[3 * 128 + i] = use_q1 ? q31 : q30;
        }
        __syncthreads();
        uint4 w_nxt{};
        if (pass + 1 < 8) w_nxt = wp_base[size_t((pass + 1) * 4) * 256u];
        const uint32_t* xp = sm.sx + k_sub * 32 + k4;
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp[off],           acc0); acc0 = __dp4a(hi, xp[off + 4],       acc0);
            acc1 = __dp4a(lo, xp[128 + off],     acc1); acc1 = __dp4a(hi, xp[128 + off + 4], acc1);
            acc2 = __dp4a(lo, xp[256 + off],     acc2); acc2 = __dp4a(hi, xp[256 + off + 4], acc2);
            acc3 = __dp4a(lo, xp[384 + off],     acc3); acc3 = __dp4a(hi, xp[384 + off + 4], acc3);
        };
        step_w(w_cur.x, 0);
        step_w(w_cur.y, 8);
        step_w(w_cur.z, 16);
        step_w(w_cur.w, 24);
        w_cur = w_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int sp_idx = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[sp_idx] = acc0;
        sm.sp.sp1[sp_idx] = acc1;
        sm.sp.sp2[sp_idx] = acc2;
        sm.sp.sp3[sp_idx] = acc3;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[ldo * 1u + size_t(row)] = float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
            if (2 < rows) {
                const uint32_t tot2 = acc2 + sm.sp.sp2[col] + sm.sp.sp2[32 + col] + sm.sp.sp2[64 + col];
                y[ldo * 2u + size_t(row)] = float(int32_t(tot2 - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            }
            if (3 < rows) {
                const uint32_t tot3 = acc3 + sm.sp.sp3[col] + sm.sp.sp3[32 + col] + sm.sp.sp3[64 + col];
                y[ldo * 3u + size_t(row)] = float(int32_t(tot3 - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
            }
        }
    }
}

// Wave M10-S4C verdict: 2x MTT S80 A/B showed S4C=0 slightly faster than S4C=1
// (b4_mix 131.09 vs 130.94, b8_mix 172.69 vs 172.15) due to 2x L2=0 FP32 input read.
// Default OFF; explicit =1 opt-in for A/B testing.
