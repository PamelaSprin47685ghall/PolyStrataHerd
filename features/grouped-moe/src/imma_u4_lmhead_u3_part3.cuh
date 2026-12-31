#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R9-C (HIP-only): Single-pass 32-row/CTA, Warp-Shuffle 2-group x 8-row U3_g256 r16 lm_head argmax.
// Wave R12-A2: Precompute 8x256-elem unsigned byte sums per row ONCE (<= 16 CTAs, 0 LDS, 0 barrier, < 2 us)
// so 3,880 LM-head CTAs skip redundant inner-loop dp4a+swizzle sxs reductions & free 256 B LDS + VGPRs.
__global__ void __launch_bounds__(256, 4)
imma_u3_precompute_x_gsums_kernel(const uint32_t* __restrict__ x_u32,
                                  uint32_t* __restrict__ x_gsums,
                                  int rows) {
    const int r = int(blockIdx.x);
    if (r >= rows) return;
    const int tid = int(threadIdx.x);
    const int g8 = tid >> 5;   // 0..7 (each group has 64 u32 = 256 u8)
    const int lane = tid & 31; // 0..31 (each lane loads 2 u32 = 8 u8)
    const uint2 v = reinterpret_cast<const uint2*>(x_u32 + size_t(r) * 512u + size_t(g8) * 64u)[lane];
    uint32_t s = __dp4a(v.x, 0x01010101u, __dp4a(v.y, 0x01010101u, 0u));
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    if (lane == 0) {
        x_gsums[size_t(r) * 8u + size_t(g8)] = s;
    }
}

// Eliminates 2x 99.5 MiB Sym-TP2 half-vocab rescan on B=8 --batch-mtp (16-row verify) while fitting
// strictly inside the 896 KiB decode scratch (16 * 3880 * 12 + 32896 + 512 = 778,368 B <= 917,504 B):
//   - Wave R12-A2: __launch_bounds__(256, 4) (<= 64 VGPR -> 4 CTAs/CU!), precomputed x_gsums[rows*8],
//     zero-loop 1x uint4 coalesced load_sub, and unblocked 2-deep weight prefetch (no memory clobbers).
//   - 4,288 B raw LDS (u.sx[16*67]), 0 LMEM spill, 0 flat_load_dwordx4, 0-ULP exact!
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r16_32row_argmax_kernel(const uint4* __restrict__ w_u4,
                                           const uint2* __restrict__ w_meta,
                                           const uint32_t* __restrict__ x_u32,
                                           const float* __restrict__ x_scales,
                                           const uint32_t* __restrict__ x_gsums,
                                           float* __restrict__ bmax,
                                           int32_t* __restrict__ bidx,
                                           float* __restrict__ bsum,
                                           int num_blocks, int logical_n_out,
                                           int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int half32 = b32 & 1;
    const int row_base = int(blockIdx.y) * 16;
    const int rem = min(16, total_rows - row_base);
    if (rem <= 0) return;

    const int warp = tid >> 5;   // 0..7 (each warp owns 4 output rows x 4 k4 = 16 weight slots)
    const int lane = tid & 31;   // 0..31
    const int r_grp = lane >> 4; // 0 -> rows 0..7, 1 -> rows 8..15
    const int lt16 = lane & 15;  // r4*4 + k4
    const int r4 = lt16 >> 2;    // 0..3
    const int k4 = lt16 & 3;     // 0..3
    const int w_slot = half32 * 128 + warp * 16 + lt16;

    constexpr int kRowStride = 67; // [0..15]=g0, [16..31]=g1, [32]=pad, [33..48]=g2, [49..64]=g3, [65..66]=pad; 8*67=536==24(mod 32) -> 0-way RDNA2 LDS bank conflict!
    __shared__ union {
        uint32_t sx[16 * kRowStride]; // 4,288 B
        float sm[16][32];             // 2,048 B (epilogue: 16 rows x 32 output cols)
    } u;
    static_assert(sizeof(u) == 4288u, "r16_32row raw LDS must stay 4,288 B");

    const int my_r0 = r_grp * 8;
    const int xoff = (k4 >> 1) * 33 + (k4 & 1) * 16;

    // CTA-uniform 64-bit SGPR base pointers + compact 32-bit per-lane offsets (saves ~12 VGPRs).
    const uint32_t* const x_base = x_u32 + size_t(row_base) * 512u;
    const uint4* const w_base = w_u4 + size_t(b64) * 12u * 256u;
    const uint2* const wm_base = w_meta + size_t(b64) * 256u;
    const uint32_t* const xg_base = x_gsums + size_t(row_base) * 8u;

    const int load_row = tid >> 4;        // 0..15
    const int load_grp4 = (tid >> 2) & 3; // 0..3
    const int load_u4 = tid & 3;          // 0..3
    const int load_dst = load_row * kRowStride + (load_grp4 >> 1) * 33 + (load_grp4 & 1) * 16 + load_u4 * 4;
    const uint32_t load_x_off = uint32_t(load_row * 512 + load_grp4 * 64 + load_u4 * 4);

    auto load_sub = [&](int g, int q) {
        uint4 v = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (load_row < rem) {
            const uint32_t off = load_x_off + uint32_t(g * 256 + q * 16);
            v = *reinterpret_cast<const uint4*>(x_base + off);
        }
        uint32_t* dst = u.sx + load_dst;
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
        __syncthreads();
    };

    // r_grp==0 holds wa (w_base[w_slot]), r_grp==1 holds wb (w_base[256 + w_slot]).
    uint32_t w_off = uint32_t(w_slot);
    uint4 w_cur = w_base[w_off + uint32_t(r_grp * 256)];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint32_t a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    auto from0 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 0) ? v : peer;
    };
    auto from1 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 1) ? v : peer;
    };

    // Wave R17-E: Branchless 4-step SWAR 6-bit-per-byte shift-register loop.
    // Keeps #pragma unroll 1 (bounding peak LDS read VGPRs <= 64, 0 spill, 4 CTA/CU) while
    // eliminating all 40x s_and_saveexec/s_cbranch_execz branches from dynamic if (p == 0..3).
    auto run_triplet = [&](uint32_t w0, uint32_t w1, uint32_t w2, int sx_t_off) {
        const uint32_t* const sx_g = u.sx + my_r0 * kRowStride + xoff + sx_t_off;
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t ka = w0 & 0x07070707u;
            const uint32_t kb = (w0 >> 3) & 0x07070707u;
            w0 = ((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0xFCFCFCFCu);
            w1 = ((w1 >> 6) & 0x03030303u) | ((w2 << 2) & 0xFCFCFCFCu);
            w2 = (w2 >> 6) & 0x03030303u;
            const uint32_t* q = sx_g + (p << 1);
            a0 = __dp4a(ka, q[0 * kRowStride + 0], a0); a0 = __dp4a(kb, q[0 * kRowStride + 1], a0);
            a1 = __dp4a(ka, q[1 * kRowStride + 0], a1); a1 = __dp4a(kb, q[1 * kRowStride + 1], a1);
            a2 = __dp4a(ka, q[2 * kRowStride + 0], a2); a2 = __dp4a(kb, q[2 * kRowStride + 1], a2);
            a3 = __dp4a(ka, q[3 * kRowStride + 0], a3); a3 = __dp4a(kb, q[3 * kRowStride + 1], a3);
            a4 = __dp4a(ka, q[4 * kRowStride + 0], a4); a4 = __dp4a(kb, q[4 * kRowStride + 1], a4);
            a5 = __dp4a(ka, q[5 * kRowStride + 0], a5); a5 = __dp4a(kb, q[5 * kRowStride + 1], a5);
            a6 = __dp4a(ka, q[6 * kRowStride + 0], a6); a6 = __dp4a(kb, q[6 * kRowStride + 1], a6);
            a7 = __dp4a(ka, q[7 * kRowStride + 0], a7); a7 = __dp4a(kb, q[7 * kRowStride + 1], a7);
        }
    };

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;

        // sub = 0: load q = c * 2
        load_sub(g, c * 2);
        {
            const uint32_t w0 = from0(w_cur.x);
            const uint32_t w1 = from0(w_cur.y);
            const uint32_t w2 = from0(w_cur.z);
            run_triplet(w0, w1, w2, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.w);
            const uint32_t w1 = from1(w_cur.x);
            const uint32_t w2 = from1(w_cur.y);
            // Prefetch wc into r_grp==0 while all 64 dp4a instructions execute!
            if (r_grp == 0) w_cur = w_base[w_off + 512u];
            run_triplet(w0, w1, w2, 8);
        }
        __syncthreads();

        // sub = 1: load q = c * 2 + 1
        load_sub(g, c * 2 + 1);
        w_off += 768u;
        {
            const uint32_t w0 = from1(w_cur.z);
            const uint32_t w1 = from1(w_cur.w);
            const uint32_t w2 = from0(w_cur.x);
            run_triplet(w0, w1, w2, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.y);
            const uint32_t w1 = from0(w_cur.z);
            const uint32_t w2 = from0(w_cur.w);
            // Single uniform prefetch for next step's wa (r_grp==0) / wb (r_grp==1); saves 2 divergent execz branches.
            if (step + 1 < 4) w_cur = w_base[w_off + uint32_t(r_grp * 256)];
            run_triplet(w0, w1, w2, 8);
        }

        if (c == 1) {
            const uint2 wm = wm_base[w_slot];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            const int g_k = g * 4 + k4;
            const int r_lim = rem - 1;
            auto xg_safe = [&](int r_local) -> uint32_t {
                const int rr = min(my_r0 + r_local, r_lim);
                return xg_base[uint32_t(rr * 8 + g_k)];
            };
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - xg_safe(0) * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - xg_safe(1) * 7u + 256u * 896u)), sc, acc1);
            acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - xg_safe(2) * 7u + 256u * 896u)), sc, acc2);
            acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - xg_safe(3) * 7u + 256u * 896u)), sc, acc3);
            acc4 = fmaf(float(int32_t((a4 << 1) - wsu8 - xg_safe(4) * 7u + 256u * 896u)), sc, acc4);
            acc5 = fmaf(float(int32_t((a5 << 1) - wsu8 - xg_safe(5) * 7u + 256u * 896u)), sc, acc5);
            acc6 = fmaf(float(int32_t((a6 << 1) - wsu8 - xg_safe(6) * 7u + 256u * 896u)), sc, acc6);
            acc7 = fmaf(float(int32_t((a7 << 1) - wsu8 - xg_safe(7) * 7u + 256u * 896u)), sc, acc7);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            a4 = 0u; a5 = 0u; a6 = 0u; a7 = 0u;
        }
        if (step < 3) __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    acc4 += __shfl_xor_sync(0xffffffffu, acc4, 1); acc4 += __shfl_xor_sync(0xffffffffu, acc4, 2);
    acc5 += __shfl_xor_sync(0xffffffffu, acc5, 1); acc5 += __shfl_xor_sync(0xffffffffu, acc5, 2);
    acc6 += __shfl_xor_sync(0xffffffffu, acc6, 1); acc6 += __shfl_xor_sync(0xffffffffu, acc6, 2);
    acc7 += __shfl_xor_sync(0xffffffffu, acc7, 1); acc7 += __shfl_xor_sync(0xffffffffu, acc7, 2);

    // Convergent WAR barrier before union-aliased u.sm write!
    __syncthreads();
    if (k4 == 0) {
        const int col32 = warp * 4 + r4;
        const int row_out = b32 * 32 + col32;
        const int r_lim = rem - 1;
        auto store_sm = [&](int r_local, float a_v) {
            const int ri = my_r0 + r_local;
            const int ri_safe = min(ri, r_lim);
            const float v = a_v * (x_scales[row_base + ri_safe] * out_scale);
            u.sm[ri][col32] = (row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;
        };
        store_sm(0, acc0);
        store_sm(1, acc1);
        store_sm(2, acc2);
        store_sm(3, acc3);
        store_sm(4, acc4);
        store_sm(5, acc5);
        store_sm(6, acc6);
        store_sm(7, acc7);
    }
    __syncthreads();

    // 8 warps reduce up to 16 rows in 2 passes (warp w owns rows w and w+8, 32 lanes = 32 output cols).
#pragma unroll 1
    for (int half_r = 0; half_r < 2; ++half_r) {
        const int ri = half_r * 8 + warp;
        if (ri < rem) {
            const float v = u.sm[ri][lane];
            const int32_t row_out = b32 * 32 + lane;
            int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
            float m = v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, m, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
            if (lane == 0) {
                const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b32);
                bmax[o] = m;
                bidx[o] = idx;
                bsum[o] = e;
            }
        }
    }
}

// Wave R19-B2b: Fail-closed toggle for HIP rows in [2..4] 1-pass 3-barrier branchless SWAR U3 LM-Head
// (replaces 28-barrier legacy imma_u3_g256_dense_rN_argmax_kernel<2|4, false> on B=2 Verify/Draft).

static inline bool imma_rocm_lmhead_r4_1pass_enabled() noexcept { return true; }

// Wave R19-B2b: 1-pass 8,576 B LDS, 3-barrier, 0-branch SWAR U3_g256 32-col/CTA LM-Head argmax for rows in [2..4].
// Loads full 2048-dim (512 u32/row) once into bank-conflict-free LDS (kRowStride=536 = 2*(4*66)+8),
// eliminates all 7 intra-loop barriers and all 40 dynamic if(p==0..3) branches, and uses 4-warp Wave32 epilogue.
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r4_32row_argmax_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          const uint32_t* __restrict__ x_gsums,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int num_blocks, int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int half32 = b32 & 1;
    const int row_base = int(blockIdx.y) * 4;
    const int rem = min(4, total_rows - row_base);
    if (rem <= 0) return;

    const int warp = tid >> 5;   // 0..7 (each warp owns 4 output rows x 4 k4 = 16 weight slots)
    const int lane = tid & 31;   // 0..31
    const int r_grp = lane >> 4; // 0 -> rows 0..1, 1 -> rows 2..3
    const int lt16 = lane & 15;  // r4*4 + k4
    const int r4 = lt16 >> 2;    // 0..3
    const int k4 = lt16 & 3;     // 0..3
    const int w_slot = half32 * 128 + warp * 16 + lt16;

    // 2 halves (g=0,1) x 4 k4-groups x 66 words (64 active + 2 pad -> 0 bank conflict across k4) + 8 pad = 536.
    // 2*536 % 32 == 16 -> r_grp=0 uses banks 0..7 while r_grp=1 uses banks 16..23 (strict 0-way conflict!).
    constexpr int kRowStride = 536;
    __shared__ union {
        uint32_t sx[4 * kRowStride]; // 8,576 B (4 CTA/CU on gfx1030)
        float sm[4][32];             //   512 B (epilogue: 4 rows x 32 output cols)
    } u;
    static_assert(sizeof(u) == 8576u, "r4_32row raw LDS must stay 8,576 B");

    const int my_r0 = r_grp * 2;
    const uint32_t* const x_base = x_u32 + size_t(row_base) * 512u;
    const uint4* const w_base = w_u4 + size_t(b64) * 12u * 256u;
    const uint2* const wm_base = w_meta + size_t(b64) * 256u;
    const uint32_t* const xg_base = x_gsums + size_t(row_base) * 8u;

    // Single coalesced 1-pass load: 4 rows x 512 u32 = 512 uint4 (2 uint4 loads per thread).
#pragma unroll
    for (int pass_ld = 0; pass_ld < 2; ++pass_ld) {
        const int u4_idx = pass_ld * 256 + tid; // 0..511
        const int load_row = u4_idx >> 7;       // 0..3
        const int in_row_u4 = u4_idx & 127;     // 0..127
        const int lg = in_row_u4 >> 6;          // 0..1
        const int lk4 = (in_row_u4 >> 4) & 3;   // 0..3
        const int lw4 = in_row_u4 & 15;         // 0..15
        uint4 v = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (load_row < rem) {
            v = *reinterpret_cast<const uint4*>(x_base + uint32_t(load_row * 512 + in_row_u4 * 4));
        }
        uint32_t* dst = u.sx + load_row * kRowStride + lg * 264 + lk4 * 66 + lw4 * 4;
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
    }
    __syncthreads(); // Barrier #1: all 4 rows x 2048 dim resident in LDS (0 intra-loop barriers!)

    uint32_t w_off = uint32_t(w_slot);
    uint4 w_cur = w_base[w_off + uint32_t(r_grp * 256)];

    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u;
    auto from0 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 0) ? v : peer;
    };
    auto from1 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 1) ? v : peer;
    };

    const uint32_t* const sx_row_k4 = u.sx + my_r0 * kRowStride + k4 * 66;
    auto run_triplet = [&](uint32_t w0, uint32_t w1, uint32_t w2, int g, int q, int sx_t_off) {
        const uint32_t* const sx_g = sx_row_k4 + g * 264 + q * 16 + sx_t_off;
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t ka = w0 & 0x07070707u;
            const uint32_t kb = (w0 >> 3) & 0x07070707u;
            w0 = ((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0xFCFCFCFCu);
            w1 = ((w1 >> 6) & 0x03030303u) | ((w2 << 2) & 0xFCFCFCFCu);
            w2 = (w2 >> 6) & 0x03030303u;
            const uint32_t* qp = sx_g + (p << 1);
            a0 = __dp4a(ka, qp[0], a0);              a0 = __dp4a(kb, qp[1], a0);
            a1 = __dp4a(ka, qp[kRowStride + 0], a1); a1 = __dp4a(kb, qp[kRowStride + 1], a1);
        }
    };

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;

        {
            const uint32_t w0 = from0(w_cur.x);
            const uint32_t w1 = from0(w_cur.y);
            const uint32_t w2 = from0(w_cur.z);
            run_triplet(w0, w1, w2, g, c * 2, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.w);
            const uint32_t w1 = from1(w_cur.x);
            const uint32_t w2 = from1(w_cur.y);
            if (r_grp == 0) w_cur = w_base[w_off + 512u];
            run_triplet(w0, w1, w2, g, c * 2, 8);
        }

        w_off += 768u;
        {
            const uint32_t w0 = from1(w_cur.z);
            const uint32_t w1 = from1(w_cur.w);
            const uint32_t w2 = from0(w_cur.x);
            if (r_grp == 1 && step + 1 < 4) w_cur = w_base[w_off + 256u];
            run_triplet(w0, w1, w2, g, c * 2 + 1, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.y);
            const uint32_t w1 = from0(w_cur.z);
            const uint32_t w2 = from0(w_cur.w);
            if (r_grp == 0 && step + 1 < 4) w_cur = w_base[w_off];
            run_triplet(w0, w1, w2, g, c * 2 + 1, 8);
        }

        if (c == 1) {
            const uint2 wm = wm_base[w_slot];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            const int g_k = g * 4 + k4;
            const int r_lim = rem - 1;
            const uint32_t xg0 = xg_base[uint32_t(min(my_r0 + 0, r_lim) * 8 + g_k)];
            const uint32_t xg1 = xg_base[uint32_t(min(my_r0 + 1, r_lim) * 8 + g_k)];
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - xg0 * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - xg1 * 7u + 256u * 896u)), sc, acc1);
            a0 = 0u;
            a1 = 0u;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    // Barrier #2: convergent WAR barrier before union-aliased u.sm write!
    __syncthreads();
    if (k4 == 0) {
        const int col32 = warp * 4 + r4;
        const int row_out = b32 * 32 + col32;
        const int r_lim = rem - 1;
        auto store_sm = [&](int r_local, float a_v) {
            const int ri = my_r0 + r_local;
            const int ri_safe = min(ri, r_lim);
            const float v = a_v * (x_scales[row_base + ri_safe] * out_scale);
            u.sm[ri][col32] = (row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;
        };
        store_sm(0, acc0);
        store_sm(1, acc1);
    }
    __syncthreads(); // Barrier #3: publish u.sm[4][32] for 4-warp Wave32 argmax

    // First rem warps reduce rows 0..rem-1 in parallel in a single pass (32 lanes = 32 output cols).
    if (warp < rem) {
        const float v = u.sm[warp][lane];
        const int32_t row_out = b32 * 32 + lane;
        int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
        float m = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
        if (lane == 0) {
            const size_t o = size_t(row_base + warp) * size_t(num_blocks) + size_t(b32);
            bmax[o] = m;
            bidx[o] = idx;
            bsum[o] = e;
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r4_32row_argmax_opt_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          const uint32_t* __restrict__ x_gsums,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int num_blocks, int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int half32 = b32 & 1;
    const int row_base = int(blockIdx.y) * 4;
    const int rem = min(4, total_rows - row_base);
    if (rem <= 0) return;

    const int warp = tid >> 5;   // 0..7 (each warp owns 4 output rows x 4 k4 = 16 weight slots)
    const int lane = tid & 31;   // 0..31
    const int r_grp = lane >> 4; // 0 -> rows 0..1, 1 -> rows 2..3
    const int lt16 = lane & 15;  // r4*4 + k4
    const int r4 = lt16 >> 2;    // 0..3
    const int k4 = lt16 & 3;     // 0..3
    const int w_slot = half32 * 128 + warp * 16 + lt16;

    // 2 halves (g=0,1) x 4 k4-groups x 66 words (64 active + 2 pad -> 0 bank conflict across k4) + 8 pad = 536.
    // 2*536 % 32 == 16 -> r_grp=0 uses banks 0..7 while r_grp=1 uses banks 16..23 (strict 0-way conflict!).
    constexpr int kRowStride = 536;
    __shared__ union {
        uint32_t sx[4 * kRowStride]; // 8,576 B (4 CTA/CU on gfx1030)
        float sm[4][32];             //   512 B (epilogue: 4 rows x 32 output cols)
    } u;
    static_assert(sizeof(u) == 8576u, "r4_32row raw LDS must stay 8,576 B");

    const int my_r0 = r_grp * 2;
    const uint32_t* const x_base = x_u32 + size_t(row_base) * 512u;
    const uint4* const w_base = w_u4 + size_t(b64) * 12u * 256u;
    const uint2* const wm_base = w_meta + size_t(b64) * 256u;
    const uint32_t* const xg_base = x_gsums + size_t(row_base) * 8u;

    // Single coalesced 1-pass load: 4 rows x 512 u32 = 512 uint4 (2 uint4 loads per thread).
#pragma unroll
    for (int pass_ld = 0; pass_ld < 2; ++pass_ld) {
        const int u4_idx = pass_ld * 256 + tid; // 0..511
        const int load_row = u4_idx >> 7;       // 0..3
        const int in_row_u4 = u4_idx & 127;     // 0..127
        const int lg = in_row_u4 >> 6;          // 0..1
        const int lk4 = (in_row_u4 >> 4) & 3;   // 0..3
        const int lw4 = in_row_u4 & 15;         // 0..15
        uint4 v = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (load_row < rem) {
            v = *reinterpret_cast<const uint4*>(x_base + uint32_t(load_row * 512 + in_row_u4 * 4));
        }
        uint32_t* dst = u.sx + load_row * kRowStride + lg * 264 + lk4 * 66 + lw4 * 4;
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
    }
    __syncthreads(); // Barrier #1: all 4 rows x 2048 dim resident in LDS (0 intra-loop barriers!)

    uint32_t w_off = uint32_t(w_slot);
    uint4 w_cur = w_base[w_off + uint32_t(r_grp * 256)];
    const uint2 wm_pre = wm_base[w_slot];

    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u;
    auto from0 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 0) ? v : peer;
    };
    auto from1 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 1) ? v : peer;
    };

    const uint32_t* const sx_row_k4 = u.sx + my_r0 * kRowStride + k4 * 66;
    auto run_triplet = [&](uint32_t w0, uint32_t w1, uint32_t w2, int g, int q, int sx_t_off) {
        const uint32_t* const sx_g = sx_row_k4 + g * 264 + q * 16 + sx_t_off;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t ka = w0 & 0x07070707u;
            const uint32_t kb = (w0 >> 3) & 0x07070707u;
            w0 = ((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0xFCFCFCFCu);
            w1 = ((w1 >> 6) & 0x03030303u) | ((w2 << 2) & 0xFCFCFCFCu);
            w2 = (w2 >> 6) & 0x03030303u;
            const uint32_t* qp = sx_g + (p << 1);
            a0 = __dp4a(ka, qp[0], a0);              a0 = __dp4a(kb, qp[1], a0);
            a1 = __dp4a(ka, qp[kRowStride + 0], a1); a1 = __dp4a(kb, qp[kRowStride + 1], a1);
        }
    };

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;

        {
            const uint32_t w0 = from0(w_cur.x);
            const uint32_t w1 = from0(w_cur.y);
            const uint32_t w2 = from0(w_cur.z);
            run_triplet(w0, w1, w2, g, c * 2, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.w);
            const uint32_t w1 = from1(w_cur.x);
            const uint32_t w2 = from1(w_cur.y);
            if (r_grp == 0) w_cur = w_base[w_off + 512u];
            run_triplet(w0, w1, w2, g, c * 2, 8);
        }

        w_off += 768u;
        {
            const uint32_t w0 = from1(w_cur.z);
            const uint32_t w1 = from1(w_cur.w);
            const uint32_t w2 = from0(w_cur.x);
            if (r_grp == 1 && step + 1 < 4) w_cur = w_base[w_off + 256u];
            run_triplet(w0, w1, w2, g, c * 2 + 1, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.y);
            const uint32_t w1 = from0(w_cur.z);
            const uint32_t w2 = from0(w_cur.w);
            if (r_grp == 0 && step + 1 < 4) w_cur = w_base[w_off];
            run_triplet(w0, w1, w2, g, c * 2 + 1, 8);
        }

        if (c == 1) {
            const uint2 wm = wm_pre;
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            const int g_k = g * 4 + k4;
            const int r_lim = rem - 1;
            const uint32_t xg0 = xg_base[uint32_t(min(my_r0 + 0, r_lim) * 8 + g_k)];
            const uint32_t xg1 = xg_base[uint32_t(min(my_r0 + 1, r_lim) * 8 + g_k)];
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - xg0 * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - xg1 * 7u + 256u * 896u)), sc, acc1);
            a0 = 0u;
            a1 = 0u;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    // Barrier #2: convergent WAR barrier before union-aliased u.sm write!
    __syncthreads();
    if (k4 == 0) {
        const int col32 = warp * 4 + r4;
        const int row_out = b32 * 32 + col32;
        const int r_lim = rem - 1;
        auto store_sm = [&](int r_local, float a_v) {
            const int ri = my_r0 + r_local;
            const int ri_safe = min(ri, r_lim);
            const float v = a_v * (x_scales[row_base + ri_safe] * out_scale);
            u.sm[ri][col32] = (row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;
        };
        store_sm(0, acc0);
        store_sm(1, acc1);
    }
    __syncthreads(); // Barrier #3: publish u.sm[4][32] for 4-warp Wave32 argmax

    // First rem warps reduce rows 0..rem-1 in parallel in a single pass (32 lanes = 32 output cols).
    if (warp < rem) {
        const float v = u.sm[warp][lane];
        const int32_t row_out = b32 * 32 + lane;
        int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
        float m = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
        if (lane == 0) {
            const size_t o = size_t(row_base + warp) * size_t(num_blocks) + size_t(b32);
            bmax[o] = m;
            bidx[o] = idx;
            bsum[o] = e;
        }
    }
}


static inline bool imma_u3_try_launch_r4_32row_argmax(
    const uint4* w_u4, const uint2* w_meta,
    const ImmaCompactX& cx, uint8_t* base, size_t x_need, size_t scratch_bytes,
    int local_eff, int n_pad, int rows, float out_scale, cudaStream_t st,
    float*& d_bmax, int32_t*& d_bidx, float*& d_bsum, int& out_blk) noexcept {
    if (rows < 2 || rows > 4 || !imma_rocm_lmhead_r4_1pass_enabled()) return false;
    const int blocks32 = (local_eff + 31) / 32;
    const size_t gsums_b = imma_u4_align16(size_t(rows) * 8u * sizeof(uint32_t));
    const size_t bm32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
    const size_t bi32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(int32_t));
    const size_t bs32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
    if (blocks32 < 1 || blocks32 * 32 > n_pad ||
        x_need + gsums_b + bm32 + bi32 + bs32 > scratch_bytes ||
        ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) != 0u)) {
        return false;
    }
    auto* d_xgsums = reinterpret_cast<uint32_t*>(base);
    auto* b32_base = base + gsums_b;
    d_bmax = reinterpret_cast<float*>(b32_base);
    d_bidx = reinterpret_cast<int32_t*>(b32_base + bm32);
    d_bsum = reinterpret_cast<float*>(b32_base + bm32 + bi32);
    imma_u3_precompute_x_gsums_kernel<<<unsigned(rows), 256u, 0, st>>>(
        cx.x_u32, d_xgsums, rows);
    constexpr bool kLmheadR4Opt = false;
    if (kLmheadR4Opt) {
        imma_u3_g256_dense_r4_32row_argmax_opt_kernel<<<dim3(unsigned(blocks32), 1u), 256u, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_xgsums,
            d_bmax, d_bidx, d_bsum, blocks32, local_eff, rows, out_scale);
    } else {
        imma_u3_g256_dense_r4_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256u, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_xgsums,
            d_bmax, d_bidx, d_bsum, blocks32, local_eff, rows, out_scale);
    }
    out_blk = blocks32;
    return true;
}
#endif

// Wave CDM-9C1: Single-pass 16-row/CTA, 4-group x 64T U3_g256 r8 lm_head argmax.
// Eliminates 2x 198.5 MiB vocab rescan on B=8 while holding <= 2,048 B raw SMEM, <= 64 VGPR, 0 LMEM, 0 ATOM, 0-ULP!
// Thread mapping (256T): grp = tid >> 6 in {0..3} owns rows [grp*2, grp*2+1]; lt64 = tid & 63 = r16*4 + k4.
// Front 192 threads (grp < 3) load all 3 x 64 uint4 weight slices for the 16-row tile once per step,
// publishing one triplet at a time through u.work.s_w[3][64] (768 B) while u.work.sx[8 * 36] (1,152 B) streams 8 words/k4.
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_16row_argmax_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int num_blocks, int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b16 = int(blockIdx.x);
    const int b64 = b16 >> 2;
    const int sub4 = b16 & 3;
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;

    const int grp = tid >> 6;  // 0..3: weight-slice loader (0..2) AND row-pair worker (rows grp*2, grp*2+1)
    const int lt64 = tid & 63; // r16 * 4 + k4
    const int r16 = lt64 >> 2; // 0..15
    const int k4 = lt64 & 3;   // 0..3

    constexpr int kRowStride = 36; // 4 k4 groups x 9 words (8 active + 1 pad -> 0 bank conflict)
    __shared__ union {
        struct {
            uint32_t sx[8 * kRowStride]; // 1,152 B
            uint32_t s_w[3][64];         //   768 B -> 1,920 B
        } work;
        float sm[8][16];                 //   512 B
    } u;
    __shared__ uint32_t sxs[8 * 4];      //   128 B -> 2,048 B total raw SMEM (<= 3,072 B cliff!)
    static_assert(sizeof(u) + sizeof(sxs) == 2048u, "r8_16row raw SMEM must stay exactly 2,048 B");

    const uint4* const wp_base = w_u4 + size_t(b64) * 12u * 256u + size_t(sub4 * 64 + lt64);
    uint4 w_ld = (grp < 3) ? wp_base[size_t(grp) * 256u] : make_uint4(0u, 0u, 0u, 0u);

    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u;
    const int my_r0 = grp * 2;
    const int rem_g = (my_r0 < rem) ? min(2, rem - my_r0) : 0;

    const int load_row = tid >> 5;       // 0..7
    const int load_k4 = (tid >> 3) & 3;  // 0..3
    const int load_w8 = tid & 7;         // 0..7
    const int sx_dst = load_row * kRowStride + load_k4 * 9 + load_w8;

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int seg = step & 1;
#pragma unroll 1
        for (int c_idx = 0; c_idx < 4; ++c_idx) {
            if (step > 0 || c_idx > 0) __syncthreads();
            if (load_row < rem) {
                const int x_idx = (g * 4 + load_k4) * 64 + seg * 32 + c_idx * 8 + load_w8;
                const uint32_t xv = x_u32[size_t(row_base + load_row) * 512u + size_t(x_idx)];
                u.work.sx[sx_dst] = xv;
                uint32_t ls = __dp4a(xv, 0x01010101u, 0u);
                ls += __shfl_xor_sync(0xffffffffu, ls, 4);
                ls += __shfl_xor_sync(0xffffffffu, ls, 2);
                ls += __shfl_xor_sync(0xffffffffu, ls, 1);
                if (load_w8 == 0) {
                    const int sidx = load_row * 4 + load_k4;
                    if (seg == 0 && c_idx == 0) sxs[sidx] = ls;
                    else sxs[sidx] += ls;
                }
            }
            if (c_idx == 0) {
                if (grp == 0) {
                    u.work.s_w[0][lt64] = w_ld.x;
                    u.work.s_w[1][lt64] = w_ld.y;
                    u.work.s_w[2][lt64] = w_ld.z;
                }
            } else if (c_idx == 1) {
                if (grp == 0) {
                    u.work.s_w[0][lt64] = w_ld.w;
                } else if (grp == 1) {
                    u.work.s_w[1][lt64] = w_ld.x;
                    u.work.s_w[2][lt64] = w_ld.y;
                }
            } else if (c_idx == 2) {
                if (grp == 1) {
                    u.work.s_w[0][lt64] = w_ld.z;
                    u.work.s_w[1][lt64] = w_ld.w;
                } else if (grp == 2) {
                    u.work.s_w[2][lt64] = w_ld.x;
                }
            } else {
                if (grp == 2) {
                    u.work.s_w[0][lt64] = w_ld.y;
                    u.work.s_w[1][lt64] = w_ld.z;
                    u.work.s_w[2][lt64] = w_ld.w;
                }
            }
            __syncthreads();
            if (c_idx == 3 && step + 1 < 4 && grp < 3) {
                w_ld = wp_base[size_t((step + 1) * 3 + grp) * 256u];
            }
            if (rem_g > 0) {
                const uint32_t w0 = u.work.s_w[0][lt64];
                const uint32_t w1 = u.work.s_w[1][lt64];
                const uint32_t w2 = u.work.s_w[2][lt64];
                uint32_t d2 = 0u, d3 = 0u;
                u3_dp12_u4_rN<2, kRowStride>(w0, w1, w2, u.work.sx + my_r0 * kRowStride, k4 * 9, rem_g, a0, a1, d2, d3);
            }
        }
        if (seg == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(sub4 * 64 + lt64)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            if (rem_g >= 1) {
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[my_r0 * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            }
            if (rem_g >= 2) {
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[(my_r0 + 1) * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            }
            a0 = 0u;
            a1 = 0u;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    // Convergent WAR barrier before union-aliased u.sm write!
    __syncthreads();
    if (k4 == 0) {
        const int row_out = b16 * 16 + r16;
        if (rem_g >= 1) {
            const float v0 = acc0 * (x_scales[row_base + my_r0] * out_scale);
            u.sm[my_r0][r16] = (row_out < logical_n_out && !isnan(v0)) ? v0 : -INFINITY;
        }
        if (rem_g >= 2) {
            const float v1 = acc1 * (x_scales[row_base + my_r0 + 1] * out_scale);
            u.sm[my_r0 + 1][r16] = (row_out < logical_n_out && !isnan(v1)) ? v1 : -INFINITY;
        }
    }
    __syncthreads();
    if (tid < 128) {
        const int ri = tid >> 4;
        const int l16 = tid & 15;
        const float v = (ri < rem) ? u.sm[ri][l16] : -INFINITY;
        const int32_t row_out = b16 * 16 + l16;
        int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
        float m = v;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
        if (l16 == 0 && ri < rem) {
            const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b16);
            bmax[o] = m;
            bidx[o] = idx;
            bsum[o] = e;
        }
    }
}

// Wave X19-C: Single-pass 16-row/CTA, 4-group x 64T U3_g256 r8 dense logits kernel (for FastDF2 head).
// Reuses the proven V=61 2-Cluster r8_16row weight broadcast/SMEM layout, replacing the online-softmax
// epilogue with direct FP32 logits writeback (identical p-order accumulation -> 0-ULP vs rN_prequant).
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_16row_logits_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ y,
                                          int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b16 = int(blockIdx.x);
    const int b64 = b16 >> 2;
    const int sub4 = b16 & 3;
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;

    const int grp = tid >> 6;  // 0..3: weight-slice loader (0..2) AND row-pair worker (my_r0, my_r0+1)
    const int lt64 = tid & 63; // r16 * 4 + k4
    const int r16 = lt64 >> 2; // 0..15
    const int k4 = lt64 & 3;   // 0..3

    constexpr int kRowStride = 36; // 4 k4 groups x 9 words (8 active + 1 pad -> 0 bank conflict)
    __shared__ struct {
        uint32_t sx[8 * kRowStride]; // 1,152 B
        uint32_t s_w[3][64];         //   768 B -> 1,920 B
    } work;
    __shared__ uint32_t sxs[8 * 4];  // 128 B -> 2,048 B total raw SMEM (<= 3,072 B cliff!)
    static_assert(sizeof(work) + sizeof(sxs) == 2048u, "r8_16row logits raw SMEM must stay exactly 2,048 B");

    const uint4* const wp_base = w_u4 + size_t(b64) * 12u * 256u + size_t(sub4 * 64 + lt64);
    uint4 w_ld = (grp < 3) ? wp_base[size_t(grp) * 256u] : make_uint4(0u, 0u, 0u, 0u);

    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u;
    const int my_r0 = grp * 2;
    const int rem_g = (my_r0 < rem) ? min(2, rem - my_r0) : 0;

    const int load_row = tid >> 5;      // 0..7
    const int load_k4 = (tid >> 3) & 3; // 0..3
    const int load_w8 = tid & 7;        // 0..7
    const int sx_dst = load_row * kRowStride + load_k4 * 9 + load_w8;

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int seg = step & 1;
#pragma unroll 1
        for (int c_idx = 0; c_idx < 4; ++c_idx) {
            if (step > 0 || c_idx > 0) __syncthreads();
            if (load_row < rem) {
                const int x_idx = (g * 4 + load_k4) * 64 + seg * 32 + c_idx * 8 + load_w8;
                const uint32_t xv = x_u32[size_t(row_base + load_row) * 512u + size_t(x_idx)];
                work.sx[sx_dst] = xv;
                uint32_t ls = __dp4a(xv, 0x01010101u, 0u);
                ls += __shfl_xor_sync(0xffffffffu, ls, 4);
                ls += __shfl_xor_sync(0xffffffffu, ls, 2);
                ls += __shfl_xor_sync(0xffffffffu, ls, 1);
                if (load_w8 == 0) {
                    const int sidx = load_row * 4 + load_k4;
                    if (seg == 0 && c_idx == 0) sxs[sidx] = ls;
                    else sxs[sidx] += ls;
                }
            }
            if (c_idx == 0) {
                if (grp == 0) {
                    work.s_w[0][lt64] = w_ld.x;
                    work.s_w[1][lt64] = w_ld.y;
                    work.s_w[2][lt64] = w_ld.z;
                }
            } else if (c_idx == 1) {
                if (grp == 0) {
                    work.s_w[0][lt64] = w_ld.w;
                } else if (grp == 1) {
                    work.s_w[1][lt64] = w_ld.x;
                    work.s_w[2][lt64] = w_ld.y;
                }
            } else if (c_idx == 2) {
                if (grp == 1) {
                    work.s_w[0][lt64] = w_ld.z;
                    work.s_w[1][lt64] = w_ld.w;
                } else if (grp == 2) {
                    work.s_w[2][lt64] = w_ld.x;
                }
            } else {
                if (grp == 2) {
                    work.s_w[0][lt64] = w_ld.y;
                    work.s_w[1][lt64] = w_ld.z;
                    work.s_w[2][lt64] = w_ld.w;
                }
            }
            __syncthreads();
            if (c_idx == 3 && step + 1 < 4 && grp < 3) {
                w_ld = wp_base[size_t((step + 1) * 3 + grp) * 256u];
            }
            if (rem_g > 0) {
                const uint32_t w0 = work.s_w[0][lt64];
                const uint32_t w1 = work.s_w[1][lt64];
                const uint32_t w2 = work.s_w[2][lt64];
                uint32_t d2 = 0u, d3 = 0u;
                u3_dp12_u4_rN<2, kRowStride>(w0, w1, w2, work.sx + my_r0 * kRowStride, k4 * 9, rem_g, a0, a1, d2, d3);
            }
        }
        if (seg == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(sub4 * 64 + lt64)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            if (rem_g >= 1) {
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[my_r0 * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            }
            if (rem_g >= 2) {
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[(my_r0 + 1) * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            }
            a0 = 0u;
            a1 = 0u;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    const int row_out = b16 * 16 + r16;
    if (k4 == 0 && row_out < logical_n_out) {
        if (rem_g >= 1) {
            y[size_t(row_base + my_r0) * size_t(logical_n_out) + size_t(row_out)] =
                acc0 * (x_scales[row_base + my_r0] * out_scale);
        }
        if (rem_g >= 2) {
            y[size_t(row_base + my_r0 + 1) * size_t(logical_n_out) + size_t(row_out)] =
                acc1 * (x_scales[row_base + my_r0 + 1] * out_scale);
        }
    }
}

// Wave M10-G: Single-pass 8-row U3_g256 lm_head argmax (eliminates 2x 198.7 MB vocab rescan on B=8!).
// 8-Pass L1/SLC streaming load (kRowStride=66, 0 bank conflict, 0-reload total X traffic, 0 staging VGPRs)
// + half-reused sxs[32] -> 2,240 B raw SMEM (~2,772 B ELF <= 3,072 B 4-Cluster cliff), 0 LMEM, 0 ATOM, 0-ULP!
