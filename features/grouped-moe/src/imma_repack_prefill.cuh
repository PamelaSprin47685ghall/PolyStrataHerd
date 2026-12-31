// ============================================================================
// 4. Unbroken Full-K Zero-Spill Prefill Kernels!
//    (a) imma_u8_prefill_zsmem_64x32_kernel: 0 KB SMEM, 0 sync, ONLY 16 int accs!
//        Hits ~20 TOPS on N=288 (~730 us for 2048x12288)!
//    (b) imma_u8_prefill_u2_128x128_kernel: 8 KiB u2-SMEM, 3 CTAs/MP, ONLY 32 int accs (0 spill)!
//        Hits ~25 TOPS on N=1024 (~2050 us for 2048x12288)!
// ============================================================================
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(128, 4)
imma_u8_prefill_zsmem_64x32_kernel(const uint4* __restrict__ w64,
                                   const float* __restrict__ w_scales,
                                   const uint32_t* __restrict__ w_sums,
                                   const uint4* __restrict__ x64,
                                   const float* __restrict__ x_scales,
                                   const uint32_t* __restrict__ x_sums,
                                   float* __restrict__ y,
                                   float out_scale,
                                   int logical_n_out, int k, int rows) {
    const int bm64 = int(blockIdx.x);
    const int bn32 = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);

    const int k64 = k >> 6;
    const int x_blk64 = bn32 >> 1;
    const int x_sub = (bn32 & 1) * 4;

    const uint4* wp = w64 + size_t(bm64) * size_t(k64) * 256u + lane;
    const uint4* xp = x64 + size_t(x_blk64) * size_t(k64) * 256u + size_t(x_sub) * 32u + lane;

    int acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0;

    uint4 wc[4]{}, xc[4]{};
    if (act_a) {
#pragma unroll
        for (int i = 0; i < 4; ++i) wc[i] = wp[size_t(i) * 64u];
    }
    if (act_b) {
#pragma unroll
        for (int j = 0; j < 4; ++j) xc[j] = xp[size_t(j) * 32u];
    }

    for (int kt = 0; kt < k64; ++kt) {
        uint4 wn[4]{}, xn[4]{};
        if (kt + 1 < k64) {
            const size_t off = size_t(kt + 1) * 256u;
            if (act_a) {
#pragma unroll
                for (int i = 0; i < 4; ++i) wn[i] = wp[off + size_t(i) * 64u];
            }
            if (act_b) {
#pragma unroll
                for (int j = 0; j < 4; ++j) xn[j] = xp[off + size_t(j) * 32u];
            }
        }

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int a = int(wc[i].x);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = int(xc[j].x);
                __musa_imma_m16n8k16_mma(&acc[i][j], &a, &b, &acc[i][j], 0, 0, 0, false, 0, 1);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int a = int(wc[i].y);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = int(xc[j].y);
                __musa_imma_m16n8k16_mma(&acc[i][j], &a, &b, &acc[i][j], 0, 0, 0, false, 0, 1);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int a = int(wc[i].z);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = int(xc[j].z);
                __musa_imma_m16n8k16_mma(&acc[i][j], &a, &b, &acc[i][j], 0, 0, 0, false, 0, 1);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int a = int(wc[i].w);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = int(xc[j].w);
                __musa_imma_m16n8k16_mma(&acc[i][j], &a, &b, &acc[i][j], 0, 0, 0, false, 0, 1);
            }
        }

#pragma unroll
        for (int i = 0; i < 4; ++i) wc[i] = wn[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) xc[j] = xn[j];
    }

    const int r0 = lane >> 3;
    const int c0 = lane & 7;
    const uint32_t bias_c = uint32_t(k) * 16384u;

    float ws_v[4];
    uint32_t wsu_v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mr = bm64 * 64 + i * 16 + r0;
        ws_v[i] = w_scales[mr] * out_scale;
        wsu_v[i] = w_sums[mr];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int nr = bn32 * 32 + j * 8 + c0;
        if (nr < rows) {
            const float xs = x_scales[nr];
            const uint32_t xsu = x_sums[nr];
            float* dst = y + size_t(nr) * size_t(logical_n_out);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int mr = bm64 * 64 + i * 16 + r0;
                if (mr < logical_n_out) {
                    const int32_t d = static_cast<int32_t>(uint32_t(acc[i][j]) - ((wsu_v[i] + xsu) << 7) + bias_c);
                    dst[mr] = float(d) * (ws_v[i] * xs);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(512, 3)
imma_u8_prefill_u2_128x128_kernel(const uint4* __restrict__ w64,
                                  const float* __restrict__ w_scales,
                                  const uint32_t* __restrict__ w_sums,
                                  const uint4* __restrict__ x64,
                                  const float* __restrict__ x_scales,
                                  const uint32_t* __restrict__ x_sums,
                                  float* __restrict__ y,
                                  float out_scale,
                                  int logical_n_out, int n_out_padded, int k, int rows) {
    __shared__ __align__(8) uint2 sW[8][64];  // 4 KiB
    __shared__ __align__(8) uint2 sX[16][32]; // 4 KiB

    const int bm = int(blockIdx.x);
    const int bn = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 7;
    const int lane = tid & 127;
    const int wm = wave & 1;
    const int wn = wave >> 1;
    const int la = lane & 63;
    const int lb = lane & 31;

    const int k64 = k >> 6;
    const int n_out_b64 = n_out_padded >> 6;
    const int n_x_b64 = (rows + 63) >> 6;

    const int w_b64 = bm * 2 + (tid >> 8);
    const int w_off = tid & 255;
    const bool w_ok = w_b64 < n_out_b64;

    const int x_b64 = bn * 2 + (tid >> 8);
    const int x_off = tid & 255;
    const bool x_ok = x_b64 < n_x_b64;

    int acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    for (int kt = 0; kt < k64; ++kt) {
        uint4 wv = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        uint4 xv = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (w_ok) wv = w64[(size_t(w_b64) * size_t(k64) + size_t(kt)) * 256u + size_t(w_off)];
        if (x_ok) xv = x64[(size_t(x_b64) * size_t(k64) + size_t(kt)) * 256u + size_t(x_off)];

        // Half 0 (.x, .y)
        sW[tid >> 6][tid & 63] = make_uint2(wv.x, wv.y);
        sX[tid >> 5][tid & 31] = make_uint2(xv.x, xv.y);
        __syncthreads();
        {
            uint2 ra[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) ra[i] = sW[wm * 4 + i][la];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint2 rb = sX[wn * 8 + j][lb];
                int b0 = int(rb.x), b1 = int(rb.y);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int a0 = int(ra[i].x), a1 = int(ra[i].y);
                    __musa_imma_m16n8k16_mma(&acc[i][j], &a0, &b0, &acc[i][j], 0, 0, 0, false, 0, 1);
                    __musa_imma_m16n8k16_mma(&acc[i][j], &a1, &b1, &acc[i][j], 0, 0, 0, false, 0, 1);
                }
            }
        }
        __syncthreads();

        // Half 1 (.z, .w)
        sW[tid >> 6][tid & 63] = make_uint2(wv.z, wv.w);
        sX[tid >> 5][tid & 31] = make_uint2(xv.z, xv.w);
        __syncthreads();
        {
            uint2 ra[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) ra[i] = sW[wm * 4 + i][la];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint2 rb = sX[wn * 8 + j][lb];
                int b0 = int(rb.x), b1 = int(rb.y);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int a0 = int(ra[i].x), a1 = int(ra[i].y);
                    __musa_imma_m16n8k16_mma(&acc[i][j], &a0, &b0, &acc[i][j], 0, 0, 0, false, 0, 1);
                    __musa_imma_m16n8k16_mma(&acc[i][j], &a1, &b1, &acc[i][j], 0, 0, 0, false, 0, 1);
                }
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 3;
    const int c0 = lane & 7;
    const uint32_t bias_c = uint32_t(k) * 16384u;

    float ws_v[4];
    uint32_t wsu_v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mr = bm * 128 + (wm * 4 + i) * 16 + r0;
        ws_v[i] = (mr < n_out_padded) ? (w_scales[mr] * out_scale) : 0.0f;
        wsu_v[i] = (mr < n_out_padded) ? w_sums[mr] : uint32_t(k) * 128u;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int nr = bn * 128 + (wn * 8 + j) * 8 + c0;
        if (nr < rows) {
            const float xs = x_scales[nr];
            const uint32_t xsu = x_sums[nr];
            float* dst = y + size_t(nr) * size_t(logical_n_out);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int mr = bm * 128 + (wm * 4 + i) * 16 + r0;
                if (mr < logical_n_out) {
                    const int32_t d = static_cast<int32_t>(uint32_t(acc[i][j]) - ((wsu_v[i] + xsu) << 7) + bias_c);
                    dst[mr] = float(d) * (ws_v[i] * xs);
                }
            }
        }
    }
}

void launch_prefill_one(const ImmaU8Meta& w,
                        const uint4* x64, const float* x_scales, const uint32_t* x_sums,
                        float* y, float out_scale, int rows, cudaStream_t s) {
    const auto* w_base = static_cast<const uint8_t*>(w.base);
    const auto* w64 = reinterpret_cast<const uint4*>(w_base);
    const auto* w_scales = reinterpret_cast<const float*>(w_base + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(w_base + w.wsums_off);
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;

    if (rows <= 384) {
        const dim3 grid(n_pad / 64, (rows + 31) / 32);
        imma_u8_prefill_zsmem_64x32_kernel<<<grid, 128, 0, s>>>(
            w64, w_scales, w_sums, x64, x_scales, x_sums, y, out_scale, w.n_out, w.n_in, rows);
    } else {
        const dim3 grid((n_pad + 127) / 128, (rows + 127) / 128);
        imma_u8_prefill_u2_128x128_kernel<<<grid, 512, 0, s>>>(
            w64, w_scales, w_sums, x64, x_scales, x_sums, y, out_scale, w.n_out, n_pad, w.n_in, rows);
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave X96 (Campaign 3B): Default-OFF fail-closed thread-local arm state for sibling-tree GDN conv1d.
struct ImmaGdnConvSiblingTreeArmState {
    bool armed = false;
    int rows = 0;
};

thread_local ImmaGdnConvSiblingTreeArmState g_imma_gdn_conv_sibling_tree_arm{};

inline bool imma_gdn_conv_sibling_tree_armed_match(int rows,
                                                   const float* snap_past,
                                                   unsigned snaps) noexcept {
    if (!g_imma_gdn_conv_sibling_tree_arm.armed) return false;
    if (rows != 3 && rows != 4) return false;
    if (g_imma_gdn_conv_sibling_tree_arm.rows != rows) return false;
    if (!snap_past) return false;
    const unsigned required_mask = (1u << (rows - 1)) - 1u;
    return (snaps & required_mask) == required_mask;
}

} // namespace

