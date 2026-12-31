template <bool HAS_SHARED>
__global__ void __launch_bounds__(512, 2)
imma_u3_moe_decode_down_fw512_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                 const int32_t* __restrict__ d_ids,
                                                 const float* __restrict__ h_buf,
                                                 float* __restrict__ d_buf,
                                                 size_t down_off, size_t d_meta_off,
                                                 int n_embd, int rr,
                                                 const uint8_t* __restrict__ sh_down_base,
                                                 size_t sh_d_sc_off, size_t sh_d_su_off,
                                                 const float* __restrict__ sh_h_buf,
                                                 float* __restrict__ sh_out, float sh_d_scale) {
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const float* h_row_ptr = nullptr;
    float* out_row_ptr = nullptr;
    const uint8_t* d_ptr = nullptr;
    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
        out_row_ptr = sh_out + size_t(tok) * size_t(n_embd);
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
        out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
    }

    const int tid = int(threadIdx.x);
    __shared__ uint32_t sh[130];
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_sub4[4];
    __shared__ uint32_t s_red[256]; // 1,024 B (total 1,576 B <= 2,500 B, 0-shfl)

    float4 v0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float am = 0.0f;
    if (tid < 128) {
        v0 = reinterpret_cast<const float4*>(h_row_ptr)[tid];
        am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        reinterpret_cast<float*>(s_red)[tid] = am;
    }
    __syncthreads();
    if (tid < 4) {
        const float* p = reinterpret_cast<const float*>(s_red) + tid * 32;
        float m0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            m0 = fmaxf(m0, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
        }
        s_wmax[tid] = m0;
    }
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    __syncthreads();
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid < 128) {
        uint32_t lsum = 0u;
        uint32_t packed = 0x80808080u;
        if (row_amax > 0.0f) {
            packed = u4_pack4_u8(v0, hinv, lsum);
        } else {
            lsum = 4u * 128u;
        }
        sh[is_sh ? tid : ((tid >> 6) * 65 + (tid & 63))] = packed;
        s_red[tid] = lsum;
    }
    __syncthreads();
    if (tid < 4) {
        const uint32_t* p = s_red + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        s_sub4[tid] = sum;
    }
    __syncthreads();
    const uint32_t shs0 = s_sub4[0] + s_sub4[1];
    const uint32_t shs1 = s_sub4[2] + s_sub4[3];

    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const uint32_t hsu = shs0 + shs1;
            const int half = tid >> 8;
            const int l256 = tid & 255;
            const int k4 = l256 & 3;
            const int b64_0 = bx * 4 + half * 2;
            const int b64_1 = b64_0 + 1;
            const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
            const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sh_d_sc_off);
            const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + sh_d_su_off);
            const uint4* wp0 = wd_u4 + size_t(b64_0) * 4u * 256u + size_t(l256);
            const uint4* wp1 = wd_u4 + size_t(b64_1) * 4u * 256u + size_t(l256);
            unsigned int acc0 = 0u, acc1 = 0u;
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const uint4 w0 = wp0[size_t(kt) * 256u];
                const uint4 w1 = wp1[size_t(kt) * 256u];
                const uint32_t* xp = sh + kt * 32 + k4;
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                acc0 = __dp4a(w0.x & 0x0F0F0F0Fu, x0, acc0); acc0 = __dp4a((w0.x >> 4) & 0x0F0F0F0Fu, x1, acc0);
                acc0 = __dp4a(w0.y & 0x0F0F0F0Fu, x2, acc0); acc0 = __dp4a((w0.y >> 4) & 0x0F0F0F0Fu, x3, acc0);
                acc0 = __dp4a(w0.z & 0x0F0F0F0Fu, x4, acc0); acc0 = __dp4a((w0.z >> 4) & 0x0F0F0F0Fu, x5, acc0);
                acc0 = __dp4a(w0.w & 0x0F0F0F0Fu, x6, acc0); acc0 = __dp4a((w0.w >> 4) & 0x0F0F0F0Fu, x7, acc0);
                acc1 = __dp4a(w1.x & 0x0F0F0F0Fu, x0, acc1); acc1 = __dp4a((w1.x >> 4) & 0x0F0F0F0Fu, x1, acc1);
                acc1 = __dp4a(w1.y & 0x0F0F0F0Fu, x2, acc1); acc1 = __dp4a((w1.y >> 4) & 0x0F0F0F0Fu, x3, acc1);
                acc1 = __dp4a(w1.z & 0x0F0F0F0Fu, x4, acc1); acc1 = __dp4a((w1.z >> 4) & 0x0F0F0F0Fu, x5, acc1);
                acc1 = __dp4a(w1.w & 0x0F0F0F0Fu, x6, acc1); acc1 = __dp4a((w1.w >> 4) & 0x0F0F0F0Fu, x7, acc1);
            }
            auto reduce4_512 = [&](unsigned int& v) {
                if (half == 0) s_red[l256] = v;
                __syncthreads();
                if (half == 0 && k4 == 0) v = (s_red[l256] + s_red[l256 + 1]) + (s_red[l256 + 2] + s_red[l256 + 3]);
                __syncthreads();
                if (half == 1) s_red[l256] = v;
                __syncthreads();
                if (half == 1 && k4 == 0) v = (s_red[l256] + s_red[l256 + 1]) + (s_red[l256 + 2] + s_red[l256 + 3]);
                __syncthreads();
            };
            reduce4_512(acc0);
            reduce4_512(acc1);
            if (k4 == 0) {
                const int r0 = b64_0 * 64 + (l256 >> 2);
                const int r1 = b64_1 * 64 + (l256 >> 2);
                out_row_ptr[r0] = float(int32_t(acc0 - (wd_sum[r0] << 7) - (hsu << 3) + (512u << 10))) * (wd_sc[r0] * sh_d_scale * hsc);
                out_row_ptr[r1] = float(int32_t(acc1 - (wd_sum[r1] << 7) - (hsu << 3) + (512u << 10))) * (wd_sc[r1] * sh_d_scale * hsc);
            }
            return;
        }
    }

    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;
    const int b64 = bx * 4 + sub;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr) + size_t(b64) * 6u * 128u + size_t(l128);
    uint32_t acc = 0u;
#pragma unroll 1
    for (int seg = 0; seg < 2; ++seg) {
        HERD_KEEP_REG_1(seg);
        acc = u3_stream128_u4(wp + size_t(seg) * 3u * 128u, 128u, sh + k2 * 65 + seg * 32, acc);
    }
    const uint32_t m = reinterpret_cast<const uint32_t*>(d_ptr + d_meta_off)[size_t(b64) * 128u + size_t(l128)];
    const uint16_t hh = uint16_t(m & 0xffffu);
    const uint32_t shs_k = (k2 == 0) ? shs0 : shs1;
    const float f = float(int32_t((acc << 1) - ((m >> 16) << 8) - shs_k * 7u + 256u * 896u)) * __half2float(*reinterpret_cast<const __half*>(&hh));
    if (k2 == 1) reinterpret_cast<float*>(s_red)[tid >> 1] = f;
    __syncthreads();
    if (k2 == 0) out_row_ptr[b64 * 64 + r] = (f + reinterpret_cast<const float*>(s_red)[tid >> 1]) * hsc;
}

struct U4DownRow {
    float* out;
    float scale;
    uint32_t sum;
};

// Wave X4-B (CF-06): 0-shfl +0 B SMEM two-tile U4 down projection.
// Both tiles finish reading quantized `sh[0..127]` (or `sh[0..255]` if has1) in strict tile order,
// then retire `sh` to perform 0-shfl 4-lane reduction in place (0 extra SMEM!).
__device__ __forceinline__ void u4_down_two_tiles(const uint8_t* weights, size_t scale_off, size_t sum_off,
                                                  uint32_t* sh, U4DownRow row0, U4DownRow row1,
                                                  float dscale, int first_tile, int tid) {
    const int k4 = tid & 3;
    const bool has1 = row1.out != nullptr;
    uint32_t a0_t0 = 0u, a1_t0 = 0u, a0_t1 = 0u, a1_t1 = 0u;
#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
        HERD_KEEP_REG_1(tile);
        const int b64 = first_tile + tile;
        const auto* wp = reinterpret_cast<const uint4*>(weights) + size_t(b64) * 4u * 256u + size_t(tid);
        uint32_t a0 = 0u, a1 = 0u;
        uint4 w = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t* xp = sh + kt * 32 + k4;
            auto dot = [&](uint32_t word, int off) {
                const uint32_t lo = word & 0x0F0F0F0Fu;
                const uint32_t hi = (word >> 4) & 0x0F0F0F0Fu;
                a0 = __dp4a(lo, xp[off], a0);
                a0 = __dp4a(hi, xp[off + 4], a0);
                if (has1) {
                    a1 = __dp4a(lo, xp[128 + off], a1);
                    a1 = __dp4a(hi, xp[128 + off + 4], a1);
                }
            };
            dot(w.x, 0); dot(w.y, 8); dot(w.z, 16); dot(w.w, 24);
            if (kt + 1 < 4) w = wp[size_t(kt + 1) * 256u];
        }
        if (tile == 0) { a0_t0 = a0; a1_t0 = a1; }
        else { a0_t1 = a0; a1_t1 = a1; }
    }
    // Convergent WAR barrier: all warps finish reading `sh` before reusing `sh[0..127]` for 0-shfl reduction!
    __syncthreads();
    auto reduce4_sh128 = [&](uint32_t& v) {
        if (tid < 128) sh[tid] = v;
        __syncthreads();
        if (tid < 128 && k4 == 0) v = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
        __syncthreads();
        if (tid >= 128) sh[tid - 128] = v;
        __syncthreads();
        if (tid >= 128 && k4 == 0) v = (sh[tid - 128] + sh[tid - 127]) + (sh[tid - 126] + sh[tid - 125]);
        __syncthreads();
    };
    reduce4_sh128(a0_t0);
    reduce4_sh128(a0_t1);
    if (has1) {
        reduce4_sh128(a1_t0);
        reduce4_sh128(a1_t1);
    }
    if (k4 == 0) {
        auto emit_tile = [&](int tile, uint32_t a0, uint32_t a1) {
            const int b64 = first_tile + tile;
            const int col = b64 * 64 + (tid >> 2);
            const float scale = reinterpret_cast<const float*>(weights + scale_off)[col] * dscale;
            const uint32_t bias = reinterpret_cast<const uint32_t*>(weights + sum_off)[col] << 7;
            auto emit = [&](U4DownRow row, uint32_t a) {
                const int32_t centered = int32_t(a - bias - (row.sum << 3) + (512u << 10));
                row.out[col] = float(centered) * (scale * row.scale);
            };
            emit(row0, a0);
            if (has1) emit(row1, a1);
        };
        emit_tile(0, a0_t0, a1_t0);
        emit_tile(1, a0_t1, a1_t1);
    }
}

// U3 down projection. Each CTA writes two tiles of 64 output columns (strict 584 B SMEM, 0-shfl).
template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                      const int32_t* __restrict__ d_ids,
                                                      const float* __restrict__ h_buf,
                                                      float* __restrict__ d_buf,
                                                      size_t down_off, size_t d_meta_off,
                                                      int n_embd, int rr,
                                                      const uint8_t* __restrict__ sh_down_base,
                                                      size_t sh_d_sc_off, size_t sh_d_su_off,
                                                      const float* __restrict__ sh_h_buf,
                                                      float* __restrict__ sh_out, float sh_d_scale) {
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const uint8_t* d_ptr = nullptr;
    const float* h_row_ptr = nullptr;
    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
    }

    __shared__ uint32_t sh[130];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    float hsc = 0.0f;
    uint32_t shs0 = 0u, shs1 = 0u;
    u3_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, !is_sh, hsc, shs0, shs1);

    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const U4DownRow row0{sh_out + size_t(a - rr) * size_t(n_embd), hsc, shs0 + shs1};
            u4_down_two_tiles(d_ptr, sh_d_sc_off, sh_d_su_off, sh, row0, {}, sh_d_scale, bx * 2, tid);
            return;
        }
    }

    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;
    const int b64 = bx * 2 + sub;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr) + size_t(b64) * 6u * 128u + size_t(l128);
    uint32_t acc = 0u;
#pragma unroll 1
    for (int seg = 0; seg < 2; ++seg) {
        HERD_KEEP_REG_1(seg);
        acc = u3_stream128_u4(wp + size_t(seg) * 3u * 128u, 128u, sh + k2 * 65 + seg * 32, acc);
    }
    const uint32_t m = reinterpret_cast<const uint32_t*>(d_ptr + d_meta_off)[size_t(b64) * 128u + size_t(l128)];
    const uint16_t hh = uint16_t(m & 0xffffu);
    const uint32_t shs_k = (k2 == 0) ? shs0 : shs1;
    const float f = float(int32_t((acc << 1) - ((m >> 16) << 8) - shs_k * 7u + 256u * 896u)) * __half2float(*reinterpret_cast<const __half*>(&hh));
    // Convergent WAR barrier: retire sh[0..129] to perform 0-shfl 2-lane reduction (128 floats <= 130 slots).
    __syncthreads();
    if (k2 == 1) reinterpret_cast<float*>(sh)[tid >> 1] = f;
    __syncthreads();
    if (k2 == 0) {
        float* out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
        out_row_ptr[b64 * 64 + r] = (f + reinterpret_cast<const float*>(sh)[tid >> 1]) * hsc;
    }
}

// U3 gated projection with cross-token expert deduplication (R=2,4,8).
// The first slots handle two-row U4 Shared experts. Each routed chunk stages one
// K half at a time for use by both projections (2,128 B raw shared memory).
template <int R, bool HAS_SHARED, bool DEFER_LOAD = false>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                              const int32_t* __restrict__ d_ids,
                                              const uint32_t* __restrict__ x_u32,
                                              const float* __restrict__ x_scales,
                                              const uint32_t* __restrict__ x_sums,
                                              float* __restrict__ h_buf,
                                              size_t gate_off, size_t up_off, size_t gu_meta_off,
                                              int n, int rr, float clamp_limit,
                                              const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                              const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                              float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    constexpr int kHalfStride = 4 * 65;
    int b32 = int(blockIdx.x);   // 0..15 (32 rows/CTA)
    const int by = int(blockIdx.y);
    const int sh_slots = (n + 1) >> 1;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = HAS_SHARED ? (by - sh_slots) : by;
    int tid = int(threadIdx.x);

    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sx[kSubR * kHalfStride];
            uint32_t sxs[kSubR * 4];
        } work;
        struct {
            float sfu[kSubR * 32];
        } sp;
        struct {
            unsigned int sp_u[kSubR * 32];
        } sp_u4;
    } sm;
    // Wave CDM-15D: 64 B scalar-only parking (zero raw T* members -> blocks LLVM LICM across loops,
    // total raw SMEM = 2,112 + 64 = 2,176 B <= 2,500 B budget, ELF ~2,708 B << 3,072 B cliff!).
    __shared__ union {
        struct {
            uint64_t x_u32_addr;
            uint64_t x_sc_addr;
            uint64_t h_buf_addr;
            uint64_t gate_base_addr;
            uint64_t up_base_addr;
            uint64_t gu_meta_off;
            uint32_t cnt;
            uint32_t dst[(R <= 8) ? 2 : 4];
            float clamp_limit;
        } rt;
        struct {
            uint64_t x_sc_addr;
            uint64_t x_su_addr;
            uint64_t sh_h_addr;
            uint64_t sh_gate_addr;
            uint64_t sh_up_addr;
            uint32_t sh_g_sc_off;
            uint32_t sh_g_su_off;
            uint32_t sh_u_sc_off;
            uint32_t sh_u_su_off;
            float sh_clamp;
            float sh_g_scale;
        } sh;
    } s_park;

    // Mutually exclusive Shared-First LPT U4 Shared Expert early-exit (SPLIT_PROJ: 1 ptr + 2 accumulators -> <=64 VGPR!).
    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const int tk_base = by * 2;
            const int m_sub = min(2, n - tk_base);
            if (m_sub <= 0) return;

            if (tid == 0) {
                s_park.sh.x_sc_addr = reinterpret_cast<uintptr_t>(x_scales);
                s_park.sh.x_su_addr = reinterpret_cast<uintptr_t>(x_sums);
                s_park.sh.sh_h_addr = reinterpret_cast<uintptr_t>(sh_h_buf);
                s_park.sh.sh_gate_addr = reinterpret_cast<uintptr_t>(sh_gate_base);
                s_park.sh.sh_up_addr = reinterpret_cast<uintptr_t>(sh_up_base);
                s_park.sh.sh_g_sc_off = uint32_t(sh_g_sc_off);
                s_park.sh.sh_g_su_off = uint32_t(sh_g_su_off);
                s_park.sh.sh_u_sc_off = uint32_t(sh_u_sc_off);
                s_park.sh.sh_u_su_off = uint32_t(sh_u_su_off);
                s_park.sh.sh_clamp = sh_clamp;
                s_park.sh.sh_g_scale = sh_g_scale;
            }
            sm.work.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + tid];
            if (m_sub >= 2) {
                sm.work.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + tid];
            }
            __syncthreads();

            const int proj = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            const int b64 = b32 >> 1;
            const int lane_off = (b32 & 1) * 128 + lt;
            HERD_MOE_SMEM_RO_REF(pks, s_park.sh);
            const uint4* wp = reinterpret_cast<const uint4*>(
                uintptr_t(proj ? pks.sh_up_addr : pks.sh_gate_addr)) +
                size_t(b64) * 16u * 256u + size_t(lane_off);

            auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0, const uint32_t* xp1,
                               unsigned int& a0, unsigned int& a1, bool has1) {
                auto step_w = [&](uint32_t ww, int off) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    a0 = __dp4a(lo, xp0[off],     a0);
                    a0 = __dp4a(hi, xp0[off + 4], a0);
                    if (has1) {
                        a1 = __dp4a(lo, xp1[off],     a1);
                        a1 = __dp4a(hi, xp1[off + 4], a1);
                    }
                };
                step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
            };

            unsigned int a0 = 0u, a1 = 0u;
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                HERD_KEEP_REG_1(pass);
                const size_t p_off = size_t(pass) * 8u * 256u;
#pragma unroll 1
                for (int k = 0; k < 8; ++k) {
                    HERD_KEEP_REG_1(k);
                    const int ko = k * 32 + k4;
                    const uint4 w = wp[p_off + size_t(k) * 256u];
                    dp_u4_r2(w, sm.work.sx + ko, sm.work.sx + 256 + ko, a0, a1, m_sub >= 2);
                }
                if (pass == 0) {
                    __syncthreads();
                    sm.work.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + 256u + tid];
                    if (m_sub >= 2) sm.work.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + 256u + tid];
                    __syncthreads();
                }
            }
            // Wave X4-B (CF-06): 0-shfl +0 B SMEM 4-lane reduction reusing retired sm.work.sx[0..511].
            __syncthreads();
            sm.work.sx[tid] = a0;
            if (m_sub >= 2) sm.work.sx[256 + tid] = a1;
            __syncthreads();
            if (k4 == 0) {
                a0 = (sm.work.sx[tid] + sm.work.sx[tid + 1]) + (sm.work.sx[tid + 2] + sm.work.sx[tid + 3]);
                if (m_sub >= 2) {
                    a1 = (sm.work.sx[256 + tid] + sm.work.sx[256 + tid + 1]) +
                         (sm.work.sx[256 + tid + 2] + sm.work.sx[256 + tid + 3]);
                }
            }
            __syncthreads();
            if (proj == 1 && k4 == 0) {
                const int col = lt >> 2;
                sm.sp_u4.sp_u[0 * 32 + col] = a0;
                if (m_sub >= 2) sm.sp_u4.sp_u[1 * 32 + col] = a1;
            }
            __syncthreads();
            if (proj == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = b32 * 32 + col;
                const uint8_t* sg_base = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_gate_addr));
                const uint8_t* su_base = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_up_addr));
                const float* wg_sc = reinterpret_cast<const float*>(sg_base + size_t(pks.sh_g_sc_off));
                const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sg_base + size_t(pks.sh_g_su_off));
                const float* wu_sc = reinterpret_cast<const float*>(su_base + size_t(pks.sh_u_sc_off));
                const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(su_base + size_t(pks.sh_u_su_off));
                const uint32_t* xsu_ptr = reinterpret_cast<const uint32_t*>(uintptr_t(pks.x_su_addr));
                const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(pks.x_sc_addr));
                float* sh_out_h = reinterpret_cast<float*>(uintptr_t(pks.sh_h_addr));
                const float cl = pks.sh_clamp;
                const uint32_t wgs7 = wg_sum[row] << 7;
                const uint32_t wus7 = wu_sum[row] << 7;
                const float wgs_c = wg_sc[row] * pks.sh_g_scale;
                const float wus_c = wu_sc[row] * sh_u_scale;
                auto emit_sh = [&](int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = xsu_ptr[tk];
                    const float xs = xsc_ptr[tk];
                    float gv = float(int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10))) * (wgs_c * xs);
                    float uv = float(int32_t(du - wus7 - (xsu << 3) + (2048u << 10))) * (wus_c * xs);
                    if (cl > 0.0f) { gv = fminf(gv, cl); uv = fminf(fmaxf(uv, -cl), cl); }
#if defined(__MUSA_ARCH__)
                    sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                    sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
                };
                emit_sh(tk_base + 0, a0, sm.sp_u4.sp_u[0 * 32 + col]);
                if (m_sub >= 2) emit_sh(tk_base + 1, a1, sm.sp_u4.sp_u[1 * 32 + col]);
            }
            return;
        }
    }

    // Routed cross-token deduplication (identical algorithm across R={2,4,8}).
    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int tok = a >> 3;
    const int slot = a & 7;
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) {
        if (sm.s_ti[tok * 8 + s] == eid) first_in_tok = false;
    }
    int cnt = 1;
    uint64_t dst_lo = uint64_t(a), dst_hi = 0ULL;
    if (first_in_tok) {
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (sm.s_ti[idx] == eid) return;
        }
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (sm.s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    if (cnt < 8) {
                        dst_lo |= uint64_t(da) << (cnt * 8);
                    } else if constexpr (R == 16) {
                        if (cnt < 16) dst_hi |= uint64_t(da) << ((cnt - 8) * 8);
                    }
                    ++cnt;
                    break;
                }
            }
        }
    }
    const uint8_t* exp_base0 = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base0) return;
    if (tid == 0) {
        s_park.rt.x_u32_addr = reinterpret_cast<uintptr_t>(x_u32);
        s_park.rt.x_sc_addr = reinterpret_cast<uintptr_t>(x_scales);
        s_park.rt.h_buf_addr = reinterpret_cast<uintptr_t>(h_buf);
        s_park.rt.gate_base_addr = reinterpret_cast<uintptr_t>(exp_base0 + gate_off);
        s_park.rt.up_base_addr = reinterpret_cast<uintptr_t>(exp_base0 + up_off);
        s_park.rt.gu_meta_off = uint64_t(gu_meta_off);
        s_park.rt.cnt = uint32_t(cnt);
        s_park.rt.dst[0] = uint32_t(dst_lo & 0xFFFFFFFFULL);
        s_park.rt.dst[1] = uint32_t(dst_lo >> 32);
        if constexpr (R == 16) {
            s_park.rt.dst[2] = uint32_t(dst_hi & 0xFFFFFFFFULL);
            s_park.rt.dst[3] = uint32_t(dst_hi >> 32);
        }
        s_park.rt.clamp_limit = clamp_limit;
    }
    // Finish reading the routes before reusing the union.
    __syncthreads();

    HERD_MOE_SMEM_RO_REF(pk, s_park.rt);
    int tot_cnt = int(pk.cnt);
    HERD_KEEP_REG_1(tot_cnt);
    const int proj = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 2;
    const int k4 = l128 & 3;
    const int load_row = tid >> 7;
    const int group = l128 >> 5;
    const int l32 = tid & 31;

    auto project_chunk = [&](int off_idx, int m_sub) {
        float f0 = 0.0f, f1 = 0.0f;
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            HERD_KEEP_REG_1(h);
#if defined(__MUSA_ARCH__)
            // Wave X32-A: Single-operand LICM barriers block mp_21 mcc from hoisting tid/b32 offsets across h-loop.
            asm volatile("" : "+R"(tid));
            asm volatile("" : "+R"(b32));
#endif
            const uint32_t d_sub_ld = pk.dst[off_idx >> 2] >> ((off_idx & 2) * 8);
            const int load_row = tid >> 7;
            if (load_row < m_sub) {
                const int l128_l = tid & 127;
                const int group_l = l128_l >> 5;
                const int l32_l = l128_l & 31;
                const int dst_idx = int((d_sub_ld >> (load_row * 8)) & 0xFFu);
                const int tk = dst_idx >> 3;
                const uintptr_t xb = uintptr_t(pk.x_u32_addr);
                const uint32_t word_off = uint32_t(tk) * 512u + uint32_t((h * 4 + group_l) * 64 + l32_l);
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(xb + size_t(word_off) * 4u);
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(xb + size_t(word_off + 32u) * 4u);
#if defined(__MUSA_ARCH__)
                const uint32_t lo = __ldg(xp0), hi = __ldg(xp1);
#else
                const uint32_t lo = *xp0, hi = *xp1;
#endif
                const int to = load_row * kHalfStride + group_l * 65 + l32_l;
                sm.work.sx[to] = lo;
                sm.work.sx[to + 32] = hi;
            }
            __syncthreads();
            // Wave X4-B (CF-06): 0-shfl +0-VGPR group sums directly over staged sm.work.sx.
            if (tid < m_sub * 4) {
                const int lr = tid >> 2;
                const int gr = tid & 3;
                const uint32_t* xp_g = sm.work.sx + lr * kHalfStride + gr * 65;
                uint32_t sum = 0u;
#pragma unroll 1
                for (int k = 0; k < 32; ++k) {
                    sum = __dp4a(0x01010101u, xp_g[k], __dp4a(0x01010101u, xp_g[k + 32], sum));
                }
                sm.work.sxs[tid] = sum;
            }
            __syncthreads();

            const int proj_w = tid >> 7;
            const int l128 = tid & 127;
            const int k4 = l128 & 3;
            const uint8_t* p_base = reinterpret_cast<const uint8_t*>(
                uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr));
            const uint4* wp = reinterpret_cast<const uint4*>(p_base) +
                              size_t(b32) * 12u * 128u + size_t(l128) + size_t(h) * 6u * 128u;
            uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
            for (int seg = 0; seg < 2; ++seg) {
                HERD_KEEP_REG_1(seg);
                const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                if (m_sub >= 2) {
                    u3_stream128_u4_r2_lean<kHalfStride, true, DEFER_LOAD>(wseg, 128u, sm.work.sx,
                                                                           k4 * 65 + seg * 32, a0, a1);
                } else {
                    u3_stream128_u4_r2_lean<kHalfStride, false, DEFER_LOAD>(wseg, 128u, sm.work.sx,
                                                                            k4 * 65 + seg * 32, a0, a1);
                }
            }
            const uintptr_t mbase = uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr) + size_t(pk.gu_meta_off);
            const uint32_t midx = uint32_t(b32) * 256u + uint32_t(l128) + uint32_t(h) * 128u;
            const uint32_t* mp = reinterpret_cast<const uint32_t*>(mbase + size_t(midx) * 4u);
#if defined(__MUSA_ARCH__)
            const uint32_t m = __ldg(mp);
#else
            const uint32_t m = *mp;
#endif
            const float v0 = u3_gu_half_sum(a0, m, sm.work.sxs[k4]);
            const float v1 = (m_sub >= 2) ? u3_gu_half_sum(a1, m, sm.work.sxs[4 + k4]) : 0.0f;
            // Exact 0-ULP per-half binary32 4-lane reduction reusing retired sm.work.sx[0..511] (+0 B SMEM, 0-shfl).
            __syncthreads();
            float* sf = reinterpret_cast<float*>(sm.work.sx);
            sf[tid] = v0;
            if (m_sub >= 2) sf[256 + tid] = v1;
            __syncthreads();
            if (k4 == 0) {
                const float h0_sum = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
                f0 = (h == 0) ? h0_sum : (f0 + h0_sum);
                if (m_sub >= 2) {
                    const float h1_sum = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
                    f1 = (h == 0) ? h1_sum : (f1 + h1_sum);
                }
            }
            // The next K half reuses the activation storage.
            if (h == 0) __syncthreads();
        }

        __syncthreads();
        const int proj_e = tid >> 7;
        const int l128_e = tid & 127;
        const int k4_e = l128_e & 3;
        const int r_e = l128_e >> 2;
        if (proj_e == 1 && k4_e == 0) {
            sm.sp.sfu[r_e] = f0;
            if (m_sub >= 2) sm.sp.sfu[32 + r_e] = f1;
        }
        __syncthreads();

        if (proj_e == 0 && k4_e == 0) {
            const int row = b32 * 32 + r_e;
            const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(pk.x_sc_addr));
            float* h_out = reinterpret_cast<float*>(uintptr_t(pk.h_buf_addr));
            const float cl = pk.clamp_limit;
            auto emit_u3 = [&](int dst_idx, float fg_sum, float fu_sum) {
                const int tk = dst_idx >> 3;
                const float xsc = xsc_ptr[tk];
                float gv = fg_sum * xsc;
                float uv = fu_sum * xsc;
                if (cl > 0.0f) {
                    gv = fminf(gv, cl);
                    uv = fminf(fmaxf(uv, -cl), cl);
                }
#if defined(__MUSA_ARCH__)
                h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
            };
            const uint32_t d_sub_ep = pk.dst[off_idx >> 2] >> ((off_idx & 2) * 8);
            emit_u3(int(d_sub_ep & 0xFFu), f0, sm.sp.sfu[r_e]);
            if (m_sub >= 2) emit_u3(int((d_sub_ep >> 8) & 0xFFu), f1, sm.sp.sfu[32 + r_e]);
        }
    };

    if constexpr (R == 2) {
        // Deduplication adds at most one row from the other token.
        project_chunk(0, tot_cnt);
    } else {
#pragma unroll 1
        for (int off = 0; off < tot_cnt; off += kSubR) {
            HERD_KEEP_REG_1(off);
            project_chunk(off, min(kSubR, tot_cnt - off));
            // Finish reading the Up result before staging the next chunk.
            if (off + kSubR < tot_cnt) __syncthreads();
        }
    }
}

// Wave M10-B2B + Wave M10-M3 + Wave N3 (Bomb 1): Cross-Token Deduplicated U3_g256 MoE_DOWN fw256_r128 + Shared-First LPT.
//   - Unified kSubR=2 + 128-bit uint4 2-deep streaming (u3_stream128_u4_rN<2, 130>) across ALL R in {2, 4, 8}!
//   - Keeps s_wmax/s_wsum strictly disjoint (M10-M3 NoAlias UB guard); raw SMEM = 1,144 B (~1,676 B ELF <= 3 KiB!).
//   - Shared-First LPT; both output tiles reuse the same quantized rows.
template <int R, bool HAS_SHARED, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
                                                          const float* __restrict__ h_buf,
                                                          float* __restrict__ d_buf,
                                                          uint32_t down_off, uint32_t d_meta_off,
                                                          int n_embd, int n, int rr,
                                                          const uint8_t* __restrict__ sh_down_base,
                                                          uint32_t sh_d_sc_off, uint32_t sh_d_su_off,
                                                          const float* __restrict__ sh_h_buf,
                                                          float* __restrict__ sh_out, float sh_d_scale,
                                                          const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                          const float* __restrict__ h_sc_preq = nullptr,
                                                          const uint32_t* __restrict__ h_shs_preq = nullptr) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x); // 0..n_embd/128-1 (128 rows/CTA = 2 x b64)
    const int by = int(blockIdx.y);
    const int sh_slots = (n + 1) >> 1;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = HAS_SHARED ? (by - sh_slots) : by;
    int tid = int(threadIdx.x);

    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sh[kSubR * 130];
            float s_wmax[8];
            uint32_t s_wsum[8];
            float hsc[kSubR];
            uint32_t shs[kSubR * 2];
        } w;
    } sm;
    // Wave CDM-15D: <=48 B scalar-only parking (R=2 raw SMEM = 1,128 + 48 = 1,176 B <= 1,200 B M10-M3 cap!).
    __shared__ union {
        struct {
            uint64_t d_ptr_addr;
            uint64_t h_buf_addr;
            uint64_t d_buf_addr;
            uint32_t d_meta_off;
            int n_embd;
            uint32_t cnt;
            uint32_t dst[(R <= 8) ? 2 : 4];
            int bx;
        } rt;
        struct {
            uint64_t sh_down_addr;
            uint64_t sh_out_addr;
            uint32_t sh_d_sc_off;
            uint32_t sh_d_su_off;
            float sh_d_scale;
            int n_embd;
            int bx;
            int tk_base;
        } sh;
    } s_park;

    // The first slots handle one or two rows of the U4 Shared expert.
    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const int tk_base = by * 2;
            const int m_sub = min(2, n - tk_base);
            if (m_sub <= 0) return;

            if (tid == 0) {
                s_park.sh.sh_down_addr = reinterpret_cast<uintptr_t>(sh_down_base);
                s_park.sh.sh_out_addr = reinterpret_cast<uintptr_t>(sh_out);
                s_park.sh.sh_d_sc_off = sh_d_sc_off;
                s_park.sh.sh_d_su_off = sh_d_su_off;
                s_park.sh.sh_d_scale = sh_d_scale;
                s_park.sh.n_embd = n_embd;
                s_park.sh.bx = bx;
                s_park.sh.tk_base = tk_base;
            }
            if constexpr (PREQUANT_H) {
                const int mi = tid >> 7;
                const int l128 = tid & 127;
                if (mi < m_sub) {
                    const int row = rr + tk_base + mi;
                    sm.w.sh[mi * 128 + l128] = h_u32_preq[size_t(row) * 128u + size_t(l128)];
                    if (l128 == 0) {
                        sm.w.hsc[mi] = h_sc_preq[row];
                        sm.w.shs[mi] = h_shs_preq[size_t(row) * 2u + 0u] + h_shs_preq[size_t(row) * 2u + 1u];
                    }
                }
            } else {
                for (int mi = 0; mi < m_sub; ++mi) {
                    float hsc = 0.0f;
                    uint32_t shs0 = 0u, shs1 = 0u;
                    u3_quant_h512_256t(sh_h_buf + size_t(tk_base + mi) * 512u,
                                       sm.w.sh + mi * 128, sm.w.s_wmax, sm.w.s_wsum,
                                       tid, /*pad65=*/false, hsc, shs0, shs1);
                    if (tid == 0) {
                        sm.w.hsc[mi] = hsc;
                        sm.w.shs[mi] = shs0 + shs1;
                    }
                }
            }
            __syncthreads();

            HERD_MOE_SMEM_RO_REF(pks, s_park.sh);
            const int k4 = tid & 3;
            const bool has1 = (m_sub >= 2);
            uint32_t a0_t0 = 0u, a1_t0 = 0u, a0_t1 = 0u, a1_t1 = 0u;
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
                HERD_KEEP_REG_1(tile);
                const int b64 = pks.bx * 2 + tile;
                const uint8_t* sh_d_ptr = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_down_addr));
                const auto* wp = reinterpret_cast<const uint4*>(sh_d_ptr) + size_t(b64) * 4u * 256u + size_t(tid);
                uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
                    HERD_KEEP_REG_1(kt);
                    const uint4 w = wp[size_t(kt) * 256u];
                    const uint32_t* xp = sm.w.sh + kt * 32 + k4;
                    auto dot = [&](uint32_t word, int off) {
                        const uint32_t lo = word & 0x0F0F0F0Fu;
                        a0 = __dp4a(lo, xp[off], a0);
                        if (has1) a1 = __dp4a(lo, xp[128 + off], a1);
                        asm volatile("" ::: "memory");
                        const uint32_t hi = (word >> 4) & 0x0F0F0F0Fu;
                        a0 = __dp4a(hi, xp[off + 4], a0);
                        if (has1) a1 = __dp4a(hi, xp[128 + off + 4], a1);
                    };
                    dot(w.x, 0);
                    asm volatile("" ::: "memory");
                    dot(w.y, 8);
                    asm volatile("" ::: "memory");
                    dot(w.z, 16);
                    asm volatile("" ::: "memory");
                    dot(w.w, 24);
                }
                if (tile == 0) { a0_t0 = a0; a1_t0 = a1; }
                else { a0_t1 = a0; a1_t1 = a1; }
            }
            // Wave X4-B (CF-06): 0-shfl +0 B SMEM 4-lane reduction reusing retired sm.w.sh[0..255].
            __syncthreads();
            auto reduce4_sh256 = [&](uint32_t& v) {
                sm.w.sh[tid] = v;
                __syncthreads();
                if (k4 == 0) v = (sm.w.sh[tid] + sm.w.sh[tid + 1]) + (sm.w.sh[tid + 2] + sm.w.sh[tid + 3]);
                __syncthreads();
            };
            reduce4_sh256(a0_t0);
            reduce4_sh256(a0_t1);
            if (has1) {
                reduce4_sh256(a1_t0);
                reduce4_sh256(a1_t1);
            }
            if (k4 == 0) {
                auto emit_sh_tile = [&](int tile, uint32_t a0, uint32_t a1) {
                    const int b64 = pks.bx * 2 + tile;
                    const int col = b64 * 64 + (tid >> 2);
                    const uint8_t* sh_ep = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_down_addr));
                    const float scale = reinterpret_cast<const float*>(sh_ep + pks.sh_d_sc_off)[col] * pks.sh_d_scale;
                    const uint32_t bias = reinterpret_cast<const uint32_t*>(sh_ep + pks.sh_d_su_off)[col] << 7;
                    const int ne = pks.n_embd;
                    float* out0 = reinterpret_cast<float*>(uintptr_t(pks.sh_out_addr)) + size_t(pks.tk_base) * size_t(ne);
                    out0[col] = float(int32_t(a0 - bias - (sm.w.shs[0] << 3) + (512u << 10))) * (scale * sm.w.hsc[0]);
                    if (has1) {
                        out0[size_t(ne) + col] = float(int32_t(a1 - bias - (sm.w.shs[1] << 3) + (512u << 10))) * (scale * sm.w.hsc[1]);
                    }
                };
                emit_sh_tile(0, a0_t0, a1_t0);
                emit_sh_tile(1, a0_t1, a1_t1);
            }
            return;
        }
    }

    // Routed cross-token deduplication.
    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int tok = a >> 3;
    const int slot = a & 7;
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) {
        if (sm.s_ti[tok * 8 + s] == eid) first_in_tok = false;
    }
    int cnt = 1;
    uint64_t dst_lo = uint64_t(a), dst_hi = 0ULL;
    if (first_in_tok) {
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (sm.s_ti[idx] == eid) return;
        }
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (sm.s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    if (cnt < 8) {
                        dst_lo |= uint64_t(da) << (cnt * 8);
                    } else if constexpr (R == 16) {
                        if (cnt < 16) dst_hi |= uint64_t(da) << ((cnt - 8) * 8);
                    }
                    ++cnt;
                    break;
                }
            }
        }
    }
    const uint8_t* exp_base_dn = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base_dn) return;
    if (tid == 0) {
        s_park.rt.d_ptr_addr = reinterpret_cast<uintptr_t>(exp_base_dn + down_off);
        s_park.rt.h_buf_addr = reinterpret_cast<uintptr_t>(h_buf);
        s_park.rt.d_buf_addr = reinterpret_cast<uintptr_t>(d_buf);
        s_park.rt.d_meta_off = d_meta_off;
        s_park.rt.n_embd = n_embd;
        s_park.rt.cnt = uint32_t(cnt);
        s_park.rt.dst[0] = uint32_t(dst_lo & 0xFFFFFFFFULL);
        s_park.rt.dst[1] = uint32_t(dst_lo >> 32);
        if constexpr (R == 16) {
            s_park.rt.dst[2] = uint32_t(dst_hi & 0xFFFFFFFFULL);
            s_park.rt.dst[3] = uint32_t(dst_hi >> 32);
        }
        s_park.rt.bx = bx;
    }
    // Convergent WAR barrier #1: all warps finish reading sm.s_ti before Phase 2 writes sm.w!
    __syncthreads();

    // U3_g256 Routed Deduplicated Path (128-lane warp -> 1 b64 = 64 output rows, m_inv sunk after for(seg)!).
    HERD_MOE_SMEM_RO_REF(pk, s_park.rt);
    int tot_cnt = int(pk.cnt);
    HERD_KEEP_REG_1(tot_cnt);
    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;

#pragma unroll 1
    for (int off = 0; off < tot_cnt; off += kSubR) {
#if defined(__MUSA_ARCH__)
        // Wave X32-A: Single-operand LICM barrier blocks mp_21 mcc from hoisting tid-derived offsets across off-loop.
        asm volatile("" : "+R"(tid));
#endif
        HERD_KEEP_REG_1(off);
        const int m_sub = min(kSubR, tot_cnt - off);
        const uint32_t d_sub = pk.dst[off >> 2] >> ((off & 2) * 8);

        if constexpr (PREQUANT_H) {
            if (sub < m_sub) {
                const int dst_mi = int((d_sub >> (sub * 8)) & 0xFFu);
                const int dst_off = sub * 130 + (l128 >> 6) * 65 + (l128 & 63);
                sm.w.sh[dst_off] = h_u32_preq[uint32_t(dst_mi) * 128u + uint32_t(l128)];
                if (l128 == 0) {
                    sm.w.hsc[sub] = h_sc_preq[dst_mi];
                    sm.w.shs[sub * 2 + 0] = h_shs_preq[size_t(dst_mi) * 2u + 0u];
                    sm.w.shs[sub * 2 + 1] = h_shs_preq[size_t(dst_mi) * 2u + 1u];
                }
            }
        } else {
#pragma unroll 1
            for (int mi = 0; mi < m_sub; ++mi) {
                const int dst_mi = int((d_sub >> (mi * 8)) & 0xFFu);
                const float* h_base = reinterpret_cast<const float*>(uintptr_t(pk.h_buf_addr));
                float hsc = 0.0f;
                uint32_t shs0 = 0u, shs1 = 0u;
                u3_quant_h512_256t(h_base + size_t(dst_mi) * 512u,
                                   sm.w.sh + mi * 130, sm.w.s_wmax, sm.w.s_wsum,
                                   tid, /*pad65=*/true, hsc, shs0, shs1);
                if (tid == 0) {
                    sm.w.hsc[mi] = hsc;
                    sm.w.shs[mi * 2 + 0] = shs0;
                    sm.w.shs[mi * 2 + 1] = shs1;
                }
            }
        }
        __syncthreads();

        const int b64 = pk.bx * 2 + sub;
        const uint8_t* d_ptr0 = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
        const uint4* wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64) * 6u * 128u + size_t(l128);
        uint32_t a0 = 0u, a1 = 0u;
        // Both segments use the same group scale, loaded AFTER the integer dot loop completes.
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            HERD_KEEP_REG_1(seg);
            const uint4* wseg = wp + size_t(seg) * 3u * 128u;
            if (m_sub >= 2) {
                u3_stream128_u4_r2_lean<130, true, PREQUANT_H>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
            } else {
                u3_stream128_u4_r2_lean<130, false, PREQUANT_H>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
            }
        }

        // Wave CDM-15D + X32-A: Sink m_inv load strictly after for(seg), 32-bit index + MUSA __ldg.
        const uint8_t* d_ptr_ep = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
        const uint32_t* mp_inv = reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off) + (uint32_t(b64) * 128u + uint32_t(l128));
#if defined(__MUSA_ARCH__)
        const uint32_t m_inv = __ldg(mp_inv);
#else
        const uint32_t m_inv = *mp_inv;
#endif
        const uint16_t hh = uint16_t(m_inv & 0xffffu);
        const float wsc = __half2float(*reinterpret_cast<const __half*>(&hh));
        const uint32_t w_bias = (m_inv >> 16) << 8;

        // Wave X4-B (CF-06): 0-shfl +0 B SMEM 2-lane reduction reusing retired sm.w.sh[0..255] (128 floats/row!).
        const float f0 = float(int32_t((a0 << 1) - w_bias - sm.w.shs[0 * 2 + k2] * 7u + 256u * 896u)) * wsc;
        const float f1 = (m_sub >= 2)
            ? (float(int32_t((a1 << 1) - w_bias - sm.w.shs[1 * 2 + k2] * 7u + 256u * 896u)) * wsc)
            : 0.0f;
        __syncthreads();
        float* rf = reinterpret_cast<float*>(sm.w.sh);
        if (k2 == 1) {
            rf[tid >> 1] = f0;
            if (m_sub >= 2) rf[128 + (tid >> 1)] = f1;
        }
        __syncthreads();
        if (k2 == 0) {
            const int r_ep = l128 >> 1;
            const int b64_ep = pk.bx * 2 + sub;
            const int out_col = b64_ep * 64 + r_ep;
            const int ne = pk.n_embd;
            float* out_r = reinterpret_cast<float*>(uintptr_t(pk.d_buf_addr));
            const uint32_t d_sub_ep = pk.dst[off >> 2] >> ((off & 2) * 8);
            const int dst0 = int(d_sub_ep & 0xFFu);
            out_r[size_t(dst0) * size_t(ne) + size_t(out_col)] = (f0 + rf[tid >> 1]) * sm.w.hsc[0];
            if (m_sub >= 2) {
                const int dst1 = int((d_sub_ep >> 8) & 0xFFu);
                out_r[size_t(dst1) * size_t(ne) + size_t(out_col)] = (f1 + rf[128 + (tid >> 1)]) * sm.w.hsc[1];
            }
        }

        if constexpr (R > 2) {
            // Convergent WAR barrier: finish reading sm.w.{sh,hsc,shs} before next chunk re-quantizes into sm.w!
            if (off + kSubR < tot_cnt) __syncthreads();
        }
    }
}

