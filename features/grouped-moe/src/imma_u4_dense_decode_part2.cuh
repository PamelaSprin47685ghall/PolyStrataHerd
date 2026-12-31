static inline bool imma_musa_wo_r4_sk4_enabled() noexcept { return false; }

static inline bool imma_launch_u4_f32_4096_r4_sk4(const uint4* w_u4, const float* w_sc,
                                                  const uint32_t* w_su, const float* x,
                                                  float* y, int n_pad, int logical_n_out,
                                                  int rows, float out_scale, cudaStream_t st) {
    if (!imma_musa_wo_r4_sk4_enabled() || (n_pad & 63) != 0 || n_pad < 1024) return false;
    imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>(
        w_u4, w_sc, w_su, x, y, logical_n_out, rows, out_scale);
    return true;
}

// Wave M10-Q3: 64x512T SK4 (r1/r2) & 32x512T SK2 (r4) Inline GDN per-head inv_rms scaling + U4 Decode (K=4096).
// Pairs with leap_q4_gdn_fp16_splitv_scaled_musa_kernel: reads pre-scaled `x_scaled = o * o_norm * gate(z)`
// and compact 512 B/row `ss[rows, 32, 4]`, applies scalar `inv_rms = rsqrtf(((s.x+s.y)+(s.z+s.w))*(1/128)+eps)`
// in quant_row (0 redundant z/o_norm/expf, 0 extra SMEM = 2,048 B, 0 LMEM, 0 atomic, 0 extra K-loop VGPR!).
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                      const float* __restrict__ w_scales,
                                                      const uint32_t* __restrict__ w_sums,
                                                      const float* __restrict__ x,
                                                      const float* __restrict__ ss,
                                                      float* __restrict__ y,
                                                      int logical_n_out, float out_scale, float eps) {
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
    const float4* ss4 = reinterpret_cast<const float4*>(ss);
    const int h0 = tid >> 5;
    const float4 s0 = ss4[h0];
    const float inv0 = rsqrtf(((s0.x + s0.y) + (s0.z + s0.w)) * (1.0f / 128.0f) + eps);
    const float4 s1 = ss4[16 + h0];
    const float inv1 = rsqrtf(((s1.x + s1.y) + (s1.z + s1.w)) * (1.0f / 128.0f) + eps);
    const float4 r0 = x4[tid];
    const float4 r1 = x4[512 + tid];
    const float4 v0 = {r0.x * inv0, r0.y * inv0, r0.z * inv0, r0.w * inv0};
    const float4 v1 = {r1.x * inv1, r1.y * inv1, r1.z * inv1, r1.w * inv1};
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

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                      const float* __restrict__ w_scales,
                                                      const uint32_t* __restrict__ w_sums,
                                                      const float* __restrict__ x,
                                                      const float* __restrict__ ss,
                                                      float* __restrict__ y,
                                                      int logical_n_out, int rows, float out_scale, float eps) {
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
        const float4* ss4 = reinterpret_cast<const float4*>(ss + size_t(r_src) * 128u);
        const int h0 = tid >> 5;
        const float4 s0 = ss4[h0];
        const float inv0 = rsqrtf(((s0.x + s0.y) + (s0.z + s0.w)) * (1.0f / 128.0f) + eps);
        const float4 s1 = ss4[16 + h0];
        const float inv1 = rsqrtf(((s1.x + s1.y) + (s1.z + s1.w)) * (1.0f / 128.0f) + eps);
        const float4 r0 = x4[tid];
        const float4 r1 = x4[512 + tid];
        const float4 v0 = {r0.x * inv0, r0.y * inv0, r0.z * inv0, r0.w * inv0};
        const float4 v1 = {r1.x * inv1, r1.y * inv1, r1.z * inv1, r1.w * inv1};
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
        if (pass > 0) __syncthreads();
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

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                      const float* __restrict__ w_scales,
                                                      const uint32_t* __restrict__ w_sums,
                                                      const float* __restrict__ x,
                                                      const float* __restrict__ ss,
                                                      float* __restrict__ y,
                                                      int logical_n_out, int rows, float out_scale, float eps) {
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
        const float4* ss4 = reinterpret_cast<const float4*>(ss + size_t(r_src) * 128u);
        const int h0 = tid >> 5;
        const float4 s0 = ss4[h0];
        const float inv0 = rsqrtf(((s0.x + s0.y) + (s0.z + s0.w)) * (1.0f / 128.0f) + eps);
        const float4 s1 = ss4[16 + h0];
        const float inv1 = rsqrtf(((s1.x + s1.y) + (s1.z + s1.w)) * (1.0f / 128.0f) + eps);
        const float4 r0 = x4[tid];
        const float4 r1 = x4[512 + tid];
        const float4 v0 = {r0.x * inv0, r0.y * inv0, r0.z * inv0, r0.w * inv0};
        const float4 v1 = {r1.x * inv1, r1.y * inv1, r1.z * inv1, r1.w * inv1};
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

// Wave M3 (O-09e): 64x512T Split-K=4 Inline mulsig (K=4096) U4 Decode for QSA attn_output
// Two-pass sx[512] union cuts static SMEM from 4,608 B -> 2,048 B (<= 3 KiB S80 cliff -> full 64 CTAs / 2.00 waves!),
// keeping a single full-row row_amax/xsc, 0 extra GDDR6 reads, 0 extra expf, 0 atomicAdd, 0 B LMEM, 0-ULP bit-identical!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, float out_scale) {
    // 16 heads x 256 dim = 4096. 512 threads = 16 warps (1 warp per head, 2x float4 per lane).
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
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

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
    const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};

    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
    __syncthreads();
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    uint32_t q0 = 0x80808080u;
    uint32_t q1 = 0x80808080u;
    if (row_amax > 0.0f) {
        q0 = u4_pack4_u8(y0, inv, lsum);
        q1 = u4_pack4_u8(y1, inv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, sm.s_wsum);
    __syncthreads();

    const uint4* wp0 = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub * 4) * 256u + size_t(lane256);
    const uint4* wp1 = wp0 + 16u * 256u;
    unsigned int acc = 0u;

    // Pass 0: heads [0..7] -> elements [0..2047] (tiles 0..15) in sm.sx[0..511] (2,048 B)
    if (head < 8) {
        sm.sx[head * 64 + lane] = q0;
        sm.sx[head * 64 + 32 + lane] = q1;
    }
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

    // Pass 1: heads [8..15] -> elements [2048..4095] (tiles 16..31) reusing sm.sx[0..511]
    __syncthreads();
    if (head >= 8) {
        sm.sx[(head - 8) * 64 + lane] = q0;
        sm.sx[(head - 8) * 64 + 32 + lane] = q1;
    }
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
//   - 0 extra GDDR6 reads, 0 extra expf, 0 B LMEM, 0 atomicAdd, cross-pass 2-deep prefetch, 0-ULP bit-identical!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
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
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r_src) * 4096u + size_t(head) * 256u);
        const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r_src) * 8192u + size_t(head) * 512u + 256u);
        const float4 av0 = a4[lane], av1 = a4[32 + lane];
        const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
        const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
        const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
        float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(y0, inv, lsum);
            oq1 = u4_pack4_u8(y1, inv, lsum);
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
        if ((head >> 2) == pass) {
            const int hloc = head & 3;
            sm.sx[0 * 256 + hloc * 64 + lane] = q00;
            sm.sx[0 * 256 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 256 + hloc * 64 + lane] = q10;
            sm.sx[1 * 256 + hloc * 64 + 32 + lane] = q11;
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

// Wave M3 (O-09e): Four-pass sx[4*256] union cuts mulsig r4 static SMEM from 17,536 B -> 4,096 B (5-6x S80 concurrency!),
// Wave M10-A4: 8-Pass sx[512] (2,048 B -> ~2,580 B ELF <= 3,072 B S80 4-Cluster cliff!),
// keeping 0 extra GDDR6 reads, 0 extra expf, 0 B LMEM, 0 atomicAdd, 2-deep prefetch, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int head = tid >> 5;
    const int lane = tid & 31;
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
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r_src) * 4096u + size_t(head) * 256u);
        const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r_src) * 8192u + size_t(head) * 512u + 256u);
        const float4 av0 = a4[lane], av1 = a4[32 + lane];
        const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
        const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
        const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
        float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(y0, inv, lsum);
            oq1 = u4_pack4_u8(y1, inv, lsum);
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
        if ((head >> 1) == pass) {
            const int hloc = head & 1;
            sm.sx[0 * 128 + hloc * 64 + lane] = q00;
            sm.sx[0 * 128 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 128 + hloc * 64 + lane] = q10;
            sm.sx[1 * 128 + hloc * 64 + 32 + lane] = q11;
            sm.sx[2 * 128 + hloc * 64 + lane] = q20;
            sm.sx[2 * 128 + hloc * 64 + 32 + lane] = q21;
            sm.sx[3 * 128 + hloc * 64 + lane] = q30;
            sm.sx[3 * 128 + hloc * 64 + 32 + lane] = q31;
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

// Wave M10-T3b: 64x512T SK4 (32-row/CTA, 2.00 full waves on 10L Full-Attn wo n_pad=2048)
// 8-Pass sx[512] union (2,048 B -> ~2,580 B ELF <= 3,072 B cliff, 0 LMEM, 0 atomic, 0 mask hoarding).
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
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
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r_src) * 4096u + size_t(head) * 256u);
        const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r_src) * 8192u + size_t(head) * 512u + 256u);
        const float4 av0 = a4[lane], av1 = a4[32 + lane];
        const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
        const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
        const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
        float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(y0, inv, lsum);
            oq1 = u4_pack4_u8(y1, inv, lsum);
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
        if ((head >> 1) == pass) {
            const int hloc = head & 1;
            sm.sx[0 * 128 + hloc * 64 + lane]      = q00;
            sm.sx[0 * 128 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 128 + hloc * 64 + lane]      = q10;
            sm.sx[1 * 128 + hloc * 64 + 32 + lane] = q11;
            sm.sx[2 * 128 + hloc * 64 + lane]      = q20;
            sm.sx[2 * 128 + hloc * 64 + 32 + lane] = q21;
            sm.sx[3 * 128 + hloc * 64 + lane]      = q30;
            sm.sx[3 * 128 + hloc * 64 + 32 + lane] = q31;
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

static inline bool imma_launch_u4_mulsig_4096_r4_sk4(const uint4* w_u4, const float* w_sc,
                                                     const uint32_t* w_su, const float* att,
                                                     const float* qg, float* y, int n_pad,
                                                     int logical_n_out, int rows, float out_scale,
                                                     cudaStream_t st) {
    if (!imma_musa_wo_r4_sk4_enabled() || (n_pad & 63) != 0 || n_pad < 1024) return false;
    imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>(
        w_u4, w_sc, w_su, att, qg, y, logical_n_out, rows, out_scale);
    return true;
}

// Wave F3: Inline 4.5 KiB K=4096 Q8_1 -> SMEM sx[1024] + Full-Width 256T Contig64 U4 Decode
// (30L GDN ssm_out + 10L QSA attn_output -> eliminates ALL 40x fast_quant_compact_u8<true> launches!).
// Uses only 4x uint32_t registers (zero local arrays -> 0 LMEM!).
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_fw256_inline_q81_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const block_q8_1* __restrict__ xb,
                                            float* __restrict__ y,
                                            int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sx[1024];
    __shared__ float s_max[256];
    __shared__ uint32_t s_sum[256];

    // 256 threads x 16 int8s = 4096 elements = 128 block_q8_1s (each 36B: 4B ds + 32B qs -> 4B aligned!).
    const block_q8_1& blk = xb[tid >> 1];
    const float d = __half2float(__low2half(blk.ds));
    const int8_t* qp = blk.qs + ((tid & 1) << 4);
    const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
    const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);
    const uint32_t q2 = *reinterpret_cast<const uint32_t*>(qp + 8);
    const uint32_t q3 = *reinterpret_cast<const uint32_t*>(qp + 12);

    auto word_max_abs = [](uint32_t w) -> int {
        int a0 = abs(int(int8_t(w & 0xFFu)));
        int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };
    const int imax = max(max(word_max_abs(q0), word_max_abs(q1)),
                         max(word_max_abs(q2), word_max_abs(q3)));
    s_max[tid] = float(imax) * fabsf(d);
    __syncthreads();
    if (tid < 16) {
        float m = s_max[tid * 16];
#pragma unroll
        for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
        s_max[tid] = m;
    }
    __syncthreads();
    float row_amax = s_max[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) row_amax = fmaxf(row_amax, s_max[i]);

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
        sx[tid * 4 + 0] = requant4(q0);
        sx[tid * 4 + 1] = requant4(q1);
        sx[tid * 4 + 2] = requant4(q2);
        sx[tid * 4 + 3] = requant4(q3);
    } else {
        sx[tid * 4 + 0] = 0x80808080u;
        sx[tid * 4 + 1] = 0x80808080u;
        sx[tid * 4 + 2] = 0x80808080u;
        sx[tid * 4 + 3] = 0x80808080u;
        lsum = 16u * 128u;
    }
    s_sum[tid] = lsum;
    __syncthreads();
    if (tid < 16) {
        uint32_t a = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
        s_sum[tid] = a;
    }
    __syncthreads();
    uint32_t xsu = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) xsu += s_sum[i];

    constexpr int k128 = 32; // 4096 / 128
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = sx + kt * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    __shared__ unsigned int sred[256];
    sred[tid] = acc;
    __syncthreads();
    if (tid < 64) {
        const int row = b64 * 64 + tid;
        if (row < logical_n_out) {
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            const int32_t sdot = int32_t(dot_u - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

// Wave F5: Multi-Row (R in {2, 4}) Inline 4.5 KiB/row K=4096 Q8_1 -> SMEM sx[R*1024] + Full-Width 256T U4 Decode
// Eliminates all 40x fast_quant_compact_u8<true> launches AND doubles bandwidth on B=4/B=8 ssm_out + attn_output!
template <int R>
__global__ void __launch_bounds__(256, R == 2 ? 3 : 2)
imma_u4_c64_fw256_inline_q81_4096_rN_kernel(const uint4* __restrict__ w_u4,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const block_q8_1* __restrict__ xb,
                                            float* __restrict__ y,
                                            int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sx[R * 1024]; // R=2 -> 8 KiB, R=4 -> 16 KiB; reused as sred[R*256] after K-loop!
    __shared__ float s_max[256];
    __shared__ uint32_t s_sum[256];

    auto word_max_abs = [](uint32_t w) -> int {
        int a0 = abs(int(int8_t(w & 0xFFu)));
        int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;

    auto quant_row_q81 = [&](int r_slot, float& out_sc, uint32_t& out_su) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const block_q8_1& blk = xb[size_t(r_src) * 128u + size_t(tid >> 1)];
        const float d = __half2float(__low2half(blk.ds));
        const int8_t* qp = blk.qs + ((tid & 1) << 4);
        const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
        const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);
        const uint32_t q2 = *reinterpret_cast<const uint32_t*>(qp + 8);
        const uint32_t q3 = *reinterpret_cast<const uint32_t*>(qp + 12);

        const int imax = max(max(word_max_abs(q0), word_max_abs(q1)),
                             max(word_max_abs(q2), word_max_abs(q3)));
        s_max[tid] = float(imax) * fabsf(d);
        __syncthreads();
        if (tid < 16) {
            float m = s_max[tid * 16];
#pragma unroll
            for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
            s_max[tid] = m;
        }
        __syncthreads();
        float row_amax = s_max[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) row_amax = fmaxf(row_amax, s_max[i]);

        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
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
            dst[tid * 4 + 0] = requant4(q0);
            dst[tid * 4 + 1] = requant4(q1);
            dst[tid * 4 + 2] = requant4(q2);
            dst[tid * 4 + 3] = requant4(q3);
        } else {
            dst[tid * 4 + 0] = 0x80808080u;
            dst[tid * 4 + 1] = 0x80808080u;
            dst[tid * 4 + 2] = 0x80808080u;
            dst[tid * 4 + 3] = 0x80808080u;
            lsum = 16u * 128u;
        }
        s_sum[tid] = lsum;
        __syncthreads();
        if (tid < 16) {
            uint32_t a = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
            s_sum[tid] = a;
        }
        __syncthreads();
        uint32_t tot = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_sum[i];
        out_su = tot;
        __syncthreads();
    };

    quant_row_q81(0, xsc0, xsu0);
    quant_row_q81(1, xsc1, xsu1);
    if constexpr (R == 4) {
        quant_row_q81(2, xsc2, xsu2);
        quant_row_q81(3, xsc3, xsu3);
    }

    constexpr int k128 = 32; // 4096 / 128
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
        const int ko = kt * 32 + k4;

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

        if constexpr (R == 4) {
            const uint32_t* xp2 = sx + 2048 + ko;
            acc2 = __dp4a(l0, xp2[0],  acc2); acc2 = __dp4a(h0, xp2[4],  acc2);
            acc2 = __dp4a(l1, xp2[8],  acc2); acc2 = __dp4a(h1, xp2[12], acc2);
            acc2 = __dp4a(l2, xp2[16], acc2); acc2 = __dp4a(h2, xp2[20], acc2);
            acc2 = __dp4a(l3, xp2[24], acc2); acc2 = __dp4a(h3, xp2[28], acc2);

            const uint32_t* xp3 = sx + 3072 + ko;
            acc3 = __dp4a(l0, xp3[0],  acc3); acc3 = __dp4a(h0, xp3[4],  acc3);
            acc3 = __dp4a(l1, xp3[8],  acc3); acc3 = __dp4a(h1, xp3[12], acc3);
            acc3 = __dp4a(l2, xp3[16], acc3); acc3 = __dp4a(h2, xp3[20], acc3);
            acc3 = __dp4a(l3, xp3[24], acc3); acc3 = __dp4a(h3, xp3[28], acc3);
        }
        w_cur = w_nxt;
    }

    __syncthreads();
    sx[tid] = acc0;
    sx[256 + tid] = acc1;
    if constexpr (R == 4) {
        sx[512 + tid] = acc2;
        sx[768 + tid] = acc3;
    }
    __syncthreads();
    if (tid < 64) {
        const int row = b64 * 64 + tid;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);

            const uint32_t d0 = sx[tid * 4 + 0] + sx[tid * 4 + 1] + sx[tid * 4 + 2] + sx[tid * 4 + 3];
            y[row] = float(int32_t(d0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t d1 = sx[256 + tid * 4 + 0] + sx[256 + tid * 4 + 1] +
                                    sx[256 + tid * 4 + 2] + sx[256 + tid * 4 + 3];
                y[ldo + size_t(row)] = float(int32_t(d1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
            if constexpr (R == 4) {
                if (2 < rows) {
                    const uint32_t d2 = sx[512 + tid * 4 + 0] + sx[512 + tid * 4 + 1] +
                                        sx[512 + tid * 4 + 2] + sx[512 + tid * 4 + 3];
                    y[ldo * 2u + size_t(row)] = float(int32_t(d2 - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
                }
                if (3 < rows) {
                    const uint32_t d3 = sx[768 + tid * 4 + 0] + sx[768 + tid * 4 + 1] +
                                        sx[768 + tid * 4 + 2] + sx[768 + tid * 4 + 3];
                    y[ldo * 3u + size_t(row)] = float(int32_t(d3 - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
                }
            }
        }
    }
}

// Wave F2: Full-Width 128T U4 Shared Expert Gate + Up + SwiGLU for rows == 1 (16 CTAs x 128T, 100% lane util!)
