#if defined(__MUSA_BUILD__)
static inline bool imma_try_launch_u3_moe_dedup_subr4_r16(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4InlineRoute* inline_route,
    bool do_inline_route,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st) {
    if (!imma_musa_u3_moe_r16_subr4_enabled()) return false;
    if (!imma_musa_u3_down_prequant_enabled()) return false;
    if (info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (n < 9 || n > 16 || rr != n * 8) return false;
    if (run_sh_gu || append_sh) {
        if (!run_sh_gu || !append_sh || !shared_append || !shared_append->w_down ||
            !shared_append->sh_out || !shared_append->sh_h_buf || !sh_g || !sh_u || !sh_h ||
            (reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) != 0u) {
            return false;
        }
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    const size_t rt_u32_b = imma_align16(size_t(rr) * 512u);
    const size_t rt_sc_b = imma_align16(size_t(rr) * sizeof(float));
    const size_t rt_shs_b = imma_align16(size_t(rr) * 2u * sizeof(uint32_t));
    const size_t rt_tot = rt_u32_b + rt_sc_b + rt_shs_b;

    const size_t sh_u32_b = append_sh ? imma_align16(size_t(n) * 512u) : 0u;
    const size_t sh_sc_b = append_sh ? imma_align16(size_t(n) * sizeof(float)) : 0u;
    const size_t sh_su_b = append_sh ? imma_align16(size_t(n) * sizeof(uint32_t)) : 0u;
    const size_t sh_tot = sh_u32_b + sh_sc_b + sh_su_b;
    if ((rt_tot + sh_tot) > (size_t(128) << 10)) return false;

    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
    }

    if (run_sh_gu) {
        // 1x-weight-read native IMMA Shared GU (32 CTAs x 128T) eliminates 8x U3 Shared reread!
        imma_u4_shared_gate_up_swiglu_kernel<false, 2>
            <<<unsigned(info.n_ff >> 4), 128, 0, st>>>(
                reinterpret_cast<const uint4*>(sh_g),
                reinterpret_cast<const float*>(sh_g + sh_g_sc),
                reinterpret_cast<const uint32_t*>(sh_g + sh_g_su),
                reinterpret_cast<const uint4*>(sh_u),
                reinterpret_cast<const float*>(sh_u + sh_u_sc),
                reinterpret_cast<const uint32_t*>(sh_u + sh_u_su),
                cx.x_u32, cx.x_scales, cx.x_sums,
                sh_h, info.n_embd, info.n_ff, n,
                sh_cl, sh_gs, sh_us);
    }

    imma_u3_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel
        <<<dim3(16, rr), 256, 0, st>>>(
            d_slots_layer, ids_use, cx.x_u32, cx.x_scales, h_buf,
            info.gate_off, info.up_off, uint32_t(info.gu_scales_off),
            n, rr, clamp_limit);

    auto* rt_u32 = reinterpret_cast<uint32_t*>(h_preq_sb);
    auto* rt_sc = reinterpret_cast<float*>(h_preq_sb + rt_u32_b);
    auto* rt_shs = reinterpret_cast<uint32_t*>(h_preq_sb + rt_u32_b + rt_sc_b);
    imma_u3_quant_h512_batch_kernel<<<unsigned(rr), 128, 0, st>>>(
        h_buf, nullptr, rr, 0, rt_u32, rt_sc, rt_shs);

    if (append_sh) {
        uint8_t* sh_sb = h_preq_sb + rt_tot;
        auto* sh_u32 = reinterpret_cast<uint32_t*>(sh_sb);
        auto* sh_sc = reinterpret_cast<float*>(sh_sb + sh_u32_b);
        auto* sh_su = reinterpret_cast<uint32_t*>(sh_sb + sh_u32_b + sh_sc_b);
        imma_u4_quant_h512_batch_kernel<<<unsigned(n), 128, 0, st>>>(
            shared_append->sh_h_buf, nullptr, n, 0, sh_u32, sh_sc, sh_su);

        const auto* sh_dn_base = static_cast<const uint8_t*>(shared_append->w_down->base);
        const auto* sh_dn_w = reinterpret_cast<const uint4*>(sh_dn_base);
        const auto* sh_dn_sc = reinterpret_cast<const float*>(sh_dn_base + shared_append->w_down->scales_off);
        const auto* sh_dn_su = reinterpret_cast<const uint32_t*>(sh_dn_base + shared_append->w_down->wsums_off);
        if (n == 16) {
            imma_u4_c64_souter_decode_n8_kernel<2, true>
                <<<unsigned(info.n_embd >> 4), 128, 0, st>>>(
                    sh_dn_w, sh_dn_sc, sh_dn_su,
                    sh_u32, sh_sc, sh_su,
                    shared_append->sh_out, info.n_ff, info.n_embd, n, shared_append->down_scale);
        } else {
            imma_u4_c64_souter_decode_n8_kernel<2, false>
                <<<unsigned(info.n_embd >> 4), 128, 0, st>>>(
                    sh_dn_w, sh_dn_sc, sh_dn_su,
                    sh_u32, sh_sc, sh_su,
                    shared_append->sh_out, info.n_ff, info.n_embd, n, shared_append->down_scale);
        }
    }

    imma_u3_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel
        <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
            d_slots_layer, ids_use, d_buf,
            uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
            rt_u32, rt_sc, rt_shs);
    return true;
}
#endif


// Wave I MoE Prefill U3_g256 (R=4 tokens per weight load -> 4x fewer DRAM reads & 4x less unpack ALU, 0 B LMEM!).
__global__ void __launch_bounds__(256, 3)
imma_u3_moe_prefill_gu_kernel(const void* const* __restrict__ d_slots_layer,
                              const int32_t* __restrict__ offsets,
                              const int32_t* __restrict__ sorted_tok,
                              const uint32_t* __restrict__ x_u32,
                              const float* __restrict__ x_scales,
                              float* __restrict__ hx_buf,
                              size_t gate_off, size_t up_off, size_t gu_meta_off,
                              float clamp_limit) {
    const int b32 = int(blockIdx.x); // 0..15
    const int e = int(blockIdx.y);
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[e]);
    if (!exp_base) return;

    const int tid = int(threadIdx.x);
    const int half = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 2;
    const int k4 = l128 & 3;
    const int gidx = half * 4 + k4;

    const uint8_t* g_ptr = exp_base + gate_off;
    const uint8_t* u_ptr = exp_base + up_off;
    const size_t woff = size_t(b32) * 12u * 128u + size_t(half * 6) * 128u + size_t(l128);
    const uint4* gp = reinterpret_cast<const uint4*>(g_ptr) + woff;
    const uint4* up = reinterpret_cast<const uint4*>(u_ptr) + woff;
    const size_t midx = size_t(b32) * 256u + size_t(tid);
    const uint32_t gm = reinterpret_cast<const uint32_t*>(g_ptr + gu_meta_off)[midx];
    const uint32_t um = reinterpret_cast<const uint32_t*>(u_ptr + gu_meta_off)[midx];
    const uint16_t gh = uint16_t(gm & 0xffffu);
    const uint16_t uh = uint16_t(um & 0xffffu);
    const float gsc = __half2float(*reinterpret_cast<const __half*>(&gh));
    const float usc = __half2float(*reinterpret_cast<const __half*>(&uh));
    const uint32_t gw8 = (gm >> 16) << 8;
    const uint32_t uw8 = (um >> 16) << 8;

    __shared__ uint32_t sx[4 * 512]; // 8 KiB
    __shared__ uint32_t sxs[4 * 8];
    __shared__ float s_xsc[4];
    __shared__ float sfg[4 * 32];
    __shared__ float sfu[4 * 32];

    for (int p0 = start; p0 < end; p0 += 4) {
        const int m = min(4, end - p0);
        for (int ri = 0; ri < m; ++ri) {
            const int tok = sorted_tok[p0 + ri];
            if (tid == 0) s_xsc[ri] = x_scales[tok];
            const uint32_t* x_row = x_u32 + size_t(tok) * 512u;
            const uint32_t v0 = x_row[tid * 2 + 0];
            const uint32_t v1 = x_row[tid * 2 + 1];
            sx[ri * 512 + tid * 2 + 0] = v0;
            sx[ri * 512 + tid * 2 + 1] = v1;
            uint32_t ls = __dp4a(v0, 0x01010101u, __dp4a(v1, 0x01010101u, 0u));
            ls += __shfl_xor_sync(0xffffffffu, ls, 16); ls += __shfl_xor_sync(0xffffffffu, ls, 8);
            ls += __shfl_xor_sync(0xffffffffu, ls, 4);  ls += __shfl_xor_sync(0xffffffffu, ls, 2);
            ls += __shfl_xor_sync(0xffffffffu, ls, 1);
            if ((tid & 31) == 0) sxs[ri * 8 + (tid >> 5)] = ls;
        }
        __syncthreads();

        uint32_t ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
        uint32_t au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            const size_t off = size_t(seg) * 3u * 128u;
            const int xoff = gidx * 64 + seg * 32;
            u3_stream128_u4_rN<4, 512>(gp + off, 128u, sx, xoff, m, ag0, ag1, ag2, ag3);
            u3_stream128_u4_rN<4, 512>(up + off, 128u, sx, xoff, m, au0, au1, au2, au3);
        }

        auto finish_one = [&](int ri, uint32_t ag, uint32_t au) {
            const uint32_t xs = sxs[ri * 8 + gidx];
            float fg = float(int32_t((ag << 1) - gw8 - xs * 7u + 256u * 896u)) * gsc;
            float fu = float(int32_t((au << 1) - uw8 - xs * 7u + 256u * 896u)) * usc;
            fg += __shfl_xor_sync(0xffffffffu, fg, 1); fg += __shfl_xor_sync(0xffffffffu, fg, 2);
            fu += __shfl_xor_sync(0xffffffffu, fu, 1); fu += __shfl_xor_sync(0xffffffffu, fu, 2);
            if (half == 1 && k4 == 0) { sfg[ri * 32 + r] = fg; sfu[ri * 32 + r] = fu; }
            return make_float2(fg, fu);
        };
        const float2 f0 = finish_one(0, ag0, au0);
        const float2 f1 = (1 < m) ? finish_one(1, ag1, au1) : make_float2(0.0f, 0.0f);
        const float2 f2 = (2 < m) ? finish_one(2, ag2, au2) : make_float2(0.0f, 0.0f);
        const float2 f3 = (3 < m) ? finish_one(3, ag3, au3) : make_float2(0.0f, 0.0f);
        __syncthreads();
        if (half == 0 && k4 == 0) {
            auto store_one = [&](int ri, float2 f) {
                const float xsc = s_xsc[ri];
                float gv = (f.x + sfg[ri * 32 + r]) * xsc;
                float uv = (f.y + sfu[ri * 32 + r]) * xsc;
                if (clamp_limit > 0.0f) { gv = fminf(gv, clamp_limit); uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit); }
                hx_buf[size_t(p0 + ri) * 512u + size_t(b32 * 32 + r)] = (gv / (1.0f + __expf(-gv))) * uv;
            };
            store_one(0, f0);
            if (1 < m) store_one(1, f1);
            if (2 < m) store_one(2, f2);
            if (3 < m) store_one(3, f3);
        }
        if (p0 + 4 < end) __syncthreads();
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u3_moe_prefill_down_kernel(const void* const* __restrict__ d_slots_layer,
                                const int32_t* __restrict__ offsets,
                                const int32_t* __restrict__ sorted_place,
                                const float* __restrict__ hx_buf,
                                float* __restrict__ dx_buf,
                                size_t down_off, size_t d_meta_off, int n_embd) {
    const int bx = int(blockIdx.x); // 0..7
    const int e = int(blockIdx.y);
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[e]);
    if (!exp_base) return;

    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;
    const int b64 = bx * 4 + sub;

    const uint8_t* d_ptr = exp_base + down_off;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr) + size_t(b64) * 6u * 128u + size_t(l128);
    const uint32_t m_w = reinterpret_cast<const uint32_t*>(d_ptr + d_meta_off)[size_t(b64) * 128u + size_t(l128)];
    const uint16_t hh = uint16_t(m_w & 0xffffu);
    const float wsc = __half2float(*reinterpret_cast<const __half*>(&hh));
    const uint32_t wsu8 = (m_w >> 16) << 8;

    __shared__ uint32_t sh[4 * 128]; // 2 KiB
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_sub4[4];
    __shared__ float s_hsc[4];
    __shared__ uint32_t s_shs[4 * 2];

    for (int p0 = start; p0 < end; p0 += 4) {
        const int m = min(4, end - p0);
        for (int ri = 0; ri < m; ++ri) {
            const float* h_row_ptr = hx_buf + size_t(p0 + ri) * 512u;
            float4 v0 = {0.0f, 0.0f, 0.0f, 0.0f};
            float am = 0.0f;
            if (tid < 128) {
                v0 = reinterpret_cast<const float4*>(h_row_ptr)[tid];
                am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            }
            const float row_amax = u4_block_max_512_shfl(am, s_wmax);
            const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            if (tid == 0) s_hsc[ri] = hsc;
            if (tid < 128) {
                uint32_t lsum = 0u;
                if (row_amax > 0.0f) sh[ri * 128 + tid] = u4_pack4_u8(v0, hinv, lsum);
                else { sh[ri * 128 + tid] = 0x80808080u; lsum = 4u * 128u; }
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
                if ((tid & 31) == 0) s_sub4[tid >> 5] = lsum;
            }
            __syncthreads();
            if (tid == 0) {
                s_shs[ri * 2 + 0] = s_sub4[0] + s_sub4[1];
                s_shs[ri * 2 + 1] = s_sub4[2] + s_sub4[3];
            }
            __syncthreads();
        }

        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            u3_stream128_u4_rN<4, 128>(wp + size_t(seg) * 3u * 128u, 128u, sh,
                                        k2 * 64 + seg * 32, m, a0, a1, a2, a3);
        }
        auto store_one = [&](int ri, uint32_t acc) {
            float f = float(int32_t((acc << 1) - wsu8 - s_shs[ri * 2 + k2] * 7u + 256u * 896u)) * wsc;
            f += __shfl_xor_sync(0xffffffffu, f, 1);
            if (k2 == 0) {
                dx_buf[size_t(sorted_place[p0 + ri]) * size_t(n_embd) + size_t(b64 * 64 + r)] = f * s_hsc[ri];
            }
        };
        store_one(0, a0);
        if (1 < m) store_one(1, a1);
        if (2 < m) store_one(2, a2);
        if (3 < m) store_one(3, a3);
        if (p0 + 4 < end) __syncthreads();
    }
}

