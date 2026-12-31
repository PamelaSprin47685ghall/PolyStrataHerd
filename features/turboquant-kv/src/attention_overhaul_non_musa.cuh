#if !defined(__MUSA_BUILD__)
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
__device__ __forceinline__ int ov_turbo_sdot4(uint32_t a, uint32_t b, int c) {
    int r;
    asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}
__device__ __forceinline__ void ov_turbo_c4_lut4_i16_pair(uint32_t nb4, uint32_t& hi, uint32_t& lo) {
    // Balanced radix-256 round(ov_centroids4 * 137713.0f) -> (hi, lo) signed int8 planes
    // (max reconstruction error 3.50e-6 vs 9.05e-4 for 1-plane int8).
    const uint32_t sel = nb4 & 0x07070707u;
    const uint32_t m = ((nb4 & 0x08080808u) >> 3) * 0xffu;
    uint32_t p0h, p1h, p0l, p1l;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(p0h) : "v"(0xfbefe3d6u), "v"(0xc8b7a181u), "v"(sel));
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(p1h) : "v"(0x7f5f4938u), "v"(0x2a1d1106u), "v"(sel));
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(p0l) : "v"(0x8931221au), "v"(0x9b8afb00u), "v"(sel));
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(p1l) : "v"(0x0005767du), "v"(0xf9f5f9a2u), "v"(sel));
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(hi) : "v"(m), "v"(p1h), "v"(p0h));
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(lo) : "v"(m), "v"(p1l), "v"(p0l));
}
#endif

// High-occupancy 256-split skinny decode for Turbo3V (Q8 K + 3b V) and Turbo4K3V (4b K + 3b V).
// On gfx1030+, quantizes Q into 2 balanced radix-256 int8 planes (15-bit signed precision) and
// uses v_dot4_i32_i8 (plus 2-plane v_perm_b32+v_bfi_b32 LUT for 4-bit K) while aliasing q_p and
// v_raw in LDS (6336 B total, 8 blocks/CU). Emits kRecord=258 layout for ov_saw_skinny_merge.
template<bool IS_TURBO4>
__global__ void __launch_bounds__(128, 8)
    ov_turbo_skinny(const float* __restrict__ query, const int8_t* __restrict__ k_codes,
                    const uint16_t* __restrict__ k_scales, const unsigned char* __restrict__ v_blocks,
                    float* __restrict__ rec, int kv_heads, int64_t pos, const long long* __restrict__ at,
                    int room, int delta, float scale, int splits, int stride) {
    constexpr int Tile = 32;
    __shared__ float weights[Tile][9], shrink[8];
    __shared__ float4 prob[Tile][2];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int kh = blockIdx.x, split = blockIdx.y;
    const int width = kv_heads * 256;
    const int64_t p = at ? *at : pos;
    const int64_t n64 = ov_visible(p, delta, room);
    const int64_t lo = p + delta > int64_t(room) ? p + delta - int64_t(room) : 0;
    const int n = int(n64);
    const int tiles = n > 0 ? (n - 1) / Tile + 1 : 0;
    const int first_tile = int(int64_t(tiles) * split / splits);
    const int last_tile = int(int64_t(tiles) * (split + 1) / splits);
    const int begin = first_tile * Tile;
    const int end = min(n, last_tile * Tile);
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    const int qs_idx = 2 + (tid >> 2), qs_sh = 2 * (tid & 3);
    const int qh_idx = 34 + (tid >> 3), qh_bit = tid & 7;
    __shared__ float q_step[8];
    // Alias q_p and raw V staging (6336 B total, 8 blocks/CU on gfx1030); cache q_p in qr[8].
    union Stage {
        uint4 q_p[8][8][4];
        uint16_t v_raw[Tile][52];
    };
    alignas(16) __shared__ Stage stg;
    const float c3_lut = IS_TURBO4 ? ((lane & 31) < 8 ? (
        (lane & 7) == 0 ? -0.190207f : (lane & 7) == 1 ? -0.118786f :
        (lane & 7) == 2 ? -0.066822f : (lane & 7) == 3 ? -0.021663f :
        (lane & 7) == 4 ?  0.021663f : (lane & 7) == 5 ?  0.066822f :
        (lane & 7) == 6 ?  0.118786f :  0.190207f) : 0.0f) : 0.0f;
    for (int hh = wave; hh < 8; hh += 4) {
        const float4* src = reinterpret_cast<const float4*>(query) + size_t(kh * 8 + hh) * 64u + lane * 2;
        const float4 q0 = src[0], q1 = src[1];
        float amax = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                           fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
#pragma unroll
        for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float step = amax * (1.f / 32512.f);
        const float inv = step > 0.f ? 1.f / step : 0.f;
        if (!lane) q_step[hh] = IS_TURBO4 ? (step * scale * (256.f / 137713.f)) : (step * scale);
        float x[8];
        if constexpr (IS_TURBO4) {
            x[0] = q0.x; x[1] = q0.z; x[2] = q1.x; x[3] = q1.z;
            x[4] = q0.y; x[5] = q0.w; x[6] = q1.y; x[7] = q1.w;
        } else {
            x[0] = q0.x; x[1] = q0.y; x[2] = q0.z; x[3] = q0.w;
            x[4] = q1.x; x[5] = q1.y; x[6] = q1.z; x[7] = q1.w;
        }
        uint32_t lo0 = 0, lo1 = 0, hi0 = 0, hi1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int z0 = isfinite(x[k]) ? int(rintf(x[k] * inv)) : 0;
            const int z1 = isfinite(x[k + 4]) ? int(rintf(x[k + 4] * inv)) : 0;
            lo0 |= (unsigned(z0) & 255u) << (8 * k);
            hi0 |= (unsigned((z0 + 128) >> 8) & 255u) << (8 * k);
            lo1 |= (unsigned(z1) & 255u) << (8 * k);
            hi1 |= (unsigned((z1 + 128) >> 8) & 255u) << (8 * k);
        }
        stg.q_p[lane & 7][hh][lane >> 3] = make_uint4(lo0, lo1, hi0, hi1);
    }
    __syncthreads();
    const int d = lane & 3, h_lane = lane >> 2;
    const float q_factor = q_step[h_lane];
    uint4 qr[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) qr[j] = stg.q_p[j][h_lane][d];
    __syncthreads();
#else
    const int qs_idx = 2 + (tid >> 2), qs_sh = 2 * (tid & 3);
    const int qh_idx = 34 + (tid >> 3), qh_bit = tid & 7;
    __shared__ float q_sh[8][256];
    alignas(16) __shared__ uint16_t v_raw[Tile][52];
    {
        const float4* qsrc = reinterpret_cast<const float4*>(query) + size_t(kh) * 512u;
        float4* qdst = reinterpret_cast<float4*>(&q_sh[0][0]);
#pragma unroll
        for (int i = 0; i < 4; ++i) qdst[i * 128 + tid] = qsrc[i * 128 + tid];
    }
    const float c4_lut = IS_TURBO4 ? ov_c4_lut_init(lane) : 0.0f;
    const int d = lane & 3, h_lane = lane >> 2;
    __syncthreads();
#endif
    float acc[8][2]{};
    float top[2]{-INFINITY, -INFINITY}, sum[2]{};
    for (int base = begin; base < end; base += Tile) {
        const int count = min(Tile, end - base);
        // Stage 100 B/key V blocks with 25 coalesced dword loads (gfx1030) into aliased LDS.
        for (int k = wave; k < count; k += 4) {
            const int64_t vp = lo + int64_t(base) + k;
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                v_blocks + (size_t(vp) * size_t(kv_heads) + size_t(kh)) * 100u);
            if (lane < 25)
                reinterpret_cast<uint32_t*>(stg.v_raw[k])[lane] = src[lane];
#else
            const uint16_t* src = reinterpret_cast<const uint16_t*>(
                v_blocks + (size_t(vp) * size_t(kv_heads) + size_t(kh)) * 100u);
            if (lane < 25) {
                v_raw[k][lane] = src[lane];
                v_raw[k][25 + lane] = src[25 + lane];
            }
#endif
        }
        for (int i = wave; i < count; i += 4) {
            const int64_t kp = lo + int64_t(base) + i;
            float dot = 0.0f;
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
            if constexpr (IS_TURBO4) {
                const unsigned char* blk = reinterpret_cast<const unsigned char*>(k_codes) +
                                           kp * int64_t((width / 128) * 66) +
                                           int64_t(kh * 2 + (d >> 1)) * 66;
                const float alpha = __half2float(*reinterpret_cast<const __half*>(blk));
                const unsigned char* qbase = blk + 2 + (d & 1) * 32;
                uint32_t kw[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) __builtin_memcpy(&kw[j], qbase + j * 4, 4);
                int hh_a = 0, hh_b = 0, mid_a = 0, mid_b = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint4 qj = qr[j];
                    uint32_t k_ev_hi, k_ev_lo, k_od_hi, k_od_lo;
                    ov_turbo_c4_lut4_i16_pair(kw[j] & 0x0f0f0f0fu, k_ev_hi, k_ev_lo);
                    ov_turbo_c4_lut4_i16_pair((kw[j] >> 4) & 0x0f0f0f0fu, k_od_hi, k_od_lo);
                    hh_a  = ov_turbo_sdot4(k_ev_hi, qj.z, hh_a);
                    mid_a = ov_turbo_sdot4(k_ev_hi, qj.x, mid_a);
                    mid_a = ov_turbo_sdot4(k_ev_lo, qj.z, mid_a);
                    hh_b  = ov_turbo_sdot4(k_od_hi, qj.w, hh_b);
                    mid_b = ov_turbo_sdot4(k_od_hi, qj.y, mid_b);
                    mid_b = ov_turbo_sdot4(k_od_lo, qj.w, mid_b);
                }
                dot = (float(hh_a + hh_b) * 256.0f + float(mid_a + mid_b)) * alpha;
            } else {
                const uint32_t* kc_u32 = reinterpret_cast<const uint32_t*>(
                    k_codes + kp * int64_t(width) + int64_t(kh) * 256 + d * 64);
                const uint16_t* ks = k_scales + kp * int64_t(width / 32) + int64_t(kh) * 8 + d * 2;
                const uint4 c0 = *reinterpret_cast<const uint4*>(kc_u32);
                const uint4 c1 = *reinterpret_cast<const uint4*>(kc_u32 + 4);
                const uint4 c2 = *reinterpret_cast<const uint4*>(kc_u32 + 8);
                const uint4 c3 = *reinterpret_cast<const uint4*>(kc_u32 + 12);
                const unsigned kw[16]{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w,
                                      c2.x, c2.y, c2.z, c2.w, c3.x, c3.y, c3.z, c3.w};
                const float s0 = __half2float(*reinterpret_cast<const __half*>(ks));
                const float s1 = __half2float(*reinterpret_cast<const __half*>(ks + 1));
                int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 qj = qr[j];
                    lo0 = ov_turbo_sdot4(kw[2 * j], qj.x, lo0);
                    hi0 = ov_turbo_sdot4(kw[2 * j], qj.z, hi0);
                    lo0 = ov_turbo_sdot4(kw[2 * j + 1], qj.y, lo0);
                    hi0 = ov_turbo_sdot4(kw[2 * j + 1], qj.w, hi0);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 qj = qr[4 + j];
                    lo1 = ov_turbo_sdot4(kw[8 + 2 * j], qj.x, lo1);
                    hi1 = ov_turbo_sdot4(kw[8 + 2 * j], qj.z, hi1);
                    lo1 = ov_turbo_sdot4(kw[8 + 2 * j + 1], qj.y, lo1);
                    hi1 = ov_turbo_sdot4(kw[8 + 2 * j + 1], qj.w, hi1);
                }
                dot = float(lo0 + 256 * hi0) * s0 + float(lo1 + 256 * hi1) * s1;
            }
            dot += __shfl_xor(dot, 2, 4);
            dot += __shfl_xor(dot, 1, 4);
            if (d == 0) weights[i][h_lane] = dot * q_factor;
#else
            if constexpr (IS_TURBO4) {
                const unsigned char* krow = reinterpret_cast<const unsigned char*>(k_codes) +
                                            kp * int64_t((width / 128) * 66);
                const int gd = kh * 256 + d * 64;
                const unsigned char* blk = krow + (gd >> 7) * 66;
                const float alpha = __half2float(*reinterpret_cast<const __half*>(blk));
                const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk + 2 + ((gd & 127) >> 1));
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const unsigned w16 = qp[j];
                    const float4 qq = *reinterpret_cast<const float4*>(&q_sh[h_lane][d * 64 + j * 4]);
                    dot += qq.x * ov_c4_lookup(c4_lut, w16 & 15u)
                         + qq.y * ov_c4_lookup(c4_lut, (w16 >> 4) & 15u)
                         + qq.z * ov_c4_lookup(c4_lut, (w16 >> 8) & 15u)
                         + qq.w * ov_c4_lookup(c4_lut, (w16 >> 12) & 15u);
                }
                dot *= alpha;
            } else {
                const int8_t* codes = k_codes + kp * int64_t(width) + int64_t(kh) * 256 + d * 64;
                const uint16_t* scales = k_scales + kp * int64_t(width / 32) + int64_t(kh) * 8 + d * 2;
                int4 cw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) cw[j] = *reinterpret_cast<const int4*>(codes + j * 16);
                const int32_t pk[16] = {cw[0].x, cw[0].y, cw[0].z, cw[0].w, cw[1].x, cw[1].y,
                                        cw[1].z, cw[1].w, cw[2].x, cw[2].y, cw[2].z, cw[2].w,
                                        cw[3].x, cw[3].y, cw[3].z, cw[3].w};
                const float s0 = __half2float(*reinterpret_cast<const __half*>(scales));
                const float s1 = __half2float(*reinterpret_cast<const __half*>(scales + 1));
                float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int32_t c = pk[j];
                    const float4 qq = *reinterpret_cast<const float4*>(&q_sh[h_lane][d * 64 + j * 4]);
                    dot0 += qq.x * float(int8_t(c & 0xff)) + qq.y * float(int8_t((c >> 8) & 0xff)) +
                            qq.z * float(int8_t((c >> 16) & 0xff)) + qq.w * float(int8_t((c >> 24) & 0xff));
                }
#pragma unroll
                for (int j = 8; j < 16; ++j) {
                    const int32_t c = pk[j];
                    const float4 qq = *reinterpret_cast<const float4*>(&q_sh[h_lane][d * 64 + j * 4]);
                    dot1 += qq.x * float(int8_t(c & 0xff)) + qq.y * float(int8_t((c >> 8) & 0xff)) +
                            qq.z * float(int8_t((c >> 16) & 0xff)) + qq.w * float(int8_t((c >> 24) & 0xff));
                }
                dot = dot0 * s0 + dot1 * s1;
            }
            dot += __shfl_xor(dot, 2, 4);
            dot += __shfl_xor(dot, 1, 4);
            if (d == 0) weights[i][h_lane] = dot * scale;
#endif
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = 2 * wave + j;
            const float wdot = lane < count ? weights[lane][h] : -INFINITY;
            float peak = fmaxf(top[j], wdot);
#pragma unroll
            for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
            const float factor = peak == -INFINITY ? 1.f : expf(top[j] - peak);
            float z = peak == -INFINITY ? 0.f : expf(wdot - peak);
            reinterpret_cast<float*>(&prob[lane][0])[h] = z;
#pragma unroll
            for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
            sum[j] = fmaf(sum[j], factor, z);
            top[j] = peak;
            if (lane == 0) shrink[h] = factor;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            acc[h][0] *= shrink[h];
            acc[h][1] *= shrink[h];
        }
        for (int j = 0; j < count; ++j) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
            const uint8_t* vb0 = reinterpret_cast<const uint8_t*>(stg.v_raw[j]);
            const uint8_t* vb1 = vb0 + 50;
            const float n0 = __half2float(*reinterpret_cast<const __half*>(vb0));
            const float n1 = __half2float(*reinterpret_cast<const __half*>(vb1));
            const unsigned idx0 = ((vb0[qs_idx] >> qs_sh) & 3u) | (((vb0[qh_idx] >> qh_bit) & 1u) << 2);
            const unsigned idx1 = ((vb1[qs_idx] >> qs_sh) & 3u) | (((vb1[qh_idx] >> qh_bit) & 1u) << 2);
            const float x0 = n0 * (IS_TURBO4 ? __shfl(c3_lut, int(idx0), 32) : ov_c3_alu(idx0));
            const float x1 = n1 * (IS_TURBO4 ? __shfl(c3_lut, int(idx1), 32) : ov_c3_alu(idx1));
#else
            const uint8_t* vb0 = reinterpret_cast<const uint8_t*>(v_raw[j]);
            const uint8_t* vb1 = vb0 + 50;
            const float n0 = __half2float(*reinterpret_cast<const __half*>(vb0));
            const float n1 = __half2float(*reinterpret_cast<const __half*>(vb1));
            const unsigned idx0 = ((vb0[qs_idx] >> qs_sh) & 3u) | (((vb0[qh_idx] >> qh_bit) & 1u) << 2);
            const unsigned idx1 = ((vb1[qs_idx] >> qs_sh) & 3u) | (((vb1[qh_idx] >> qh_bit) & 1u) << 2);
            const float x0 = n0 * ov_c3_alu(idx0);
            const float x1 = n1 * ov_c3_alu(idx1);
#endif
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const float4 pv = prob[j][g];
                const float pw[4]{pv.x, pv.y, pv.z, pv.w};
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    acc[4 * g + h][0] = fmaf(pw[h], x0, acc[4 * g + h][0]);
                    acc[4 * g + h][1] = fmaf(pw[h], x1, acc[4 * g + h][1]);
                }
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = wave * 2 + j;
            float* hdr = rec + size_t(kh * 8 + h) * size_t(stride) + size_t(split) * kRecord;
            hdr[0] = top[j];
            hdr[1] = sum[j];
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float* val = rec + size_t(kh * 8 + h) * size_t(stride) + size_t(split) * kRecord + 2;
        val[tid] = acc[h][0];
        val[tid + 128] = acc[h][1];
    }
}
#endif
