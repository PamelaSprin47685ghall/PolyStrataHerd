template <int R>
__device__ __forceinline__ void qsa_c64_accum_one_pass(
    bool is_u4, const uint4* __restrict__ w_base, int b64, int pass,
    const uint32_t* __restrict__ sx, int tid, int k4,
    uint32_t& acc0, uint32_t& acc1) {
    if (is_u4) {
        const uint4* wp = w_base + size_t(b64) * 16u * 256u + size_t(pass * 8) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto step_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0], acc0);
            acc0 = __dp4a(hi, xp0[4], acc0);
            if constexpr (R == 2) {
                acc1 = __dp4a(lo, xp0[256], acc1);
                acc1 = __dp4a(hi, xp0[260], acc1);
            }
        };
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 8) {
                wp += 256u;
                w_nxt = wp[0];
            }
            const uint32_t* xp0 = sx + kt * 32 + k4;
            step_w(w_cur.x, xp0 + 0);
            asm volatile("" ::: "memory");
            step_w(w_cur.y, xp0 + 8);
            asm volatile("" ::: "memory");
            step_w(w_cur.z, xp0 + 16);
            asm volatile("" ::: "memory");
            step_w(w_cur.w, xp0 + 24);
            w_cur = w_nxt;
        }
    } else {
        const uint4* wp = w_base + size_t(b64) * 32u * 256u + size_t(pass * 16) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto step_u8 = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0], acc0);
            if constexpr (R == 2) acc1 = __dp4a(ww, xp0[256], acc1);
        };
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 16) {
                wp += 256u;
                w_nxt = wp[0];
            }
            const uint32_t* xp0 = sx + kt * 16 + k4;
            step_u8(w_cur.x, xp0 + 0);
            asm volatile("" ::: "memory");
            step_u8(w_cur.y, xp0 + 4);
            asm volatile("" ::: "memory");
            step_u8(w_cur.z, xp0 + 8);
            asm volatile("" ::: "memory");
            step_u8(w_cur.w, xp0 + 12);
            w_cur = w_nxt;
        }
    }
}

// Wave M10-V1: __forceinline__ value-returning helper eliminates mp_21 __noinline__ ABI stack
// & float& address-escape LMEM spill (priv=24 -> 0 B/thread LMEM).
__device__ __forceinline__ float2 qsa_rope_sincos(
    long long turn_pos, float theta_scale, int j) {
#if defined(__MUSA_ARCH__)
    const float theta = float(turn_pos) * herd::musa_math::pow_pos_int_fast(theta_scale, j);
#else
    const float theta = float(turn_pos) * powf(theta_scale, float(j));
#endif
    float s, c;
    sincosf(theta, &s, &c);
    return make_float2(s, c);
}

__device__ __forceinline__ float qsa_finish_c64_val(
    bool is_u4, uint32_t dot_u, uint32_t wsu, uint32_t xsu, float ws, float xsc) {
    const int32_t sd = is_u4
        ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
        : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
    return float(sd) * (ws * xsc);
}

struct QsaSawEncCompact {
    // Peak and sum use slots 0 and 1 before the candidate barrier.
    float r[2][4][4];
    uint16_t cand_bits[2][4];
    uint16_t s_scale_bits[2];
    uint8_t s_q[2][128];
};

struct QsaSawSmem {
    float sv[2][128];
    QsaSawEncCompact enc;
    alignas(4) uint8_t bad_lanes[256]; // 1,428 + 256 = 1,684 B <= 2,048 B (0 B union growth!)
};

struct QsaPrepSmem {
    union {
        uint32_t sx[512];
        float f256[2][256];
        QsaSawSmem saw;
    } sm;
    union {
        float s_wmax[8];
        uint32_t s_wsum[8];
        float sw_r[8];
        uint32_t sw_bad[8];
    } rw;
    float s_xsc[2];
    uint32_t s_xsu[2];
    long long s_pos[2];
    long long s_trn[2];
};
static_assert(sizeof(QsaPrepSmem) <= 2200u, "QsaPrepSmem must stay <= 2,200 B (0 B explicit growth)");

// Zero-atomic, zero-shuffle convergent SAW4 encoder for either 2 half-heads (half_only=false, 256T)
// or 1 half-head (half_only=true, tid<128 computes, ALL 256T participate in every __syncthreads()!).
__device__ __forceinline__ void qsa_saw4_encode_convergent(
    bool half_only,
    float y, int bad_flag,
    uint8_t* __restrict__ codes_base, uint16_t* __restrict__ scales_base,
    int kvh, int fixed_vh, long long target_pos,
    int tid, QsaSawEncCompact& saw, float sv_scratch[2][128]) {
    const bool active = half_only ? (tid < 128) : true;
    const int sub = half_only ? 0 : (tid >> 7);
    const int lane = tid & 127;
    if (active && bad_flag != 0) y = 0.0f;

    const float pk = active ? fabsf(y) : 0.0f;
    const float sq = active ? (y * y) : 0.0f;
    if (active) sv_scratch[sub][lane] = pk;
    __syncthreads();
    if (tid < 8) {
        const int wsub = tid >> 2;
        const int w = tid & 3;
        if (!half_only || wsub == 0) {
            saw.r[wsub][0][w] = imma_tree32_max_f(sv_scratch[wsub] + w * 32);
        }
    }
    __syncthreads();
    if (active) sv_scratch[sub][lane] = sq;
    __syncthreads();
    if (tid < 8) {
        const int wsub = tid >> 2;
        const int w = tid & 3;
        if (!half_only || wsub == 0) {
            saw.r[wsub][1][w] = imma_tree32_sum_f(sv_scratch[wsub] + w * 32);
        }
    }
    __syncthreads();

    float peak = 0.0f;
    if (active) {
        peak = fmaxf(fmaxf(saw.r[sub][0][0], saw.r[sub][0][1]),
                     fmaxf(saw.r[sub][0][2], saw.r[sub][0][3]));
        const float ms = ((saw.r[sub][1][0] + saw.r[sub][1][1]) +
                          (saw.r[sub][1][2] + saw.r[sub][1][3])) * (1.0f / 128.0f);
#if defined(__MUSA_ARCH__)
        const float rms = herd::musa_math::sqrtf_fast(ms);
#else
        const float rms = sqrtf(ms);
#endif
        if (lane < 4) {
            if (peak != 0.0f) {
                const float cand = (lane == 0) ? (peak * (1.0f / 7.0f))
                                 : (lane == 1) ? (peak * (0.85f / 7.0f))
                                 : (lane == 2) ? (peak * (0.72f / 7.0f))
                                               : (kQsaRmsStepMult * rms);
                uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(cand, 65504.0f))));
                if (!isfinite(cand) || bits >= 0x7c00u) bits = 0x7bffu;
                else if (bits == 0u) bits = 0x0001u;
                saw.cand_bits[sub][lane] = bits;
            } else {
                saw.cand_bits[sub][lane] = 0x3c00u;
            }
        }
    }
    __syncthreads();

#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        float e = 0.0f;
        if (active) {
            const float stored = __half2float(__ushort_as_half(saw.cand_bits[sub][c]));
            const int qi = qsa_quantize_s4(y, stored);
            const float diff = y - static_cast<float>(qi) * stored;
            e = diff * diff;
            sv_scratch[sub][lane] = e;
        }
        __syncthreads();
        if (tid < 8) {
            const int wsub = tid >> 2;
            const int w = tid & 3;
            if (!half_only || wsub == 0) {
                saw.r[wsub][c][w] = imma_tree32_sum_f(sv_scratch[wsub] + w * 32);
            }
        }
        __syncthreads();
    }

    if (active && lane == 0) {
        uint16_t best_bits = 0x3c00u;
        if (peak != 0.0f) {
            best_bits = saw.cand_bits[sub][0];
            float best_err = (saw.r[sub][0][0] + saw.r[sub][0][1]) +
                             (saw.r[sub][0][2] + saw.r[sub][0][3]);
            for (int c = 1; c < 4; ++c) {
                const float tot = (saw.r[sub][c][0] + saw.r[sub][c][1]) +
                                  (saw.r[sub][c][2] + saw.r[sub][c][3]);
                if (tot < best_err) {
                    best_err = tot;
                    best_bits = saw.cand_bits[sub][c];
                }
            }
        }
        saw.s_scale_bits[sub] = best_bits;
    }
    __syncthreads();

    if (active) {
        const float stored = __half2float(__ushort_as_half(saw.s_scale_bits[sub]));
        const int q = qsa_quantize_s4(y, stored);
        saw.s_q[sub][lane] = static_cast<uint8_t>(static_cast<unsigned>(q) & 0xFu);
    }
    __syncthreads();

    if (active) {
        const int group = kvh * 2 + (half_only ? fixed_vh : sub);
        const int64_t group_slot = int64_t(target_pos) * 4 + int64_t(group);
        uint8_t* dst_codes = codes_base + group_slot * 64;
        uint16_t* dst_scale = scales_base + group_slot;
        if (bad_flag != 0) {
            if (lane == 0) *dst_scale = 0x7c00u;
            if ((reinterpret_cast<uintptr_t>(dst_codes) & 3u) == 0u) {
                if (lane < 16) reinterpret_cast<uint32_t*>(dst_codes)[lane] = 0u;
            } else if (lane < 64) {
                dst_codes[lane] = 0u;
            }
        } else {
            if (lane == 0) *dst_scale = saw.s_scale_bits[sub];
            if ((reinterpret_cast<uintptr_t>(dst_codes) & 3u) == 0u) {
                if (lane < 16) {
                    const int base = lane * 8;
                    const uint32_t b0 = static_cast<uint32_t>(saw.s_q[sub][base + 0]) |
                                        (static_cast<uint32_t>(saw.s_q[sub][base + 1]) << 4);
                    const uint32_t b1 = static_cast<uint32_t>(saw.s_q[sub][base + 2]) |
                                        (static_cast<uint32_t>(saw.s_q[sub][base + 3]) << 4);
                    const uint32_t b2 = static_cast<uint32_t>(saw.s_q[sub][base + 4]) |
                                        (static_cast<uint32_t>(saw.s_q[sub][base + 5]) << 4);
                    const uint32_t b3 = static_cast<uint32_t>(saw.s_q[sub][base + 6]) |
                                        (static_cast<uint32_t>(saw.s_q[sub][base + 7]) << 4);
                    reinterpret_cast<uint32_t*>(dst_codes)[lane] =
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            } else if (lane < 64) {
                const int base = lane * 2;
                dst_codes[lane] = static_cast<uint8_t>(saw.s_q[sub][base] | (saw.s_q[sub][base + 1] << 4));
            }
        }
    }
}

constexpr int kQsaPrepKqCtas = 18;
constexpr int kQsaPrepRestCtas = 68;

// K/Q uses four tiles per CTA. Gate uses one tile. V and IDX use two tiles.
template <int R, bool USE_HOT, int ROLE, int NBLK>
__global__ void __launch_bounds__(256, 4)
imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {
    static_assert(R == 1 || R == 2);
    __shared__ QsaPrepSmem s;
    auto& sm = s.sm;
    auto& rw = s.rw;
    auto& s_xsc = s.s_xsc;
    auto& s_xsu = s.s_xsu;
    auto& s_pos = s.s_pos;
    auto& s_trn = s.s_trn;
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    const int sub = tid >> 7;
    const int lane = tid & 127;

    const bool has_idx = (d.cfg & 1u) != 0u;
    const int idx_block = int((d.cfg >> 8) & 0xFFu);
    const int n_rot = int((d.cfg >> 16) & 0xFFFFu);
    const bool is_gate = ROLE == 1 && blk < 64;
    const int role_total = (ROLE == 0) ? kQsaPrepKqCtas : kQsaPrepRestCtas + int(has_idx);
    if (blk >= role_total) return;

    // Inline FP32 -> U8 input quantization into sm.sx (Pass 0 = K[0..1023], q*_hi = K[1024..2047]).
    // 0-shfl, 0-extra-SMEM: sm.sx[256..511] (1,024 B) is idle for ri==0 and before writing ri==1's lo-half.
    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;
#pragma unroll 1
    for (int ri = 0; ri < R; ++ri) {
        HERD_KEEP_REG_1(ri);
        const float4* x4 = reinterpret_cast<const float4*>(d.x + size_t(ri) * 2048u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_smem(am, reinterpret_cast<float*>(sm.sx + 256), rw.s_wmax);
        __syncthreads();
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        uint32_t r_lo = 0x80808080u;
        uint32_t r_hi = 0x80808080u;
        if (row_amax > 0.0f) {
            auto pack4 = [&](const float4& v) -> uint32_t {
                const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
                const uint32_t b = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
                const uint32_t c = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
                const uint32_t dv = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
                lsum += a + b + c + dv;
                return a | (b << 8) | (c << 16) | (dv << 24);
            };
            r_lo = pack4(v0);
            r_hi = pack4(v1);
        } else {
            lsum = 8u * 128u;
        }
        const uint32_t su = imma_block_sum_u_256_smem(lsum, sm.sx + 256, rw.s_wsum);
        __syncthreads();
        sm.sx[ri * 256 + tid] = r_lo;
        if (tid == 0) {
            s_xsc[ri] = sc;
            s_xsu[ri] = su;
            s_pos[ri] = d.at ? d.at[ri * 2] : (d.pos + ri);
            s_trn[ri] = d.at ? d.at[ri * 2 + 1] : (d.turn0 + ri);
        }
        if (ri == 0) q0_hi = r_hi;
        else         q1_hi = r_hi;
        __syncthreads();
    }

    // Wave N5-A: Compile-time role descriptor (no runtime n_blk union live-range!)
    //   ROLE 0 (blk 0..1=K, 2..17=Q): NBLK=4
    //   ROLE 1 local blk: 0..63=Gate, 64..67=V-Half, 68=IDX (68/69 CTAs): NBLK=2
    QsaMatSlim mat = d.wq;
    int b64_0 = 0;
    if constexpr (ROLE == 0) {
        if (blk >= 2) {
            const int h = blk - 2;
            mat = d.wq;
            b64_0 = h * 8;
        } else {
            mat = d.wk;
            b64_0 = blk * 4;
        }
    } else {
        if (is_gate) {
            const int g = blk;
            mat = d.wq;
            b64_0 = (g >> 2) * 8 + 4 + (g & 3);
        } else if (blk < 68) {
            const int v_local = blk - 64;
            const int kvh = v_local >> 1;
            const int vh = v_local & 1;
            mat = d.wv;
            b64_0 = kvh * 4 + vh * 2;
        } else {
            mat = d.widx;
        }
    }

    const uint4* w_base = static_cast<const uint4*>(mat.base);
    const bool mat_u4 = (mat.is_u4 != 0u);
    auto use_high_half = [&] {
        __syncthreads();
        sm.sx[tid] = q0_hi;
        if constexpr (R == 2) sm.sx[256 + tid] = q1_hi;
        __syncthreads();
    };
    auto emit_c = [&](int c, uint32_t v0, uint32_t v1) {
        const float* w_sc = reinterpret_cast<const float*>(static_cast<const uint8_t*>(mat.base) + mat.scales_off);
        const uint32_t* w_su = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(mat.base) + mat.wsums_off);
        const int mr = (b64_0 + c) * 64 + r64;
        const float ws = w_sc[mr] * mat.out_scale;
        const uint32_t wsu = w_su[mr];
        const float v0_scaled = qsa_finish_c64_val(mat_u4, v0, wsu, s_xsu[0], ws, s_xsc[0]);
        if (is_gate) d.qg_out[mr] = v0_scaled;
        else sm.f256[0][c * 64 + r64] = v0_scaled;
        if constexpr (R == 2) {
            const float v1_scaled = qsa_finish_c64_val(mat_u4, v1, wsu, s_xsu[1], ws, s_xsc[1]);
            if (is_gate) d.qg_out[8192u + size_t(mr)] = v1_scaled;
            else sm.f256[1][c * 64 + r64] = v1_scaled;
        }
    };

    uint32_t a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
    uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        qsa_c64_accum_one_pass<R>(mat_u4, w_base, b64_0, pass, sm.sx, tid, k4, a0_0, a1_0);
        if constexpr (NBLK >= 2) {
            if (!is_gate) {
                qsa_c64_accum_one_pass<R>(mat_u4, w_base, b64_0 + 1, pass, sm.sx, tid, k4, a0_1, a1_1);
            }
        }
        if constexpr (NBLK >= 4) {
            qsa_c64_accum_one_pass<R>(mat_u4, w_base, b64_0 + 2, pass, sm.sx, tid, k4, a0_2, a1_2);
            qsa_c64_accum_one_pass<R>(mat_u4, w_base, b64_0 + 3, pass, sm.sx, tid, k4, a0_3, a1_3);
        }
        if (pass == 0) use_high_half();
    }
    __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
    if constexpr (R == 2) {
        imma_reduce4_u32_pair_smem(a0_0, a1_0, sm.sx);
    } else {
        imma_reduce4_u32_smem(a0_0, sm.sx);
    }
    if constexpr (NBLK >= 2) {
        if (!is_gate) {
            if constexpr (R == 2) {
                imma_reduce4_u32_pair_smem(a0_1, a1_1, sm.sx);
            } else {
                imma_reduce4_u32_smem(a0_1, sm.sx);
            }
        }
    }
    if constexpr (NBLK >= 4) {
        imma_reduce4_u32_pair_smem(a0_2, a0_3, sm.sx);
        if constexpr (R == 2) {
            imma_reduce4_u32_pair_smem(a1_2, a1_3, sm.sx);
        }
    }
    if (k4 == 0) {
        emit_c(0, a0_0, a1_0);
        if constexpr (NBLK >= 2) {
            if (!is_gate) emit_c(1, a0_1, a1_1);
        }
        if constexpr (NBLK >= 4) {
            emit_c(2, a0_2, a1_2);
            emit_c(3, a0_3, a1_3);
        }
    }
    if (is_gate) return;
    __syncthreads();

    // Convergent 0-atomic, 0-ballot non-finite check across 128-lane half-head(s)
    auto check_bad_128 = [&](bool is_bad, bool half_only, int& bad_flag) {
        if (imma_any_bad_128_smem(is_bad, sm.saw.bad_lanes, rw.sw_bad, tid, half_only)) {
            bad_flag = 1;
        }
    };

    // Wave M10-T1 + Wave N5-A: ROLE 0 = K (blk 0..1) + Q (blk 2..17) shared norm+RoPE+H128 WHT.
    if constexpr (ROLE == 0) {
        const bool is_k = (blk < 2);
        const float* rn_w = is_k ? d.k_norm : d.q_norm;
        auto norm_rope = [&](int ri) {
            const float* xr = sm.f256[ri];
            const float xval = xr[tid];
            // 0-shfl, 0-extra-SMEM: sm.f256[ri][0..255] is already synchronized and read-only.
            if (tid < 8) rw.sw_r[tid] = imma_tree32_sqsum_f(xr + tid * 32);
            __syncthreads();
            const float ss = ((rw.sw_r[0] + rw.sw_r[1]) + (rw.sw_r[2] + rw.sw_r[3])) +
                             ((rw.sw_r[4] + rw.sw_r[5]) + (rw.sw_r[6] + rw.sw_r[7]));
#if defined(__MUSA_ARCH__)
            const float scale = herd::musa_math::rsqrtf_fast(ss * (1.0f / 256.0f) + d.eps);
#else
            const float scale = 1.0f / sqrtf(ss * (1.0f / 256.0f) + d.eps);
#endif
            const int half = n_rot >> 1;
            float out_v;
            if (tid >= n_rot) {
                out_v = rn_w ? (xval * scale * rn_w[tid]) : (xval * scale);
            } else {
                const int j = (tid < half) ? tid : (tid - half);
                const float x0 = rn_w ? (xr[j] * scale * rn_w[j]) : (xr[j] * scale);
                const float x1 = rn_w ? (xr[j + half] * scale * rn_w[j + half]) : (xr[j + half] * scale);
                const float2 sc = qsa_rope_sincos(s_trn[ri], d.theta_scale, j);
                out_v = (tid < half) ? (x0 * sc.y - x1 * sc.x) : (x0 * sc.x + x1 * sc.y);
            }
            __syncthreads();  // No thread can overwrite a RoPE input still in use.
            return out_v;
        };
        float nr0 = 0.0f, nr1 = 0.0f;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            HERD_KEEP_REG_1(ri);
            const float row = norm_rope(ri);
            if (ri == 0) nr0 = row;
            else         nr1 = row;
        }
        uint16_t prev_hbits = 0u;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            HERD_KEEP_REG_1(ri);
            const float raw = (ri == 0) ? nr0 : nr1;
            int bad = 0;
            if (is_k) check_bad_128(!isfinite(raw), false, bad);
            float x = (!is_k || isfinite(raw)) ? (raw * static_cast<float>(kQsaSign1[lane])) : 0.0f;
            x = imma_wht128_smem_inplace(sm.saw.sv[sub], x, lane, true);
            const float y = x * (kQsaInvSqrt128 * static_cast<float>(kQsaSign2[lane]));
            if (blk < 2) {
                const int kvh = blk;
                const long long p0 = s_pos[0];
                const long long target_pos = s_pos[ri];
                check_bad_128(!isfinite(y), false, bad);
                auto& saw_enc = sm.saw.enc;
                if constexpr (USE_HOT) {
                    const size_t slot = size_t(target_pos & 127);
                    const uint16_t hbits = (bad != 0)
                        ? uint16_t(0x7c00u)
                        : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
                    d.hot_k[(slot * 2u + size_t(kvh)) * 256u + size_t(tid)] = hbits;
                    __syncthreads();
                    if ((target_pos & 63) == 63) {
                        const long long blk_start = target_pos - 63;
#pragma unroll 1
                        for (int i = 0; i < 64; ++i) {
                            const long long rp = blk_start + i;
                            const uint16_t bits =
                                (i == 63)
                                    ? hbits
                                    : ((R == 2 && ri == 1 && i == 62 && p0 == target_pos - 1)
                                           ? prev_hbits
                                           : d.hot_k[(size_t(rp & 127) * 2u + size_t(kvh)) * 256u + size_t(tid)]);
                            const float hy = __half2float(__ushort_as_half(bits));
                            int hbad = 0;
                            check_bad_128(!isfinite(hy), false, hbad);
                            qsa_saw4_encode_convergent(false, hy, hbad, d.k_codes, d.k_scales, kvh, 0, rp, tid, saw_enc, sm.saw.sv);
                            __syncthreads();
                        }
                    }
                    if constexpr (R == 2) {
                        if (ri == 0) prev_hbits = hbits;
                    }
                } else {
                    qsa_saw4_encode_convergent(false, y, bad, d.k_codes, d.k_scales, kvh, 0, target_pos, tid, saw_enc, sm.saw.sv);
                }
            } else {
                const int h = blk - 2;
                d.q_out[size_t(ri) * 4096u + size_t(h) * 256u + size_t(tid)] = y;
            }
            if (ri + 1 < R) __syncthreads();
        }
        return;
    }

    // ROLE 1 V-Half (local blk 64..67): 4 CTAs — V-Half-Fused (128-dim half-head, zero coupling!)
    // CRITICAL CONVERGENCE LAW: every __syncthreads() stays OUTSIDE `if (tid < 128)`!
    if constexpr (ROLE == 1) {
        if (blk >= 64 && blk < 68) {
        const int v_local = blk - 64;
        const int kvh = v_local >> 1;
        const int vh = v_local & 1;
        // Snapshot Row 0 and Row 1 into registers BEFORE sm.saw reuses union storage!
        const float raw0 = (tid < 128) ? sm.f256[0][tid] : 0.0f;
        const float raw1 = (R == 2 && tid < 128) ? sm.f256[1][tid] : 0.0f;
        __syncthreads();

        const long long p0 = s_pos[0];
        uint16_t prev_hbits = 0u;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const float raw = (ri == 0) ? raw0 : raw1;
            const long long target_pos = s_pos[ri];
            int bad = 0;
            check_bad_128((tid < 128) && !isfinite(raw), true, bad);
            float x = (tid < 128 && isfinite(raw)) ? (raw * static_cast<float>(kQsaSign1[tid])) : 0.0f;
            x = imma_wht128_smem_inplace(sm.saw.sv[0], x, lane, tid < 128);
            const float y = (tid < 128) ? (x * (kQsaInvSqrt128 * static_cast<float>(kQsaSign2[tid]))) : 0.0f;
            check_bad_128((tid < 128) && !isfinite(y), true, bad);

            auto& saw_enc = sm.saw.enc;
            if constexpr (USE_HOT) {
                uint16_t hbits = 0u;
                if (tid < 128) {
                    const size_t slot = size_t(target_pos & 127);
                    hbits = (bad != 0)
                        ? uint16_t(0x7c00u)
                        : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
                    d.hot_v[(slot * 2u + size_t(kvh)) * 256u + size_t(vh) * 128u + size_t(tid)] = hbits;
                }
                __syncthreads();
                if ((target_pos & 63) == 63) {
                    const long long blk_start = target_pos - 63;
#pragma unroll 1
                    for (int i = 0; i < 64; ++i) {
                        const long long rp = blk_start + i;
                        float hy = 0.0f;
                        if (tid < 128) {
                            const uint16_t bits =
                                (i == 63)
                                    ? hbits
                                    : ((R == 2 && ri == 1 && i == 62 && p0 == target_pos - 1)
                                           ? prev_hbits
                                           : d.hot_v[(size_t(rp & 127) * 2u + size_t(kvh)) * 256u + size_t(vh) * 128u + size_t(tid)]);
                            hy = __half2float(__ushort_as_half(bits));
                        }
                        int hbad = 0;
                        check_bad_128((tid < 128) && !isfinite(hy), true, hbad);
                        qsa_saw4_encode_convergent(true, hy, hbad, d.v_codes, d.v_scales, kvh, vh, rp, tid, saw_enc, sm.saw.sv);
                        __syncthreads();
                    }
                }
                if constexpr (R == 2) {
                    if (ri == 0) prev_hbits = hbits;
                }
            } else {
                qsa_saw4_encode_convergent(true, y, bad, d.v_codes, d.v_scales, kvh, vh, target_pos, tid, saw_enc, sm.saw.sv);
            }
            if (ri + 1 < R) __syncthreads();
        }
        return;
        }
    }

    // IDX keeps both raw rows until the last pool operation reads them.
    if constexpr (ROLE == 1) {
        if (blk == kQsaPrepRestCtas) {
            constexpr int kIdxDim = 128;
            constexpr int kIdxRing = 32;
            const float r0_val = (tid < kIdxDim) ? sm.f256[0][tid] : 0.0f;
            const float r1_val = (R == 2 && tid < kIdxDim) ? sm.f256[1][tid] : 0.0f;
            __syncthreads();
            auto raw_row = [&](int ri) { return (ri == 0) ? r0_val : r1_val; };
            const long long p0 = s_pos[0];
#pragma unroll 1
            for (int ri = 0; ri < R; ++ri) {
                const long long target_pos = s_pos[ri];
                if (target_pos % idx_block == idx_block - 1) {
                    float m = 0.0f;
                    if (tid < kIdxDim) {
                        float sum = 0.0f;
                        for (int k = 0; k < idx_block; ++k) {
                            const long long pk = target_pos - (idx_block - 1 - k);
                            float v;
                            if (pk == p0) {
                                v = raw_row(0);
                            } else if (R == 2 && ri == 1 && pk == target_pos) {
                                v = raw_row(1);
                            } else {
                                v = d.idx_raw_ring[size_t(pk & (kIdxRing - 1)) * kIdxDim + size_t(tid)];
                            }
                            sum += v;
                        }
                        m = sum * (1.0f / float(idx_block));
                    }
                    if (tid < kIdxDim) sm.saw.sv[0][tid] = m * m;
                    __syncthreads();
                    if (tid < 4) rw.sw_r[tid] = imma_tree32_sum_f(sm.saw.sv[0] + tid * 32);
                    __syncthreads();
                    const float total_ss = (rw.sw_r[0] + rw.sw_r[1]) + (rw.sw_r[2] + rw.sw_r[3]);
                    if (tid < kIdxDim) {
#if defined(__MUSA_ARCH__)
                        const float inv = herd::musa_math::rsqrtf_fast(total_ss * (1.0f / float(kIdxDim)) + d.eps);
#else
                        const float inv = rsqrtf(total_ss * (1.0f / float(kIdxDim)) + d.eps);
#endif
                        sm.saw.sv[0][tid] = m * inv * d.idx_k_norm[tid];
                    }
                    __syncthreads();
                    const float* sv = sm.saw.sv[0];
                    const long long b = target_pos / idx_block;
                    const int half = n_rot >> 1;
                    const int idx_pool_fmt = int((d.cfg >> 1) & 0x7u);
                    if (idx_pool_fmt == 0) {
                        float* dst_pool = d.idx_pool + size_t(b) * kIdxDim;
                        if (tid < half) {
                            const float2 sc = qsa_rope_sincos(s_trn[ri] - (idx_block - 1), d.theta_scale, tid);
                            const float x0 = sv[tid];
                            const float x1 = sv[tid + half];
                            dst_pool[tid] = x0 * sc.y - x1 * sc.x;
                            dst_pool[tid + half] = x0 * sc.x + x1 * sc.y;
                        } else if (tid >= n_rot && tid < kIdxDim) {
                            dst_pool[tid] = sv[tid];
                        }
                    } else {
                        if (tid < half) {
                            const float2 sc = qsa_rope_sincos(s_trn[ri] - (idx_block - 1), d.theta_scale, tid);
                            const float x0 = sv[tid];
                            const float x1 = sv[tid + half];
                            sm.saw.sv[1][tid] = x0 * sc.y - x1 * sc.x;
                            sm.saw.sv[1][tid + half] = x0 * sc.x + x1 * sc.y;
                        } else if (tid >= n_rot && tid < kIdxDim) {
                            sm.saw.sv[1][tid] = sv[tid];
                        }
                        __syncthreads();
                        const auto fmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(idx_pool_fmt);
                        uint8_t* dst_blk = reinterpret_cast<uint8_t*>(d.idx_pool) +
                                           size_t(b) * herd::idx_pool_quant::block_bytes(fmt);
                        herd::idx_pool_quant::encode_block_128_smem(sm.saw.sv[1], dst_blk, tid, fmt);
                    }
                }
                if (tid < kIdxDim) {
                    d.idx_raw_ring[size_t(target_pos & (kIdxRing - 1)) * kIdxDim + size_t(tid)] = raw_row(ri);
                }
                if (ri + 1 < R) __syncthreads();
            }
        }
    }
}

} // anonymous namespace

bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream) {
    if (!stream || !d.x || !d.qg_out || !d.q_out ||
        !d.k_codes || !d.k_scales || !d.v_codes || !d.v_scales) {
        return false;
    }
    if (d.rows != 1 && d.rows != 2) return false;
    if (!d.wq.base || d.wq.n_in != 2048 || d.wq.n_out != 8192 || d.wq.is_u3) return false;
    if (!d.wk.base || d.wk.n_in != 2048 || d.wk.n_out != 512 || d.wk.is_u3) return false;
    if (!d.wv.base || d.wv.n_in != 2048 || d.wv.n_out != 512 || d.wv.is_u3) return false;
    if (d.has_idx) {
        if (!d.widx.base || d.widx.n_in != 2048 || d.widx.n_out != 128 || d.widx.is_u3) return false;
        if (!d.idx_k_norm || !d.idx_raw_ring || !d.idx_pool || d.idx_block <= 0 || d.idx_block > 31) return false;
        if (d.n_rot > 128) return false;
    }
    if (d.n_rot < 0 || d.n_rot > 256 || (d.n_rot & 1) != 0) return false;
    if (d.idx_pool_fmt < 0 || d.idx_pool_fmt > 2) return false;

    auto check_u32_offs = [](const ImmaGrMatDesc& m) -> bool {
        return m.scales_off <= 0xFFFFFFFFull && m.wsums_off <= 0xFFFFFFFFull;
    };
    if (!check_u32_offs(d.wq) || !check_u32_offs(d.wk) || !check_u32_offs(d.wv)) return false;
    if (d.has_idx && !check_u32_offs(d.widx)) return false;

    auto pack_mat = [](const ImmaGrMatDesc& m) -> QsaMatSlim {
        return QsaMatSlim{
            m.base,
            static_cast<uint32_t>(m.scales_off),
            static_cast<uint32_t>(m.wsums_off),
            m.out_scale,
            m.is_u4 ? 1u : 0u,
        };
    };
    QsaKernelArgs args{};
    args.wq = pack_mat(d.wq);
    args.wk = pack_mat(d.wk);
    args.wv = pack_mat(d.wv);
    if (d.has_idx) args.widx = pack_mat(d.widx);
    args.x = d.x;
    args.qg_out = d.qg_out;
    args.q_out = d.q_out;
    args.q_norm = d.q_norm;
    args.k_norm = d.k_norm;
    args.k_codes = d.k_codes;
    args.k_scales = d.k_scales;
    args.v_codes = d.v_codes;
    args.v_scales = d.v_scales;
    args.idx_k_norm = d.idx_k_norm;
    args.idx_raw_ring = d.idx_raw_ring;
    args.idx_pool = d.idx_pool;
    args.at = d.at;
    args.hot_k = d.hot_k;
    args.hot_v = d.hot_v;
    args.pos = d.pos;
    args.turn0 = d.turn0;
    args.theta_scale = d.theta_scale;
    args.eps = d.eps;
    args.cfg = (d.has_idx ? 1u : 0u) |
               ((static_cast<uint32_t>(d.idx_pool_fmt) & 0x7u) << 1) |
               ((static_cast<uint32_t>(d.idx_block) & 0xFFu) << 8) |
               ((static_cast<uint32_t>(d.n_rot) & 0xFFFFu) << 16);

    const bool use_hot = (d.hot_k != nullptr && d.hot_v != nullptr);
    auto s = static_cast<cudaStream_t>(stream);
    const unsigned grid_kq = kQsaPrepKqCtas;
    const unsigned grid_rest = kQsaPrepRestCtas + int(d.has_idx);
    if (d.rows == 1) {
        if (use_hot) {
            imma_qsa_mixed_prep_rN_kernel<1, true, 0, 4><<<grid_kq, 256, 0, s>>>(args);
            imma_qsa_mixed_prep_rN_kernel<1, true, 1, 2><<<grid_rest, 256, 0, s>>>(args);
        } else {
            imma_qsa_mixed_prep_rN_kernel<1, false, 0, 4><<<grid_kq, 256, 0, s>>>(args);
            imma_qsa_mixed_prep_rN_kernel<1, false, 1, 2><<<grid_rest, 256, 0, s>>>(args);
        }
    } else {
        if (use_hot) {
            imma_qsa_mixed_prep_rN_kernel<2, true, 0, 4><<<grid_kq, 256, 0, s>>>(args);
            imma_qsa_mixed_prep_rN_kernel<2, true, 1, 2><<<grid_rest, 256, 0, s>>>(args);
        } else {
            imma_qsa_mixed_prep_rN_kernel<2, false, 0, 4><<<grid_kq, 256, 0, s>>>(args);
            imma_qsa_mixed_prep_rN_kernel<2, false, 1, 2><<<grid_rest, 256, 0, s>>>(args);
        }
    }
    return true;
}

// ============================================================================
// Wave M10-S2 (S2A + S2B + S2C): blk.40 Whole-Draft MUSA Graph 0-ULP U8 Acceleration
//   - S2A: 64x512T SK4 2-KiB-SMEM inline mul_sigmoid + U8 attn_output (4096->2048, rows 1..4)
//   - S2B: Full-wave 32x256T SK4 2-KiB-SMEM U8 Shared GU+SwiGLU (2048->512) +
//          32x256T inline-q512 U8 Shared Down (512->2048) for rows 1..4
//   - S2C: Fused 0-ULP MTP eh_concat + CompactX(4096) quantizer (64 B SMEM, 0 gr_xn_ traffic)
//   All kernels strictly maintain 0 B LMEM, 0 global atomics, __shfl_xor_sync only, SMEM <= 2,144 B.
// ============================================================================

__device__ __forceinline__ float u8_block_max_512_shfl(float v, float* s_wmax) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) s_wmax[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 16) ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, off));
        if (lane == 0) s_wmax[0] = w;
    }
    __syncthreads();
    return s_wmax[0];
}

__device__ __forceinline__ uint32_t u8_block_sum_512_shfl(uint32_t v, uint32_t* s_wsum) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) s_wsum[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = (lane < 16) ? s_wsum[lane] : 0u;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) w += __shfl_xor_sync(0xffffffffu, w, off);
        if (lane == 0) s_wsum[0] = w;
    }
    __syncthreads();
    return s_wsum[0];
}

__device__ __forceinline__ float u8_block_max_256_shfl(float v, float* s_wmax) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) s_wmax[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, off));
        if (lane == 0) s_wmax[0] = w;
    }
    __syncthreads();
    const float out = s_wmax[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint32_t u8_block_sum_256_shfl(uint32_t v, uint32_t* s_wsum) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) s_wsum[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = (lane < 8) ? s_wsum[lane] : 0u;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) w += __shfl_xor_sync(0xffffffffu, w, off);
        if (lane == 0) s_wsum[0] = w;
    }
    __syncthreads();
    const uint32_t out = s_wsum[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float u8_block_fsum_256_shfl(float v, float* s_part) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) s_part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_part[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) w += __shfl_xor_sync(0xffffffffu, w, off);
        if (lane == 0) s_part[0] = w;
    }
    __syncthreads();
    const float out = s_part[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ void u8_quant_h512_256t(const float* __restrict__ h_row_ptr,
                                                   uint32_t* __restrict__ sh,
                                                   float* s_wmax,
                                                   uint32_t* s_wsum,
                                                   int tid,
                                                   float& out_hsc,
                                                   uint32_t& out_hsu) {
    const float2 v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
    const float row_amax = u8_block_max_256_shfl(am, s_wmax);
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t pair16 = 0x8080u;
    uint32_t lsum = 2u * 128u;
    if (row_amax > 0.0f) {
        int q0 = __float2int_rn(v2.x * hinv); q0 = max(-127, min(127, q0));
        int q1 = __float2int_rn(v2.y * hinv); q1 = max(-127, min(127, q1));
        const uint32_t u0 = uint32_t(q0 + 128);
        const uint32_t u1 = uint32_t(q1 + 128);
        pair16 = u0 | (u1 << 8);
        lsum = u0 + u1;
    }
    const uint32_t mate = __shfl_xor_sync(0xffffffffu, pair16, 1);
    if ((tid & 1) == 0) sh[tid >> 1] = pair16 | (mate << 16);
    out_hsu = u8_block_sum_256_shfl(lsum, s_wsum);
}

// --- S2A: 64x512T SK4 2-KiB-SMEM Inline MulSigmoid + U8 Decode (4096 -> n_out) ---
__global__ void __launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel(const uint4* __restrict__ w64,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, float out_scale) {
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
    const float row_amax = u8_block_max_512_shfl(am, sm.s_wmax);
    __syncthreads();
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    uint32_t q0 = 0x80808080u;
    uint32_t q1 = 0x80808080u;
    if (row_amax > 0.0f) {
        q0 = pack4_u8_from_f4(y0, inv, lsum);
        q1 = pack4_u8_from_f4(y1, inv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u8_block_sum_512_shfl(lsum, sm.s_wsum);
    __syncthreads();

    const uint4* wp0 = w64 + size_t(b64) * 64u * 256u + size_t(k_sub * 8) * 256u + size_t(lane256);
    const uint4* wp1 = wp0 + 32u * 256u;
    unsigned int acc = 0u;

    // Pass 0: heads [0..7] -> elements [0..2047] (tiles 0..31) in sm.sx[0..511] (2,048 B)
    if (head < 8) {
        sm.sx[head * 64 + lane] = q0;
        sm.sx[head * 64 + 32 + lane] = q1;
    }
    __syncthreads();
    uint4 w_cur = wp0[0];
#pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        const uint4 w_nxt = (kt + 1 < 8) ? wp0[size_t(kt + 1) * 256u] : wp1[0];
        const uint32_t* xp = sm.sx + (k_sub * 8 + kt) * 16 + k4;
        acc = __dp4a(w_cur.x, xp[0],  acc);
        acc = __dp4a(w_cur.y, xp[4],  acc);
        acc = __dp4a(w_cur.z, xp[8],  acc);
        acc = __dp4a(w_cur.w, xp[12], acc);
        w_cur = w_nxt;
    }

    // Pass 1: heads [8..15] -> elements [2048..4095] (tiles 32..63) reusing sm.sx[0..511]
    __syncthreads();
    if (head >= 8) {
        sm.sx[(head - 8) * 64 + lane] = q0;
        sm.sx[(head - 8) * 64 + 32 + lane] = q1;
    }
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 8) w_nxt = wp1[size_t(kt + 1) * 256u];
        const uint32_t* xp = sm.sx + (k_sub * 8 + kt) * 16 + k4;
        acc = __dp4a(w_cur.x, xp[0],  acc);
        acc = __dp4a(w_cur.y, xp[4],  acc);
        acc = __dp4a(w_cur.z, xp[8],  acc);
        acc = __dp4a(w_cur.w, xp[12], acc);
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
            const int32_t sdot = static_cast<int32_t>(tot - ((w_sums[row] + xsu) << 7) + 4096u * 16384u);
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel(const uint4* __restrict__ w64,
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
        const float row_amax = u8_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = pack4_u8_from_f4(y0, inv, lsum);
            oq1 = pack4_u8_from_f4(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u8_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);

    const uint4* wp_base = w64 + size_t(b64) * 64u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 4) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads();
        if ((head >> 2) == pass) {
            const int hloc = head & 3;
            sm.sx[0 * 256 + hloc * 64 + lane] = q00;
            sm.sx[0 * 256 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 256 + hloc * 64 + lane] = q10;
            sm.sx[1 * 256 + hloc * 64 + 32 + lane] = q11;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 16 + k_sub * 4) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp_p[size_t(kt + 1) * 256u];
            else if (pass + 1 < 4) w_nxt = wp_base[size_t((pass + 1) * 16 + k_sub * 4) * 256u];
            const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 16 + k4;
            acc0 = __dp4a(w_cur.x, xp[0],  acc0); acc0 = __dp4a(w_cur.y, xp[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp[8],  acc0); acc0 = __dp4a(w_cur.w, xp[12], acc0);
            acc1 = __dp4a(w_cur.x, xp[256 + 0],  acc1); acc1 = __dp4a(w_cur.y, xp[256 + 4],  acc1);
            acc1 = __dp4a(w_cur.z, xp[256 + 8],  acc1); acc1 = __dp4a(w_cur.w, xp[256 + 12], acc1);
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
            const uint32_t wsu = w_sums[row];
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(static_cast<int32_t>(tot0 - ((wsu + xsu0) << 7) + 4096u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[size_t(logical_n_out) + size_t(row)] =
                    float(static_cast<int32_t>(tot1 - ((wsu + xsu1) << 7) + 4096u * 16384u)) * (ws * xsc1);
            }
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel(const uint4* __restrict__ w64,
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
        const float row_amax = u8_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = pack4_u8_from_f4(y0, inv, lsum);
            oq1 = pack4_u8_from_f4(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u8_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* wp_base = w64 + size_t(b64) * 64u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 2) * 256u];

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
        const uint4* wp_p = wp_base + size_t(pass * 8 + k_sub * 2) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp_p[256u];
            else if (pass + 1 < 8) w_nxt = wp_base[size_t((pass + 1) * 8 + k_sub * 2) * 256u];
            const uint32_t* xp = sm.sx + (k_sub * 2 + kt) * 16 + k4;
            acc0 = __dp4a(w_cur.x, xp[0],  acc0); acc0 = __dp4a(w_cur.y, xp[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp[8],  acc0); acc0 = __dp4a(w_cur.w, xp[12], acc0);
            acc1 = __dp4a(w_cur.x, xp[128 + 0],  acc1); acc1 = __dp4a(w_cur.y, xp[128 + 4],  acc1);
            acc1 = __dp4a(w_cur.z, xp[128 + 8],  acc1); acc1 = __dp4a(w_cur.w, xp[128 + 12], acc1);
            acc2 = __dp4a(w_cur.x, xp[256 + 0],  acc2); acc2 = __dp4a(w_cur.y, xp[256 + 4],  acc2);
            acc2 = __dp4a(w_cur.z, xp[256 + 8],  acc2); acc2 = __dp4a(w_cur.w, xp[256 + 12], acc2);
            acc3 = __dp4a(w_cur.x, xp[384 + 0],  acc3); acc3 = __dp4a(w_cur.y, xp[384 + 4],  acc3);
            acc3 = __dp4a(w_cur.z, xp[384 + 8],  acc3); acc3 = __dp4a(w_cur.w, xp[384 + 12], acc3);
            w_cur = w_nxt;
        }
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
            const uint32_t wsu = w_sums[row];
            const size_t ldo = size_t(logical_n_out);
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(static_cast<int32_t>(tot0 - ((wsu + xsu0) << 7) + 4096u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[1u * ldo + size_t(row)] =
                    float(static_cast<int32_t>(tot1 - ((wsu + xsu1) << 7) + 4096u * 16384u)) * (ws * xsc1);
            }
            if (2 < rows) {
                const uint32_t tot2 = acc2 + sm.sp.sp2[col] + sm.sp.sp2[32 + col] + sm.sp.sp2[64 + col];
                y[2u * ldo + size_t(row)] =
                    float(static_cast<int32_t>(tot2 - ((wsu + xsu2) << 7) + 4096u * 16384u)) * (ws * xsc2);
            }
            if (3 < rows) {
                const uint32_t tot3 = acc3 + sm.sp.sp3[col] + sm.sp.sp3[32 + col] + sm.sp.sp3[64 + col];
                y[3u * ldo + size_t(row)] =
                    float(static_cast<int32_t>(tot3 - ((wsu + xsu3) << 7) + 4096u * 16384u)) * (ws * xsc3);
            }
        }
    }
}

static inline bool imma_musa_u8_mulsig_sk4_enabled() noexcept {
    return true;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R14-D (HIP-only): 1-CTA-per-row FP32 att*sigmoid(gate) -> CompactX U8 quantize for
// Sym-TP2 half-width n_in == 2048 (covers blk.40 U8 wo, eliminating the final Q8_1 round-trip).
// Uses exact herd::musa_math::sigmoidf_fast (1/(1+expf(-v)) on HIP, zero __builtin_amdgcn_rcpf).
__global__ void __launch_bounds__(256, 4)
imma_u8_quant_compact_mulsig_2048_kernel(const float* __restrict__ att,
                                         const float* __restrict__ qg,
                                         uint32_t* __restrict__ x_u32_out,
                                         float* __restrict__ x_scales,
                                         uint32_t* __restrict__ x_sums) {
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int head = tid >> 5; // 0..7
    const int lane = tid & 31; // 0..31

    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r) * 2048u + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r) * 4096u + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    auto sig_seq = [](float v, float dep) -> float {
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        // Zero-instruction dependency chain prevents LLVM from hoisting multiple IEEE
        // 1/(1+expf(-v)) divisions simultaneously (59 -> 25 VGPR, 0-ULP exact, 4-load overlapped).
        asm volatile("" : "+v"(v) : "v"(dep));
        float out = herd::musa_math::sigmoidf_fast(v);
        asm volatile("" : "+v"(out));
        return out;
#else
        (void)dep;
        return herd::musa_math::sigmoidf_fast(v);
#endif
    };
    float4 y0, y1;
    y0.x = av0.x * sig_seq(gv0.x, 0.0f);
    y0.y = av0.y * sig_seq(gv0.y, y0.x);
    y0.z = av0.z * sig_seq(gv0.z, y0.y);
    y0.w = av0.w * sig_seq(gv0.w, y0.z);
    y1.x = av1.x * sig_seq(gv1.x, y0.w);
    y1.y = av1.y * sig_seq(gv1.y, y1.x);
    y1.z = av1.z * sig_seq(gv1.z, y1.y);
    y1.w = av1.w * sig_seq(gv1.w, y1.z);
    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));

    const float row_amax = imma_block_max_256_shfl(am, s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t* dst = x_u32_out + size_t(r) * 512u;
    const int s0 = head * 64 + lane;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        dst[s0] = pack4_u8_from_f4(y0, inv, lsum);
        dst[s0 + 32] = pack4_u8_from_f4(y1, inv, lsum);
    } else {
        dst[s0] = 0x80808080u;
        dst[s0 + 32] = 0x80808080u;
        lsum = 8u * 128u;
    }

    const uint32_t xsu = imma_block_sum_u_256_shfl(lsum, s_wsum);
    if (tid == 0) {
        x_scales[r] = xsc;
        x_sums[r] = xsu;
    }
}
#endif

bool imma_u8_dense_decode_mulsig(const ImmaU8Meta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale,
                                 void* x_scratch, size_t x_scratch_bytes) {
