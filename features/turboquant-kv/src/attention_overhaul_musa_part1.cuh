#if defined(__MUSA_BUILD__)
// Former captured `q4_scaled` lambdas (ov_saw_regq_scan / ov_saw_regq_hottail_scan)
// as a file-scope __forceinline__ helper: captured values were read-only (qh base,
// scale), passed explicitly here so no closure state is kept alive in the scans.
__device__ __forceinline__ float4 ov_saw_q4_scaled(const float4* qh, float scale, int idx) {
    const float4 qv = qh[idx];
    return make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
}

// Wave M10-Q2: Shared 0-ULP SAW4 dot & float4-vectorized 8-head V-accum helpers for MUSA QSA scans.
__device__ __forceinline__ float ov_saw_dot_s4_f4_half(
    uint32_t w, const float4& qa, const float4& qb, float d) {
    d = fmaf(float(ov_s4_unpack_nib(w)),       qa.x, d);
    d = fmaf(float(ov_s4_unpack_nib(w >> 4)),  qa.y, d);
    d = fmaf(float(ov_s4_unpack_nib(w >> 8)),  qa.z, d);
    d = fmaf(float(ov_s4_unpack_nib(w >> 12)), qa.w, d);
    d = fmaf(float(ov_s4_unpack_nib(w >> 16)), qb.x, d);
    d = fmaf(float(ov_s4_unpack_nib(w >> 20)), qb.y, d);
    d = fmaf(float(ov_s4_unpack_nib(w >> 24)), qb.z, d);
    d = fmaf(float(ov_s4_unpack_nib(w >> 28)), qb.w, d);
    return d;
}

__device__ __forceinline__ float ov_saw_dot_s4_f4(
    uint32_t w0, uint32_t w1,
    const float4& q0, const float4& q1, const float4& q2, const float4& q3) {
    return ov_saw_dot_s4_f4_half(w1, q2, q3, ov_saw_dot_s4_f4_half(w0, q0, q1, 0.f));
}

template<int Head>
__device__ __forceinline__ void ov_saw_accum_v4_f4(
    float (&acc)[8][2], const float4& w, float lo, float hi) {
    acc[Head + 0][0] = fmaf(w.x, lo, acc[Head + 0][0]);
    acc[Head + 0][1] = fmaf(w.x, hi, acc[Head + 0][1]);
    acc[Head + 1][0] = fmaf(w.y, lo, acc[Head + 1][0]);
    acc[Head + 1][1] = fmaf(w.y, hi, acc[Head + 1][1]);
    acc[Head + 2][0] = fmaf(w.z, lo, acc[Head + 2][0]);
    acc[Head + 2][1] = fmaf(w.z, hi, acc[Head + 2][1]);
    acc[Head + 3][0] = fmaf(w.w, lo, acc[Head + 3][0]);
    acc[Head + 3][1] = fmaf(w.w, hi, acc[Head + 3][1]);
}

__device__ __forceinline__ void ov_saw_accum_v8_f4(
    float (&acc)[8][2], const float4& w03, const float4& w47, float lo, float hi) {
    ov_saw_accum_v4_f4<0>(acc, w03, lo, hi);
    ov_saw_accum_v4_f4<4>(acc, w47, lo, hi);
}

__device__ __forceinline__ void ov_saw_accum_hot_v8_f4(
    float (&acc)[8][2], const float4* weights, float lo, float hi) {
    {
        const float4 w03 = weights[0];
        ov_saw_accum_v4_f4<0>(acc, w03, lo, hi);
    }
    asm volatile("" ::: "memory");
    {
        const float4 w47 = weights[1];
        ov_saw_accum_v4_f4<4>(acc, w47, lo, hi);
    }
}

#if defined(__MUSA_BUILD__)
// SAW4 keys use signed nibbles. XOR maps each key k to k+8. Split
// q+32768 into two unsigned byte planes; both reuse the same key load.
struct OvSawQ16 {
    uint4 lo, hi;
    uint32_t sum;
    float scale;
};

__device__ __forceinline__ void ov_saw_pack4_u16(float a, float b, float c, float d, float inv,
                                                uint32_t& lo, uint32_t& hi, uint32_t& sum) {
    const auto code = [=](float v) {
        return uint32_t(max(-32767, min(32767, __float2int_rn(v * inv))) + 32768);
    };
    const uint32_t u0 = code(a), u1 = code(b), u2 = code(c), u3 = code(d);
    sum += u0 + u1 + u2 + u3;
    lo = (u0 & 255u) | ((u1 & 255u) << 8) | ((u2 & 255u) << 16) | (u3 << 24);
    hi = (u0 >> 8) | (u1 & 0xff00u) | ((u2 & 0xff00u) << 8) | ((u3 & 0xff00u) << 16);
}

__device__ __forceinline__ OvSawQ16 ov_saw_quant_q128_u16_pair(const float4* __restrict__ qh, float scale) {
    float4 q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];
    const auto peak = [](float4 v) {
        return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    };
    // Non-finite lanes (inf/NaN) are quarantined to zero before the peak:
    // an inf lane would force am=inf -> inv=0 and collapse the whole row's
    // codes, a NaN would poison the shuffle-reduced am. Finite lanes keep
    // the exact pre-guard path (isfinite is identity on finite inputs).
    const auto finite4 = [](float4 v) {
        const auto f = [](float x) { return std::isfinite(x) ? x : 0.f; };
        return make_float4(f(v.x), f(v.y), f(v.z), f(v.w));
    };
    q0 = finite4(q0); q1 = finite4(q1); q2 = finite4(q2); q3 = finite4(q3);
    float am = fmaxf(fmaxf(peak(q0), peak(q1)), fmaxf(peak(q2), peak(q3)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    OvSawQ16 q{};
    q.scale = (am * (1.f / 32767.f)) * scale;
    // Avoid an infinite reciprocal for small finite inputs. A common binary
    // exponent shift preserves rounding, including zero components.
    if (am > 0.f && am < 0x1p-112f) {
        const auto lift = [](float4 v) {
            return make_float4(v.x * 0x1p64f, v.y * 0x1p64f, v.z * 0x1p64f, v.w * 0x1p64f);
        };
        q0 = lift(q0); q1 = lift(q1); q2 = lift(q2); q3 = lift(q3);
        am *= 0x1p64f;
    }
    const float inv = am > 0.f ? 32767.f / am : 0.f;
    ov_saw_pack4_u16(q0.x, q0.z, q1.x, q1.z, inv, q.lo.x, q.hi.x, q.sum);
    ov_saw_pack4_u16(q0.y, q0.w, q1.y, q1.w, inv, q.lo.y, q.hi.y, q.sum);
    ov_saw_pack4_u16(q2.x, q2.z, q3.x, q3.z, inv, q.lo.z, q.hi.z, q.sum);
    ov_saw_pack4_u16(q2.y, q2.w, q3.y, q3.w, inv, q.lo.w, q.hi.w, q.sum);
    q.sum += __shfl_xor_sync(0xffffffffu, q.sum, 4);
    q.sum += __shfl_xor_sync(0xffffffffu, q.sum, 2);
    q.sum += __shfl_xor_sync(0xffffffffu, q.sum, 1);
    return q;
}

__device__ __forceinline__ uint32_t ov_saw_xor_and_sum_u4(uint4& kv) {
    kv.x ^= 0x88888888u;
    kv.y ^= 0x88888888u;
    kv.z ^= 0x88888888u;
    kv.w ^= 0x88888888u;
    uint32_t ks = 0u;
    ks = __dp4a(kv.x & 0x0F0F0F0Fu, 0x01010101u, ks);
    ks = __dp4a((kv.x >> 4) & 0x0F0F0F0Fu, 0x01010101u, ks);
    ks = __dp4a(kv.y & 0x0F0F0F0Fu, 0x01010101u, ks);
    ks = __dp4a((kv.y >> 4) & 0x0F0F0F0Fu, 0x01010101u, ks);
    ks = __dp4a(kv.z & 0x0F0F0F0Fu, 0x01010101u, ks);
    ks = __dp4a((kv.z >> 4) & 0x0F0F0F0Fu, 0x01010101u, ks);
    ks = __dp4a(kv.w & 0x0F0F0F0Fu, 0x01010101u, ks);
    ks = __dp4a((kv.w >> 4) & 0x0F0F0F0Fu, 0x01010101u, ks);
    return ks;
}

__device__ __forceinline__ float ov_saw_dot_u4_dp4a_half(
    uint32_t wu0, uint32_t wu1, const OvSawQ16& q, uint32_t ksum_u, float sk_s) {
    const auto dot = [=](uint4 p) {
        constexpr uint32_t mask = 0x0f0f0f0fu;
        uint32_t s = __dp4a(wu0 & mask, p.x, 0u);
        s = __dp4a((wu0 >> 4) & mask, p.y, s);
        s = __dp4a(wu1 & mask, p.z, s);
        return __dp4a((wu1 >> 4) & mask, p.w, s);
    };
    // Combine before reduction: 128 * 15 * 65535 fits in signed int32.
    uint32_t du = (dot(q.hi) << 8) + dot(q.lo);
    du += __shfl_xor_sync(0xffffffffu, du, 4);
    du += __shfl_xor_sync(0xffffffffu, du, 2);
    du += __shfl_xor_sync(0xffffffffu, du, 1);
    const int32_t sd = int32_t(du) - int32_t(q.sum << 3) - int32_t(ksum_u << 15) + 128 * 8 * 32768;
    const float d = float(sd) * (q.scale * sk_s);
    return d + __shfl_xor_sync(0xffffffffu, d, 8);
}

#if defined(__MUSA_BUILD__)
// Wave X3.5 (CF-06): 0-shfl ColdDp4a helpers reusing idle s_args.red[128] (+0 B SMEM,
// eliminates last 12x MUTEX_LOCK_CLUSTER in USE_COLD=true kernels & drops ELF SMEM 3,456 -> 2,944 B!).
__device__ __forceinline__ OvSawQ16 ov_saw_quant_q128_u16_pair_smem(
    const float4* __restrict__ qh, float scale, float* s_red128, int tid) {
    float4 q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];
    const auto peak = [](float4 v) {
        return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    };
    const auto finite4 = [](float4 v) {
        const auto f = [](float x) { return std::isfinite(x) ? x : 0.f; };
        return make_float4(f(v.x), f(v.y), f(v.z), f(v.w));
    };
    q0 = finite4(q0); q1 = finite4(q1); q2 = finite4(q2); q3 = finite4(q3);
    float am = fmaxf(fmaxf(peak(q0), peak(q1)), fmaxf(peak(q2), peak(q3)));
    s_red128[tid] = am;
    __syncthreads();
    const int b8 = tid & ~7;
    am = fmaxf(fmaxf(fmaxf(s_red128[b8 + 0], s_red128[b8 + 1]), fmaxf(s_red128[b8 + 2], s_red128[b8 + 3])),
               fmaxf(fmaxf(s_red128[b8 + 4], s_red128[b8 + 5]), fmaxf(s_red128[b8 + 6], s_red128[b8 + 7])));
    __syncthreads(); // Convergent WAR guard before reusing s_red128 for uint32_t q.sum
    OvSawQ16 q{};
    q.scale = (am * (1.f / 32767.f)) * scale;
    if (am > 0.f && am < 0x1p-112f) {
        const auto lift = [](float4 v) {
            return make_float4(v.x * 0x1p64f, v.y * 0x1p64f, v.z * 0x1p64f, v.w * 0x1p64f);
        };
        q0 = lift(q0); q1 = lift(q1); q2 = lift(q2); q3 = lift(q3);
        am *= 0x1p64f;
    }
    const float inv = am > 0.f ? 32767.f / am : 0.f;
    ov_saw_pack4_u16(q0.x, q0.z, q1.x, q1.z, inv, q.lo.x, q.hi.x, q.sum);
    ov_saw_pack4_u16(q0.y, q0.w, q1.y, q1.w, inv, q.lo.y, q.hi.y, q.sum);
    ov_saw_pack4_u16(q2.x, q2.z, q3.x, q3.z, inv, q.lo.z, q.hi.z, q.sum);
    ov_saw_pack4_u16(q2.y, q2.w, q3.y, q3.w, inv, q.lo.w, q.hi.w, q.sum);
    uint32_t* s_u = reinterpret_cast<uint32_t*>(s_red128);
    s_u[tid] = q.sum;
    __syncthreads();
    q.sum = ((s_u[b8 + 0] + s_u[b8 + 1]) + (s_u[b8 + 2] + s_u[b8 + 3])) +
            ((s_u[b8 + 4] + s_u[b8 + 5]) + (s_u[b8 + 6] + s_u[b8 + 7]));
    __syncthreads(); // Convergent WAR guard before K-load writes s_red128
    return q;
}

__device__ __forceinline__ float ov_saw_dot_u4_dp4a_half_smem(
    uint32_t wu0, uint32_t wu1, const OvSawQ16& q, uint32_t ksum_u, float sk_s,
    float* s_red128, int tid) {
    const auto dot = [=](uint4 p) {
        constexpr uint32_t mask = 0x0f0f0f0fu;
        uint32_t s = __dp4a(wu0 & mask, p.x, 0u);
        s = __dp4a((wu0 >> 4) & mask, p.y, s);
        s = __dp4a(wu1 & mask, p.z, s);
        return __dp4a((wu1 >> 4) & mask, p.w, s);
    };
    uint32_t du = (dot(q.hi) << 8) + dot(q.lo);
    uint32_t* s_u = reinterpret_cast<uint32_t*>(s_red128);
    s_u[tid] = du;
    __syncthreads();
    if ((tid & 7) == 0) {
        const uint32_t d_sum = ((s_u[tid + 0] + s_u[tid + 1]) + (s_u[tid + 2] + s_u[tid + 3])) +
                               ((s_u[tid + 4] + s_u[tid + 5]) + (s_u[tid + 6] + s_u[tid + 7]));
        const int32_t sd = int32_t(d_sum) - int32_t(q.sum << 3) - int32_t(ksum_u << 15) + 128 * 8 * 32768;
        s_red128[tid] = float(sd) * (q.scale * sk_s);
    }
    __syncthreads();
    const float out = ((tid & 15) == 0) ? (s_red128[tid] + s_red128[tid + 8]) : 0.f;
    __syncthreads(); // Convergent WAR guard before next key writes s_red128
    return out;
}
#endif

static inline constexpr bool ov_musa_qsa_cold_dp4a_enabled() noexcept { return false; }
static inline constexpr bool ov_musa_qsa_256t_dual_enabled() noexcept { return false; }
static inline constexpr bool ov_musa_qsa_selected_cold16_enabled() noexcept { return true; }
#endif

// MTT S80 (mp_21) has no v_dot8_i32_i4 instruction (making scalar ov_saw_dot8 ~10x slower
// than FP32 FMA). Pin all 16 FP32 Q dims per thread in registers (8 heads x 16 lanes = 128)
// and reuse a single 4 KiB sk[32][8] SMEM tile for K then V (~5.5 KiB total -> 4-5 CTAs/MP).
template<bool Selected = false, bool ColdDp4a = false>
__device__ __forceinline__ void ov_saw_regq_scan(
    const float* query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs, float* __restrict__ rec, int kv_heads,
    int64_t pos, int room, int delta, float scale, int splits, int stride, int kh, int split,
    float* tail = nullptr, int main_heads = INT_MAX, const int32_t* __restrict__ sel_ids = nullptr,
    int window = 0, int ring = 0) {
    // Wave M8-B1: Keep logical Tile=32 softmax chunking (strict 0-ULP bit-exact!) while
    // streaming K/V in 4x8-row SubTile=8 slices so static SMEM drops from 5,568 B -> 2,176 B
    // (mp_21 ELF SMEM 6,080 B -> ~2,696 B <= 3,072 B 4-Cluster cliff!).
    constexpr int Tile = 32;
    constexpr int SubTile = 8;
    alignas(16) __shared__ uint4 sk[SubTile][8];   // 1,024 B
    __shared__ float sks[SubTile][2];              //    64 B
    __shared__ uint32_t sk_ksum[SubTile][2];       //    64 B (ColdDp4a shared 128-dim ksum)
    alignas(16) __shared__ float weights[Tile][8]; // 1,024 B (16B-aligned for float4 LDS)
    __shared__ float shrink[8];                    //    32 B
    __shared__ float2 s_ts[8];                     //    64 B (x=top, y=sum)
    __shared__ uint8_t valid[Tile];                //    32 B
    __shared__ struct {
        uint64_t kc;
        uint64_t ks;
        uint64_t vc;
        uint64_t vs;
        uint64_t rec;
        uint64_t tail;
        uint64_t sel_ids;
        int begin;
        int end;
        int kv_heads;
        int kh;
        int split;
        int stride;
        int main_heads;
        int lo;
        int ring;
#if defined(__MUSA_BUILD__)
        alignas(16) float red[128];                // 512 B (0-shfl K-dot scratch; offset by -512 B implicit shfl SMEM)
#endif
    } s_args;                                      //    92 B (fits in 96 B align-16 pad -> 0 extra SMEM)

    const int tid = int(threadIdx.x);
    if (tid == 0) {
        int64_t lo64 = 0;
        int n = 0;
        if constexpr (Selected) {
            n = room > 0 ? room : 0;
        } else {
            ov_visible_window(pos, delta, room, window, ring, &lo64, &n);
        }
        const int tiles = n > 0 ? (n - 1) / Tile + 1 : 0;
        const int first = int(int64_t(tiles) * split / splits);
        const int last = int(int64_t(tiles) * (split + 1) / splits);
        s_args.kc = reinterpret_cast<uint64_t>(kc);
        s_args.ks = reinterpret_cast<uint64_t>(ks);
        s_args.vc = reinterpret_cast<uint64_t>(vc);
        s_args.vs = reinterpret_cast<uint64_t>(vs);
        s_args.rec = reinterpret_cast<uint64_t>(rec);
        s_args.tail = reinterpret_cast<uint64_t>(tail);
        s_args.sel_ids = reinterpret_cast<uint64_t>(sel_ids);
        s_args.begin = first * Tile;
        s_args.end = min(n, last * Tile);
        s_args.kv_heads = kv_heads;
        s_args.kh = kh;
        s_args.split = split;
        s_args.stride = stride;
        s_args.main_heads = main_heads;
        s_args.lo = int(lo64);
        s_args.ring = ring;
    }
    __syncthreads();
    const volatile auto& sa = s_args;

    const float4* qh = reinterpret_cast<const float4*>(query) + (kh * 8 + (tid >> 4)) * 64 + (tid & 15) * 4;
    OvSawQ16 q16{};
    if constexpr (ColdDp4a) {
#if defined(__MUSA_BUILD__)
        q16 = ov_saw_quant_q128_u16_pair_smem(qh, scale, s_args.red, tid);
#else
        q16 = ov_saw_quant_q128_u16_pair(qh, scale);
#endif
    }

    float acc[8][2]{};
    if (tid < 8) { s_ts[tid].x = -INFINITY; s_ts[tid].y = 0.0f; }
    __syncthreads();

#pragma unroll 1
    for (int base = sa.begin; base < sa.end; base += Tile) {
        const int count = min(Tile, sa.end - base);
#pragma unroll 1
        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            {
                const int sub = tid & 7, i0 = tid >> 3;
                const int kvh = sa.kv_heads, kh_l = sa.kh;
                const auto* sel_p = reinterpret_cast<const int32_t*>(static_cast<size_t>(sa.sel_ids));
                uint32_t ksum_part = 0u;
                if (i0 < scnt) {
                    const int64_t p0 = Selected ? int64_t(sel_p[base + sub_off + i0]) : int64_t(ov_ring_phys(int64_t(sa.lo) + base + sub_off + i0, sa.ring));
                    const bool ok0 = !Selected || p0 >= 0;
                    const size_t row0 = ok0 ? size_t(p0) * kvh + kh_l : 0;
                    const auto* key = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.kc));
                    uint4 kv = ok0 ? key[row0 * 8 + sub] : uint4{};
                    if constexpr (ColdDp4a) {
                        ksum_part = ov_saw_xor_and_sum_u4(kv);
                    }
                    sk[i0][sub] = kv;
                }
                if constexpr (ColdDp4a) {
#if defined(__MUSA_BUILD__)
                    // Wave X3.5 (CF-06): 0-shfl 4-lane ksum reduction via idle s_args.red (eliminates last LOCK & -512 B SMEM).
                    reinterpret_cast<uint32_t*>(s_args.red)[tid] = ksum_part;
                    __syncthreads();
                    if (i0 < scnt && (sub & 3) == 0) {
                        const uint32_t* kr = reinterpret_cast<const uint32_t*>(s_args.red);
                        sk_ksum[i0][sub >> 2] = (kr[tid] + kr[tid + 1]) + (kr[tid + 2] + kr[tid + 3]);
                    }
#else
                    ksum_part += __shfl_xor_sync(0xffffffffu, ksum_part, 1);
                    ksum_part += __shfl_xor_sync(0xffffffffu, ksum_part, 2);
                    if (i0 < scnt && (sub & 3) == 0) {
                        sk_ksum[i0][sub >> 2] = ksum_part;
                    }
#endif
                }
                if (tid < scnt) {
                    const int64_t kp = Selected ? int64_t(sel_p[base + sub_off + tid]) : int64_t(ov_ring_phys(int64_t(sa.lo) + base + sub_off + tid, sa.ring));
                    const bool ok = !Selected || kp >= 0;
                    valid[sub_off + tid] = ok ? 1u : 0u;
                    if (ok) {
                        const auto* ksp = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.ks)) +
                                          (size_t(kp) * kvh + kh_l) * 2;
                        sks[tid][0] = __half2float(__ushort_as_half(ksp[0]));
                        sks[tid][1] = __half2float(__ushort_as_half(ksp[1]));
                    } else {
                        sks[tid][0] = 0.f;
                        sks[tid][1] = 0.f;
                    }
                }
            }
            __syncthreads();

            const uint2* sk_u64 = reinterpret_cast<const uint2*>(sk);
            if (scnt > 0) {
                const int h = tid >> 4, l16 = tid & 15, half_id = l16 >> 3;
                if constexpr (ColdDp4a) {
#pragma unroll 1
                    for (int i = 0; i < scnt; ++i) {
                        const int idx = sub_off + i;
                        if (Selected && !valid[idx]) {
                            if (l16 == 0) weights[idx][h] = -INFINITY;
                        } else {
                            const uint2 w01 = sk_u64[i * 16 + l16];
#if defined(__MUSA_BUILD__)
                            const float d = ov_saw_dot_u4_dp4a_half_smem(
                                w01.x, w01.y, q16, sk_ksum[i][half_id], sks[i][half_id], s_args.red, tid);
#else
                            const float d = ov_saw_dot_u4_dp4a_half(
                                w01.x, w01.y, q16, sk_ksum[i][half_id], sks[i][half_id]);
#endif
                            if (l16 == 0) weights[idx][h] = d;
                        }
                    }
                } else {
#pragma unroll 1
                    for (int i = 0; i < scnt; ++i) {
                        const int idx = sub_off + i;
                        if (Selected && !valid[idx]) {
                            if (l16 == 0) weights[idx][h] = -INFINITY;
                            continue;
                        }
                        const uint2 w01 = sk_u64[i * 16 + l16];
                        const float sk_s = sks[i][half_id];
                        float d = ov_saw_dot_s4_f4_half(w01.x, ov_saw_q4_scaled(qh, scale, 0), ov_saw_q4_scaled(qh, scale, 1), 0.f);
                        asm volatile("" ::: "memory");
                        d = ov_saw_dot_s4_f4_half(w01.y, ov_saw_q4_scaled(qh, scale, 2), ov_saw_q4_scaled(qh, scale, 3), d) * sk_s;
#if defined(__MUSA_BUILD__)
                        s_args.red[tid] = d;
                        __syncthreads();
                        if (l16 == 0) {
                            weights[idx][h] = herd::musa_reduce::reduce16_sum_aligned_f4(s_args.red + h * 16);
                        }
                        if (i + 1 < scnt) __syncthreads();
#else
#pragma unroll
                        for (int off = 8; off; off >>= 1) d += __shfl_xor(d, off, 16);
                        if (l16 == 0) weights[idx][h] = d;
#endif
                    }
                }
            }
            __syncthreads();
        }

        // Exact Tile=32 online softmax (0-ULP identical to single-load version).
        {
#if defined(__MUSA_BUILD__)
            if (tid < 8) {
                const int hh = tid;
                const float prev_top = s_ts[hh].x;
                const float peak = herd::musa_reduce::reduce32_max_strided<8>(&weights[0][hh], count, prev_top);
                const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);
#pragma unroll 1
                for (int k = 0; k < count; ++k) {
                    const float dot = weights[k][hh];
                    weights[k][hh] = peak == -INFINITY ? 0.f : ov_saw_expf(dot - peak);
                }
                const float z = herd::musa_reduce::reduce32_sum_strided<8>(&weights[0][hh], count);
                s_ts[hh].y = fmaf(s_ts[hh].y, factor, z);
                s_ts[hh].x = peak;
                shrink[hh] = factor;
            }
#else
            const int lane = tid & 31, wave = tid >> 5;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int hh = 2 * wave + j;
                const float dot = lane < count ? weights[lane][hh] : -INFINITY;
                const float prev_top = s_ts[hh].x;
                float peak = fmaxf(prev_top, dot);
#pragma unroll
                for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
                const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);
                float z = peak == -INFINITY ? 0.f : ov_saw_expf(dot - peak);
                weights[lane][hh] = z;
#pragma unroll
                for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
                if (lane == 0) {
                    s_ts[hh].y = fmaf(s_ts[hh].y, factor, z);
                    s_ts[hh].x = peak;
                    shrink[hh] = factor;
                }
            }
#endif
        }
        __syncthreads();

#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            if (shrink[hh] != 1.f) {
                acc[hh][0] *= shrink[hh];
                acc[hh][1] *= shrink[hh];
            }
        }
#pragma unroll 1
        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            {
                const int sub = tid & 7, i0 = tid >> 3;
                const int kvh = sa.kv_heads, kh_l = sa.kh;
                const auto* sel_p = reinterpret_cast<const int32_t*>(static_cast<size_t>(sa.sel_ids));
                if (i0 < scnt) {
                    const int64_t p0 = Selected ? int64_t(sel_p[base + sub_off + i0]) : int64_t(ov_ring_phys(int64_t(sa.lo) + base + sub_off + i0, sa.ring));
                    const bool ok0 = !Selected || p0 >= 0;
                    const size_t row0 = ok0 ? size_t(p0) * kvh + kh_l : 0;
                    const auto* value = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.vc));
                    sk[i0][sub] = ok0 ? value[row0 * 8 + sub] : uint4{};
                }
                if (tid < scnt) {
                    const int64_t vp = Selected ? int64_t(sel_p[base + sub_off + tid]) : int64_t(ov_ring_phys(int64_t(sa.lo) + base + sub_off + tid, sa.ring));
                    if (!Selected || vp >= 0) {
                        const auto* vsp = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.vs)) +
                                          (size_t(vp) * kvh + kh_l) * 2;
                        sks[tid][0] = __half2float(__ushort_as_half(vsp[0]));
                        sks[tid][1] = __half2float(__ushort_as_half(vsp[1]));
                    } else {
                        sks[tid][0] = 0.f;
                        sks[tid][1] = 0.f;
                    }
                }
            }
            __syncthreads();

            if (scnt > 0) {
                const uint32_t* sk_v32 = reinterpret_cast<const uint32_t*>(sk);
#pragma unroll 1
                for (int j = 0; j < scnt; ++j) {
                    const unsigned word = sk_v32[j * 32 + (tid >> 2)];
                    const float norm = sks[j][tid >> 6];
                    const unsigned byte = word >> ((tid & 3) * 8);
                    const float lo = float(ov_s4_unpack_nib(byte)) * norm;
                    const float hi = float(ov_s4_unpack_nib(byte >> 4)) * norm;
                    const float4* wp = reinterpret_cast<const float4*>(weights[sub_off + j]);
                    ov_saw_accum_hot_v8_f4(acc, wp, lo, hi);
                }
            }
            __syncthreads();
        }
    }

    {
        const int lane = tid & 31, wave = tid >> 5;
        const int kh_e = sa.kh, main_h = sa.main_heads, stride_e = sa.stride, split_e = sa.split;
        float* rec_e = reinterpret_cast<float*>(static_cast<size_t>(sa.rec));
        float* tail_e = reinterpret_cast<float*>(static_cast<size_t>(sa.tail));
        const auto record = [&](int hh) {
            const int head = kh_e * 8 + hh;
            return (head < main_h ? rec_e + size_t(head) * stride_e :
                    tail_e + size_t(head - main_h) * stride_e) + split_e * kRecord;
        };
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float* hdr = record(wave * 2 + j);
                hdr[0] = s_ts[wave * 2 + j].x;
                hdr[1] = s_ts[wave * 2 + j].y;
            }
        }
#pragma unroll
        for (int hh = 0; hh < 8; ++hh)
            reinterpret_cast<float2*>(record(hh) + 2)[tid] = make_float2(acc[hh][0], acc[hh][1]);
    }
}

__device__ __forceinline__ void ov_saw_accum_v4_4h(
    float (&acc)[4][2], const float4& w, float lo, float hi) {
    acc[0][0] = fmaf(w.x, lo, acc[0][0]);
    acc[0][1] = fmaf(w.x, hi, acc[0][1]);
    acc[1][0] = fmaf(w.y, lo, acc[1][0]);
    acc[1][1] = fmaf(w.y, hi, acc[1][1]);
    acc[2][0] = fmaf(w.z, lo, acc[2][0]);
    acc[2][1] = fmaf(w.z, hi, acc[2][1]);
    acc[3][0] = fmaf(w.w, lo, acc[3][0]);
    acc[3][1] = fmaf(w.w, hi, acc[3][1]);
}

// Wave CDM-9D: 256T dual-group (vg=tid>>7, t128=tid&127) <=64 VGPR QSA scan for mp_21.
// Preserves exact Tile=32 / SubTile=8 (0-ULP bit-identical to 128T ov_saw_regq_scan),
// 1x KV reads (vg==0 loads), 2-key parallel vectorized K-dot (even/odd keys),
// 1-warp-per-head scalar softmax (top, sum), and 2-group split V-accum (acc[4][2] + ov_saw_accum_v4_4h).
// Raw static SMEM = 2,272 B (<= 2,500 B budget -> ~2,804 B ELF <= 3,072 B 4-Cluster cliff), 0 atomics, 0 qr[4].
template<bool Selected = false>
__device__ __forceinline__ void ov_saw_regq_scan_256t_dual(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs, float* __restrict__ rec, int kv_heads,
    int64_t pos, int room, int delta, float scale, int splits, int stride, int kh, int split,
    float* tail = nullptr, int main_heads = INT_MAX, const int32_t* __restrict__ sel_ids = nullptr,
    int window = 0, int ring = 0) {
    constexpr int Tile = 32;
    constexpr int SubTile = 8;
    alignas(16) __shared__ uint4 sk[SubTile][8];   // 1,024 B
    __shared__ float sks[SubTile][2];              //    64 B
    alignas(16) __shared__ float weights[Tile][8]; // 1,024 B
    __shared__ float shrink[8];                    //    32 B
    __shared__ uint8_t valid[Tile];                //    32 B
    __shared__ struct {
        uintptr_t query, kc, ks, vc, vs, rec, tail, sel_ids;
        int begin, end, kv_heads, kh, split, stride, main_heads, lo, ring;
        float scale;
    } s_args;                                      //   104 B -> 2,280 B raw SMEM

    const int tid = int(threadIdx.x);
    const int vg = tid >> 7;
    const int t128 = tid & 127;

    if (tid == 0) {
        int64_t lo64 = 0;
        int n = 0;
        if constexpr (Selected) {
            n = room > 0 ? room : 0;
        } else {
            ov_visible_window(pos, delta, room, window, ring, &lo64, &n);
        }
        const int tiles = n > 0 ? (n - 1) / Tile + 1 : 0;
        const int first = int(int64_t(tiles) * split / splits);
        const int last = int(int64_t(tiles) * (split + 1) / splits);
        s_args.query = reinterpret_cast<uintptr_t>(query);
        s_args.kc = reinterpret_cast<uintptr_t>(kc);
        s_args.ks = reinterpret_cast<uintptr_t>(ks);
        s_args.vc = reinterpret_cast<uintptr_t>(vc);
        s_args.vs = reinterpret_cast<uintptr_t>(vs);
        s_args.rec = reinterpret_cast<uintptr_t>(rec);
        s_args.tail = reinterpret_cast<uintptr_t>(tail);
        s_args.sel_ids = reinterpret_cast<uintptr_t>(sel_ids);
        s_args.begin = first * Tile;
        s_args.end = min(n, last * Tile);
        s_args.kv_heads = kv_heads;
        s_args.kh = kh;
        s_args.split = split;
        s_args.stride = stride;
        s_args.main_heads = main_heads;
        s_args.lo = int(lo64);
        s_args.ring = ring;
        s_args.scale = scale;
    }
    __syncthreads();
    const volatile auto& sa = s_args;

    float acc[4][2]{};
    float top = -INFINITY;
    float sum = 0.0f;

#pragma unroll 1
    for (int base = sa.begin; base < sa.end; base += Tile) {
        const int count = min(Tile, sa.end - base);
#pragma unroll 1
        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            {
                const int kvh = sa.kv_heads;
                const int kh_l = sa.kh;
                const auto* sel_p = reinterpret_cast<const int32_t*>(uintptr_t(sa.sel_ids));
                const int sub = t128 & 7;
                const int i0 = t128 >> 3;
                if (vg == 0 && i0 < scnt) {
                    const int64_t p0 = Selected ? int64_t(sel_p[base + sub_off + i0]) : int64_t(ov_ring_phys(int64_t(sa.lo) + base + sub_off + i0, sa.ring));
                    const bool ok0 = !Selected || p0 >= 0;
                    const size_t row0 = ok0 ? size_t(p0) * kvh + kh_l : 0;
                    const auto* key = reinterpret_cast<const uint4*>(uintptr_t(sa.kc));
                    sk[i0][sub] = ok0 ? key[row0 * 8 + sub] : uint4{};
                }
                if (tid < scnt) {
                    const int64_t kp = Selected ? int64_t(sel_p[base + sub_off + tid]) : int64_t(ov_ring_phys(int64_t(sa.lo) + base + sub_off + tid, sa.ring));
                    const bool ok = !Selected || kp >= 0;
                    valid[sub_off + tid] = ok ? 1u : 0u;
                    if (ok) {
                        const auto* ksp = reinterpret_cast<const uint16_t*>(uintptr_t(sa.ks)) + (size_t(kp) * kvh + kh_l) * 2;
                        sks[tid][0] = __half2float(__ushort_as_half(ksp[0]));
                        sks[tid][1] = __half2float(__ushort_as_half(ksp[1]));
                    } else {
                        sks[tid][0] = 0.f;
                        sks[tid][1] = 0.f;
                    }
                }
            }
            __syncthreads();

            {
                const int h = t128 >> 4;
                const int l16 = t128 & 15;
                const float4* qh = reinterpret_cast<const float4*>(uintptr_t(sa.query)) + (sa.kh * 8 + h) * 64 + l16 * 4;
                const uint32_t* sk_u32 = reinterpret_cast<const uint32_t*>(sk);
                float ds[4] = {0.f, 0.f, 0.f, 0.f};
                {
                    const float sc_l = sa.scale;
                    int qz = 0;
                    asm volatile("" : "+R"(qz) :: "memory");
                    float4 q0 = qh[qz + 0];
                    float4 q1 = qh[qz + 1];
                    q0.x *= sc_l; q0.y *= sc_l; q0.z *= sc_l; q0.w *= sc_l;
                    q1.x *= sc_l; q1.y *= sc_l; q1.z *= sc_l; q1.w *= sc_l;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int i = k * 2 + vg;
                        if (i < scnt && (!Selected || valid[sub_off + i]))
                            ds[k] = ov_saw_dot_s4_f4_half(sk_u32[i * 32 + l16 * 2], q0, q1, 0.f);
                    }
                }
                {
                    const float sc_l = sa.scale;
                    int qz = 0;
                    asm volatile("" : "+R"(qz) :: "memory");
                    float4 q2 = qh[qz + 2];
                    float4 q3 = qh[qz + 3];
                    q2.x *= sc_l; q2.y *= sc_l; q2.z *= sc_l; q2.w *= sc_l;
                    q3.x *= sc_l; q3.y *= sc_l; q3.z *= sc_l; q3.w *= sc_l;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int i = k * 2 + vg;
                        if (i < scnt) {
                            const int idx = sub_off + i;
                            if (Selected && !valid[idx]) {
                                if (l16 == 0) weights[idx][h] = -INFINITY;
                            } else {
                                float d = ov_saw_dot_s4_f4_half(sk_u32[i * 32 + l16 * 2 + 1], q2, q3, ds[k]) * sks[i][l16 >> 3];
#pragma unroll
                                for (int off = 8; off; off >>= 1) d += __shfl_xor(d, off, 16);
                                if (l16 == 0) weights[idx][h] = d;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Exact Tile=32 online softmax: 8 warps = 8 Q-heads in parallel (1 scalar top/sum per thread).
        {
            const int wave = tid >> 5;
            const int lane = tid & 31;
            const float dot = lane < count ? weights[lane][wave] : -INFINITY;
            float peak = fmaxf(top, dot);
#pragma unroll
            for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
            const float factor = peak == -INFINITY ? 1.f : expf(top - peak);
            float z = peak == -INFINITY ? 0.f : expf(dot - peak);
            weights[lane][wave] = z;
#pragma unroll
            for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
            sum = fmaf(sum, factor, z);
            top = peak;
            if (lane == 0) shrink[wave] = factor;
        }
        __syncthreads();

        {
            const int h_base = vg * 4;
#pragma unroll
            for (int hh = 0; hh < 4; ++hh) {
                const float sf = shrink[h_base + hh];
                if (sf != 1.f) {
                    acc[hh][0] *= sf;
                    acc[hh][1] *= sf;
                }
            }
        }
#pragma unroll 1
        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            {
                const int kvh = sa.kv_heads;
                const int kh_l = sa.kh;
                const auto* sel_p = reinterpret_cast<const int32_t*>(uintptr_t(sa.sel_ids));
                const int sub = t128 & 7;
                const int i0 = t128 >> 3;
                if (vg == 0 && i0 < scnt) {
                    const int64_t p0 = Selected ? int64_t(sel_p[base + sub_off + i0]) : int64_t(ov_ring_phys(int64_t(sa.lo) + base + sub_off + i0, sa.ring));
                    const bool ok0 = !Selected || p0 >= 0;
                    const size_t row0 = ok0 ? size_t(p0) * kvh + kh_l : 0;
                    const auto* value = reinterpret_cast<const uint4*>(uintptr_t(sa.vc));
                    sk[i0][sub] = ok0 ? value[row0 * 8 + sub] : uint4{};
                }
                if (tid < scnt) {
                    const int64_t vp = Selected ? int64_t(sel_p[base + sub_off + tid]) : int64_t(ov_ring_phys(int64_t(sa.lo) + base + sub_off + tid, sa.ring));
                    if (!Selected || vp >= 0) {
                        const auto* vsp = reinterpret_cast<const uint16_t*>(uintptr_t(sa.vs)) + (size_t(vp) * kvh + kh_l) * 2;
                        sks[tid][0] = __half2float(__ushort_as_half(vsp[0]));
                        sks[tid][1] = __half2float(__ushort_as_half(vsp[1]));
                    } else {
                        sks[tid][0] = 0.f;
                        sks[tid][1] = 0.f;
                    }
                }
            }
            __syncthreads();

            const uint32_t* sk_v32 = reinterpret_cast<const uint32_t*>(sk);
#pragma unroll 1
            for (int j = 0; j < scnt; ++j) {
                const unsigned word = sk_v32[j * 32 + (t128 >> 2)];
                const float norm = sks[j][t128 >> 6];
                const unsigned byte = word >> ((t128 & 3) * 8);
                const float lo = float(ov_s4_unpack_nib(byte)) * norm;
                const float hi = float(ov_s4_unpack_nib(byte >> 4)) * norm;
                const float4 w4 = reinterpret_cast<const float4*>(weights[sub_off + j])[vg];
                ov_saw_accum_v4_4h(acc, w4, lo, hi);
            }
            __syncthreads();
        }
    }

    asm volatile("" ::: "memory");
    const int kh_e = sa.kh;
    const int stride_e = sa.stride;
    const int split_e = sa.split;
    const int main_e = sa.main_heads;
    float* rec_e = reinterpret_cast<float*>(uintptr_t(sa.rec));
    float* tail_e = reinterpret_cast<float*>(uintptr_t(sa.tail));
    const auto record = [&](int hh) {
        const int head = kh_e * 8 + hh;
        return (head < main_e ? rec_e + size_t(head) * stride_e :
                tail_e + size_t(head - main_e) * stride_e) + split_e * kRecord;
    };
    if ((tid & 31) == 0) {
        float* hdr = record(tid >> 5);
        hdr[0] = top;
        hdr[1] = sum;
    }
    const int h_base = vg * 4;
#pragma unroll
    for (int hh = 0; hh < 4; ++hh)
        reinterpret_cast<float2*>(record(h_base + hh) + 2)[t128] = make_float2(acc[hh][0], acc[hh][1]);
}

#endif
