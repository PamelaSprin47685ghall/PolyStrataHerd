#if defined(__MUSA_BUILD__)
__device__ __forceinline__ uint32_t ov_pack_f16x2(float a, float b) {
    const uint32_t lo = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(a)));
    const uint32_t hi = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(b)));
    return lo | (hi << 16);
}

__device__ __forceinline__ uint4 ov_load_selected_hot_row(
    int64_t p, int64_t sel_cold_end,
    const uint32_t* __restrict__ saw_u32, const uint16_t* __restrict__ saw_scales,
    const uint4* __restrict__ hot_u4, int kv_heads, int kh, int lane) {
    if (p < 0) return make_uint4(0u, 0u, 0u, 0u);
    if (p >= sel_cold_end) {
        const size_t hrow = size_t(p & 127) * size_t(kv_heads) + size_t(kh);
        return hot_u4[hrow * 32u + size_t(lane)];
    }
    const size_t srow = size_t(p) * size_t(kv_heads) + size_t(kh);
    const uint32_t w = saw_u32[srow * 32u + size_t(lane)];
    const float sc = __half2float(__ushort_as_half(saw_scales[srow * 2u + size_t(lane >> 4)]));
    const uint32_t u0 = ov_pack_f16x2(float(ov_s4_unpack_nib(w))       * sc,
                                      float(ov_s4_unpack_nib(w >> 4))  * sc);
    const uint32_t u1 = ov_pack_f16x2(float(ov_s4_unpack_nib(w >> 8))  * sc,
                                      float(ov_s4_unpack_nib(w >> 12)) * sc);
    const uint32_t u2 = ov_pack_f16x2(float(ov_s4_unpack_nib(w >> 16)) * sc,
                                      float(ov_s4_unpack_nib(w >> 20)) * sc);
    const uint32_t u3 = ov_pack_f16x2(float(ov_s4_unpack_nib(w >> 24)) * sc,
                                      float(ov_s4_unpack_nib(w >> 28)) * sc);
    return make_uint4(u0, u1, u2, u3);
}

static constexpr int kMusaQsaFuseMaxSplits = 16;
static constexpr int kMusaQsaDoneMaxSlots = 64;
static constexpr int kMusaQsaDoneStride = 16;  // 16 x uint32_t = 64 B per slot (cache-line isolated)

__device__ __forceinline__ float* ov_saw_record(float* rec, int kh, int hh, int stride, int split) {
    return rec + size_t(kh * 8 + hh) * size_t(stride) + size_t(split) * size_t(kRecord);
}

__device__ __forceinline__ void ov_saw_wht128_store(
    float (&x)[4], float denom, float* __restrict__ out, int head, int group, int lane) {
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = ov_signed(x[j], ov_sign2, j * 32 + lane);
    ov_wht128_wave(x, lane);
    float* dst = out + size_t(head) * 256u + size_t(group) * 128u + size_t(lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j * 32] = ov_signed(x[j] * denom, ov_sign1, j * 32 + lane);
}

#if defined(__MUSA_BUILD__)
// Wave X2 (CF-06): 0-shfl 128T ping-pong SMEM WHT128 epilogue (2x 128-dim groups, 0-ULP).
// Caller writes ov_signed(raw, ov_sign2, dim & 127) into buf[0][0..255] and executes __syncthreads().
__device__ __forceinline__ void ov_saw_wht128_store_smem_128t(
    float (*buf)[256], float denom, float* __restrict__ out, int head, int tid) {
    const float2 res = herd::musa_reduce::wht128_smem_pingpong_2x128(buf, tid);
    float* dst = out + size_t(head) * 256u;
    dst[tid]       = ov_signed(res.x * denom, ov_sign1, tid);
    dst[128 + tid] = ov_signed(res.y * denom, ov_sign1, tid);
}

// Convergent 0-shfl WHT128 epilogue for Parts==1 (safe for both 64T and 128T launches;
// every __syncthreads() stays strictly outside `if (tid < 64)`).
__device__ __forceinline__ void ov_saw_wht128_store_smem_64t(
    float (*buf)[256], float denom, float* __restrict__ out, int head, int tid) {
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        const int st = 1 << s;
        const int src_i = s & 1;
        const int dst_i = src_i ^ 1;
        if (tid < 64) {
            const int l0 = tid;
            const int l1 = tid + 64;
            const float a0 = buf[src_i][l0], p0 = buf[src_i][l0 ^ st];
            buf[dst_i][l0] = (l0 & st) ? (p0 - a0) : (a0 + p0);
            const float a1 = buf[src_i][l1], p1 = buf[src_i][l1 ^ st];
            buf[dst_i][l1] = (l1 & st) ? (p1 - a1) : (a1 + p1);
            const float b0 = buf[src_i][128 + l0], q0 = buf[src_i][128 + (l0 ^ st)];
            buf[dst_i][128 + l0] = (l0 & st) ? (q0 - b0) : (b0 + q0);
            const float b1 = buf[src_i][128 + l1], q1 = buf[src_i][128 + (l1 ^ st)];
            buf[dst_i][128 + l1] = (l1 & st) ? (q1 - b1) : (b1 + q1);
        }
        __syncthreads();
    }
    if (tid < 64) {
        const int l0 = tid;
        const int l1 = tid + 64;
        float* dst = out + size_t(head) * 256u;
        const float x0 = buf[0][l0], x1 = buf[0][l1];
        dst[l0] = ov_signed((x0 + x1) * denom, ov_sign1, l0);
        dst[l1] = ov_signed((x0 - x1) * denom, ov_sign1, l1);
        const float y0 = buf[0][128 + l0], y1 = buf[0][128 + l1];
        dst[128 + l0] = ov_signed((y0 + y1) * denom, ov_sign1, l0);
        dst[128 + l1] = ov_signed((y0 - y1) * denom, ov_sign1, l1);
    }
}
#endif

__device__ __forceinline__ float ov_saw_dot_f16x8(
    uint4 k, const float4& qa, const float4& qb, float d) {
    d = fmaf(__half2float(__ushort_as_half(k.x & 0xffffu)), qa.x, d);
    d = fmaf(__half2float(__ushort_as_half(k.x >> 16)),     qa.y, d);
    d = fmaf(__half2float(__ushort_as_half(k.y & 0xffffu)), qa.z, d);
    d = fmaf(__half2float(__ushort_as_half(k.y >> 16)),     qa.w, d);
    d = fmaf(__half2float(__ushort_as_half(k.z & 0xffffu)), qb.x, d);
    d = fmaf(__half2float(__ushort_as_half(k.z >> 16)),     qb.y, d);
    d = fmaf(__half2float(__ushort_as_half(k.w & 0xffffu)), qb.z, d);
    d = fmaf(__half2float(__ushort_as_half(k.w >> 16)),     qb.w, d);
    return d;
}

// Wave K (Black Magic 2) + Wave L4D-QSA + Wave M3 (O-04 + 3 KiB SMEM cliff):
// Zero-extra-SMEM dual-speed SAW4 + H128-FP16 hot-tail scan with empty-split 64B fast exit,
// splits==1 direct WHT128 write (0 score_ / 0 atomics), and Spin-Free Last-Arriver fused merge
// (2 <= splits <= 16, all-128T SLC release/acquire fence + immediate self-reset + non-volatile loads).
// On MUSA (mp_21), Tile=16 & HotTile=4 + union(sk, fuse) shrink QrSmem=false SMEM from 5,688 B -> ~2,796 B
// (<= 3,072 B 4-Cluster cliff -> full 32/32 CTA concurrency), while reusing smem_u.sk (2048 B on MUSA,
// 4096 B non-MUSA) as sh_hot[HotTile][32], smem_v[2][256] (2048 B), and smem_u.fuse (136 B).
// - !Selected: disjoint two-segment loop [begin, min(end, cold_end)) SAW4 + [max(begin, cold_end), end) FP16
//   where cold_end = n & ~63 (a multiple of Tile in {16, 32}) -> 0 branches inside inner loops!
// - Selected: HotTile in {4, 8} loop reading hot FP16 for p >= sel_cold_end and SAW4 for p < sel_cold_end.
// Wave M4-A: 3-state compile-time FuseMode separates splits==1 direct epilogue (kDirectSplit1,
// strictly 0 atomicAdd / 0 __musa_barrier_slc) from the multi-split two-stage merge
// (kFusedMulti: scan writes rec like kSplit, a separate merge kernel combines them)
// so short-context default QSA never triggers mp_21's Static Global-Atomic ~3.65x Degrade Law!
enum class QsaFuseMode : int {
    kSplit = 0,
    kDirectSplit1 = 1,
    kFusedMulti = 2,
};

template<bool Enable>
struct OvSmemSqStorage {
    __device__ __forceinline__ float* row(int) { return nullptr; }
};
template<>
struct OvSmemSqStorage<true> {
    alignas(16) float data[8][256];
    __device__ __forceinline__ float* row(int h) { return data[h]; }
};

// Split tiles proportionally. The launch uses 1..256 splits and 0 <= split < splits.
template<int Tile>
__device__ __forceinline__ void ov_saw_split_range(int n, int split, int splits, int& begin, int& end) {
    if (n <= 0) {
        begin = 0;
        end = 0;
        return;
    }
    if (splits == 1) {
        begin = 0;
        end = n;
        return;
    }
    const int tiles = (n - 1) / Tile + 1;
    int first, last;
    if (Tile >= 16 && splits == 16) {
        // At most (2^27) * 16; the product fits in uint32_t.
        first = int((uint32_t(tiles) * uint32_t(split)) >> 4);
        last = int((uint32_t(tiles) * uint32_t(split + 1)) >> 4);
    } else {
        // Divide before multiplying. The remainder product is at most 255 * 255.
        const int q = tiles / splits;
        const int r = tiles - q * splits;
        const int p = r * split;
        const int u = p / splits;
        first = q * split + u;
        last = first + q + (p - u * splits + r >= splits ? 1 : 0);
    }
    begin = first < tiles ? first * Tile : n;
    end = last < tiles ? last * Tile : n;
}

template<bool Selected = false, QsaFuseMode FuseMode = QsaFuseMode::kSplit, bool QrSmem = false,
         bool ColdDp4a = false, int Phase = 0, bool Cold16Fast = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs,
    const uint16_t* __restrict__ hot_k, const uint16_t* __restrict__ hot_v,
    float* __restrict__ rec, int kv_heads,
    int64_t pos, int room, int delta, float scale, int splits, int stride, int kh, int split,
    int64_t sel_cold_end = 0, const int32_t* __restrict__ sel_ids = nullptr,
    float* __restrict__ out = nullptr, uint32_t* __restrict__ done_cnt = nullptr,
    int slot = 0) {
#if defined(__MUSA_BUILD__)
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
#else
    constexpr int Tile = 32;
    constexpr int HotTile = 8;
#endif
    constexpr int SubTile = HotTile * 2;
    static_assert(Tile == 16 || Tile == 32, "ov_saw_regq_hottail_scan requires Tile in {16, 32}");
    static_assert(HotTile == 4 || HotTile == 8, "ov_saw_regq_hottail_scan requires HotTile in {4, 8}");
    static_assert(SubTile <= 16 && (Tile % SubTile) == 0, "ov_saw_regq_hottail_scan SubTile must divide Tile");
    static_assert(HotTile <= Tile, "HotTile must not exceed Tile");
    // Wave M8-B1: Disjoint-phase SMEM union keeps static SMEM at 2,228 B on mp_21
    // (ELF SMEM ~2,748 B <= 3,072 B 4-Cluster cliff vs old 3,328 B / 3,204 B) while
    // preserving exact Tile=16 cold softmax & HotTile=4 hot softmax (strict 0-ULP!).
    // Wave N2: cold.sk_ksum (+64 B -> 1,664 B) stays strictly inside union size 2,192 B (0 extra SMEM!).
    alignas(16) __shared__ union {
        uint4 sk[HotTile * 32];        // 2,048 B alias for kDirectSplit1 smem_v[2][256] (0 extra SMEM)
        struct {
            uint4 sk[HotTile * 2][8];      // MUSA: 1,024 B (SubTile=8)
            float sks[HotTile * 2][2];     // MUSA:    64 B
            uint32_t sk_ksum[HotTile * 2][2]; // MUSA: 64 B (ColdDp4a shared 128-dim ksum)
            float weights[Tile][8];        // MUSA:   512 B
#if defined(__MUSA_BUILD__)
            alignas(16) float red2[128];   // MUSA:   512 B -> 2,176 B total (<= 2,192 B union, +0 B SMEM!)
#endif
        } cold;
        struct {
            uint4 sh[HotTile * 32];    // MUSA: 2,048 B
            float weights[HotTile][8]; // MUSA:   128 B
            uint8_t valid[HotTile];    // MUSA:     4 B -> 2,180 B (aligned 2,192 B)
        } hot;
        struct {
            float fac[2][kMusaQsaFuseMaxSplits];
            float denom[2];
        } fuse;
    } smem_u;
    static_assert(sizeof(smem_u.sk) >= 2u * 256u * sizeof(float),
                  "smem_u.sk must hold splits==1 smem_v[2][256] (2048 B)");
    static_assert(sizeof(smem_u.hot.sh) >= size_t(HotTile) * 256u * sizeof(uint16_t),
                  "smem_u.hot.sh must hold HotTile x 256 FP16 rows");
    static_assert(sizeof(smem_u) >= sizeof(smem_u.fuse),
                  "smem_u must cover fused merge scratch without growing SMEM");
    __shared__ float shrink[8];
    __shared__ float2 s_ts[8];
    __shared__ OvSmemSqStorage<QrSmem> sq;
    __shared__ int s_is_last;
    __shared__ struct {
        uint64_t kc;
        uint64_t ks;
        uint64_t vc;
        uint64_t vs;
        uint64_t hot_k;
        uint64_t hot_v;
        uint64_t rec;
        uint64_t out;
        uint64_t sel_ids;
        int64_t sel_cold_end;
        int end;
        int cold_hi;
        int hot_lo;
        int stride;
        uint16_t kv_heads;
        uint16_t kh;
        uint16_t split;
#if defined(__MUSA_BUILD__)
        alignas(16) float red[128]; // 512 B (0-shfl 16-lane K-dot scratch; offset by -512 B implicit shfl SMEM)
#endif
    } s_args;
    // s_args park 硬门: QrSmem=false 时本扫描体静态 SMEM 合计必须 <= 3072B
    // (mp_21 4-Cluster cliff)。QrSmem=true 时 OvSmemSqStorage 的 sq=8192B 已知超限,
    // 属既有 opt-in 路径而非本改动引入, 故断言仅在 !QrSmem 下生效; 不改 sq 存储、
    // 不关默认 QrSmem。query/scale 不再停放进 s_args(见 qh 构造处): 停放使
    // 指针退化 addrspace(0) 并破坏 uniform shared-reg, 触发 LICM 膨胀至
    // 124 VGPR 溢栈; 直接取 kernel 参数后 SMEM 反降 16B, 合计仍 <= 3072B。
    if constexpr (!QrSmem) {
        static_assert(sizeof(smem_u) + sizeof(shrink) + sizeof(s_ts) + sizeof(sq) + sizeof(s_is_last) + sizeof(s_args) <= 3072u,
                      "ov_saw_regq_hottail_scan static SMEM exceeds 3072B 4-Cluster cliff (!QrSmem)");
    }

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int n = Selected ? (room > 0 ? room : 0) : int(ov_visible(pos, delta, room));

    int begin, end;
    ov_saw_split_range<Selected ? HotTile : Tile>(n, split, splits, begin, end);

    // Wave L4D-QSA: empty-split 64B fast path (skips query load and 8,192 B acc write).
    // kSplit and kFusedMulti both publish the (-INF, 0) header here; the latter is merged
    // by the separate ov_saw_skinny_fuse_merge kernel(s), never by an in-scan last-arriver.
    // For split cold/hot (Phase 1 / Phase 2): Phase 1 skips empty splits cleanly and Phase 2 publishes
    // the (-INF, 0) headers, matching unsplit Phase 0 bit-for-bit.
    if constexpr (!Selected && Phase == 1) {
        if (begin >= end) return;
    }
    if constexpr (!Selected && Phase != 1) {
        if (begin >= end) {
            if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {
                const float2 z2 = make_float2(0.0f, 0.0f);
#pragma unroll
                for (int hh = 0; hh < 8; ++hh) {
                    reinterpret_cast<float2*>(out + size_t(kh * 8 + hh) * 256u)[tid] = z2;
                }
                return;
            }
            if (tid < 8) {
                float* hdr = ov_saw_record(rec, kh, tid, stride, split);
                hdr[0] = -INFINITY;
                hdr[1] = 0.0f;
            }
            (void)done_cnt;  // Two-stage merge is stream-ordered; no scan-side arrival.
            return;
        }
    }

    if (Selected || begin < end) {
        if (tid == 0) {
            const int cold_end = n & ~63;
            s_args.kc = reinterpret_cast<uint64_t>(kc);
            s_args.ks = reinterpret_cast<uint64_t>(ks);
            s_args.vc = reinterpret_cast<uint64_t>(vc);
            s_args.vs = reinterpret_cast<uint64_t>(vs);
            s_args.hot_k = reinterpret_cast<uint64_t>(hot_k);
            s_args.hot_v = reinterpret_cast<uint64_t>(hot_v);
            s_args.rec = reinterpret_cast<uint64_t>(rec);
            s_args.out = reinterpret_cast<uint64_t>(out);
            s_args.sel_ids = reinterpret_cast<uint64_t>(sel_ids);
            s_args.sel_cold_end = sel_cold_end;
            s_args.end = end;
            s_args.cold_hi = min(end, cold_end);
            s_args.hot_lo = max(begin, cold_end);
            s_args.stride = stride;
            s_args.kv_heads = uint16_t(kv_heads);
            s_args.kh = uint16_t(kh);
            s_args.split = uint16_t(split);
        }
        __syncthreads();
        // On-chip __shared__ s_args read barrier (blocks LLVM LICM into live VGPRs;
        // never applied to global rec/vrec so kFusedMulti has zero SLC flushinv tax).
        const __volatile__ auto& sa = s_args;

#if defined(__MUSA_BUILD__)
        constexpr bool kUseColdDp4a = ColdDp4a && (!Selected || Cold16Fast) && !QrSmem;
#else
        constexpr bool kUseColdDp4a = false;
#endif
        // query/scale 直接取 kernel 参数(不经 s_args 停放): 停放为 uint64_t
        // 并 inttoptr 还原会丢失 addrspace(1) 与 uniform shared-reg 属性, 触发
        // LICM 膨胀至 124 VGPR 溢栈; 参数指针可保持 uniform, kh 用参数值。
        const float4* qh = reinterpret_cast<const float4*>(query) + (kh * 8 + (tid >> 4)) * 64 + (tid & 15) * 4;
        if constexpr (!kUseColdDp4a && QrSmem) {
            float4* sq_dst = reinterpret_cast<float4*>(sq.row(tid >> 4)) + (tid & 15) * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sq_dst[j] = ov_saw_q4_scaled(qh, scale, j);
            }
        }

        float acc[8][2]{};
        if (tid < 8) { s_ts[tid].x = -INFINITY; s_ts[tid].y = 0.0f; }
        __syncthreads();

        if constexpr (!Selected) {
            // Phase 2 (HotOnly): reload (top,sum,acc) written by the cold phase
            // into the same rec slots (byte-identical continuation of the
            // online-softmax state; the split point is cold_end exactly as in
            // the unsplit scan). Every lane in wave w owns heads (w*2 + 0, w*2 + 1).
            if constexpr (Phase == 2) {
                if (lane == 0) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float* hdr = ov_saw_record(rec, kh, wave * 2 + j, stride, split);
                        s_ts[wave * 2 + j].x = hdr[0];
                        s_ts[wave * 2 + j].y = hdr[1];
                    }
                }
                // acc[hh] is distributed across threads; reload this thread's float2 lanes.
#pragma unroll
                for (int hh = 0; hh < 8; ++hh) {
                    const float2 v = reinterpret_cast<const float2*>(ov_saw_record(rec, kh, hh, stride, split) + 2)[tid];
                    acc[hh][0] = v.x; acc[hh][1] = v.y;
                }
                __syncthreads();
            }

            // Segment 1: Cold SAW4 [begin, cold_hi) — 2x8-row SubTile streaming preserves exact Tile=16 softmax.
            if constexpr (Phase != 2) {
            const int cold_hi = sa.cold_hi;
            if (begin < cold_hi) {
#if defined(__MUSA_BUILD__)
                OvSawQ16 q16{};
                if constexpr (kUseColdDp4a) {
                    q16 = ov_saw_quant_q128_u16_pair_smem(qh, scale, s_args.red, tid);
                }
#endif
#pragma unroll 1
                for (int base = begin; base < cold_hi; base += Tile) {
                    const int count = min(Tile, cold_hi - base);
#pragma unroll 1
                    for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
                        const int scnt = min(SubTile, count - sub_off);
                        {
                            const int sub = tid & 7, i0 = tid >> 3;
                            const int kvh = sa.kv_heads, kh_l = sa.kh;
#if defined(__MUSA_BUILD__)
                            uint32_t ksum_part = 0u;
#endif
                            if (i0 < scnt) {
                                const size_t row0 = size_t(base + sub_off + i0) * kvh + kh_l;
                                const auto* key = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.kc));
                                uint4 kv = key[row0 * 8 + sub];
#if defined(__MUSA_BUILD__)
                                if constexpr (kUseColdDp4a) {
                                    ksum_part = ov_saw_xor_and_sum_u4(kv);
                                }
#endif
                                smem_u.cold.sk[i0][sub] = kv;
                            }
#if defined(__MUSA_BUILD__)
                            if constexpr (kUseColdDp4a) {
                                // Wave X3.5 (CF-06): 0-shfl 4-lane ksum reduction via idle s_args.red (eliminates last LOCK & -512 B SMEM).
                                reinterpret_cast<uint32_t*>(s_args.red)[tid] = ksum_part;
                                __syncthreads();
                                if (i0 < scnt && (sub & 3) == 0) {
                                    const uint32_t* kr = reinterpret_cast<const uint32_t*>(s_args.red);
                                    smem_u.cold.sk_ksum[i0][sub >> 2] = (kr[tid] + kr[tid + 1]) + (kr[tid + 2] + kr[tid + 3]);
                                }
                            }
#endif
                            if (tid < scnt) {
                                const auto* ksp = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.ks)) +
                                                  (size_t(base + sub_off + tid) * kvh + kh_l) * 2;
                                smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(ksp[0]));
                                smem_u.cold.sks[tid][1] = __half2float(__ushort_as_half(ksp[1]));
                            }
                        }
                        __syncthreads();

                        const uint2* sk_u64 = reinterpret_cast<const uint2*>(smem_u.cold.sk);
                        if (scnt > 0) {
                            const int h = tid >> 4, l16 = tid & 15, half_id = l16 >> 3;
#if defined(__MUSA_BUILD__)
                            if constexpr (kUseColdDp4a) {
#pragma unroll 1
                                for (int i = 0; i < scnt; ++i) {
                                    const uint2 w01 = sk_u64[i * 16 + l16];
                                    const float d = ov_saw_dot_u4_dp4a_half_smem(
                                        w01.x, w01.y, q16, smem_u.cold.sk_ksum[i][half_id], smem_u.cold.sks[i][half_id], s_args.red, tid);
                                    if (l16 == 0) smem_u.cold.weights[sub_off + i][h] = d;
                                }
                            } else
#endif
                            {
#if defined(__MUSA_BUILD__)
                                // Wave X2-B2: 2-Key K-dot batching using free smem_u.cold.red2 (+0 B SMEM, halves barriers!).
#pragma unroll 1
                                for (int i = 0; i < scnt; i += 2) {
                                    {
                                        const uint2 w01 = sk_u64[i * 16 + l16];
                                        const float sk_s = smem_u.cold.sks[i][half_id];
                                        float d = 0.f;
                                        if constexpr (QrSmem) {
                                            const float4* sq_h = reinterpret_cast<const float4*>(sq.row(h)) + l16 * 4;
                                            d = ov_saw_dot_s4_f4(w01.x, w01.y, sq_h[0], sq_h[1], sq_h[2], sq_h[3]);
                                        } else {
                                            d = ov_saw_dot_s4_f4_half(w01.x, ov_saw_q4_scaled(qh, scale, 0), ov_saw_q4_scaled(qh, scale, 1), 0.f);
                                            d = ov_saw_dot_s4_f4_half(w01.y, ov_saw_q4_scaled(qh, scale, 2), ov_saw_q4_scaled(qh, scale, 3), d);
                                        }
                                        s_args.red[tid] = d * sk_s;
                                    }
                                    if (i + 1 < scnt) {
                                        const uint2 w01 = sk_u64[(i + 1) * 16 + l16];
                                        const float sk_s = smem_u.cold.sks[i + 1][half_id];
                                        float d = 0.f;
                                        if constexpr (QrSmem) {
                                            const float4* sq_h = reinterpret_cast<const float4*>(sq.row(h)) + l16 * 4;
                                            d = ov_saw_dot_s4_f4(w01.x, w01.y, sq_h[0], sq_h[1], sq_h[2], sq_h[3]);
                                        } else {
                                            d = ov_saw_dot_s4_f4_half(w01.x, ov_saw_q4_scaled(qh, scale, 0), ov_saw_q4_scaled(qh, scale, 1), 0.f);
                                            d = ov_saw_dot_s4_f4_half(w01.y, ov_saw_q4_scaled(qh, scale, 2), ov_saw_q4_scaled(qh, scale, 3), d);
                                        }
                                        smem_u.cold.red2[tid] = d * sk_s;
                                    }
                                    __syncthreads();
                                    if (l16 == 0) {
                                        smem_u.cold.weights[sub_off + i][h] =
                                            herd::musa_reduce::reduce16_sum_aligned_f4(s_args.red + h * 16);
                                        if (i + 1 < scnt) {
                                            smem_u.cold.weights[sub_off + i + 1][h] =
                                                herd::musa_reduce::reduce16_sum_aligned_f4(smem_u.cold.red2 + h * 16);
                                        }
                                    }
                                    if (i + 2 < scnt) __syncthreads();
                                }
#else
#pragma unroll 1
                                for (int i = 0; i < scnt; ++i) {
                                    const uint2 w01 = sk_u64[i * 16 + l16];
                                    const float sk_s = smem_u.cold.sks[i][half_id];
                                    float d = 0.f;
                                    if constexpr (QrSmem) {
                                        const float4* sq_h = reinterpret_cast<const float4*>(sq.row(h)) + l16 * 4;
                                        d = ov_saw_dot_s4_f4(w01.x, w01.y, sq_h[0], sq_h[1], sq_h[2], sq_h[3]);
                                    } else {
                                        d = ov_saw_dot_s4_f4_half(w01.x, ov_saw_q4_scaled(qh, scale, 0), ov_saw_q4_scaled(qh, scale, 1), 0.f);
                                        d = ov_saw_dot_s4_f4_half(w01.y, ov_saw_q4_scaled(qh, scale, 2), ov_saw_q4_scaled(qh, scale, 3), d);
                                    }
                                    d *= sk_s;
#pragma unroll
                                    for (int off = 8; off; off >>= 1) d += __shfl_xor(d, off, 16);
                                    if (l16 == 0) smem_u.cold.weights[sub_off + i][h] = d;
                                }
#endif
                            }
                        }
                        __syncthreads();
                    }

#if defined(__MUSA_BUILD__)
                    // Wave X2-B2: 128T parallel softmax expf (eliminates 8T x 16 serial expf bottleneck, 0-ULP).
                    if (tid < 8) {
                        const int hh = tid;
                        const float prev_top = s_ts[hh].x;
                        const float peak = herd::musa_reduce::reduce16_max_strided<8>(
                            &smem_u.cold.weights[0][hh], count, prev_top);
                        const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);
                        s_ts[hh].x = peak;
                        shrink[hh] = factor;
                    }
                    __syncthreads();
                    if (tid < count * 8) {
                        const int kk = tid >> 3, hh = tid & 7;
                        const float peak = s_ts[hh].x;
                        const float dot = smem_u.cold.weights[kk][hh];
                        smem_u.cold.weights[kk][hh] = peak == -INFINITY ? 0.f : ov_saw_expf(dot - peak);
                    }
                    __syncthreads();
                    if (tid < 8) {
                        const int hh = tid;
                        const float z = herd::musa_reduce::reduce16_sum_strided<8>(
                            &smem_u.cold.weights[0][hh], count);
                        s_ts[hh].y = fmaf(s_ts[hh].y, shrink[hh], z);
                    }
#else
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int hh = 2 * wave + j;
                        const float dot = lane < count ? smem_u.cold.weights[lane][hh] : -INFINITY;
                        const float prev_top = s_ts[hh].x;
                        float peak = fmaxf(prev_top, dot);
#pragma unroll
                        for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
                        const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);
                        float z = peak == -INFINITY ? 0.f : ov_saw_expf(dot - peak);
                        if (lane < count) smem_u.cold.weights[lane][hh] = z;
#pragma unroll
                        for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
                        if (lane == 0) {
                            s_ts[hh].y = fmaf(s_ts[hh].y, factor, z);
                            s_ts[hh].x = peak;
                            shrink[hh] = factor;
                        }
                    }
#endif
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
                            if (i0 < scnt) {
                                const size_t row0 = size_t(base + sub_off + i0) * kvh + kh_l;
                                const auto* value = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.vc));
                                smem_u.cold.sk[i0][sub] = value[row0 * 8 + sub];
                            }
                            if (tid < scnt) {
                                const auto* vsp = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.vs)) +
                                                  (size_t(base + sub_off + tid) * kvh + kh_l) * 2;
                                smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(vsp[0]));
                                smem_u.cold.sks[tid][1] = __half2float(__ushort_as_half(vsp[1]));
                            }
                        }
                        __syncthreads();

                        if (scnt > 0) {
                            const uint32_t* sk_v32 = reinterpret_cast<const uint32_t*>(smem_u.cold.sk);
                            const int word_idx = tid >> 2;
                            const int norm_idx = tid >> 6;
                            const int shift = (tid & 3) * 8;
#pragma unroll 1
                            for (int j = 0; j < scnt; ++j) {
                                const unsigned word = sk_v32[j * 32 + word_idx];
                                const float norm = smem_u.cold.sks[j][norm_idx];
                                const unsigned packed = word >> shift;
                                const float lo = float(ov_s4_unpack_nib(packed)) * norm;
                                const float hi = float(ov_s4_unpack_nib(packed >> 4)) * norm;
                                if (lo != 0.f || hi != 0.f) {
                                    const float4* wp = reinterpret_cast<const float4*>(smem_u.cold.weights[sub_off + j]);
                                    ov_saw_accum_hot_v8_f4(acc, wp, lo, hi);
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }

            }  // if constexpr (Phase != 2): cold segment body ends
            if constexpr (Phase == 1) {
                // Cold phase exit: publish (top,sum,acc) into the same rec slots
                // the unsplit scan writes at its tail (hdr[0]=top,hdr[1]=sum,
                // acc float2 at +2). Empty cold segment => all -inf/0 headers.
                if (lane == 0) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float* hdr = ov_saw_record(rec, kh, wave * 2 + j, stride, split);
                        hdr[0] = s_ts[wave * 2 + j].x;
                        hdr[1] = s_ts[wave * 2 + j].y;
                    }
                }
#pragma unroll
                for (int hh = 0; hh < 8; ++hh) {
                    float* dst = ov_saw_record(rec, kh, hh, stride, split) + 2;
                    reinterpret_cast<float2*>(dst)[tid] = make_float2(acc[hh][0], acc[hh][1]);
                }
                return;
            }

            // Segment 2: Hot H128-FP16 [hot_lo, end) using smem_u.hot (strictly disjoint from smem_u.cold)
            const int hot_lo = sa.hot_lo;
            const int hot_end = sa.end;
            if (hot_lo < hot_end) {
#pragma unroll 1
                for (int base = hot_lo; base < hot_end; base += HotTile) {
                    const int count = min(HotTile, hot_end - base);
                    {
                        const int kvh = sa.kv_heads, kh_l = sa.kh;
                        const auto* hot_k_u4 = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.hot_k));
                        if (wave < count) {
                            const size_t row0 = size_t((base + wave) & 127) * kvh + kh_l;
                            smem_u.hot.sh[wave * 32 + lane] = hot_k_u4[row0 * 32 + lane];
                        }
                        if constexpr (HotTile > 4) {
                            if (wave + 4 < count) {
                                const size_t row1 = size_t((base + wave + 4) & 127) * kvh + kh_l;
                                smem_u.hot.sh[(wave + 4) * 32 + lane] = hot_k_u4[row1 * 32 + lane];
                            }
                        }
                    }
                    __syncthreads();

                    {
                        const int h = tid >> 4, l16 = lane & 15;
#pragma unroll 1
                        for (int i = 0; i < count; ++i) {
                            float d = 0.f;
                            if constexpr (QrSmem) {
                                const float4* sq_h = reinterpret_cast<const float4*>(sq.row(h)) + l16 * 4;
                                {
                                    const uint4 k0 = smem_u.hot.sh[i * 32 + l16 * 2];
                                    d = ov_saw_dot_f16x8(k0, sq_h[0], sq_h[1], d);
                                }
                                {
                                    const uint4 k1 = smem_u.hot.sh[i * 32 + l16 * 2 + 1];
                                    d = ov_saw_dot_f16x8(k1, sq_h[2], sq_h[3], d);
                                }
                            } else {
                                {
                                    const uint4 k0 = smem_u.hot.sh[i * 32 + l16 * 2];
                                    d = ov_saw_dot_f16x8(k0, ov_saw_q4_scaled(qh, scale, 0), ov_saw_q4_scaled(qh, scale, 1), d);
                                }
                                {
                                    const uint4 k1 = smem_u.hot.sh[i * 32 + l16 * 2 + 1];
                                    d = ov_saw_dot_f16x8(k1, ov_saw_q4_scaled(qh, scale, 2), ov_saw_q4_scaled(qh, scale, 3), d);
                                }
                            }
#if defined(__MUSA_BUILD__)
                            s_args.red[tid] = d;
                            __syncthreads();
                            if (l16 == 0) {
                                smem_u.hot.weights[i][h] =
                                    herd::musa_reduce::reduce16_sum_aligned_f4(s_args.red + h * 16);
                            }
                            if (i + 1 < count) __syncthreads();
#else
#pragma unroll
                            for (int off = 8; off; off >>= 1) d += __shfl_xor(d, off, 16);
                            if (l16 == 0) smem_u.hot.weights[i][h] = d;
#endif
                        }
                    }
                    __syncthreads();

                    {
                        const int kvh = sa.kv_heads, kh_l = sa.kh;
                        const auto* hot_v_u4 = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.hot_v));
                        if (wave < count) {
                            const size_t row0 = size_t((base + wave) & 127) * kvh + kh_l;
                            smem_u.hot.sh[wave * 32 + lane] = hot_v_u4[row0 * 32 + lane];
                        }
                        if constexpr (HotTile > 4) {
                            if (wave + 4 < count) {
                                const size_t row1 = size_t((base + wave + 4) & 127) * kvh + kh_l;
                                smem_u.hot.sh[(wave + 4) * 32 + lane] = hot_v_u4[row1 * 32 + lane];
                            }
                        }
                    }
#if defined(__MUSA_BUILD__)
                    if (tid < 8) {
                        const int hh = tid;
                        const float prev_top = s_ts[hh].x;
                        const float d0 = (0 < count) ? fmaxf(prev_top, smem_u.hot.weights[0][hh]) : prev_top;
                        const float d1 = (1 < count) ? fmaxf(prev_top, smem_u.hot.weights[1][hh]) : prev_top;
                        const float d2 = (2 < count) ? fmaxf(prev_top, smem_u.hot.weights[2][hh]) : prev_top;
                        const float d3 = (3 < count) ? fmaxf(prev_top, smem_u.hot.weights[3][hh]) : prev_top;
                        const float peak = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                        const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);
                        const float z0 = (peak == -INFINITY || !(0 < count)) ? 0.f : ov_saw_expf(smem_u.hot.weights[0][hh] - peak);
                        const float z1 = (peak == -INFINITY || !(1 < count)) ? 0.f : ov_saw_expf(smem_u.hot.weights[1][hh] - peak);
                        const float z2 = (peak == -INFINITY || !(2 < count)) ? 0.f : ov_saw_expf(smem_u.hot.weights[2][hh] - peak);
                        const float z3 = (peak == -INFINITY || !(3 < count)) ? 0.f : ov_saw_expf(smem_u.hot.weights[3][hh] - peak);
                        if (0 < count) smem_u.hot.weights[0][hh] = z0;
                        if (1 < count) smem_u.hot.weights[1][hh] = z1;
                        if (2 < count) smem_u.hot.weights[2][hh] = z2;
                        if (3 < count) smem_u.hot.weights[3][hh] = z3;
                        const float z = (z0 + z1) + (z2 + z3);
                        s_ts[hh].y = fmaf(s_ts[hh].y, factor, z);
                        s_ts[hh].x = peak;
                        shrink[hh] = factor;
                    }
#else
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int hh = 2 * wave + j;
                        const float dot = lane < count ? smem_u.hot.weights[lane][hh] : -INFINITY;
                        const float prev_top = s_ts[hh].x;
                        float peak = fmaxf(prev_top, dot);
#pragma unroll
                        for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
                        const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);
                        float z = peak == -INFINITY ? 0.f : ov_saw_expf(dot - peak);
                        if (lane < count) smem_u.hot.weights[lane][hh] = z;
#pragma unroll
                        for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
                        if (lane == 0) {
                            s_ts[hh].y = fmaf(s_ts[hh].y, factor, z);
                            s_ts[hh].x = peak;
                            shrink[hh] = factor;
                        }
                    }
#endif
                    __syncthreads();

#pragma unroll
                    for (int hh = 0; hh < 8; ++hh) {
                        if (shrink[hh] != 1.f) {
                            acc[hh][0] *= shrink[hh];
                            acc[hh][1] *= shrink[hh];
                        }
                    }
                    const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);
#pragma unroll 1
                    for (int j = 0; j < count; ++j) {
                        const float4* wp = reinterpret_cast<const float4*>(smem_u.hot.weights[j]);
                        const uint32_t vp = sh_u32[j * 128 + tid];
                        const float lo = __half2float(__ushort_as_half(vp & 0xffffu));
                        const float hi = __half2float(__ushort_as_half(vp >> 16));
                        if (lo != 0.f || hi != 0.f) ov_saw_accum_hot_v8_f4(acc, wp, lo, hi);
                    }
                    __syncthreads();
                }
            }
        } else {
#if defined(__MUSA_BUILD__)
            OvSawQ16 q16{};
            if constexpr (Cold16Fast && kUseColdDp4a) {
                q16 = ov_saw_quant_q128_u16_pair_smem(qh, scale, s_args.red, tid);
            }
#endif
#pragma unroll 1
            for (int base = begin; base < sa.end; ) {
                if constexpr (Cold16Fast) {
                    // Cold16Fast reuses s_is_last as per-tile all-cold scratch; the two-stage
                    // kFusedMulti scan writes rec identically to kSplit, so it stays legal here.
                    (void)sizeof(FuseMode);
                    if (base + Tile <= sa.end) {
#if defined(__MUSA_BUILD__)
                        // Wave X2 (CF-07): 0-ballot full 16-lane cold-range check (eliminates __all_sync
                        // Flow255/254 loop while checking every lane 0..Tile-1 with zero endpoints shortcut).
                        if (tid == 0) {
                            const auto* sel_p = reinterpret_cast<const int32_t*>(static_cast<size_t>(sa.sel_ids));
                            int all_ok = 1;
#pragma unroll
                            for (int k = 0; k < Tile; ++k) {
                                const int32_t pi = sel_p[base + k];
                                const bool lane_ok = (pi >= 0 && int64_t(pi) < sa.sel_cold_end);
                                if (!lane_ok) { all_ok = 0; break; }
                            }
                            s_is_last = all_ok;
                        }
#else
                        if (wave == 0) {
                            const auto* sel_p = reinterpret_cast<const int32_t*>(static_cast<size_t>(sa.sel_ids));
                            const int32_t pi = (lane < Tile) ? sel_p[base + lane] : 0;
                            // Wave CDM-15B: Any 16 valid cold keys (including non-contiguous 4-key QSA blocks)
                            // take Tile=16 smem_u.cold directly with 128B row-coalesced loads -> ~97-98% hit rate!
                            const bool lane_ok = (lane >= Tile) ||
                                (pi >= 0 && int64_t(pi) < sa.sel_cold_end);
#if defined(__MUSACC__) || defined(__HIPCC__) || defined(__CUDACC__)
                            const int all_ok = (__all_sync(0xffffffffu, lane_ok) != 0) ? 1 : 0;
#else
                            int all_ok = lane_ok ? 1 : 0;
#pragma unroll
                            for (int off = 16; off; off >>= 1) all_ok &= __shfl_xor(all_ok, off, 32);
#endif
                            if (lane == 0) s_is_last = all_ok;
                        }
#endif
                        __syncthreads();
                        if (s_is_last != 0) {
#pragma unroll 1
                            for (int sub_off = 0; sub_off < Tile; sub_off += SubTile) {
                                {
                                    const int sub = tid & 7, i0 = tid >> 3;
                                    const int kvh = sa.kv_heads, kh_l = sa.kh;
                                    const auto* sel_p = reinterpret_cast<const int32_t*>(static_cast<size_t>(sa.sel_ids));
#if defined(__MUSA_BUILD__)
                                    uint32_t ksum_part = 0u;
#endif
                                    if (i0 < SubTile) {
                                        const int64_t kp = int64_t(sel_p[base + sub_off + i0]);
                                        const size_t row0 = size_t(kp) * kvh + kh_l;
                                        const auto* key = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.kc));
                                        uint4 kv = key[row0 * 8 + sub];
#if defined(__MUSA_BUILD__)
                                        if constexpr (kUseColdDp4a) {
                                            ksum_part = ov_saw_xor_and_sum_u4(kv);
                                        }
#endif
                                        smem_u.cold.sk[i0][sub] = kv;
                                    }
#if defined(__MUSA_BUILD__)
                                    if constexpr (kUseColdDp4a) {
                                        // Wave X3.5 (CF-06): 0-shfl 4-lane ksum reduction via idle s_args.red (eliminates last LOCK & -512 B SMEM).
                                        reinterpret_cast<uint32_t*>(s_args.red)[tid] = ksum_part;
                                        __syncthreads();
                                        if (i0 < SubTile && (sub & 3) == 0) {
                                            const uint32_t* kr = reinterpret_cast<const uint32_t*>(s_args.red);
                                            smem_u.cold.sk_ksum[i0][sub >> 2] = (kr[tid] + kr[tid + 1]) + (kr[tid + 2] + kr[tid + 3]);
                                        }
                                    }
#endif
                                    if (tid < SubTile) {
                                        const int64_t kp = int64_t(sel_p[base + sub_off + tid]);
                                        const auto* ksp = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.ks)) +
                                                          (size_t(kp) * kvh + kh_l) * 2;
                                        smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(ksp[0]));
                                        smem_u.cold.sks[tid][1] = __half2float(__ushort_as_half(ksp[1]));
                                    }
                                }
                                __syncthreads();

                                const uint2* sk_u64 = reinterpret_cast<const uint2*>(smem_u.cold.sk);
                                {
                                    const int h = tid >> 4, l16 = tid & 15, half_id = l16 >> 3;
#if defined(__MUSA_BUILD__)
                                    if constexpr (kUseColdDp4a) {
#pragma unroll 1
                                        for (int i = 0; i < SubTile; ++i) {
                                            const uint2 w01 = sk_u64[i * 16 + l16];
                                            const float d = ov_saw_dot_u4_dp4a_half_smem(
                                                w01.x, w01.y, q16, smem_u.cold.sk_ksum[i][half_id], smem_u.cold.sks[i][half_id], s_args.red, tid);
                                            if (l16 == 0) smem_u.cold.weights[sub_off + i][h] = d;
                                        }
                                    } else
#endif
                                    {
#if defined(__MUSA_BUILD__)
                                        // Wave X2-B2: 2-Key K-dot batching using free smem_u.cold.red2 (+0 B SMEM, halves barriers!).
#pragma unroll 1
                                        for (int i = 0; i < SubTile; i += 2) {
                                            {
                                                const uint2 w01 = sk_u64[i * 16 + l16];
                                                const float sk_s = smem_u.cold.sks[i][half_id];
                                                float d = 0.f;
                                                if constexpr (QrSmem) {
                                                    const float4* sq_h = reinterpret_cast<const float4*>(sq.row(h)) + l16 * 4;
                                                    d = ov_saw_dot_s4_f4(w01.x, w01.y, sq_h[0], sq_h[1], sq_h[2], sq_h[3]);
                                                } else {
                                                    d = ov_saw_dot_s4_f4_half(w01.x, ov_saw_q4_scaled(qh, scale, 0), ov_saw_q4_scaled(qh, scale, 1), 0.f);
                                                    d = ov_saw_dot_s4_f4_half(w01.y, ov_saw_q4_scaled(qh, scale, 2), ov_saw_q4_scaled(qh, scale, 3), d);
                                                }
                                                s_args.red[tid] = d * sk_s;
                                            }
                                            {
                                                const uint2 w01 = sk_u64[(i + 1) * 16 + l16];
                                                const float sk_s = smem_u.cold.sks[i + 1][half_id];
                                                float d = 0.f;
                                                if constexpr (QrSmem) {
                                                    const float4* sq_h = reinterpret_cast<const float4*>(sq.row(h)) + l16 * 4;
                                                    d = ov_saw_dot_s4_f4(w01.x, w01.y, sq_h[0], sq_h[1], sq_h[2], sq_h[3]);
                                                } else {
                                                    d = ov_saw_dot_s4_f4_half(w01.x, ov_saw_q4_scaled(qh, scale, 0), ov_saw_q4_scaled(qh, scale, 1), 0.f);
                                                    d = ov_saw_dot_s4_f4_half(w01.y, ov_saw_q4_scaled(qh, scale, 2), ov_saw_q4_scaled(qh, scale, 3), d);
                                                }
                                                smem_u.cold.red2[tid] = d * sk_s;
                                            }
                                            __syncthreads();
                                            if (l16 == 0) {
                                                smem_u.cold.weights[sub_off + i][h] =
                                                    herd::musa_reduce::reduce16_sum_aligned_f4(s_args.red + h * 16);
                                                smem_u.cold.weights[sub_off + i + 1][h] =
                                                    herd::musa_reduce::reduce16_sum_aligned_f4(smem_u.cold.red2 + h * 16);
                                            }
                                            if (i + 2 < SubTile) __syncthreads();
                                        }
#else
#pragma unroll 1
                                        for (int i = 0; i < SubTile; ++i) {
                                            const uint2 w01 = sk_u64[i * 16 + l16];
                                            const float sk_s = smem_u.cold.sks[i][half_id];
                                            float d = 0.f;
                                            if constexpr (QrSmem) {
                                                const float4* sq_h = reinterpret_cast<const float4*>(sq.row(h)) + l16 * 4;
                                                d = ov_saw_dot_s4_f4(w01.x, w01.y, sq_h[0], sq_h[1], sq_h[2], sq_h[3]);
                                            } else {
                                                d = ov_saw_dot_s4_f4_half(w01.x, ov_saw_q4_scaled(qh, scale, 0), ov_saw_q4_scaled(qh, scale, 1), 0.f);
                                                d = ov_saw_dot_s4_f4_half(w01.y, ov_saw_q4_scaled(qh, scale, 2), ov_saw_q4_scaled(qh, scale, 3), d);
                                            }
                                            d *= sk_s;
#pragma unroll
                                            for (int off = 8; off; off >>= 1) d += __shfl_xor(d, off, 16);
                                            if (l16 == 0) smem_u.cold.weights[sub_off + i][h] = d;
                                        }
#endif
                                    }
                                }
                                __syncthreads();
                            }

#if defined(__MUSA_BUILD__)
                            // Wave X2-B2: 128T parallel softmax expf (Tile==16 -> 128 threads x 1 expf each, 0-ULP).
                            if (tid < 8) {
                                const int hh = tid;
                                const float prev_top = s_ts[hh].x;
                                const float peak = herd::musa_reduce::reduce16_max_strided<8>(
                                    &smem_u.cold.weights[0][hh], Tile, prev_top);
                                const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);
                                s_ts[hh].x = peak;
                                shrink[hh] = factor;
                            }
                            __syncthreads();
                            {
                                const int kk = tid >> 3, hh = tid & 7;
                                const float peak = s_ts[hh].x;
                                const float dot = smem_u.cold.weights[kk][hh];
                                smem_u.cold.weights[kk][hh] = peak == -INFINITY ? 0.f : ov_saw_expf(dot - peak);
                            }
                            __syncthreads();
                            if (tid < 8) {
                                const int hh = tid;
                                const float z = herd::musa_reduce::reduce16_sum_strided<8>(
                                    &smem_u.cold.weights[0][hh], Tile);
                                s_ts[hh].y = fmaf(s_ts[hh].y, shrink[hh], z);
                            }
#else
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                const int hh = 2 * wave + j;
                                const float dot = lane < Tile ? smem_u.cold.weights[lane][hh] : -INFINITY;
                                const float prev_top = s_ts[hh].x;
                                float peak = fmaxf(prev_top, dot);
#pragma unroll
                                for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
                                const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);
                                float z = peak == -INFINITY ? 0.f : ov_saw_expf(dot - peak);
                                if (lane < Tile) smem_u.cold.weights[lane][hh] = z;
#pragma unroll
                                for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
                                if (lane == 0) {
                                    s_ts[hh].y = fmaf(s_ts[hh].y, factor, z);
                                    s_ts[hh].x = peak;
                                    shrink[hh] = factor;
                                }
                            }
#endif
                            __syncthreads();

#pragma unroll
                            for (int hh = 0; hh < 8; ++hh) {
                                if (shrink[hh] != 1.f) {
                                    acc[hh][0] *= shrink[hh];
                                    acc[hh][1] *= shrink[hh];
                                }
                            }
#pragma unroll 1
                            for (int sub_off = 0; sub_off < Tile; sub_off += SubTile) {
                                {
                                    const int sub = tid & 7, i0 = tid >> 3;
                                    const int kvh = sa.kv_heads, kh_l = sa.kh;
                                    const auto* sel_p = reinterpret_cast<const int32_t*>(static_cast<size_t>(sa.sel_ids));
                                    if (i0 < SubTile) {
                                        const int64_t vp = int64_t(sel_p[base + sub_off + i0]);
                                        const size_t row0 = size_t(vp) * kvh + kh_l;
                                        const auto* value = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.vc));
                                        smem_u.cold.sk[i0][sub] = value[row0 * 8 + sub];
                                    }
                                    if (tid < SubTile) {
                                        const int64_t vp = int64_t(sel_p[base + sub_off + tid]);
                                        const auto* vsp = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.vs)) +
                                                          (size_t(vp) * kvh + kh_l) * 2;
                                        smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(vsp[0]));
                                        smem_u.cold.sks[tid][1] = __half2float(__ushort_as_half(vsp[1]));
                                    }
                                }
                                __syncthreads();

                                {
                                    const uint32_t* sk_v32 = reinterpret_cast<const uint32_t*>(smem_u.cold.sk);
                                    const int word_idx = tid >> 2;
                                    const int norm_idx = tid >> 6;
                                    const int shift = (tid & 3) * 8;
#pragma unroll 1
                                    for (int j = 0; j < SubTile; ++j) {
                                        const unsigned word = sk_v32[j * 32 + word_idx];
                                        const float norm = smem_u.cold.sks[j][norm_idx];
                                        const unsigned packed = word >> shift;
                                        const float lo = float(ov_s4_unpack_nib(packed)) * norm;
                                        const float hi = float(ov_s4_unpack_nib(packed >> 4)) * norm;
                                        if (lo != 0.f || hi != 0.f) {
                                            const float4* wp = reinterpret_cast<const float4*>(smem_u.cold.weights[sub_off + j]);
                                            ov_saw_accum_hot_v8_f4(acc, wp, lo, hi);
                                        }
                                    }
                                }
                                __syncthreads();
                            }
                            base += Tile;
                            continue;
                        }
                    }
                }
                const int count = min(HotTile, sa.end - base);
                {
                    const auto* sel_p = reinterpret_cast<const int32_t*>(static_cast<size_t>(sa.sel_ids));
                    const auto* kc_u32 = reinterpret_cast<const uint32_t*>(static_cast<size_t>(sa.kc));
                    const auto* ks_p = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.ks));
                    const auto* hot_k_u4 = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.hot_k));
                    const int64_t sce = sa.sel_cold_end;
                    const int kvh = sa.kv_heads, kh_l = sa.kh;
                    if (tid < count) smem_u.hot.valid[tid] = (sel_p[base + tid] >= 0) ? 1u : 0u;
                    if (wave < count) {
                        const int64_t p0 = int64_t(sel_p[base + wave]);
                        smem_u.hot.sh[wave * 32 + lane] = ov_load_selected_hot_row(
                            p0, sce, kc_u32, ks_p, hot_k_u4, kvh, kh_l, lane);
                    }
                    if constexpr (HotTile > 4) {
                        if (wave + 4 < count) {
                            const int64_t p1 = int64_t(sel_p[base + wave + 4]);
                            smem_u.hot.sh[(wave + 4) * 32 + lane] = ov_load_selected_hot_row(
                                p1, sce, kc_u32, ks_p, hot_k_u4, kvh, kh_l, lane);
                        }
                    }
                }
                __syncthreads();

                {
                    const int h = tid >> 4, l16 = lane & 15;
#pragma unroll 1
                    for (int i = 0; i < count; ++i) {
                        if (!smem_u.hot.valid[i]) {
                            if (l16 == 0) smem_u.hot.weights[i][h] = -INFINITY;
                            continue;
                        }
                        float d = 0.f;
                        if constexpr (QrSmem) {
                            const float4* sq_h = reinterpret_cast<const float4*>(sq.row(h)) + l16 * 4;
                            {
                                const uint4 k0 = smem_u.hot.sh[i * 32 + l16 * 2];
                                d = ov_saw_dot_f16x8(k0, sq_h[0], sq_h[1], d);
                            }
                            {
                                const uint4 k1 = smem_u.hot.sh[i * 32 + l16 * 2 + 1];
                                d = ov_saw_dot_f16x8(k1, sq_h[2], sq_h[3], d);
                            }
                        } else {
                            {
                                const uint4 k0 = smem_u.hot.sh[i * 32 + l16 * 2];
                                d = ov_saw_dot_f16x8(k0, ov_saw_q4_scaled(qh, scale, 0), ov_saw_q4_scaled(qh, scale, 1), d);
                            }
                            {
                                const uint4 k1 = smem_u.hot.sh[i * 32 + l16 * 2 + 1];
                                d = ov_saw_dot_f16x8(k1, ov_saw_q4_scaled(qh, scale, 2), ov_saw_q4_scaled(qh, scale, 3), d);
                            }
                        }
#if defined(__MUSA_BUILD__)
                        s_args.red[tid] = d;
                        __syncthreads();
                        if (l16 == 0) {
                            smem_u.hot.weights[i][h] =
                                herd::musa_reduce::reduce16_sum_aligned_f4(s_args.red + h * 16);
                        }
                        if (i + 1 < count) __syncthreads();
#else
#pragma unroll
                        for (int off = 8; off; off >>= 1) d += __shfl_xor(d, off, 16);
                        if (l16 == 0) smem_u.hot.weights[i][h] = d;
#endif
                    }
                }
                __syncthreads();

                {
                    const auto* sel_p = reinterpret_cast<const int32_t*>(static_cast<size_t>(sa.sel_ids));
                    const auto* vc_u32 = reinterpret_cast<const uint32_t*>(static_cast<size_t>(sa.vc));
                    const auto* vs_p = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.vs));
                    const auto* hot_v_u4 = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.hot_v));
                    const int64_t sce = sa.sel_cold_end;
                    const int kvh = sa.kv_heads, kh_l = sa.kh;
                    if (wave < count) {
                        const int64_t p0 = int64_t(sel_p[base + wave]);
                        smem_u.hot.sh[wave * 32 + lane] = ov_load_selected_hot_row(
                            p0, sce, vc_u32, vs_p, hot_v_u4, kvh, kh_l, lane);
                    }
                    if constexpr (HotTile > 4) {
                        if (wave + 4 < count) {
                            const int64_t p1 = int64_t(sel_p[base + wave + 4]);
                            smem_u.hot.sh[(wave + 4) * 32 + lane] = ov_load_selected_hot_row(
                                p1, sce, vc_u32, vs_p, hot_v_u4, kvh, kh_l, lane);
                        }
                    }
                }
#if defined(__MUSA_BUILD__)
                if (tid < 8) {
                    const int hh = tid;
                    const float prev_top = s_ts[hh].x;
                    const float d0 = (0 < count) ? fmaxf(prev_top, smem_u.hot.weights[0][hh]) : prev_top;
                    const float d1 = (1 < count) ? fmaxf(prev_top, smem_u.hot.weights[1][hh]) : prev_top;
                    const float d2 = (2 < count) ? fmaxf(prev_top, smem_u.hot.weights[2][hh]) : prev_top;
                    const float d3 = (3 < count) ? fmaxf(prev_top, smem_u.hot.weights[3][hh]) : prev_top;
                    const float peak = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                    const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);
                    const float z0 = (peak == -INFINITY || !(0 < count)) ? 0.f : ov_saw_expf(smem_u.hot.weights[0][hh] - peak);
                    const float z1 = (peak == -INFINITY || !(1 < count)) ? 0.f : ov_saw_expf(smem_u.hot.weights[1][hh] - peak);
                    const float z2 = (peak == -INFINITY || !(2 < count)) ? 0.f : ov_saw_expf(smem_u.hot.weights[2][hh] - peak);
                    const float z3 = (peak == -INFINITY || !(3 < count)) ? 0.f : ov_saw_expf(smem_u.hot.weights[3][hh] - peak);
                    if (0 < count) smem_u.hot.weights[0][hh] = z0;
                    if (1 < count) smem_u.hot.weights[1][hh] = z1;
                    if (2 < count) smem_u.hot.weights[2][hh] = z2;
                    if (3 < count) smem_u.hot.weights[3][hh] = z3;
                    const float z = (z0 + z1) + (z2 + z3);
                    s_ts[hh].y = fmaf(s_ts[hh].y, factor, z);
                    s_ts[hh].x = peak;
                    shrink[hh] = factor;
                }
#else
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int hh = 2 * wave + j;
                    const float dot = lane < count ? smem_u.hot.weights[lane][hh] : -INFINITY;
                    const float prev_top = s_ts[hh].x;
                    float peak = fmaxf(prev_top, dot);
#pragma unroll
                    for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
                    const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);
                    float z = peak == -INFINITY ? 0.f : ov_saw_expf(dot - peak);
                    if (lane < count) smem_u.hot.weights[lane][hh] = z;
#pragma unroll
                    for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
                    if (lane == 0) {
                        s_ts[hh].y = fmaf(s_ts[hh].y, factor, z);
                        s_ts[hh].x = peak;
                        shrink[hh] = factor;
                    }
                }
#endif
                __syncthreads();

#pragma unroll
                for (int hh = 0; hh < 8; ++hh) {
                    if (shrink[hh] != 1.f) {
                        acc[hh][0] *= shrink[hh];
                        acc[hh][1] *= shrink[hh];
                    }
                }
                const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);
#pragma unroll 1
                for (int j = 0; j < count; ++j) {
                    const uint32_t vp = sh_u32[j * 128 + tid];
                    const float lo = __half2float(__ushort_as_half(vp & 0xffffu));
                    const float hi = __half2float(__ushort_as_half(vp >> 16));
                    if (lo != 0.f || hi != 0.f) {
                        const float4* wp = reinterpret_cast<const float4*>(smem_u.hot.weights[j]);
                        ov_saw_accum_hot_v8_f4(acc, wp, lo, hi);
                    }
                }
                __syncthreads();
                base += count;
            }
        }

        if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {
            // splits == 1 direct WHT128 epilogue: reuses smem_u.sk (>= 2048 B) as smem_v[2][256] (2048 B)
            // and shrink[8] for per-head sums -> 0 score_ traffic, 0 atomics (.global_atomic_count == 0!), 0 extra SMEM.
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < 2; ++j) shrink[wave * 2 + j] = s_ts[wave * 2 + j].y;
            }
            __syncthreads();
            float (*smem_v)[256] = reinterpret_cast<float (*)[256]>(smem_u.sk);
            float* out_e = reinterpret_cast<float*>(static_cast<size_t>(sa.out));
            const int kh_e = sa.kh;
#if defined(__MUSA_BUILD__)
            // Wave X2 (CF-06) + Wave X44: 0-shfl ping-pong SMEM WHT128 (reuses smem_v[2][256], 0 extra SMEM, 0-ULP);
            // constant-index switch keeps acc[8][2] scalarized in VGPRs (0 B private spill) inside the unroll-1 loop.
#pragma unroll 1
            for (int hh = 0; hh < 8; ++hh) {
                const int d0 = tid * 2;
                float a0 = 0.0f, a1 = 0.0f;
                switch (hh) {
                    case 0: a0 = acc[0][0]; a1 = acc[0][1]; break;
                    case 1: a0 = acc[1][0]; a1 = acc[1][1]; break;
                    case 2: a0 = acc[2][0]; a1 = acc[2][1]; break;
                    case 3: a0 = acc[3][0]; a1 = acc[3][1]; break;
                    case 4: a0 = acc[4][0]; a1 = acc[4][1]; break;
                    case 5: a0 = acc[5][0]; a1 = acc[5][1]; break;
                    case 6: a0 = acc[6][0]; a1 = acc[6][1]; break;
                    case 7: a0 = acc[7][0]; a1 = acc[7][1]; break;
                    default: break;
                }
                smem_v[0][d0]     = ov_signed(a0, ov_sign2, d0 & 127);
                smem_v[0][d0 + 1] = ov_signed(a1, ov_sign2, (d0 + 1) & 127);
                __syncthreads();
                const float total = shrink[hh];
                const float denom = total > 0.f ? kUnit / total : 0.f;
                ov_saw_wht128_store_smem_128t(smem_v, denom, out_e, kh_e * 8 + hh, tid);
                if (hh < 7) __syncthreads();
            }
#else
            const int hid = tid >> 6;
            const int group = (tid >> 5) & 1;
#pragma unroll
            for (int hb = 0; hb < 8; hb += 2) {
                reinterpret_cast<float2*>(smem_v[0])[tid] = make_float2(acc[hb][0], acc[hb][1]);
                reinterpret_cast<float2*>(smem_v[1])[tid] = make_float2(acc[hb + 1][0], acc[hb + 1][1]);
                __syncthreads();
                const float total = shrink[hb + hid];
                const float denom = total > 0.f ? kUnit / total : 0.f;
                float x[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x[j] = smem_v[hid][group * 128 + j * 32 + lane];
                }
                ov_saw_wht128_store(x, denom, out_e, kh_e * 8 + hb + hid, group, lane);
                if (hb < 6) __syncthreads();
            }
#endif
            return;
        }

        {
            float* rec_e = reinterpret_cast<float*>(static_cast<size_t>(sa.rec));
            const int kh_e = sa.kh, stride_e = sa.stride, split_e = sa.split;
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float* hdr = ov_saw_record(rec_e, kh_e, wave * 2 + j, stride_e, split_e);
                    hdr[0] = s_ts[wave * 2 + j].x;
                    hdr[1] = s_ts[wave * 2 + j].y;
                }
            }
#pragma unroll
            for (int hh = 0; hh < 8; ++hh) {
                float* dst = ov_saw_record(rec_e, kh_e, hh, stride_e, split_e) + 2;
                reinterpret_cast<float2*>(dst)[tid] = make_float2(acc[hh][0], acc[hh][1]);
            }
        }
    }

    if constexpr (FuseMode == QsaFuseMode::kFusedMulti) {
        // Two-stage merge: the scan only writes rec here (exact kSplit semantics,
        // header + 256 values per split, ascending tid order). The stream-ordered
        // ov_saw_skinny_fuse_merge(_window) kernels below perform the merge that the
        // former in-scan last-arriver did, with no arrival counter or SLC fence.
        (void)done_cnt;
        (void)slot;
        return;
    }

}

template<QsaFuseMode FuseMode = QsaFuseMode::kSplit, bool QrSmem = false, bool ColdDp4a = false>
__global__ void __launch_bounds__(128, 8) ov_saw_skinny_hot(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int kv_heads, int64_t pos, const long long* at,
    int room, int delta, float scale, int splits, int stride,
    float* out = nullptr, uint32_t* done_cnt = nullptr) {
    const int kh = int(blockIdx.x);
    ov_saw_regq_hottail_scan<false, FuseMode, QrSmem, ColdDp4a>(
        query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, kh, int(blockIdx.y),
        0, nullptr, out, done_cnt, kh);
}

template<QsaFuseMode FuseMode = QsaFuseMode::kSplit, bool QrSmem = false, bool ColdDp4a = false>
__global__ void __launch_bounds__(128, 8) ov_saw_skinny_window_hot(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, int splits, int stride,
    float* out = nullptr, uint32_t* done_cnt = nullptr) {
    const int t = int(blockIdx.z);
    if (t >= tokens) return;
    const int kh = int(blockIdx.x);
    const size_t q_off = size_t(first + t) * size_t(heads) * 256u;
    const size_t r_off = size_t(t) * size_t(heads) * size_t(stride);
    const size_t o_off = size_t(first + t) * size_t(heads) * 256u;
    const int delta = whole ? (first + tokens) : (first + t + 1);
    const int slot = t * kv_heads + kh;
    ov_saw_regq_hottail_scan<false, FuseMode, QrSmem, ColdDp4a>(
        query + q_off, kc, ks, vc, vs, hot_k, hot_v, rec + r_off, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, kh, int(blockIdx.y),
        0, nullptr, out ? (out + o_off) : nullptr, done_cnt, slot);
}

template<QsaFuseMode FuseMode = QsaFuseMode::kSplit, bool QrSmem = false, bool ColdDp4a = false>
__global__ void __launch_bounds__(128, 8) ov_saw_skinny_window_hot_cold(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, int splits, int stride) {
    const int t = int(blockIdx.z);
    if (t >= tokens) return;
    const int kh = int(blockIdx.x);
    const size_t q_off = size_t(first + t) * size_t(heads) * 256u;
    const size_t r_off = size_t(t) * size_t(heads) * size_t(stride);
    const int delta = whole ? (first + tokens) : (first + t + 1);
    ov_saw_regq_hottail_scan<false, FuseMode, QrSmem, ColdDp4a, 1>(
        query + q_off, kc, ks, vc, vs, hot_k, hot_v, rec + r_off, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, kh, int(blockIdx.y),
        0, nullptr, nullptr, nullptr, 0);
}

template<QsaFuseMode FuseMode = QsaFuseMode::kSplit, bool QrSmem = false, bool ColdDp4a = false>
__global__ void __launch_bounds__(128, 8) ov_saw_skinny_window_hot_hot(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, int splits, int stride,
    float* out = nullptr, uint32_t* done_cnt = nullptr) {
    const int t = int(blockIdx.z);
    if (t >= tokens) return;
    const int kh = int(blockIdx.x);
    const size_t q_off = size_t(first + t) * size_t(heads) * 256u;
    const size_t r_off = size_t(t) * size_t(heads) * size_t(stride);
    const size_t o_off = size_t(first + t) * size_t(heads) * 256u;
    const int delta = whole ? (first + tokens) : (first + t + 1);
    const int slot = t * kv_heads + kh;
    ov_saw_regq_hottail_scan<false, FuseMode, QrSmem, ColdDp4a, 2>(
        query + q_off, kc, ks, vc, vs, hot_k, hot_v, rec + r_off, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, kh, int(blockIdx.y),
        0, nullptr, out ? (out + o_off) : nullptr, done_cnt, slot);
}

#if defined(__MUSA_BUILD__)
// Wave CDM-9D: Isomorphic 256T dual-group (vg=tid>>7, t128=tid&127) <=64 VGPR hot-tail QSA scan.
// Preserves exact Tile=16 / HotTile=4 / SubTile=8 (0-ULP vs 128T ov_saw_regq_hottail_scan),
// 1x KV reads, 2-key parallel vectorized K-dot, 1-warp-per-head scalar softmax (top, sum),
// 2-group split V-accum (acc[4][2] + ov_saw_accum_v4_4h), 0 atomics, 0 qr[4].
// Raw static SMEM = 2,320 B (<= 2,500 B budget -> ~2,852 B ELF <= 3,072 B 4-Cluster cliff).
template<QsaFuseMode FuseMode>
__device__ __forceinline__ void ov_saw_regq_hottail_scan_256t_dual(
    const float* __restrict__ query, const uint8_t* __restrict__ kc, const uint16_t* __restrict__ ks,
    const uint8_t* __restrict__ vc, const uint16_t* __restrict__ vs,
    const uint16_t* __restrict__ hot_k, const uint16_t* __restrict__ hot_v,
    float* __restrict__ rec, int kv_heads, int64_t pos, int room, int delta, float scale,
    int splits, int stride, int kh, int split, float* __restrict__ out = nullptr) {
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
    constexpr int SubTile = 8;
    alignas(16) __shared__ union {
        uint4 sk[HotTile * 32]; // 2,048 B alias for direct WHT128 smem_v[2][256]
        struct {
            uint4 sk[SubTile][8];               // 1,024 B
            float sks[SubTile][2];              //    64 B
            alignas(16) float weights[Tile][8]; //   512 B -> 1,600 B
        } cold;
        struct {
            uint4 sh[HotTile * 32];                // 2,048 B
            alignas(16) float weights[HotTile][8]; //   128 B -> 2,176 B
        } hot;
    } smem_u;
    __shared__ float shrink[8]; // 32 B
    __shared__ struct {
        uintptr_t query, kc, ks, vc, vs, hot_k, hot_v, rec, out;
        int begin, end, cold_hi, hot_lo, kv_heads, kh, split, stride;
        float scale;
    } s_args;                   // 112 B -> 2,320 B total raw SMEM

    const int tid = int(threadIdx.x);
    const int vg = tid >> 7;
    const int t128 = tid & 127;

    if (tid == 0) {
        const int n = int(ov_visible(pos, delta, room));
        int b = 0, e = 0;
        ov_saw_split_range<Tile>(n, split, splits, b, e);
        const int cold_end = n & ~63;
        s_args.query = reinterpret_cast<uintptr_t>(query);
        s_args.kc = reinterpret_cast<uintptr_t>(kc);
        s_args.ks = reinterpret_cast<uintptr_t>(ks);
        s_args.vc = reinterpret_cast<uintptr_t>(vc);
        s_args.vs = reinterpret_cast<uintptr_t>(vs);
        s_args.hot_k = reinterpret_cast<uintptr_t>(hot_k);
        s_args.hot_v = reinterpret_cast<uintptr_t>(hot_v);
        s_args.rec = reinterpret_cast<uintptr_t>(rec);
        s_args.out = reinterpret_cast<uintptr_t>(out);
        s_args.begin = b;
        s_args.end = e;
        s_args.cold_hi = min(e, cold_end);
        s_args.hot_lo = max(b, cold_end);
        s_args.kv_heads = kv_heads;
        s_args.kh = kh;
        s_args.split = split;
        s_args.stride = stride;
        s_args.scale = scale;
    }
    __syncthreads();
    const volatile auto& sa = s_args;

    if (sa.begin >= sa.end) {
        const int kh_e = sa.kh;
        if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {
            float* out_e = reinterpret_cast<float*>(uintptr_t(sa.out));
            const float2 z2 = make_float2(0.0f, 0.0f);
            const int h_base = vg * 4;
#pragma unroll
            for (int hh = 0; hh < 4; ++hh) {
                reinterpret_cast<float2*>(out_e + size_t(kh_e * 8 + h_base + hh) * 256u)[t128] = z2;
            }
            return;
        }
        if (tid < 8) {
            float* rec_e = reinterpret_cast<float*>(uintptr_t(sa.rec));
            float* hdr = ov_saw_record(rec_e, kh_e, tid, sa.stride, sa.split);
            hdr[0] = -INFINITY;
            hdr[1] = 0.0f;
        }
        return;
    }

    float acc[4][2]{};
    float top = -INFINITY;
    float sum = 0.0f;

    // Segment 1: Cold SAW4 [begin, cold_hi) — exact Tile=16 / SubTile=8.
    {
#pragma unroll 1
        for (int base = sa.begin; base < sa.cold_hi; base += Tile) {
            const int count = min(Tile, sa.cold_hi - base);
#pragma unroll 1
            for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
                const int scnt = min(SubTile, count - sub_off);
                {
                    const int kvh = sa.kv_heads;
                    const int kh_l = sa.kh;
                    const int sub = t128 & 7;
                    const int i0 = t128 >> 3;
                    if (vg == 0 && i0 < scnt) {
                        const size_t row0 = size_t(base + sub_off + i0) * kvh + kh_l;
                        const auto* key = reinterpret_cast<const uint4*>(uintptr_t(sa.kc));
                        smem_u.cold.sk[i0][sub] = key[row0 * 8 + sub];
                    }
                    if (tid < scnt) {
                        const auto* ksp = reinterpret_cast<const uint16_t*>(uintptr_t(sa.ks)) +
                            (size_t(base + sub_off + tid) * kvh + kh_l) * 2;
                        smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(ksp[0]));
                        smem_u.cold.sks[tid][1] = __half2float(__ushort_as_half(ksp[1]));
                    }
                }
                __syncthreads();

                {
                    const int h = t128 >> 4;
                    const int l16 = t128 & 15;
                    const float4* qh = reinterpret_cast<const float4*>(uintptr_t(sa.query)) +
                        (sa.kh * 8 + h) * 64 + l16 * 4;
                    const uint32_t* sk_u32 = reinterpret_cast<const uint32_t*>(smem_u.cold.sk);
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
                            if (i < scnt)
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
                                float d = ov_saw_dot_s4_f4_half(
                                    sk_u32[i * 32 + l16 * 2 + 1], q2, q3, ds[k]) * smem_u.cold.sks[i][l16 >> 3];
#pragma unroll
                                for (int off = 8; off; off >>= 1) d += __shfl_xor(d, off, 16);
                                if (l16 == 0) smem_u.cold.weights[sub_off + i][h] = d;
                            }
                        }
                    }
                }
                __syncthreads();
            }

            {
                const int wave = tid >> 5;
                const int lane = tid & 31;
                const float dot = lane < count ? smem_u.cold.weights[lane][wave] : -INFINITY;
                float peak = fmaxf(top, dot);
#pragma unroll
                for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
                const float factor = peak == -INFINITY ? 1.f : expf(top - peak);
                float z = peak == -INFINITY ? 0.f : expf(dot - peak);
                if (lane < count) smem_u.cold.weights[lane][wave] = z;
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
                    const int sub = t128 & 7;
                    const int i0 = t128 >> 3;
                    if (vg == 0 && i0 < scnt) {
                        const size_t row0 = size_t(base + sub_off + i0) * kvh + kh_l;
                        const auto* value = reinterpret_cast<const uint4*>(uintptr_t(sa.vc));
                        smem_u.cold.sk[i0][sub] = value[row0 * 8 + sub];
                    }
                    if (tid < scnt) {
                        const auto* vsp = reinterpret_cast<const uint16_t*>(uintptr_t(sa.vs)) +
                            (size_t(base + sub_off + tid) * kvh + kh_l) * 2;
                        smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(vsp[0]));
                        smem_u.cold.sks[tid][1] = __half2float(__ushort_as_half(vsp[1]));
                    }
                }
                __syncthreads();

                const uint32_t* sk_v32 = reinterpret_cast<const uint32_t*>(smem_u.cold.sk);
#pragma unroll 1
                for (int j = 0; j < scnt; ++j) {
                    const unsigned word = sk_v32[j * 32 + (t128 >> 2)];
                    const float norm = smem_u.cold.sks[j][t128 >> 6];
                    const unsigned byte = word >> ((t128 & 3) * 8);
                    const float lo = float(ov_s4_unpack_nib(byte)) * norm;
                    const float hi = float(ov_s4_unpack_nib(byte >> 4)) * norm;
                    if (lo != 0.f || hi != 0.f) {
                        const float4 w4 = reinterpret_cast<const float4*>(smem_u.cold.weights[sub_off + j])[vg];
                        ov_saw_accum_v4_4h(acc, w4, lo, hi);
                    }
                }
                __syncthreads();
            }
        }
    }

    // Segment 2: Hot H128-FP16 [hot_lo, end) — exact HotTile=4.
    {
#pragma unroll 1
        for (int base = sa.hot_lo; base < sa.end; base += HotTile) {
            const int count = min(HotTile, sa.end - base);
            {
                const int wave = tid >> 5;
                const int lane = tid & 31;
                if (wave < count) {
                    const int kvh = sa.kv_heads;
                    const int kh_l = sa.kh;
                    const size_t row0 = size_t((base + wave) & 127) * kvh + kh_l;
                    const auto* hot_k_u4 = reinterpret_cast<const uint4*>(uintptr_t(sa.hot_k));
                    smem_u.hot.sh[wave * 32 + lane] = hot_k_u4[row0 * 32 + lane];
                }
            }
            __syncthreads();

            {
                const int h = t128 >> 4;
                const int l16 = t128 & 15;
                const float4* qh = reinterpret_cast<const float4*>(uintptr_t(sa.query)) +
                    (sa.kh * 8 + h) * 64 + l16 * 4;
                float ds[2] = {0.f, 0.f};
                {
                    const float sc_l = sa.scale;
                    int qz = 0;
                    asm volatile("" : "+R"(qz) :: "memory");
                    float4 q0 = qh[qz + 0];
                    float4 q1 = qh[qz + 1];
                    q0.x *= sc_l; q0.y *= sc_l; q0.z *= sc_l; q0.w *= sc_l;
                    q1.x *= sc_l; q1.y *= sc_l; q1.z *= sc_l; q1.w *= sc_l;
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int i = k * 2 + vg;
                        if (i < count) {
                            const uint4 k0 = smem_u.hot.sh[i * 32 + l16 * 2];
                            ds[k] = ov_saw_dot_f16x8(k0, q0, q1, 0.f);
                        }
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
                    for (int k = 0; k < 2; ++k) {
                        const int i = k * 2 + vg;
                        if (i < count) {
                            const uint4 k1 = smem_u.hot.sh[i * 32 + l16 * 2 + 1];
                            float d = ov_saw_dot_f16x8(k1, q2, q3, ds[k]);
#pragma unroll
                            for (int off = 8; off; off >>= 1) d += __shfl_xor(d, off, 16);
                            if (l16 == 0) smem_u.hot.weights[i][h] = d;
                        }
                    }
                }
            }
            __syncthreads();

            {
                const int wave = tid >> 5;
                const int lane = tid & 31;
                if (wave < count) {
                    const int kvh = sa.kv_heads;
                    const int kh_l = sa.kh;
                    const size_t row0 = size_t((base + wave) & 127) * kvh + kh_l;
                    const auto* hot_v_u4 = reinterpret_cast<const uint4*>(uintptr_t(sa.hot_v));
                    smem_u.hot.sh[wave * 32 + lane] = hot_v_u4[row0 * 32 + lane];
                }
                const float dot = lane < count ? smem_u.hot.weights[lane][wave] : -INFINITY;
                float peak = fmaxf(top, dot);
#pragma unroll
                for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
                const float factor = peak == -INFINITY ? 1.f : expf(top - peak);
                float z = peak == -INFINITY ? 0.f : expf(dot - peak);
                if (lane < count) smem_u.hot.weights[lane][wave] = z;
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
            const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);
#pragma unroll 1
            for (int j = 0; j < count; ++j) {
                const uint32_t vp = sh_u32[j * 128 + t128];
                const float lo = __half2float(__ushort_as_half(vp & 0xffffu));
                const float hi = __half2float(__ushort_as_half(vp >> 16));
                if (lo != 0.f || hi != 0.f) {
                    const float4 w4 = reinterpret_cast<const float4*>(smem_u.hot.weights[j])[vg];
                    ov_saw_accum_v4_4h(acc, w4, lo, hi);
                }
            }
            __syncthreads();
        }
    }

    asm volatile("" ::: "memory");
    const int kh_e = sa.kh;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h_base = vg * 4;
    if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {
        if (lane == 0) shrink[wave] = sum;
        __syncthreads();
        float* out_e = reinterpret_cast<float*>(uintptr_t(sa.out));
        float (*smem_v)[256] = reinterpret_cast<float (*)[256]>(smem_u.sk);
        const int group = (t128 >> 5) & 1;
#pragma unroll 1
        for (int hh = 0; hh < 4; ++hh) {
            reinterpret_cast<float2*>(smem_v[vg])[t128] = make_float2(acc[hh][0], acc[hh][1]);
            __syncthreads();
            if (t128 < 64) {
                const int head_local = h_base + hh;
                const float total = shrink[head_local];
                const float denom = total > 0.f ? kUnit / total : 0.f;
                float x[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x[j] = smem_v[vg][group * 128 + j * 32 + lane];
                }
                ov_saw_wht128_store(x, denom, out_e, kh_e * 8 + head_local, group, lane);
            }
            if (hh < 3) __syncthreads();
        }
        return;
    }

    float* rec_e = reinterpret_cast<float*>(uintptr_t(sa.rec));
    const int stride_e = sa.stride;
    const int split_e = sa.split;
    if (lane == 0) {
        float* hdr = ov_saw_record(rec_e, kh_e, wave, stride_e, split_e);
        hdr[0] = top;
        hdr[1] = sum;
    }
#pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        reinterpret_cast<float2*>(ov_saw_record(rec_e, kh_e, h_base + hh, stride_e, split_e) + 2)[t128] =
            make_float2(acc[hh][0], acc[hh][1]);
    }
}

template<QsaFuseMode FuseMode>
__global__ void __launch_bounds__(256, 4) ov_saw_skinny_hot_256t_dual(
    const float* query, const uint8_t* kc, const uint16_t* ks,
    const uint8_t* vc, const uint16_t* vs,
    const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int kv_heads, int64_t pos, const long long* at,
    int room, int delta, float scale, int splits, int stride,
    float* out = nullptr) {
    ov_saw_regq_hottail_scan_256t_dual<FuseMode>(
        query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, int(blockIdx.x), int(blockIdx.y), out);
}

template<QsaFuseMode FuseMode>
__global__ void __launch_bounds__(256, 4) ov_saw_skinny_window_hot_256t_dual(
    const float* query, const uint8_t* kc, const uint16_t* ks,
    const uint8_t* vc, const uint16_t* vs,
    const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, int splits, int stride,
    float* out = nullptr) {
    const int t = int(blockIdx.z);
    if (t >= tokens) return;
    const int kh = int(blockIdx.x);
    const size_t q_off = size_t(first + t) * size_t(heads) * 256u;
    const size_t r_off = size_t(t) * size_t(heads) * size_t(stride);
    const size_t o_off = size_t(first + t) * size_t(heads) * 256u;
    const int delta = whole ? (first + tokens) : (first + t + 1);
    ov_saw_regq_hottail_scan_256t_dual<FuseMode>(
        query + q_off, kc, ks, vc, vs, hot_k, hot_v, rec + r_off, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, kh, int(blockIdx.y),
        out ? (out + o_off) : nullptr);
}
#endif



#if defined(__MUSA_BUILD__)
// A 256-thread block loads overlapping K/V rows once for two tokens.
// Grid: dim3(kv_heads, splits, tokens >> 1), Block: 256 (tloc = tid >> 7 in {0, 1}, ltid = tid & 127).
// Wave CDM-10A-3A: <=64 VGPR (__launch_bounds__(256, 4)), compact s_args (total raw SMEM = 2,504 B <= 2,540 B),
// zero Cold K/V double-buffer register bloat, and Cold V sub_off==0 overlapped with Softmax barrier (9->8 barriers/Tile, 0-ULP).
template<bool ColdDp4a = false>
__global__ void __launch_bounds__(256, 4) ov_saw_skinny_window2_hot(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs,
    const uint16_t* __restrict__ hot_k, const uint16_t* __restrict__ hot_v,
    float* __restrict__ rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, int splits, int stride) {
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
    constexpr int SubTile = 8;

    if (int(blockIdx.z) * 2 + 1 >= tokens) return;

    alignas(16) __shared__ union {
        struct {
            uint4 sk[SubTile][8];          // 1,024 B (shared across 2 tokens)
            float sks[SubTile][2];         //    64 B (shared across 2 tokens)
            uint32_t sk_ksum[SubTile][2];  //    64 B (ColdDp4a shared 128-dim ksum)
            float weights[2][Tile][8];     // 1,024 B (16B-aligned per token) -> 2,176 B
            union {
                uint32_t ksum_tmp[SubTile][4]; // 128 B (0-shfl ColdDp4a 4-lane scratch)
                float red[32];                 // 128 B (0-shfl Cold dot/softmax scratch)
            } red_u;                       // -> 2,304 B (matches hot)
        } cold;
        struct {
            uint4 sh[HotTile * 32];        // 2,048 B (shared across 2 tokens)
            float weights[2][HotTile][8];  //   256 B (16B-aligned per token) -> 2,304 B
        } hot;
    } smem_u;
    __shared__ float shrink[2][8]; // 64 B
    __shared__ struct {
        union {
            struct { uint64_t kc, ks, vc, vs; } c;   // 32 B (Cold-only pointers)
            float hot_red[8];                        // 32 B (0-shfl Hot dot/softmax scratch)
        } ptr_or_red;
        uint64_t hot_k, hot_v, rec;                  // 24 B (56 B total with ptr_or_red)
        int c_beg, c_end, h_beg, h_end;              // 16 B
        int c_lo[2], c_hi[2], h_lo[2], h_hi[2];      // 32 B
        int kv_heads, heads, kh, split, stride, first, t_pair; // 28 B
        unsigned empty_mask;                         //  4 B -> 136 B total
    } s_args;
    static_assert(sizeof(smem_u) + sizeof(shrink) + sizeof(s_args) <= 2540u,
                  "ov_saw_skinny_window2_hot static SMEM must stay <= 2,540 B for mp_21 3 KiB cliff");

    const int tid = int(threadIdx.x);
    const int tloc = tid >> 7;
    const int ltid = tid & 127;
    const int lane = ltid & 31;
    const int wave = ltid >> 5;

    if (tid == 0) {
        const int tp = int(blockIdx.z) * 2;
        const int kh0 = int(blockIdx.x);
        const int sp0 = int(blockIdx.y);
        const int64_t p_cur = at ? *at : pos;
        const int delta0 = whole ? (first + tokens) : (first + tp + 1);
        const int delta1 = whole ? (first + tokens) : (first + tp + 2);
        const int n0 = int(ov_visible(p_cur, delta0, room));
        const int n1 = int(ov_visible(p_cur, delta1, room));

        int begin0, end0, begin1, end1;
        ov_saw_split_range<Tile>(n0, sp0, splits, begin0, end0);
        ov_saw_split_range<Tile>(n1, sp0, splits, begin1, end1);

        const int cold_end0 = n0 & ~63;
        const int cold_hi0 = min(end0, cold_end0);
        const int hot_lo0 = max(begin0, cold_end0);

        const int cold_end1 = n1 & ~63;
        const int cold_hi1 = min(end1, cold_end1);
        const int hot_lo1 = max(begin1, cold_end1);

        const bool has_c0 = (begin0 < cold_hi0);
        const bool has_c1 = (begin1 < cold_hi1);
        s_args.c_beg = (has_c0 && has_c1) ? min(begin0, begin1) : (has_c0 ? begin0 : (has_c1 ? begin1 : 0));
        s_args.c_end = (has_c0 && has_c1) ? max(cold_hi0, cold_hi1) : (has_c0 ? cold_hi0 : (has_c1 ? cold_hi1 : 0));

        const bool has_h0 = (hot_lo0 < end0);
        const bool has_h1 = (hot_lo1 < end1);
        s_args.h_beg = (has_h0 && has_h1) ? min(hot_lo0, hot_lo1) : (has_h0 ? hot_lo0 : (has_h1 ? hot_lo1 : 0));
        s_args.h_end = (has_h0 && has_h1) ? max(end0, end1) : (has_h0 ? end0 : (has_h1 ? end1 : 0));

        s_args.c_lo[0] = begin0;   s_args.c_lo[1] = begin1;
        s_args.c_hi[0] = cold_hi0; s_args.c_hi[1] = cold_hi1;
        s_args.h_lo[0] = hot_lo0;  s_args.h_lo[1] = hot_lo1;
        s_args.h_hi[0] = end0;     s_args.h_hi[1] = end1;
        s_args.empty_mask = (begin0 >= end0 ? 1u : 0u) | (begin1 >= end1 ? 2u : 0u);

        s_args.ptr_or_red.c.kc = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kc));
        s_args.ptr_or_red.c.ks = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ks));
        s_args.ptr_or_red.c.vc = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vc));
        s_args.ptr_or_red.c.vs = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vs));
        s_args.hot_k = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hot_k));
        s_args.hot_v = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hot_v));
        s_args.rec = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rec));
        s_args.kv_heads = kv_heads;
        s_args.heads = heads;
        s_args.kh = kh0;
        s_args.split = sp0;
        s_args.stride = stride;
        s_args.first = first;
        s_args.t_pair = tp;
    }
    __syncthreads();

    // Keep each phase's addresses and bounds out of the other phase's register live range.
    const volatile auto& sa = s_args;
    const auto empty = [&] { return (sa.empty_mask & (1u << tloc)) != 0u; };
    const auto record_base = [&] {
        return reinterpret_cast<float*>(static_cast<size_t>(sa.rec)) +
               size_t(sa.t_pair + tloc) * size_t(sa.heads) * size_t(sa.stride);
    };

    if (sa.empty_mask == 3u) {
        if (ltid < 8) {
            float* hdr = ov_saw_record(record_base(), sa.kh, ltid, sa.stride, sa.split);
            hdr[0] = -INFINITY;
            hdr[1] = 0.0f;
        }
        return;
    }

    float acc[8][2]{};
    float top[2]{-INFINITY, -INFINITY};
    float sum[2]{};

    // Segment 1: Cold SAW4 union [c_beg, c_end) across active tokens (Tile=16, SubTile=8).
    if (sa.c_beg < sa.c_end) {
        OvSawQ16 q16{};
        if constexpr (ColdDp4a) {
            if (!empty()) {
                const int h = ltid >> 4;
                const int l16 = ltid & 15;
                const size_t q_off = size_t(sa.first + sa.t_pair + tloc) * size_t(sa.heads) * 256u;
                const float4* qh = reinterpret_cast<const float4*>(query + q_off) + (sa.kh * 8 + h) * 64 + l16 * 4;
                q16 = ov_saw_quant_q128_u16_pair(qh, scale);
            }
        }

#pragma unroll 1
        for (int base = sa.c_beg; base < sa.c_end; base += Tile) {
            const int load_cnt = min(Tile, sa.c_end - base);
            const int my_cnt = (base >= sa.c_lo[tloc] && base < sa.c_hi[tloc])
                ? min(Tile, sa.c_hi[tloc] - base) : 0;
            const bool my_act = (my_cnt > 0);

#pragma unroll 1
            for (int sub_off = 0; sub_off < load_cnt; sub_off += SubTile) {
                const int scnt = min(SubTile, load_cnt - sub_off);
                {
                    const int sub = ltid & 7;
                    const int i0 = ltid >> 3;
                    const int kvh = sa.kv_heads;
                    const int kh_l = sa.kh;
                    uint32_t ksum_part = 0u;
                    if (tloc == 0) {
                        if (i0 < scnt) {
                            const size_t row0 = size_t(base + sub_off + i0) * kvh + kh_l;
                            const auto* key = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.ptr_or_red.c.kc));
                            uint4 kv = key[row0 * 8 + sub];
                            if constexpr (ColdDp4a) {
                                ksum_part = ov_saw_xor_and_sum_u4(kv);
                            }
                            smem_u.cold.sk[i0][sub] = kv;
                        }
                    }
                    if constexpr (ColdDp4a) {
#pragma unroll
                        for (int half_id = 0; half_id < 2; ++half_id) {
                            if (tloc == 0 && i0 < scnt && (sub >> 2) == half_id) {
                                smem_u.cold.red_u.ksum_tmp[i0][sub & 3] = ksum_part;
                            }
                            __syncthreads();
                            if (tloc == 0 && i0 < scnt && (sub >> 2) == half_id && (sub & 3) == 0) {
                                const uint32_t* kt = smem_u.cold.red_u.ksum_tmp[i0];
                                smem_u.cold.sk_ksum[i0][half_id] = (kt[0] + kt[1]) + (kt[2] + kt[3]);
                            }
                            __syncthreads();
                        }
                    }
                    if (tid < scnt) {
                        const auto* ksp = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.ptr_or_red.c.ks)) +
                                          (size_t(base + sub_off + tid) * kvh + kh_l) * 2;
                        smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(ksp[0]));
                        smem_u.cold.sks[tid][1] = __half2float(__ushort_as_half(ksp[1]));
                    }
                }
                __syncthreads();

                if constexpr (ColdDp4a) {
                    if (my_act && sub_off < my_cnt) {
                        const int my_scnt = min(SubTile, my_cnt - sub_off);
                        const int h = ltid >> 4;
                        const int l16 = ltid & 15;
                        const int half_id = l16 >> 3;
                        const uint2* sk_u64 = reinterpret_cast<const uint2*>(smem_u.cold.sk);
#pragma unroll 1
                        for (int i = 0; i < my_scnt; ++i) {
                            const uint2 w01 = sk_u64[i * 16 + l16];
                            const float d = ov_saw_dot_u4_dp4a_half(
                                w01.x, w01.y, q16, smem_u.cold.sk_ksum[i][half_id], smem_u.cold.sks[i][half_id]);
                            if (l16 == 0) smem_u.cold.weights[tloc][sub_off + i][h] = d;
                        }
                    }
                } else {
                    const int my_scnt = (my_act && sub_off < my_cnt) ? min(SubTile, my_cnt - sub_off) : 0;
                    const int h = ltid >> 4;
                    const int l16 = ltid & 15;
                    const int half_id = l16 >> 3;
                    const uint2* sk_u64 = reinterpret_cast<const uint2*>(smem_u.cold.sk);
                    const size_t q_off = size_t(sa.first + sa.t_pair + tloc) * size_t(sa.heads) * 256u;
                    const float4* qh = reinterpret_cast<const float4*>(query + q_off) + (sa.kh * 8 + h) * 64 + l16 * 4;
#pragma unroll 1
                    for (int i = 0; i < scnt; ++i) {
                        const bool do_i = (i < my_scnt);
                        float d = 0.f;
                        if (do_i) {
                            const uint2 w01 = sk_u64[i * 16 + l16];
                            const float sk_s = smem_u.cold.sks[i][half_id];
                            {
                                int qz = 0;
                                asm volatile("" : "+R"(qz) :: "memory");
                                float4 q0 = qh[qz + 0];
                                float4 q1 = qh[qz + 1];
                                q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
                                q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;
                                d = ov_saw_dot_s4_f4_half(w01.x, q0, q1, 0.f);
                            }
                            {
                                int qz = 0;
                                asm volatile("" : "+R"(qz) :: "memory");
                                float4 q2 = qh[qz + 2];
                                float4 q3 = qh[qz + 3];
                                q2.x *= scale; q2.y *= scale; q2.z *= scale; q2.w *= scale;
                                q3.x *= scale; q3.y *= scale; q3.z *= scale; q3.w *= scale;
                                d = ov_saw_dot_s4_f4_half(w01.y, q2, q3, d) * sk_s;
                            }
                        }
                        // 0-shfl SMEM 16-lane tree sum (2 heads x 16 lanes = 32 floats in cold.red_u.red).
#pragma unroll
                        for (int t_sel = 0; t_sel < 2; ++t_sel) {
#pragma unroll
                            for (int hg = 0; hg < 4; ++hg) {
                                if (do_i && tloc == t_sel && (h >> 1) == hg) {
                                    smem_u.cold.red_u.red[(h & 1) * 16 + l16] = d;
                                }
                                __syncthreads();
                                if (do_i && tloc == t_sel && (h >> 1) == hg && l16 == 0) {
                                    const float* r = &smem_u.cold.red_u.red[(h & 1) * 16];
                                    const float s0 = (r[0] + r[8]) + (r[1] + r[9]);
                                    const float s1 = (r[2] + r[10]) + (r[3] + r[11]);
                                    const float s2 = (r[4] + r[12]) + (r[5] + r[13]);
                                    const float s3 = (r[6] + r[14]) + (r[7] + r[15]);
                                    smem_u.cold.weights[tloc][sub_off + i][h] = (s0 + s1) + (s2 + s3);
                                }
                                __syncthreads();
                            }
                        }
                    }
                }
                __syncthreads();
            }

            // Overlap Cold V sub_off==0 load into freed smem_u.cold.sk/sks during Softmax (9->8 barriers/Tile, 0-ULP).
            {
                const int scnt0 = min(SubTile, load_cnt);
                const int sub = ltid & 7;
                const int i0 = ltid >> 3;
                const int kvh = sa.kv_heads;
                const int kh_l = sa.kh;
                if (tloc == 0 && i0 < scnt0) {
                    const size_t row0 = size_t(base + i0) * kvh + kh_l;
                    const auto* value = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.ptr_or_red.c.vc));
                    smem_u.cold.sk[i0][sub] = value[row0 * 8 + sub];
                }
                if (tid < scnt0) {
                    const auto* vsp = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.ptr_or_red.c.vs)) +
                                      (size_t(base + tid) * kvh + kh_l) * 2;
                    smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(vsp[0]));
                    smem_u.cold.sks[tid][1] = __half2float(__ushort_as_half(vsp[1]));
                }
            }
            // 0-shfl SMEM online softmax over Tile=16 active lanes (reuses cold.red_u.red[0..15]).
#pragma unroll
            for (int t_sel = 0; t_sel < 2; ++t_sel) {
#pragma unroll
                for (int w_sel = 0; w_sel < 4; ++w_sel) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const bool sel = my_act && (tloc == t_sel) && (wave == w_sel);
                        const int hh = 2 * wave + j;
                        const float dot = (sel && lane < my_cnt) ? smem_u.cold.weights[tloc][lane][hh] : -INFINITY;
                        if (sel && lane < Tile) {
                            smem_u.cold.red_u.red[lane] = fmaxf(top[j], dot);
                        }
                        __syncthreads();
                        float peak = -INFINITY;
                        float factor = 1.f;
                        float z_val = 0.f;
                        if (sel) {
                            const float* r = smem_u.cold.red_u.red;
                            const float m0 = fmaxf(fmaxf(r[0], r[8]), fmaxf(r[1], r[9]));
                            const float m1 = fmaxf(fmaxf(r[2], r[10]), fmaxf(r[3], r[11]));
                            const float m2 = fmaxf(fmaxf(r[4], r[12]), fmaxf(r[5], r[13]));
                            const float m3 = fmaxf(fmaxf(r[6], r[14]), fmaxf(r[7], r[15]));
                            peak = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
                            factor = (peak == -INFINITY) ? 1.f : expf(top[j] - peak);
                            z_val = (peak == -INFINITY) ? 0.f : expf(dot - peak);
                            if (lane < my_cnt) smem_u.cold.weights[tloc][lane][hh] = z_val;
                        }
                        __syncthreads();
                        if (sel && lane < Tile) {
                            smem_u.cold.red_u.red[lane] = z_val;
                        }
                        __syncthreads();
                        if (sel) {
                            const float* r = smem_u.cold.red_u.red;
                            const float z0 = (r[0] + r[8]) + (r[1] + r[9]);
                            const float z1 = (r[2] + r[10]) + (r[3] + r[11]);
                            const float z2 = (r[4] + r[12]) + (r[5] + r[13]);
                            const float z3 = (r[6] + r[14]) + (r[7] + r[15]);
                            const float z = (z0 + z1) + (z2 + z3);
                            sum[j] = fmaf(sum[j], factor, z);
                            top[j] = peak;
                            if (lane == 0) shrink[tloc][hh] = factor;
                        }
                        __syncthreads();
                    }
                }
            }

            if (my_act) {
                uint32_t allzero = 0u;
#pragma unroll
                for (int hh = 0; hh < 8; ++hh) allzero |= shrink[tloc][hh] != 0.f ? 1u : 0u;
                if (allzero != 0u) {
#pragma unroll
                    for (int hh = 0; hh < 8; ++hh) {
                        acc[hh][0] *= shrink[tloc][hh];
                        acc[hh][1] *= shrink[tloc][hh];
                    }
                }
            }
#pragma unroll 1
            for (int sub_off = 0; sub_off < load_cnt; sub_off += SubTile) {
                if (sub_off > 0) {
                    const int scnt = min(SubTile, load_cnt - sub_off);
                    const int sub = ltid & 7;
                    const int i0 = ltid >> 3;
                    const int kvh = sa.kv_heads;
                    const int kh_l = sa.kh;
                    if (tloc == 0 && i0 < scnt) {
                        const size_t row0 = size_t(base + sub_off + i0) * kvh + kh_l;
                        const auto* value = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.ptr_or_red.c.vc));
                        smem_u.cold.sk[i0][sub] = value[row0 * 8 + sub];
                    }
                    if (tid < scnt) {
                        const auto* vsp = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.ptr_or_red.c.vs)) +
                                          (size_t(base + sub_off + tid) * kvh + kh_l) * 2;
                        smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(vsp[0]));
                        smem_u.cold.sks[tid][1] = __half2float(__ushort_as_half(vsp[1]));
                    }
                    __syncthreads();
                }

                if (my_act && sub_off < my_cnt) {
                    const int my_scnt = min(SubTile, my_cnt - sub_off);
                    const uint32_t* sk_v32 = reinterpret_cast<const uint32_t*>(smem_u.cold.sk);
                    const int word_idx = ltid >> 2;
                    const int norm_idx = ltid >> 6;
                    const int shift = (ltid & 3) * 8;
#pragma unroll 1
                    for (int j = 0; j < my_scnt; ++j) {
                        const unsigned word = sk_v32[j * 32 + word_idx];
                        const float norm = smem_u.cold.sks[j][norm_idx];
                        const unsigned byte = word >> shift;
                        const float lo = float(ov_s4_unpack_nib(byte)) * norm;
                        const float hi = float(ov_s4_unpack_nib(byte >> 4)) * norm;
                        if (lo != 0.f || hi != 0.f) {
                            const float4* wp = reinterpret_cast<const float4*>(smem_u.cold.weights[tloc][sub_off + j]);
                            ov_saw_accum_hot_v8_f4(acc, wp, lo, hi);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Segment 2: Hot H128-FP16 union [h_beg, h_end) across active tokens (HotTile=4).
    if (sa.h_beg < sa.h_end) {
        // Cold-phase pointers (kc/ks/vc/vs) are dead after Cold loop trailing __syncthreads().
        float* const hot_red = s_args.ptr_or_red.hot_red;
#pragma unroll 1
        for (int base = sa.h_beg; base < sa.h_end; base += HotTile) {
            const int h_load_cnt = min(HotTile, sa.h_end - base);
            const int my_cnt = (base >= sa.h_lo[tloc] && base < sa.h_hi[tloc])
                ? min(HotTile, sa.h_hi[tloc] - base) : 0;
            if (tloc == 0 && wave < h_load_cnt) {
                const size_t row0 = size_t((base + wave) & 127) * sa.kv_heads + sa.kh;
                const auto* hot_k_u4 = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.hot_k));
                smem_u.hot.sh[wave * 32 + lane] = hot_k_u4[row0 * 32 + lane];
            }
            __syncthreads();

            {
                const int h = ltid >> 4;
                const int l16 = ltid & 15;
                const size_t q_off = size_t(sa.first + sa.t_pair + tloc) * size_t(sa.heads) * 256u;
                const float4* qh = reinterpret_cast<const float4*>(query + q_off) + (sa.kh * 8 + h) * 64 + l16 * 4;
#pragma unroll 1
                for (int i = 0; i < h_load_cnt; ++i) {
                    const bool do_i = (my_cnt > 0 && i < my_cnt);
                    float d = 0.f;
                    if (do_i) {
                        {
                            const uint4 k0 = smem_u.hot.sh[i * 32 + l16 * 2];
                            int qz = 0;
                            asm volatile("" : "+R"(qz) :: "memory");
                            float4 q0 = qh[qz + 0];
                            float4 q1 = qh[qz + 1];
                            q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
                            q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;
                            d = ov_saw_dot_f16x8(k0, q0, q1, 0.f);
                        }
                        {
                            const uint4 k1 = smem_u.hot.sh[i * 32 + l16 * 2 + 1];
                            int qz = 0;
                            asm volatile("" : "+R"(qz) :: "memory");
                            float4 q2 = qh[qz + 2];
                            float4 q3 = qh[qz + 3];
                            q2.x *= scale; q2.y *= scale; q2.z *= scale; q2.w *= scale;
                            q3.x *= scale; q3.y *= scale; q3.z *= scale; q3.w *= scale;
                            d = ov_saw_dot_f16x8(k1, q2, q3, d);
                        }
                    }
                    // 0-shfl SMEM 16-lane tree sum using hot_red[8] in two 8-lane halves.
#pragma unroll
                    for (int t_sel = 0; t_sel < 2; ++t_sel) {
#pragma unroll
                        for (int h_sel = 0; h_sel < 8; ++h_sel) {
                            const bool sel = do_i && (tloc == t_sel) && (h == h_sel);
                            float acc_d = 0.f;
#pragma unroll
                            for (int half_l = 0; half_l < 2; ++half_l) {
                                if (sel && (l16 >> 3) == half_l) {
                                    hot_red[l16 & 7] = d;
                                }
                                __syncthreads();
                                if (sel && l16 == 0) {
                                    acc_d += ((hot_red[0] + hot_red[1]) + (hot_red[2] + hot_red[3])) +
                                             ((hot_red[4] + hot_red[5]) + (hot_red[6] + hot_red[7]));
                                }
                                __syncthreads();
                            }
                            if (sel && l16 == 0) {
                                smem_u.hot.weights[tloc][i][h] = acc_d;
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (tloc == 0 && wave < h_load_cnt) {
                const size_t row0 = size_t((base + wave) & 127) * sa.kv_heads + sa.kh;
                const auto* hot_v_u4 = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.hot_v));
                smem_u.hot.sh[wave * 32 + lane] = hot_v_u4[row0 * 32 + lane];
            }
            // 0-shfl SMEM online softmax over HotTile=4 active lanes (reuses hot_red[0..3]).
#pragma unroll
            for (int t_sel = 0; t_sel < 2; ++t_sel) {
#pragma unroll
                for (int w_sel = 0; w_sel < 4; ++w_sel) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const bool sel = (my_cnt > 0) && (tloc == t_sel) && (wave == w_sel);
                        const int hh = 2 * wave + j;
                        const float dot = (sel && lane < my_cnt) ? smem_u.hot.weights[tloc][lane][hh] : -INFINITY;
                        if (sel && lane < HotTile) {
                            hot_red[lane] = fmaxf(top[j], dot);
                        }
                        __syncthreads();
                        float peak = -INFINITY;
                        float factor = 1.f;
                        float z_val = 0.f;
                        if (sel) {
                            peak = fmaxf(fmaxf(hot_red[0], hot_red[1]),
                                         fmaxf(hot_red[2], hot_red[3]));
                            factor = (peak == -INFINITY) ? 1.f : expf(top[j] - peak);
                            z_val = (peak == -INFINITY) ? 0.f : expf(dot - peak);
                            if (lane < my_cnt) smem_u.hot.weights[tloc][lane][hh] = z_val;
                        }
                        __syncthreads();
                        if (sel && lane < HotTile) {
                            hot_red[lane] = z_val;
                        }
                        __syncthreads();
                        if (sel) {
                            const float z = (hot_red[0] + hot_red[1]) + (hot_red[2] + hot_red[3]);
                            sum[j] = fmaf(sum[j], factor, z);
                            top[j] = peak;
                            if (lane == 0) shrink[tloc][hh] = factor;
                        }
                        __syncthreads();
                    }
                }
            }

            if (my_cnt > 0) {
                uint32_t allzero = 0u;
#pragma unroll
                for (int hh = 0; hh < 8; ++hh) allzero |= shrink[tloc][hh] != 0.f ? 1u : 0u;
                if (allzero != 0u) {
#pragma unroll
                    for (int hh = 0; hh < 8; ++hh) {
                        acc[hh][0] *= shrink[tloc][hh];
                        acc[hh][1] *= shrink[tloc][hh];
                    }
                }
                const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);
#pragma unroll 1
                for (int j = 0; j < my_cnt; ++j) {
                    const uint32_t vp = sh_u32[j * 128 + ltid];
                    const float lo = __half2float(__ushort_as_half(vp & 0xffffu));
                    const float hi = __half2float(__ushort_as_half(vp >> 16));
                    if (lo != 0.f || hi != 0.f) {
                        const float4* wp = reinterpret_cast<const float4*>(smem_u.hot.weights[tloc][j]);
                        ov_saw_accum_hot_v8_f4(acc, wp, lo, hi);
                    }
                }
            }
            __syncthreads();
        }
    }

    float* const my_rec = record_base();
    const int kh_o = sa.kh;
    const int stride_o = sa.stride;
    const int split_o = sa.split;
    if (empty()) {
        if (ltid < 8) {
            float* hdr = ov_saw_record(my_rec, kh_o, ltid, stride_o, split_o);
            hdr[0] = -INFINITY;
            hdr[1] = 0.0f;
        }
        return;
    }

    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float* hdr = ov_saw_record(my_rec, kh_o, wave * 2 + j, stride_o, split_o);
            hdr[0] = top[j];
            hdr[1] = sum[j];
        }
    }
#pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        reinterpret_cast<float2*>(ov_saw_record(my_rec, kh_o, hh, stride_o, split_o) + 2)[ltid] =
            make_float2(acc[hh][0], acc[hh][1]);
    }
}
#endif

// Wave M10-L: QGroups=4 (2 Q-Heads/CTA, 64T/head) 0-Atomic 0-Merge Direct WHT128 Attention!
// Expands B=2 (tokens=2, kv_heads=2) from 4 CTAs -> 16 CTAs (and B=4 -> 32 CTAs) with ZERO
// score_ traffic, ZERO atomics, ZERO merge launches, -24 VGPR (1 float4 qr + acc[2][2]),
// and 2,160 B raw SMEM (ELF ~2,692 B <= 3,072 B S80 4-Cluster cliff) across bound <= 2048!
__device__ __forceinline__ void ov_saw_regq_hottail_qg4_scan(
    const float* __restrict__ query, const uint8_t* __restrict__ kc, const uint16_t* __restrict__ ks,
    const uint8_t* __restrict__ vc, const uint16_t* __restrict__ vs,
    const uint16_t* __restrict__ hot_k, const uint16_t* __restrict__ hot_v,
    int kv_heads, int64_t pos, int room, int delta, float scale,
    int kh, int qg, float* __restrict__ out) {
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
    constexpr int SubTile = 8;
    alignas(16) __shared__ union {
        uint4 sk[HotTile * 32]; // 2,048 B alias for 1-pass WHT128 smem_v[2][256]
        struct {
            uint4 sk[SubTile][8];      // 1,024 B
            float sks[SubTile][2];     //    64 B
            float dots[Tile][2][2];    //   256 B
            float weights[Tile][2];    //   128 B -> 1,472 B
        } cold;
        struct {
            uint4 sh[HotTile * 32];    // 2,048 B
            float dots[HotTile][2][2]; //    64 B
            float weights[HotTile][2]; //    32 B -> 2,144 B
        } hot;
    } smem_u;
    static_assert(sizeof(smem_u.sk) >= 2u * 256u * sizeof(float),
                  "smem_u.sk must hold 1-pass smem_v[2][256] (2048 B)");
    __shared__ float shrink[2];
    __shared__ float s_sum[2];

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int h_loc = tid >> 6;         // 0..1 (2 Q heads per CTA)
    const int l64 = tid & 63;           // 0..63 (4 dims per thread)
    const int half_id = l64 >> 5;       // 0..1 (0: d[0..127], 1: d[128..255])
    const int sub = tid & 7;
    const int i0 = tid >> 3;
    const int head_base = kh * 8 + qg * 2;
    const int n = int(ov_visible(pos, delta, room));

    if (n <= 0) {
        const float2 z2 = make_float2(0.0f, 0.0f);
        reinterpret_cast<float2*>(out + size_t(head_base + 0) * 256u)[tid] = z2;
        reinterpret_cast<float2*>(out + size_t(head_base + 1) * 256u)[tid] = z2;
        return;
    }

    const float4 qv = reinterpret_cast<const float4*>(query)[size_t(head_base + h_loc) * 64u + size_t(l64)];
    const float4 qr = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);

    float acc[2][2]{};
    float top = -INFINITY;
    float sum = 0.0f;

    const int cold_end = n & ~63;
    const auto* key = reinterpret_cast<const uint4*>(kc);
    const auto* value = reinterpret_cast<const uint4*>(vc);
    const auto* hot_k_u4 = reinterpret_cast<const uint4*>(hot_k);
    const auto* hot_v_u4 = reinterpret_cast<const uint4*>(hot_v);

    // Segment 1: Cold SAW4 [0, cold_end) — 2x8-row SubTile streaming preserves exact Tile=16 softmax.
    for (int base = 0; base < cold_end; base += Tile) {
        const int count = min(Tile, cold_end - base);
        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            if (i0 < scnt) {
                const size_t row0 = size_t(base + sub_off + i0) * size_t(kv_heads) + size_t(kh);
                smem_u.cold.sk[i0][sub] = key[row0 * 8u + size_t(sub)];
            }
            if (tid < scnt) {
                const auto* ksp = ks + (size_t(base + sub_off + tid) * size_t(kv_heads) + size_t(kh)) * 2u;
                smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(ksp[0]));
                smem_u.cold.sks[tid][1] = __half2float(__ushort_as_half(ksp[1]));
            }
            __syncthreads();

            const uint32_t* sk_u32 = reinterpret_cast<const uint32_t*>(smem_u.cold.sk);
            const int w_idx = l64 >> 1;
            const int nib_shift = (l64 & 1) * 16;
            for (int i = 0; i < scnt; ++i) {
                const uint32_t w = sk_u32[i * 32 + w_idx] >> nib_shift;
                float d = fmaf(float(ov_s4_unpack_nib(w)), qr.x, 0.0f);
                d = fmaf(float(ov_s4_unpack_nib(w >> 4)), qr.y, d);
                d = fmaf(float(ov_s4_unpack_nib(w >> 8)), qr.z, d);
                d = fmaf(float(ov_s4_unpack_nib(w >> 12)), qr.w, d);
                d *= smem_u.cold.sks[i][half_id];
#pragma unroll
                for (int off = 16; off; off >>= 1) d += __shfl_xor(d, off, 32);
                if (lane == 0) smem_u.cold.dots[sub_off + i][h_loc][half_id] = d;
            }
            __syncthreads();
        }

        if (half_id == 0) {
            const float dot = lane < count
                ? (smem_u.cold.dots[lane][h_loc][0] + smem_u.cold.dots[lane][h_loc][1])
                : -INFINITY;
            float peak = fmaxf(top, dot);
#pragma unroll
            for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
            const float factor = (peak == -INFINITY) ? 1.0f : expf(top - peak);
            float z = (peak == -INFINITY) ? 0.0f : expf(dot - peak);
            if (lane < count) smem_u.cold.weights[lane][h_loc] = z;
#pragma unroll
            for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
            sum = fmaf(sum, factor, z);
            top = peak;
            if (lane == 0) shrink[h_loc] = factor;
        }
        __syncthreads();

        acc[0][0] *= shrink[0];
        acc[0][1] *= shrink[0];
        acc[1][0] *= shrink[1];
        acc[1][1] *= shrink[1];

        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            if (i0 < scnt) {
                const size_t row0 = size_t(base + sub_off + i0) * size_t(kv_heads) + size_t(kh);
                smem_u.cold.sk[i0][sub] = value[row0 * 8u + size_t(sub)];
            }
            if (tid < scnt) {
                const auto* vsp = vs + (size_t(base + sub_off + tid) * size_t(kv_heads) + size_t(kh)) * 2u;
                smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(vsp[0]));
                smem_u.cold.sks[tid][1] = __half2float(__ushort_as_half(vsp[1]));
            }
            __syncthreads();

            for (int j = 0; j < scnt; ++j) {
                const unsigned word = reinterpret_cast<const uint32_t*>(smem_u.cold.sk[j])[tid >> 2];
                const unsigned byte = word >> ((tid & 3) * 8);
                const float norm = smem_u.cold.sks[j][tid >> 6];
                const float lo = float(ov_s4_unpack_nib(byte)) * norm;
                const float hi = float(ov_s4_unpack_nib(byte >> 4)) * norm;
                const float w0 = smem_u.cold.weights[sub_off + j][0];
                const float w1 = smem_u.cold.weights[sub_off + j][1];
                acc[0][0] = fmaf(w0, lo, acc[0][0]);
                acc[0][1] = fmaf(w0, hi, acc[0][1]);
                acc[1][0] = fmaf(w1, lo, acc[1][0]);
                acc[1][1] = fmaf(w1, hi, acc[1][1]);
            }
            __syncthreads();
        }
    }

    // Segment 2: Hot H128-FP16 [cold_end, n) using 128-ring (& 127) and smem_u.hot.
    for (int base = cold_end; base < n; base += HotTile) {
        const int count = min(HotTile, n - base);
        if (wave < count) {
            const size_t row0 = size_t((base + wave) & 127) * size_t(kv_heads) + size_t(kh);
            smem_u.hot.sh[wave * 32 + lane] = hot_k_u4[row0 * 32u + size_t(lane)];
        }
        __syncthreads();

        for (int i = 0; i < count; ++i) {
            const uint2 kp = reinterpret_cast<const uint2*>(smem_u.hot.sh + i * 32)[l64];
            float d = fmaf(__half2float(__ushort_as_half(kp.x & 0xffffu)), qr.x, 0.0f);
            d = fmaf(__half2float(__ushort_as_half(kp.x >> 16)), qr.y, d);
            d = fmaf(__half2float(__ushort_as_half(kp.y & 0xffffu)), qr.z, d);
            d = fmaf(__half2float(__ushort_as_half(kp.y >> 16)), qr.w, d);
#pragma unroll
            for (int off = 16; off; off >>= 1) d += __shfl_xor(d, off, 32);
            if (lane == 0) smem_u.hot.dots[i][h_loc][half_id] = d;
        }
        __syncthreads();

        if (wave < count) {
            const size_t row0 = size_t((base + wave) & 127) * size_t(kv_heads) + size_t(kh);
            smem_u.hot.sh[wave * 32 + lane] = hot_v_u4[row0 * 32u + size_t(lane)];
        }
        if (half_id == 0) {
            const float dot = lane < count
                ? (smem_u.hot.dots[lane][h_loc][0] + smem_u.hot.dots[lane][h_loc][1])
                : -INFINITY;
            float peak = fmaxf(top, dot);
#pragma unroll
            for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
            const float factor = (peak == -INFINITY) ? 1.0f : expf(top - peak);
            float z = (peak == -INFINITY) ? 0.0f : expf(dot - peak);
            if (lane < count) smem_u.hot.weights[lane][h_loc] = z;
#pragma unroll
            for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
            sum = fmaf(sum, factor, z);
            top = peak;
            if (lane == 0) shrink[h_loc] = factor;
        }
        __syncthreads();

        acc[0][0] *= shrink[0];
        acc[0][1] *= shrink[0];
        acc[1][0] *= shrink[1];
        acc[1][1] *= shrink[1];

        const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);
        for (int j = 0; j < count; ++j) {
            const uint32_t vp = sh_u32[j * 128 + tid];
            const float lo = __half2float(__ushort_as_half(vp & 0xffffu));
            const float hi = __half2float(__ushort_as_half(vp >> 16));
            const float w0 = smem_u.hot.weights[j][0];
            const float w1 = smem_u.hot.weights[j][1];
            acc[0][0] = fmaf(w0, lo, acc[0][0]);
            acc[0][1] = fmaf(w0, hi, acc[0][1]);
            acc[1][0] = fmaf(w1, lo, acc[1][0]);
            acc[1][1] = fmaf(w1, hi, acc[1][1]);
        }
        __syncthreads();
    }

    // 1-Pass Direct WHT128 Epilogue: both heads fit in smem_u.sk (2,048 B -> smem_v[2][256]).
    if (half_id == 0 && lane == 0) {
        s_sum[h_loc] = sum;
    }
    float (*smem_v)[256] = reinterpret_cast<float (*)[256]>(smem_u.sk);
    reinterpret_cast<float2*>(smem_v[0])[tid] = make_float2(acc[0][0], acc[0][1]);
    reinterpret_cast<float2*>(smem_v[1])[tid] = make_float2(acc[1][0], acc[1][1]);
    __syncthreads();

    const int hid = tid >> 6;
    const int group = (tid >> 5) & 1;
    const float total = s_sum[hid];
    const float denom = (total > 0.0f) ? (kUnit / total) : 0.0f;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = smem_v[hid][group * 128 + j * 32 + lane];
    }
    ov_saw_wht128_store(x, denom, out, head_base + hid, group, lane);
}

__global__ void __launch_bounds__(128, 6) ov_saw_skinny_hot_qg4(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    int kv_heads, int64_t pos, const long long* at,
    int room, int delta, float scale, float* out) {
    const int kh = int(blockIdx.x) >> 2;
    const int qg = int(blockIdx.x) & 3;
    ov_saw_regq_hottail_qg4_scan(
        query, kc, ks, vc, vs, hot_k, hot_v, kv_heads,
        at ? *at : pos, room, delta, scale, kh, qg, out);
}

__global__ void __launch_bounds__(128, 6) ov_saw_skinny_window_hot_qg4(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, float* out) {
    const int t = int(blockIdx.z);
    if (t >= tokens) return;
    const int kh = int(blockIdx.x) >> 2;
    const int qg = int(blockIdx.x) & 3;
    const size_t q_off = size_t(first + t) * size_t(heads) * 256u;
    const size_t o_off = size_t(first + t) * size_t(heads) * 256u;
    const int delta = whole ? (first + tokens) : (first + t + 1);
    ov_saw_regq_hottail_qg4_scan(
        query + q_off, kc, ks, vc, vs, hot_k, hot_v, kv_heads,
        at ? *at : pos, room, delta, scale, kh, qg, out + o_off);
}

template<bool ColdDp4a = false, bool Cold16Fast = false>
__global__ void __launch_bounds__(128, 8) ov_saw_selected_hot(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs,
    const uint16_t* __restrict__ hot_k, const uint16_t* __restrict__ hot_v,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ counts, int capacity,
    int64_t total_pos, int total_rows, const long long* __restrict__ at,
    float* __restrict__ rec, int heads, int kv_heads, int first_tok,
    int splits, int stride, float scale) {
    (void)total_rows;
    const int row = blockIdx.z, token = first_tok + row;
    const int32_t cnt = counts[token];
    const int visible = cnt < 0 ? 0 : (cnt > capacity ? capacity : cnt);
    const int32_t* tok_ids = ids + size_t(token) * capacity;
    // Wave CDM-15B: Use per-token visible length (token + 1) matching dense hot_tail cold_end,
    // ensuring 0-ULP window-length invariance (wlen=1/2/3/4) across 64-token archival boundaries!
    const int64_t sel_cold_end = ((at ? int64_t(*at) : total_pos) + int64_t(token + 1)) & ~int64_t(63);
    if constexpr (!Cold16Fast && !ColdDp4a) {
        ov_saw_regq_hottail_scan<true>(
            query + size_t(token) * heads * 256, kc, ks, vc, vs, hot_k, hot_v,
            rec + size_t(row) * heads * stride, kv_heads,
            0, visible, visible, scale, splits, stride, blockIdx.x, blockIdx.y,
            sel_cold_end, tok_ids);
    } else {
        ov_saw_regq_hottail_scan<true, QsaFuseMode::kSplit, false, ColdDp4a, 0, Cold16Fast>(
            query + size_t(token) * heads * 256, kc, ks, vc, vs, hot_k, hot_v,
            rec + size_t(row) * heads * stride, kv_heads,
            0, visible, visible, scale, splits, stride, blockIdx.x, blockIdx.y,
            sel_cold_end, tok_ids);
    }
}
#endif
