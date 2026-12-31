void imma_pack_u8_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                       int row_begin, int row_end) {
    const int k64 = n_in >> 6;
    auto* codes_u32 = reinterpret_cast<uint32_t*>(dst_buf);
    auto* scales = reinterpret_cast<float*>(dst_buf + imma_u8_scales_off(n_in, n_out));
    auto* wsums = reinterpret_cast<uint32_t*>(dst_buf + imma_u8_wsums_off(n_in, n_out));

    uint8_t q64[64];

    for (int r = row_begin; r < row_end; ++r) {
        const float* row_f = src_f32 + size_t(r - row_begin) * size_t(n_in);
        const int b64 = r >> 6;
        const int sub = (r >> 4) & 3;
        const int r16 = r & 15;

        float amax = 0.0f;
        for (int j = 0; j < n_in; ++j) {
            const float a = std::fabs(row_f[j]);
            if (a > amax) amax = a;
        }

        const float scale = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t sum = 0;

        for (int kt = 0; kt < k64; ++kt) {
            const float* src64 = row_f + size_t(kt) * 64u;
            if (amax == 0.0f) {
                std::memset(q64, 128, sizeof(q64));
                sum += 64u * 128u;
            } else {
                for (int j = 0; j < 64; ++j) {
                    int qi = int(std::lrintf(src64[j] * inv));
                    if (qi < -127) qi = -127;
                    else if (qi > 127) qi = 127;
                    const uint8_t u = static_cast<uint8_t>(qi + 128);
                    q64[j] = u;
                    sum += u;
                }
            }
            const size_t tile_u4_base = ((size_t(b64) * size_t(k64) + size_t(kt)) * 4u + size_t(sub)) * 64u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int lane = (r16 << 2) | k4;
                const size_t u32_base = (tile_u4_base + size_t(lane)) * 4u;
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t word = 0;
                    std::memcpy(&word, &q64[ks * 16 + k4 * 4], sizeof(uint32_t));
                    codes_u32[u32_base + size_t(ks)] = word;
                }
            }
        }

        scales[r] = scale;
        wsums[r] = sum;
    }
}

static void* g_repack_gdn_cx_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static constexpr size_t kRepackGdnCxScratchBytes = size_t(64) << 10;
#else
static constexpr size_t kRepackGdnCxScratchBytes = size_t(32) << 10;
#endif
static uint32_t* g_router_top8_done_cnt[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static constexpr unsigned kRouterTop8DoneCntSlots = 4u;
// Wave X80: Per-device zero-atomic BAR32 flag buffer (32 * 32 uint32 = 4 KiB, 128B stride/CTA)
// for Graph-replay-safe sense-reversing / self-clearing cross-CTA barrier in router_fuse_top8.
static uint32_t* g_router_bar32_flags[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static constexpr size_t kRouterBar32FlagWords = 32u * 32u;
// Layout: [0..1023] = arrive flags (32 CTAs x 32-word stride = 128B/CTA),
//         [1024] = monotonic device epoch g_ep, [1025] = timeout diagnostic slot.
static constexpr size_t kRouterBar32AllocWords = kRouterBar32FlagWords + 32u; // 32 flags + 1 cacheline for g_ep

// Wave X86: Dedicated per-device zero-atomic BAR32 buffer for GR prep_noq 32-CTA kernel.
// Layout: [0..1023] flags, [1024] g_ep, [1025] timeout sentinel, [1056..1183] float ss_part[2*16*4].
static uint32_t* g_gr_prep_bar32_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static constexpr size_t kGrPrepBar32AllocWords = 1024u + 32u + 128u; // 1184 words = 4,736 B

static uint32_t* imma_gr_prep_bar32_buf(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_gr_prep_bar32_buf[dev]) return g_gr_prep_bar32_buf[dev];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    uint32_t* p = nullptr;
    const size_t bytes = kGrPrepBar32AllocWords * sizeof(uint32_t);
    if (cudaMalloc(&p, bytes) == cudaSuccess && p) {
        if (cudaMemset(p, 0, bytes) == cudaSuccess) {
            g_gr_prep_bar32_buf[dev] = p;
            return p;
        }
        (void)cudaFree(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}
// Wave X94 (Campaign 2A-PMAX): Per-device partial_amax[2][128] and x_part_sums[2][16] buffers
// plus last-produced GR_up out_mixed pointer tracking to prevent cross-layer stale reuse.
static float* g_gr_pmax_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static uint32_t* g_gr_part_xsum_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static const float* g_last_pmax_x_ptr[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static int g_last_pmax_rows[8] = {0, 0, 0, 0, 0, 0, 0, 0};
static int g_last_pmax_n[8] = {0, 0, 0, 0, 0, 0, 0, 0};
static void* g_last_pmax_stream[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

static float* imma_gr_pmax_buf(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_gr_pmax_buf[dev]) return g_gr_pmax_buf[dev];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    float* p = nullptr;
    const size_t bytes = 256u * sizeof(float);
    if (cudaMalloc(&p, bytes) == cudaSuccess && p) {
        if (cudaMemset(p, 0, bytes) == cudaSuccess) {
            g_gr_pmax_buf[dev] = p;
            return p;
        }
        (void)cudaFree(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

static uint32_t* imma_gr_part_xsum_buf(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_gr_part_xsum_buf[dev]) return g_gr_part_xsum_buf[dev];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    uint32_t* p = nullptr;
    const size_t bytes = 32u * sizeof(uint32_t);
    if (cudaMalloc(&p, bytes) == cudaSuccess && p) {
        if (cudaMemset(p, 0, bytes) == cudaSuccess) {
            g_gr_part_xsum_buf[dev] = p;
            return p;
        }
        (void)cudaFree(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}
static uint8_t* imma_repack_gdn_cx_scratch(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_repack_gdn_cx_buf[dev]) return static_cast<uint8_t*>(g_repack_gdn_cx_buf[dev]);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, kRepackGdnCxScratchBytes) == cudaSuccess && p) {
        g_repack_gdn_cx_buf[dev] = p;
        return static_cast<uint8_t*>(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

static uint32_t* imma_router_top8_done_cnt(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_router_top8_done_cnt[dev]) return g_router_top8_done_cnt[dev];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    uint32_t* p = nullptr;
    const size_t bytes = size_t(kRouterTop8DoneCntSlots) * sizeof(uint32_t);
    if (cudaMalloc(&p, bytes) == cudaSuccess && p) {
        if (cudaMemset(p, 0, bytes) == cudaSuccess) {
            g_router_top8_done_cnt[dev] = p;
            return p;
        }
        (void)cudaFree(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

void imma_release_repack_scratch(int dev) noexcept {
    if (dev < 0 || dev >= 8) return;
    int prev_dev = 0;
    const bool got = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (got && prev_dev != dev) (void)cudaSetDevice(dev);
    if (g_repack_gdn_cx_buf[dev]) {
        (void)cudaFree(g_repack_gdn_cx_buf[dev]);
        g_repack_gdn_cx_buf[dev] = nullptr;
    }
    if (g_router_top8_done_cnt[dev]) {
        (void)cudaFree(g_router_top8_done_cnt[dev]);
        g_router_top8_done_cnt[dev] = nullptr;
    }
    if (g_router_bar32_flags[dev]) {
        (void)cudaFree(g_router_bar32_flags[dev]);
        g_router_bar32_flags[dev] = nullptr;
    }
    if (g_gr_prep_bar32_buf[dev]) {
        (void)cudaFree(g_gr_prep_bar32_buf[dev]);
        g_gr_prep_bar32_buf[dev] = nullptr;
    }
    if (g_gr_pmax_buf[dev]) {
        (void)cudaFree(g_gr_pmax_buf[dev]);
        g_gr_pmax_buf[dev] = nullptr;
    }
    if (g_gr_part_xsum_buf[dev]) {
        (void)cudaFree(g_gr_part_xsum_buf[dev]);
        g_gr_part_xsum_buf[dev] = nullptr;
    }
    g_last_pmax_x_ptr[dev] = nullptr;
    g_last_pmax_rows[dev] = 0;
    g_last_pmax_n[dev] = 0;
    g_last_pmax_stream[dev] = nullptr;
    (void)cudaGetLastError();
    if (got && prev_dev != dev) (void)cudaSetDevice(prev_dev);
}

static uint32_t* imma_router_bar32_flags(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_router_bar32_flags[dev]) return g_router_bar32_flags[dev];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    uint32_t* p = nullptr;
    const size_t bytes = kRouterBar32AllocWords * sizeof(uint32_t);
    if (cudaMalloc(&p, bytes) == cudaSuccess && p) {
        if (cudaMemset(p, 0, bytes) == cudaSuccess) {
            g_router_bar32_flags[dev] = p;
            return p;
        }
        (void)cudaFree(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

static inline bool musa_router_fuse_top8_enabled() noexcept {
    return false;
}

void imma_register_u8(const ImmaU8Meta& meta) {
    {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            (void)imma_repack_gdn_cx_scratch(dev, nullptr);
            (void)imma_router_top8_done_cnt(dev, nullptr);
#if defined(__MUSA_BUILD__)
            (void)imma_router_bar32_flags(dev, nullptr);
            (void)imma_gr_prep_bar32_buf(dev, nullptr);
            (void)imma_gr_pmax_buf(dev, nullptr);
            (void)imma_gr_part_xsum_buf(dev, nullptr);
#endif
        }
    }
    registry().insert(meta);
}

const ImmaU8Meta* imma_lookup_u8(const void* ptr) noexcept {
    return registry().find(ptr);
}

void imma_clear_u8_range(const void* base, size_t bytes) {
    registry().clear_range(base, bytes);
}

void imma_register_decode_scratch(const void* engine_key, void* dev_ptr, size_t bytes) {
    // Wave M2 (O-05): Zero-initialize the 1024 B tail slot_bar (16 x 16 u32 cache-line slots)
    // once at registration so the self-resetting 9-CTA Last-Arriver barrier starts strictly clean.
    if (dev_ptr && bytes >= 1024u) {
        (void)cudaMemset(static_cast<uint8_t*>(dev_ptr) + (bytes - 1024u), 0, 1024u);
        (void)cudaGetLastError();
    }
    scratch_registry().set(engine_key, dev_ptr, bytes);
}

void* imma_lookup_decode_scratch(const void* engine_key, size_t* out_bytes) noexcept {
    return scratch_registry().find(engine_key, out_bytes);
}

void imma_clear_decode_scratch_range(const void* base, size_t bytes) {
    scratch_registry().clear_range(base, bytes);
}

size_t imma_u8_decode_x_scratch_bytes(int n_in, int rows) noexcept {
    if (n_in < kImmaGroupK || n_in > kImmaMaxK || (n_in % kImmaGroupK) != 0 || rows <= 0 || rows > 32) return 0;
    const int bn_tiles = (rows + 7) / 8;
    const size_t packed_b = imma_align16(size_t(bn_tiles) * size_t(n_in / 64) * 32u * sizeof(uint4));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t sums_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    return packed_b + scales_b + sums_b;
}

size_t imma_u8_x_scratch_bytes(int n_in, int rows) noexcept {
    if (n_in < kImmaGroupK || n_in > kImmaMaxK || (n_in % kImmaGroupK) != 0 || rows <= 0) return 0;
    const size_t n_pad = size_t(((rows + 63) / 64) * 64);
    const size_t codes_b = imma_align16(n_pad * size_t(n_in));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t sums_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    return codes_b + scales_b + sums_b;
}

#if defined(__MUSA_BUILD__)
static inline bool musa_quant_r2_u32_enabled() noexcept {
    return true;
}
#endif

// Wave X36-A: Fail-closed opt-in toggle enabling 0-shfl SMEM fast_quant_compact_u8_0shfl_kernel for rows >= 8.
// Default OFF after S80 b16_288/b16_16uniq A/B showed +0.11..+0.40 ms/beat regression (16 CTAs across 32 MPs
// is <=1 CTA/MP with zero cross-CTA cluster mutex contention, so shfl beats 2-barrier SMEM tree); retained opt-in.
static inline bool musa_quant_compact_u8_0shfl_enabled() noexcept {
    return false;
}

bool imma_quant_compact_u8(const float* x, const void* xq, int n_in, int rows,
                           void* scratch, size_t scratch_bytes, void* stream, ImmaCompactX* out,
                           const uint16_t* w_smooth,
                           const int32_t* d_ids_skip) {
    if ((!x && !xq) || !scratch || !stream || !out || rows < 1 || n_in < 16 || (n_in & 15) != 0) return false;
    if (xq && n_in % QK8_1 != 0) return false;
    const size_t need = imma_compact_x_bytes(n_in, rows);
    if (need == 0 || need > scratch_bytes) return false;

    const size_t codes_b = imma_align16(size_t(rows) * size_t(n_in));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto s = static_cast<cudaStream_t>(stream);

#if defined(__MUSA_BUILD__)
    // Real MUSA build defines __MUSA_BUILD__=1 (root CMakeLists.txt). Legacy host-witness tests
    // (musa_wave_x28a / musa_wave_n28) extract imma_quant_compact_u8 without this macro and stub
    // only the legacy kernel; keep them green while enabling the full dispatch in MUSA builds.
    if (!xq && !w_smooth && n_in == 2048 && rows == 2 && imma_gr_pmax_quant_enabled()) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 8 &&
            g_last_pmax_x_ptr[dev] == x && g_last_pmax_rows[dev] == 2 && g_last_pmax_n[dev] == 2048) {
            float* pmax_buf = imma_gr_pmax_buf(dev, s);
            uint32_t* pxsum_buf = imma_gr_part_xsum_buf(dev, s);
            if (pmax_buf && pxsum_buf) {
                fast_quant_pack_from_pmax_32cta_r2_kernel<<<dim3(16u, 2u), 64, 0, s>>>(
                    x, pmax_buf, x_u32, x_scales, pxsum_buf);
                g_last_pmax_x_ptr[dev] = nullptr;
                g_last_pmax_rows[dev] = 0;
                g_last_pmax_n[dev] = 0;
                g_last_pmax_stream[dev] = nullptr;
                out->x_u32 = x_u32;
                out->x_scales = x_scales;
                out->x_sums = x_sums;
                out->n_in = n_in;
                out->rows = rows;
                out->x_part_sums = pxsum_buf;
                out->n_part_sums = 16;
                return true;
            }
        }
    }
    const bool use_0shfl = rows >= 8 && musa_quant_compact_u8_0shfl_enabled();
#endif

    if (xq) {
        // CRITICAL: Callers like q4_mul_sigmoid_q8_1 / GDN finish write gated activations ONLY into xq!
        // Always consume xq whenever provided; 1-pass Q8_1 unpack above matches FP32 speed.
        const auto* xq_bytes = static_cast<const uint8_t*>(xq);
        const size_t xq_row_bytes = size_t(n_in / QK8_1) * sizeof(block_q8_1);
#if defined(__MUSA_BUILD__)
        if (use_0shfl) {
            fast_quant_compact_u8_0shfl_kernel<true><<<rows, 256, 0, s>>>(
                nullptr, xq_bytes, xq_row_bytes, x_u32, x_scales, x_sums, n_in, w_smooth, d_ids_skip);
        } else
#endif
        {
            fast_quant_compact_u8_kernel<true><<<rows, 256, 0, s>>>(
                nullptr, xq_bytes, xq_row_bytes, x_u32, x_scales, x_sums, n_in, w_smooth, d_ids_skip);
        }
    } else {
#if defined(__MUSA_BUILD__)
        constexpr bool quant_r16_u32_on = false;
        constexpr bool trunk_r34_quant_on = false;
        if ((rows == 2 || ((rows == 3 || rows == 4) && trunk_r34_quant_on) || (rows >= 5 && rows <= 16 && quant_r16_u32_on)) &&
            !w_smooth && (n_in == 2048 || n_in == 4096) &&
            ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15u) == 0 &&
            musa_quant_r2_u32_enabled()) {
            if (n_in == 2048) {
                fast_quant_r2_u32_kernel<2048><<<rows, 512, 0, s>>>(x, x_u32, x_scales, x_sums);
            } else {
                fast_quant_r2_u32_kernel<4096><<<rows, 512, 0, s>>>(x, x_u32, x_scales, x_sums);
            }
            // Report dispatch, not a graph replay count. No extra device work.
            static thread_local bool reported[2]{};
            bool& seen = reported[n_in == 4096];
            if (!seen) {
                std::fprintf(stderr, "[herd-x101] quant_r2_u32 n=%d\n", n_in);
                seen = true;
            }
        } else if (use_0shfl) {
            fast_quant_compact_u8_0shfl_kernel<false><<<rows, 256, 0, s>>>(
                x, nullptr, 0, x_u32, x_scales, x_sums, n_in, w_smooth, d_ids_skip);
        } else
#endif
        {
            fast_quant_compact_u8_kernel<false><<<rows, 256, 0, s>>>(
                x, nullptr, 0, x_u32, x_scales, x_sums, n_in, w_smooth, d_ids_skip);
        }
    }

    out->x_u32 = x_u32;
    out->x_scales = x_scales;
    out->x_sums = x_sums;
    out->n_in = n_in;
    out->rows = rows;
    out->x_part_sums = nullptr;
    out->n_part_sums = 0;
    return true;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_c64_prequant_128cta_rN_kernel(const uint4* __restrict__ w64,
                                      const float* __restrict__ w_scales,
                                      const uint32_t* __restrict__ w_sums,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ y,
                                      float out_scale,
                                      int logical_n_out, int k, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub = b16 & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][64];
    } sm;

    constexpr int kStride = (R == 2) ? 256 : ((R == 3 || R == 4) ? 128 : 64);
    const int n_passes = k_u32 / kStride;
    constexpr int k_p = kStride >> 4; // 16 for R=2, 8 for R=4, 4 for R=8

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = x_u32[off];
            sm.sx[256 + tid] = (1 < rows) ? x_u32[size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]       : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? x_u32[size_t(ri + 4) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w64 + size_t(b64) * size_t(k64) * 256u + size_t(sub * 64 + lane64) + size_t(k_sub) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;

    auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
        acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
        acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
        if constexpr (R >= 4) {
            acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
            acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
        }
        if constexpr (R == 8) {
            acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
            acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
            acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
            acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
        }
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 4) {
            uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 4 < k_p) {
                wp += 1024u;
                wv_nxt = wp[0];
            } else if (p + 1 < n_passes) {
                wp += size_t(k_p + k_sub - kt) * 256u;
                wv_nxt = wp[0];
            }
            const uint32_t* xp0 = sm.sx + kt * 16 + k4;
            dp_u8_w(wv.x, xp0 + 0);
            dp_u8_w(wv.y, xp0 + 4);
            dp_u8_w(wv.z, xp0 + 8);
            dp_u8_w(wv.w, xp0 + 12);
            wv = wv_nxt;
        }
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        if constexpr (R >= 4) { sm.sr_a[2][rslot] = acc2; sm.sr_a[3][rslot] = acc3; }
        if constexpr (R == 8) {
            sm.sr_a[4][rslot] = acc4; sm.sr_a[5][rslot] = acc5;
            sm.sr_a[6][rslot] = acc6; sm.sr_a[7][rslot] = acc7;
        }
    }
    __syncthreads();
    if (tid < 16) {
        const int mr = b16 * 16 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(k) * 16384u;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                         + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                    const int32_t sd = int32_t(dot_u - ((wsu + x_sums[ri]) << 7) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

// Wave X34-A2: Fail-closed toggle dispatching U8 dense rows 9..32 to 4-Cluster s-outer N8 kernels
// (V=33..45, 1-deep W prefetch, 0-ULP exact). Default ON (unset/""/"1" -> true; "0" -> false; invalid aborts).
static inline bool musa_u8_dense_souter_enabled() noexcept {
    return true;
}

// Wave X38-2: Fail-closed toggle dispatching U8 dense rows 9..32 to 4-Cluster coalesced LDG.128 SMEM-B
// s-outer N8 kernels (0-bank-conflict XOR swizzle, 1-deep W&X prefetch, 0-ULP exact). Default ON.
static inline bool musa_u8_dense_souter_smemb_enabled() noexcept {
    return true;
}

// Wave X39-1a: Fail-closed toggle dispatching U8 dense rows 3..8 to 4-Cluster 128T 4-kt-per-pass
// coalesced LDG.128 SMEM-B native IMMA kernel (0-bank-conflict XOR swizzle, 0-ULP exact). Default ON.
static inline bool musa_u8_dense_r8_smemb_enabled() noexcept {
    return true;
}

bool imma_u8_decode_prequant(const ImmaU8Meta& w, const ImmaCompactX& cx, float* y,
                             void* stream, float out_scale) {
    if (!w.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !y || !stream) return false;
    if (cx.n_in != w.n_in || cx.rows < 1 || cx.rows > 64) return false;
    // Wave X21-C: Single-pass DRW2B_R16 yields up to 16 * 4 = 64 rows for d_proj (4096x2048 U8).
    // Split cleanly into 2 x <=32-row chunks (0 new kernel bloat, exact 0-ULP, w.n_in>>2 u32 stride & w.n_out row stride).
    if (cx.rows > 32) {
        if ((w.n_in & 3) != 0) return false;
        const int c0 = 32;
        const int c1 = cx.rows - c0;
        ImmaCompactX cx0 = cx;
        cx0.rows = c0;
        ImmaCompactX cx1 = cx;
        cx1.x_u32 = cx.x_u32 + size_t(c0) * size_t(w.n_in >> 2);
        cx1.x_scales = cx.x_scales + size_t(c0);
        cx1.x_sums = cx.x_sums + size_t(c0);
        cx1.rows = c1;
        return imma_u8_decode_prequant(w, cx0, y, stream, out_scale) &&
               imma_u8_decode_prequant(w, cx1, y + size_t(c0) * size_t(w.n_out), stream, out_scale);
    }
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if ((n_pad % 64) != 0 || n_pad < w.n_out) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // ROCm / 0-IMMA pure udot4 multi-row path: Wave R7 uses R=16 (compact 512 stride) / R=8 to cut weight re-reads 2x-4x.
    launch_u8_c64_fw_rocm(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
                          y, out_scale, w.n_out, n_pad, w.n_in, cx.rows, s);
#else
    if (cx.rows >= 3 && cx.rows <= 8 && ((n_pad & 15) == 0) && ((w.n_in & 63) == 0) &&
        ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u) && musa_u8_dense_r8_smemb_enabled()) {
        const int blocks_r8 = n_pad >> 4;
        if (cx.rows == 8) {
            imma_u8_c64_souter_smemb_n8_1_kernel<true><<<blocks_r8, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else {
            imma_u8_c64_souter_smemb_n8_1_kernel<false><<<blocks_r8, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        }
        return true;
    }

    constexpr bool dense_128cta_on = true;
    if (dense_128cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 && n_pad <= 4096 &&
        ((w.n_in & 1023) == 0)) {
        const unsigned blocks16 = unsigned(n_pad >> 4);
        if (cx.rows <= 2) {
            imma_u8_c64_prequant_128cta_rN_kernel<2><<<blocks16, 256, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (cx.rows <= 4) {
            imma_u8_c64_prequant_128cta_rN_kernel<4><<<blocks16, 256, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else {
            imma_u8_c64_prequant_128cta_rN_kernel<8><<<blocks16, 256, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        }
        return true;
    }

    // Wave F2/F5.1: rows in {1, 2} use Full-Width 128T/256T Contig64 __dp4a (100% lane util, 0 LMEM!);
    // rows >= 3 uses Native IMMA Tensor Core (__musa_imma_m16n8k16_mma: 8 rows/inst, avoids scalar ALU wall!).
    if (cx.rows == 1) {
        const bool use_sx = (w.n_in <= 4096);
        if (n_pad >= 2048) {
            const int blocks = n_pad / 64;
            if (use_sx) {
                imma_u8_c64_fw_r1_kernel<256, true><<<blocks, 256, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in);
            } else {
                imma_u8_c64_fw_r1_kernel<256, false><<<blocks, 256, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in);
            }
        } else {
            const int blocks = n_pad / 32;
            if (use_sx) {
                imma_u8_c64_fw_r1_kernel<128, true><<<blocks, 128, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in);
            } else {
                imma_u8_c64_fw_r1_kernel<128, false><<<blocks, 128, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in);
            }
        }
        return true;
    }
    if (cx.rows == 2) {
        const bool use_sx = (w.n_in <= 4096);
        if (n_pad >= 2048) {
            const int blocks = n_pad / 64;
            if (use_sx) {
                imma_u8_c64_fw_rN_kernel<256, true, 2><<<blocks, 256, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
            } else {
                imma_u8_c64_fw_rN_kernel<256, false, 2><<<blocks, 256, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
            }
        } else {
            const int blocks = n_pad / 32;
            if (use_sx) {
                imma_u8_c64_fw_rN_kernel<128, true, 2><<<blocks, 128, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
            } else {
                imma_u8_c64_fw_rN_kernel<128, false, 2><<<blocks, 128, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
            }
        }
        return true;
    }

    if (cx.rows > 8 && cx.rows < 33 && ((n_pad & 15) == 0) && ((w.n_in & 63) == 0) &&
        ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u) && musa_u8_dense_souter_smemb_enabled()) {
        const int blocks_smemb = n_pad >> 4;
        if (cx.rows == 16) {
            imma_u8_c64_souter_smemb_decode_n8_kernel<2, true><<<blocks_smemb, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (cx.rows < 16) {
            imma_u8_c64_souter_smemb_decode_n8_kernel<2, false><<<blocks_smemb, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (cx.rows <= 24) {
            imma_u8_c64_souter_smemb_decode_n8_kernel<3, false><<<blocks_smemb, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (cx.rows == 32) {
            imma_u8_c64_souter_smemb_decode_n8_kernel<4, true><<<blocks_smemb, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else {
            imma_u8_c64_souter_smemb_decode_n8_kernel<4, false><<<blocks_smemb, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        }
        return true;
    }

    if (cx.rows >= 9 && cx.rows <= 32 && ((n_pad & 15) == 0) && musa_u8_dense_souter_enabled()) {
        const int blocks_s = n_pad >> 4;
        if (cx.rows == 16) {
            imma_u8_c64_souter_decode_n8_kernel<2, true><<<blocks_s, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (cx.rows < 16) {
            imma_u8_c64_souter_decode_n8_kernel<2, false><<<blocks_s, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (cx.rows <= 24) {
            imma_u8_c64_souter_decode_n8_kernel<3, false><<<blocks_s, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (cx.rows == 32) {
            imma_u8_c64_souter_decode_n8_kernel<4, true><<<blocks_s, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else {
            imma_u8_c64_souter_decode_n8_kernel<4, false><<<blocks_s, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        }
        return true;
    }

    static const int u8_m4_min = herd::env_int("HERD_MUSA_U4_DIRECT_M4_MIN", 4096, 64, 131072);
    static const int u8_m2_min = herd::env_int("HERD_MUSA_DENSE_M2_MIN_N", 2048, 32, 131072);
    const bool use_m4 = (n_pad >= u8_m4_min) && ((n_pad & 63) == 0);
    const bool use_m2 = !use_m4 && (n_pad >= u8_m2_min) && ((n_pad & 31) == 0);
    const int n8 = (cx.rows + 7) / 8;

    if (use_m4) {
        const int blocks = n_pad / 64;
        if (cx.rows == 1 && w.n_in <= 4096) {
            imma_u8_c64_direct_decode_kernel<4, true, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 1) {
            imma_u8_c64_direct_decode_kernel<4, false, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 2) {
            imma_u8_c64_direct_decode_kernel<4, false, 2><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 3) {
            imma_u8_c64_direct_decode_kernel<4, false, 3><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else {
            imma_u8_c64_direct_decode_kernel<4, false, 4><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        }
    } else if (use_m2) {
        const int blocks = n_pad / 32;
        if (cx.rows == 1 && w.n_in <= 4096) {
            imma_u8_c64_direct_decode_kernel<2, true, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 1) {
            imma_u8_c64_direct_decode_kernel<2, false, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 2) {
            imma_u8_c64_direct_decode_kernel<2, false, 2><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 3) {
            imma_u8_c64_direct_decode_kernel<2, false, 3><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else {
            imma_u8_c64_direct_decode_kernel<2, false, 4><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        }
    } else {
        const int blocks = n_pad / 16;
        if (cx.rows == 1 && w.n_in <= 4096) {
            imma_u8_c64_direct_decode_kernel<1, true, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 1) {
            imma_u8_c64_direct_decode_kernel<1, false, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 2) {
            imma_u8_c64_direct_decode_kernel<1, false, 2><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 3) {
            imma_u8_c64_direct_decode_kernel<1, false, 3><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else {
            imma_u8_c64_direct_decode_kernel<1, false, 4><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        }
    }
#endif
    return true;
}

// Wave X31-C + Wave X32-B: Fail-closed toggle enabling 4-Cluster pre-quantized R<=4 Router + sh_gate
// (raw SMEM 2048 B, 0 shfl, ELF V=28 pre-sync overlap load). Default ON (unset/""/"1" -> true);
// "0" -> false; any other value aborts.
static inline bool musa_router_preq_4c_enabled() noexcept {
    return true;
}

// Wave X68-B: Fail-closed opt-in toggle allowing rows==2 to dispatch 4-Cluster 2 KiB SMEM
// imma_u8_router_shgate_preq_r4_kernel (instead of 4.2 KiB LDS fast_rN<2>). Default OFF;
// unset/""/"0" -> false, "1" -> true; any other value aborts.
static inline bool musa_router_r2_preq_enabled() noexcept {
    return false;
}

// Wave R11-B: Fail-closed HIP toggles for R=8 Router (halves router weight reads) & Last-CTA Fused Top-8+Parity.
static inline bool imma_rocm_router_r8_enabled() noexcept {
    return true;
}

static inline bool imma_rocm_router_fuse_top8_enabled() noexcept {
    return true;
}

bool imma_u8_router_and_shgate(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                               const float* xn, float* rl_out, float* sg_out,
                               int rows, void* x_scratch, size_t x_scratch_bytes,
                               void* stream, float router_scale, ImmaCompactX* out_cx,
                               int32_t* d_ids_out, float* d_wts_out,
                               int parity_rank, bool* out_routed,
                               bool (*pre_router_fn)(void*, const ImmaCompactX&, void*),
                               void* pre_router_user,
                               const void* pre_router_kfn,
                               bool* out_pre_router_ok,
                               bool fast_top8, RocmRouteSlot* plan, bool* wrote_plan) {
    if (wrote_plan) *wrote_plan = false;
    if (out_routed) *out_routed = false;
    if (out_pre_router_ok) *out_pre_router_ok = false;
    if (!w_router.base || !w_shgate || !xn || !rl_out || !sg_out || !x_scratch || !stream) return false;
    if (rows < 1 || rows > 32 || (w_router.n_out & 31) != 0 || (w_router.n_in & 15) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(w_shgate) | reinterpret_cast<uintptr_t>(xn)) & 15u) != 0u) return false;

    const auto* wb = static_cast<const uint8_t*>(w_router.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w_router.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w_router.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    // Wave X7-A: Fail-closed toggle for 4..5-barrier 1-Pass zero-swap fast Router (`rows in 2..8`).
    // Default ON (unset / "" / "1"); "0" falls back to Layer-1 optimized `imma_u8_router_shgate_inline_rN_kernel`.
    constexpr bool router_fast = true;

    // Wave F4/F5.1/J1a/J3/L1A/X7-A/R7/R11-B + Wave X19-A1: Inline 8 KiB/row FP32 quantization directly into
    // the router+shgate kernel (grid.y=(rows+3)/4) AND write CompactX(xn) into x_scratch.
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const bool hip_r8_on = imma_rocm_router_r8_enabled();
    const bool hip_fuse_top8_on = imma_rocm_router_fuse_top8_enabled();
#else
    constexpr bool hip_r8_on = false;
    const bool hip_fuse_top8_on = false;
    (void)hip_fuse_top8_on;
#endif
#if defined(__MUSA_BUILD__)
    const bool musa_fuse_top8_on = musa_router_fuse_top8_enabled();
#else
    constexpr bool musa_fuse_top8_on = false;
#endif
    const bool inline_router_ok =
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        rows >= 1 && rows <= 16 &&
#else
        rows >= 1 && rows <= 8 &&
#endif
        w_router.n_in == 2048 && w_router.n_out > 0 && (w_router.n_out & 63) == 0;
    if (inline_router_ok) {
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (codes_b + sc_b + su_b <= x_scratch_bytes) {
            auto* sb = static_cast<uint8_t*>(x_scratch);
            auto* xu = reinterpret_cast<uint32_t*>(sb);
            auto* xsc = reinterpret_cast<float*>(sb + codes_b);
            auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
            const unsigned grid_x = unsigned((w_router.n_out + 7) >> 3);

            auto acquire_top8_done_cnt = [&](unsigned grid_y) noexcept -> uint32_t* {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!hip_fuse_top8_on || !d_ids_out || !d_wts_out) return nullptr;
                if (w_router.n_out < 8 || w_router.n_out > 256 || grid_y == 0u || grid_y > kRouterTop8DoneCntSlots) {
                    return nullptr;
                }
                int dev = 0;
                if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
                return imma_router_top8_done_cnt(dev, s);
#elif defined(__MUSA_BUILD__)
                if (!musa_fuse_top8_on || !d_ids_out || !d_wts_out) return nullptr;
                if (rows != 2 || grid_y != 1u || w_router.n_out != 256 || parity_rank >= 0) return nullptr;
                int dev = 0;
                if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
                return imma_router_bar32_flags(dev, s);
#else
                (void)grid_y;
                return nullptr;
#endif
            };

            if (rows == 1) {
                if (shgate_bf16) {
                    imma_u8_router_shgate_inline_r1_kernel<true><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out);
                } else {
                    imma_u8_router_shgate_inline_r1_kernel<false><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out);
                }
#if defined(__MUSA_BUILD__)
            } else if (rows == 2 && w_router.n_out == 256 && imma_router_128cta_mode() > 0) {
                ImmaCompactX qcx{};
                if (!imma_quant_compact_u8(xn, nullptr, 2048, rows, x_scratch, x_scratch_bytes, stream, &qcx))
                    return false;
                // Wave X98c Campaign 1 Steelman (Small-First Pair 1): launch disjoint small kernel
                // (e.g. sh_gu_r2, 16 CTAs) right after quant_u8 and BEFORE router_128cta (128 CTAs),
                // registering (pre_router_kfn, router_128cta) for CDM Zero-Fence skip.
                if (pre_router_fn && !qcx.x_part_sums) {
                    if (pre_router_fn(pre_router_user, qcx, stream)) {
                        if (out_pre_router_ok) *out_pre_router_ok = true;
                        if (pre_router_kfn) {
                            static std::once_flag s_reg_pre_rt_once;
                            const void* kpre = pre_router_kfn;
                            std::call_once(s_reg_pre_rt_once, [kpre]() {
                                musa_cdm_overlap_register_disjoint_pair(
                                    kpre, reinterpret_cast<const void*>(&imma_u8_router_shgate_128cta_r2_kernel<true, false>));
                                musa_cdm_overlap_register_disjoint_pair(
                                    kpre, reinterpret_cast<const void*>(&imma_u8_router_shgate_128cta_r2_kernel<false, false>));
                                musa_cdm_overlap_register_disjoint_pair(
                                    kpre, reinterpret_cast<const void*>(&imma_u8_router_shgate_128cta_r2_v2_kernel<true>));
                                musa_cdm_overlap_register_disjoint_pair(
                                    kpre, reinterpret_cast<const void*>(&imma_u8_router_shgate_128cta_r2_v2_kernel<false>));
                            });
                        }
                    }
                }
                const int r128_v2 = imma_router_128cta_v2_mode();
                if (qcx.x_part_sums && qcx.n_part_sums == 16) {
                    if (shgate_bf16) {
                        imma_u8_router_shgate_128cta_pxsum_r2_kernel<true><<<128u, 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn,
                            qcx.x_u32, qcx.x_scales, const_cast<uint32_t*>(qcx.x_sums),
                            qcx.x_part_sums, rl_out, sg_out, router_scale, w_router.n_out, rows);
                    } else {
                        imma_u8_router_shgate_128cta_pxsum_r2_kernel<false><<<128u, 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn,
                            qcx.x_u32, qcx.x_scales, const_cast<uint32_t*>(qcx.x_sums),
                            qcx.x_part_sums, rl_out, sg_out, router_scale, w_router.n_out, rows);
                    }
                } else if (r128_v2 == 1) {
                    if (shgate_bf16) {
                        imma_u8_router_shgate_128cta_r2_v2_kernel<true><<<128u, 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn,
                            qcx.x_u32, qcx.x_scales, qcx.x_sums,
                            rl_out, sg_out, router_scale, w_router.n_out, rows);
                    } else {
                        imma_u8_router_shgate_128cta_r2_v2_kernel<false><<<128u, 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn,
                            qcx.x_u32, qcx.x_scales, qcx.x_sums,
                            rl_out, sg_out, router_scale, w_router.n_out, rows);
                    }
                } else if (shgate_bf16) {
                    imma_u8_router_shgate_128cta_r2_kernel<true, false><<<128u, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn,
                        const_cast<uint32_t*>(qcx.x_u32), const_cast<float*>(qcx.x_scales),
                        const_cast<uint32_t*>(qcx.x_sums),
                        rl_out, sg_out, router_scale, w_router.n_out, rows);
                } else {
                    imma_u8_router_shgate_128cta_r2_kernel<false, false><<<128u, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn,
                        const_cast<uint32_t*>(qcx.x_u32), const_cast<float*>(qcx.x_scales),
                        const_cast<uint32_t*>(qcx.x_sums),
                        rl_out, sg_out, router_scale, w_router.n_out, rows);
                }
                if (out_cx) *out_cx = qcx;
                return true;
            } else if (rows >= 3 && rows <= 4 && w_router.n_out == 256 &&
                       imma_musa_trunk_r34_fast_enabled() && imma_router_128cta_mode() > 0) {
                ImmaCompactX qcx{};
                if (!imma_quant_compact_u8(xn, nullptr, 2048, rows, x_scratch, x_scratch_bytes, stream, &qcx))
                    return false;
                if (shgate_bf16) {
                    imma_u8_router_shgate_128cta_r34_kernel<true><<<dim3(128u, 2u), 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn,
                        qcx.x_u32, qcx.x_scales, qcx.x_sums,
                        rl_out, sg_out, router_scale, w_router.n_out, rows);
                } else {
                    imma_u8_router_shgate_128cta_r34_kernel<false><<<dim3(128u, 2u), 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn,
                        qcx.x_u32, qcx.x_scales, qcx.x_sums,
                        rl_out, sg_out, router_scale, w_router.n_out, rows);
                }
                if (out_cx) *out_cx = qcx;
                return true;
#endif
#if defined(__MUSA_BUILD__)
            } else if ((rows >= 3 || (rows == 2 && musa_router_r2_preq_enabled())) && musa_router_preq_4c_enabled()) {
                ImmaCompactX qcx{};
                if (!imma_quant_compact_u8(xn, nullptr, 2048, rows, x_scratch, x_scratch_bytes, stream, &qcx))
                    return false;
                if (rows >= 9 && rows <= 16 && ((w_router.n_out & 15) == 0) && imma_musa_router_r16_imma_enabled()) {
                    const unsigned grid16 = unsigned(w_router.n_out >> 4);
                    if (rows == 16) {
                        if (shgate_bf16) {
                            imma_u8_router_shgate_imma_r16_kernel<true, true><<<grid16, 128, 0, s>>>(
                                w64, w_scales, w_sums, w_shgate, xn,
                                qcx.x_u32, qcx.x_scales, qcx.x_sums, rl_out, sg_out,
                                router_scale, w_router.n_out, rows);
                        } else {
                            imma_u8_router_shgate_imma_r16_kernel<false, true><<<grid16, 128, 0, s>>>(
                                w64, w_scales, w_sums, w_shgate, xn,
                                qcx.x_u32, qcx.x_scales, qcx.x_sums, rl_out, sg_out,
                                router_scale, w_router.n_out, rows);
                        }
                    } else {
                        if (shgate_bf16) {
                            imma_u8_router_shgate_imma_r16_kernel<true, false><<<grid16, 128, 0, s>>>(
                                w64, w_scales, w_sums, w_shgate, xn,
                                qcx.x_u32, qcx.x_scales, qcx.x_sums, rl_out, sg_out,
                                router_scale, w_router.n_out, rows);
                        } else {
                            imma_u8_router_shgate_imma_r16_kernel<false, false><<<grid16, 128, 0, s>>>(
                                w64, w_scales, w_sums, w_shgate, xn,
                                qcx.x_u32, qcx.x_scales, qcx.x_sums, rl_out, sg_out,
                                router_scale, w_router.n_out, rows);
                        }
                    }
                    if (out_cx) {
                        out_cx->x_u32 = qcx.x_u32;
                        out_cx->x_scales = qcx.x_scales;
                        out_cx->x_sums = qcx.x_sums;
                        out_cx->n_in = 2048;
                        out_cx->rows = rows;
                    }
                    return true;
                }
                if (shgate_bf16) {
                    imma_u8_router_shgate_preq_r4_kernel<true><<<dim3(grid_x, unsigned((rows + 3) / 4)), 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn,
                        qcx.x_u32, qcx.x_scales, qcx.x_sums, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                } else {
                    imma_u8_router_shgate_preq_r4_kernel<false><<<dim3(grid_x, unsigned((rows + 3) / 4)), 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn,
                        qcx.x_u32, qcx.x_scales, qcx.x_sums, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                }
                if (out_cx) {
                    out_cx->x_u32 = qcx.x_u32;
                    out_cx->x_scales = qcx.x_scales;
                    out_cx->x_sums = qcx.x_sums;
                    out_cx->n_in = 2048;
                    out_cx->rows = rows;
                }
                return true;
            }
#else
            }
#endif // defined(__MUSA_BUILD__)
            else if (rows == 2) {
                if (router_fast) {
                    uint32_t* done_cnt = acquire_top8_done_cnt(1u);
                    const bool fuse_top8 = (done_cnt != nullptr);
                    int32_t* ids_arg = fuse_top8 ? d_ids_out : nullptr;
                    float* wts_arg = fuse_top8 ? d_wts_out : nullptr;
                    if (shgate_bf16) {
                        imma_u8_router_shgate_fast_rN_kernel<true, 2><<<dim3(grid_x, 1u), 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                            router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                    } else {
                        imma_u8_router_shgate_fast_rN_kernel<false, 2><<<dim3(grid_x, 1u), 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                            router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                    }
                    if (fuse_top8 && out_routed) *out_routed = true;
                } else if (shgate_bf16) {
                    imma_u8_router_shgate_inline_rN_kernel<true, 2><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                } else {
                    imma_u8_router_shgate_inline_rN_kernel<false, 2><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                }
            } else if (router_fast && hip_r8_on && rows >= 5) {
                const unsigned grid_y = unsigned((rows + 7) / 8);
                const dim3 rgrid(grid_x, grid_y);
                uint32_t* done_cnt = acquire_top8_done_cnt(grid_y);
                const bool fuse_top8 = (done_cnt != nullptr);
                int32_t* ids_arg = fuse_top8 ? d_ids_out : nullptr;
                float* wts_arg = fuse_top8 ? d_wts_out : nullptr;
                if (shgate_bf16) {
                    imma_u8_router_shgate_fast_rN_kernel<true, 8><<<rgrid, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                } else {
                    imma_u8_router_shgate_fast_rN_kernel<false, 8><<<rgrid, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                }
                if (fuse_top8 && out_routed) *out_routed = true;
            } else {
                const dim3 rgrid(grid_x, unsigned((rows + 3) / 4));
                if (router_fast) {
                    uint32_t* done_cnt = acquire_top8_done_cnt(unsigned((rows + 3) / 4));
                    const bool fuse_top8 = (done_cnt != nullptr);
                    int32_t* ids_arg = fuse_top8 ? d_ids_out : nullptr;
                    float* wts_arg = fuse_top8 ? d_wts_out : nullptr;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    constexpr bool router_r4_opt = true;
#else
                    constexpr bool router_r4_opt = false;
#endif
                    if (shgate_bf16) {
                        if (router_r4_opt) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (rows == 4 && w_router.n_out == 256 && fuse_top8 &&
                                parity_rank >= 48 && parity_rank <= 50 && (fast_top8 || plan) &&
                                !(reinterpret_cast<uintptr_t>(plan) & 15u)) {
                                auto launch = [&](auto fast, auto publish) {
                                    imma_u8_router_shgate_tp3_r4_kernel<decltype(fast)::value, decltype(publish)::value>
                                        <<<rgrid, 256, 0, s>>>(w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu,
                                            rl_out, sg_out, router_scale, w_router.n_out, rows, ids_arg, wts_arg,
                                            parity_rank, done_cnt, plan);
                                };
                                if (!fast_top8) launch(std::false_type{}, std::true_type{});
                                else if (plan) launch(std::true_type{}, std::true_type{});
                                else launch(std::true_type{}, std::false_type{});
                                check_tp3_launch("TP3 router launch failed");
                                if (wrote_plan) *wrote_plan = plan != nullptr;
                            } else
#endif
                            imma_u8_router_shgate_fast_rN_kernel<true, 4, true><<<rgrid, 256, 0, s>>>(
                                w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                                router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                        } else {
                            imma_u8_router_shgate_fast_rN_kernel<true, 4><<<rgrid, 256, 0, s>>>(
                                w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                                router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                        }
                    } else {
                        if (router_r4_opt) {
                            imma_u8_router_shgate_fast_rN_kernel<false, 4, true><<<rgrid, 256, 0, s>>>(
                                w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                                router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                        } else {
                            imma_u8_router_shgate_fast_rN_kernel<false, 4><<<rgrid, 256, 0, s>>>(
                                w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                                router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                        }
                    }
                    if (fuse_top8 && out_routed) *out_routed = true;
                } else if (shgate_bf16) {
                    imma_u8_router_shgate_inline_rN_kernel<true, 4><<<rgrid, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                } else {
                    imma_u8_router_shgate_inline_rN_kernel<false, 4><<<rgrid, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                }
            }
            if (out_cx) {
                out_cx->x_u32 = xu;
                out_cx->x_scales = xsc;
                out_cx->x_sums = xsu;
                out_cx->n_in = 2048;
                out_cx->rows = rows;
            }
            return true;
        }
    }

    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(xn, nullptr, w_router.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx))
        return false;

    const dim3 grid(unsigned((w_router.n_out >> 5) + 1), unsigned(rows));
    if (shgate_bf16) {
        imma_u8_router_shgate_kernel<true><<<grid, 128, 0, s>>>(
            w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
            w_shgate, xn, rl_out, sg_out, router_scale, w_router.n_out, w_router.n_in);
    } else {
        imma_u8_router_shgate_kernel<false><<<grid, 128, 0, s>>>(
            w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
            w_shgate, xn, rl_out, sg_out, router_scale, w_router.n_out, w_router.n_in);
    }
    if (out_cx) *out_cx = cx;
    return true;
}

bool imma_u8_router_shgate_shgu_r1(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                                   const ImmaRouterSharedGuDesc& sh_gu,
                                   const float* xn, float* rl_out, float* sg_out,
                                   void* x_scratch, size_t x_scratch_bytes,
                                   void* stream, float router_scale, ImmaCompactX* out_cx) {
    if (!w_router.base || !w_shgate || !xn || !rl_out || !sg_out || !x_scratch || !stream) return false;
    if (!sh_gu.sh_gate_base || !sh_gu.sh_up_base || !sh_gu.sh_h_buf) return false;
    if (w_router.n_in != 2048 || (w_router.n_out & 63) != 0 || w_router.n_out < 64) return false;
    if (((reinterpret_cast<uintptr_t>(w_shgate) | reinterpret_cast<uintptr_t>(xn) |
          reinterpret_cast<uintptr_t>(sh_gu.sh_h_buf)) & 15u) != 0u) {
        return false;
    }

    const size_t codes_b = imma_align16(2048u);
    const size_t sc_b = imma_align16(sizeof(float));
    const size_t su_b = imma_align16(sizeof(uint32_t));
    if (codes_b + sc_b + su_b > x_scratch_bytes) return false;

    const auto* wb = static_cast<const uint8_t*>(w_router.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w_router.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w_router.wsums_off);
    auto* sb = static_cast<uint8_t*>(x_scratch);
    auto* xu = reinterpret_cast<uint32_t*>(sb);
    auto* xsc = reinterpret_cast<float*>(sb + codes_b);
    auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
    auto s = static_cast<cudaStream_t>(stream);

    // Wave M2 (O-20a): 32 SK8 Router (with sh_gate piggybacked on CTA 0) + 32 U4 SK4 Shared_Gate+Up+SwiGLU
    // = 64 CTAs (exact 2.00 full waves on 32-MP MTT S80, balanced 16-row Shared_GU!).
    const unsigned n_b8 = unsigned((w_router.n_out + 7) >> 3);
    const unsigned grid_x = n_b8 + 32u;
    if (shgate_bf16) {
        imma_u8_router_shgate_shgu_inline_r1_kernel<true><<<grid_x, 256, 0, s>>>(
            w64, w_scales, w_sums, w_shgate,
            static_cast<const uint8_t*>(sh_gu.sh_gate_base), sh_gu.sh_g_scales_off, sh_gu.sh_g_wsums_off,
            static_cast<const uint8_t*>(sh_gu.sh_up_base), sh_gu.sh_u_scales_off, sh_gu.sh_u_wsums_off,
            xn, xu, xsc, xsu, rl_out, sg_out, sh_gu.sh_h_buf, sh_gu.moe_slot_bar,
            router_scale, sh_gu.gate_scale, sh_gu.up_scale, sh_gu.clamp_limit, w_router.n_out);
    } else {
        imma_u8_router_shgate_shgu_inline_r1_kernel<false><<<grid_x, 256, 0, s>>>(
            w64, w_scales, w_sums, w_shgate,
            static_cast<const uint8_t*>(sh_gu.sh_gate_base), sh_gu.sh_g_scales_off, sh_gu.sh_g_wsums_off,
            static_cast<const uint8_t*>(sh_gu.sh_up_base), sh_gu.sh_u_scales_off, sh_gu.sh_u_wsums_off,
            xn, xu, xsc, xsu, rl_out, sg_out, sh_gu.sh_h_buf, sh_gu.moe_slot_bar,
            router_scale, sh_gu.gate_scale, sh_gu.up_scale, sh_gu.clamp_limit, w_router.n_out);
    }
    if (out_cx) {
        out_cx->x_u32 = xu;
        out_cx->x_scales = xsc;
        out_cx->x_sums = xsu;
        out_cx->n_in = 2048;
        out_cx->rows = 1;
    }
    return true;
}

bool imma_gr_down_silu_split_compact(const ImmaGrMatDesc& w_down, const float* gr_xn,
                                     float* gr_lo, float* out_inj,
                                     int hc_lr, int hc, bool fused_inj, int rows,
                                     void* scratch, size_t scratch_bytes, void* stream,
                                     ImmaCompactX* out_lo_cx) {
    if (!w_down.base || !gr_xn || !gr_lo || !scratch || !stream || !out_lo_cx) return false;
    if (rows < 1 || rows > 32 || hc < 1 || hc > 8 || hc_lr < 16 || hc_lr > 256 || (hc_lr & 15) != 0) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0 || (w_down.n_in & 511) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + hc) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;

    const size_t xn_b = imma_align16(imma_compact_x_bytes(w_down.n_in, rows));
    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(uint32_t));
    const size_t lo_codes_b = imma_align16(size_t(rows) * size_t(hc_lr));
    const size_t lo_sc_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t lo_su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    if (xn_b + part_b + lo_codes_b + lo_sc_b + lo_su_b > scratch_bytes) return false;

    auto* sb = static_cast<uint8_t*>(scratch);
    const uint16_t* wd_smooth =
        (w_down.smooth_off != 0u)
            ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(w_down.base) + w_down.smooth_off)
            : nullptr;
    ImmaCompactX cx_xn{};
    if (!imma_quant_compact_u8(gr_xn, nullptr, w_down.n_in, rows, sb, xn_b, stream, &cx_xn, wd_smooth)) return false;

    auto* partials = reinterpret_cast<uint32_t*>(sb + xn_b);
    auto* lo_sb = sb + xn_b + part_b;
    auto* lo_u32 = reinterpret_cast<uint32_t*>(lo_sb);
    auto* lo_scales = reinterpret_cast<float*>(lo_sb + lo_codes_b);
    auto* lo_sums = reinterpret_cast<uint32_t*>(lo_sb + lo_codes_b + lo_sc_b);

    const auto* wb = static_cast<const uint8_t*>(w_down.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w_down.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w_down.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const dim3 pgrid(unsigned(n_pad / 16), 4u, unsigned(rows));
    if (w_down.is_u4) {
        imma_gr_down_k4_partial_kernel<true><<<pgrid, 256, 0, s>>>(
            w_u4, cx_xn.x_u32, partials, w_down.n_in, n_pad);
        imma_gr_down_k4_finish_silu_quant_kernel<true><<<unsigned(rows), 256, 0, s>>>(
            partials, w_sc, w_su, cx_xn.x_scales, cx_xn.x_sums,
            gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
            w_down.out_scale, w_down.n_in, n_pad, hc_lr, hc, fused_inj);
    } else {
        imma_gr_down_k4_partial_kernel<false><<<pgrid, 256, 0, s>>>(
            w_u4, cx_xn.x_u32, partials, w_down.n_in, n_pad);
        imma_gr_down_k4_finish_silu_quant_kernel<false><<<unsigned(rows), 256, 0, s>>>(
            partials, w_sc, w_su, cx_xn.x_scales, cx_xn.x_sums,
            gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
            w_down.out_scale, w_down.n_in, n_pad, hc_lr, hc, fused_inj);
    }

    out_lo_cx->x_u32 = lo_u32;
    out_lo_cx->x_scales = lo_scales;
    out_lo_cx->x_sums = lo_sums;
    out_lo_cx->n_in = hc_lr;
    out_lo_cx->rows = rows;
    return true;
}

bool imma_gr_up_gate_mean(const ImmaGrMatDesc& w_up, const ImmaCompactX& lo_cx,
                          const float* gr_xn, float* out_mixed,
                          int n_embd, int hc, int rows, void* stream) {
    if (!w_up.base || !lo_cx.x_u32 || !lo_cx.x_scales || !lo_cx.x_sums || !gr_xn || !out_mixed || !stream)
        return false;
    if (rows < 1 || rows > 32 || hc < 1 || hc > 8 || (n_embd & 63) != 0) return false;
    if (lo_cx.n_in != w_up.n_in || lo_cx.rows != rows || w_up.n_in > 512 || (w_up.n_in & 127) != 0) return false;
    if (w_up.n_out != hc * n_embd) return false;

    const auto* wb = static_cast<const uint8_t*>(w_up.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w_up.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const dim3 grid(unsigned(n_embd >> 5), unsigned(rows));
    if (w_up.is_u4) {
        imma_gr_up_gate_mean_kernel<true><<<grid, 128, 0, s>>>(
            w_u4, w_sc, w_su, lo_cx.x_u32, lo_cx.x_scales, lo_cx.x_sums,
            gr_xn, out_mixed, w_up.out_scale, w_up.n_in, n_embd, hc);
    } else {
        imma_gr_up_gate_mean_kernel<false><<<grid, 128, 0, s>>>(
            w_u4, w_sc, w_su, lo_cx.x_u32, lo_cx.x_scales, lo_cx.x_sums,
            gr_xn, out_mixed, w_up.out_scale, w_up.n_in, n_embd, hc);
    }
    return true;
}


bool imma_rocm_gr_pf_fuse_epilogue_enabled() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    return true;
#else
    return false;
#endif
}

uint8_t* imma_rocm_gr_pf_u8_scratch_ensure(size_t need_bytes) noexcept {
#if defined(__MUSA_BUILD__)
    (void)need_bytes;
    return nullptr;
#else
    return imma_rocm_gr_pf_u8_scratch(need_bytes);
#endif
}

bool imma_gr_pf_down_silu_up_tiled(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                   const float* gr_xn, float* gr_lo, float* out_inj,
                                   float* gr_gate, int hc_lr, int hc, bool fused_inj,
                                   int rows, void* stream,
                                   const ImmaCompactX* pre_cx_xn) {
#if defined(__MUSA_BUILD__)
    (void)w_down; (void)w_up; (void)gr_xn; (void)gr_lo; (void)out_inj;
    (void)gr_gate; (void)hc_lr; (void)hc; (void)fused_inj; (void)rows; (void)stream; (void)pre_cx_xn;
    return false;
#else
    if (!w_down.base || !w_up.base || !gr_xn || !gr_lo || !gr_gate || !stream) return false;
    if (w_down.is_u4 || w_up.is_u4 || w_down.is_u3 || w_up.is_u3) return false;
    if (w_up.smooth_off != 0u) return false;
    if (rows < 512 || hc < 1 || hc > 8 || hc_lr < 16 || hc_lr > 256 || (hc_lr & 15) != 0) return false;
    const int d_n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    const int u_n_pad = (w_up.n_out_padded > 0) ? w_up.n_out_padded : w_up.n_out;
    if (w_down.n_in != 8192 || d_n_pad < w_down.n_out || (d_n_pad & 63) != 0 || d_n_pad < 64) return false;
    if (w_up.n_in != hc_lr || (w_up.n_in & 63) != 0 || u_n_pad < w_up.n_out || (u_n_pad & 63) != 0 || u_n_pad < 64) return false;
    if (fused_inj && w_down.n_out < hc_lr + hc) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;

    const size_t xn_b = imma_align16(imma_compact_x_bytes(w_down.n_in, rows));
    const size_t lo_codes_b = imma_align16(size_t(rows) * size_t(hc_lr));
    const size_t lo_sc_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t lo_su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    uint8_t* sb = imma_rocm_gr_pf_u8_scratch(xn_b + lo_codes_b + lo_sc_b + lo_su_b);
    if (!sb) return false;

    constexpr int kSk = 4;
    const size_t part_elems = size_t(kSk) * size_t(rows) * size_t(d_n_pad);
    uint32_t* partials = imma_rocm_gr_sk_partials(part_elems);
    if (!partials) return false;

    const uint16_t* wd_smooth =
        (w_down.smooth_off != 0u)
            ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(w_down.base) + w_down.smooth_off)
            : nullptr;
    ImmaCompactX cx_xn{};
    if (pre_cx_xn && pre_cx_xn->x_u32 && pre_cx_xn->x_scales && pre_cx_xn->x_sums &&
        pre_cx_xn->n_in == w_down.n_in && pre_cx_xn->rows == rows && wd_smooth == nullptr) {
        cx_xn = *pre_cx_xn;
    } else {
        if (!imma_quant_compact_u8(gr_xn, nullptr, w_down.n_in, rows, sb, xn_b, stream, &cx_xn, wd_smooth))
            return false;
    }

    uint8_t* lo_sb = sb + xn_b;
    auto* lo_u32 = reinterpret_cast<uint32_t*>(lo_sb);
    auto* lo_scales = reinterpret_cast<float*>(lo_sb + lo_codes_b);
    auto* lo_sums = reinterpret_cast<uint32_t*>(lo_sb + lo_codes_b + lo_sc_b);

    const auto* dwb = static_cast<const uint8_t*>(w_down.base);
    const auto* dw64 = reinterpret_cast<const uint4*>(dwb);
    const auto* dw_sc = reinterpret_cast<const float*>(dwb + w_down.scales_off);
    const auto* dw_su = reinterpret_cast<const uint32_t*>(dwb + w_down.wsums_off);

    const auto* uwb = static_cast<const uint8_t*>(w_up.base);
    const auto* uw64 = reinterpret_cast<const uint4*>(uwb);
    const auto* uw_sc = reinterpret_cast<const float*>(uwb + w_up.scales_off);
    const auto* uw_su = reinterpret_cast<const uint32_t*>(uwb + w_up.wsums_off);

    auto s = static_cast<cudaStream_t>(stream);

    const dim3 grid_sk(unsigned(d_n_pad / 64), unsigned((rows + 63) / 64), unsigned(kSk));
    imma_u8_c64_pf_tiled_64x64_v2_kernel<true, kSk, false><<<grid_sk, 256, 0, s>>>(
        dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
        w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
    imma_gr_down_k4_finish_silu_quant_kernel<false, true, 4><<<unsigned(rows), 256, 0, s>>>(
        partials, dw_sc, dw_su, cx_xn.x_scales, cx_xn.x_sums,
        gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
        w_down.out_scale, w_down.n_in, d_n_pad, hc_lr, hc, fused_inj, rows);

    const dim3 grid_up(unsigned(u_n_pad / 64), unsigned((rows + 63) / 64));
    imma_u8_c64_pf_tiled_64x64_v2_kernel<false, 1, false><<<grid_up, 256, 0, s>>>(
        uw64, uw_sc, uw_su, lo_u32, lo_scales, lo_sums, gr_gate, nullptr,
        w_up.out_scale, w_up.n_out, u_n_pad, w_up.n_in, rows);

    return true;
#endif
}

bool imma_gr_down_k4_seg_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                          const ImmaSegCompactX& seg_cx,
                                          const float* gr_xn, float* gr_lo, float* out_inj,
                                          float* out_mixed, int hc_lr, int n_embd, int hc,
                                          bool fused_inj, void* partials_scratch, size_t partials_bytes,
                                          void* stream) {
    if (!w_down.base || !w_up.base || !seg_cx.seg_u32 || !seg_cx.seg_scales || !seg_cx.seg_sums ||
        !gr_xn || !out_mixed || !partials_scratch || !stream) return false;
    if (hc != 4 || n_embd != 2048 || seg_cx.n_embd != 2048 || seg_cx.hc != 4 ||
        seg_cx.rows < 1 || seg_cx.rows > 32) return false;
    if (w_down.n_in != 8192 || hc_lr < 16 || hc_lr > 256 || (hc_lr & 15) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != hc * n_embd || (w_up.n_in & 127) != 0) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + hc) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;

    const size_t need_b = imma_align16(size_t(seg_cx.rows) * 4u * size_t(n_pad) * sizeof(float));
    if (need_b > partials_bytes) return false;

    auto* partials = static_cast<float*>(partials_scratch);
    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const dim3 pgrid(unsigned(n_pad / 16), 4u, unsigned(seg_cx.rows));
    if (w_down.is_u4) {
        imma_gr_down_k4_seg_partial_kernel<true><<<pgrid, 256, 0, s>>>(
            wd_u4, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums, partials, w_down.n_in, n_pad);
    } else {
        imma_gr_down_k4_seg_partial_kernel<false><<<pgrid, 256, 0, s>>>(
            wd_u4, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums, partials, w_down.n_in, n_pad);
    }

    const dim3 ugrid(unsigned(n_embd >> 5), unsigned(seg_cx.rows));
    if (w_up.is_u4) {
        imma_gr_finish_up_gate_mean_kernel<true><<<ugrid, 128, 0, s>>>(
            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, n_embd, hc);
    } else {
        imma_gr_finish_up_gate_mean_kernel<false><<<ugrid, 128, 0, s>>>(
            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, n_embd, hc);
    }
    return true;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R16-C: Fail-closed HIP toggle enabling fused 128-CTA finish+up for U8 GR
// (eliminates 6x imma_gr_finish_lo_quant_kernel launches per step on gfx1030, 0-ULP exact).

static inline bool imma_rocm_u8_gr_fuse_finish_enabled() noexcept {
    return true;
}
#endif

// Wave X70: In-graph 1-thread clock64() per-subkernel probe for rows==2 2xGR (HERD_MUSA_PROFILE_GR_GRAPH=1, default OFF, 0-atomics).
static inline bool imma_gr_graph_prof_enabled() noexcept {
    static const bool on = herd::parse_strict_01_getenv("herd", "HERD_MUSA_PROFILE_GR_GRAPH", false);
    return on;
}

__global__ void __launch_bounds__(1)
imma_gr_ts_mark_kernel(uint64_t* __restrict__ dst) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        *dst = static_cast<uint64_t>(wall_clock64());
#else
        *dst = static_cast<uint64_t>(clock64());
#endif
    }
#if defined(__MUSA_ARCH__)
    // Wave X83: Keep .has_barrier=true so profiling marks do not inject ~29 us 0->1 barrier-mode flushes.
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

struct ImmaGrGraphProfDev {
    uint64_t* d_ts = nullptr;
    int calls = 0;
    static constexpr int kMaxCalls = 48;
    static constexpr int kCalMarks = 6;
    static constexpr int kTotalMarks = kCalMarks + kMaxCalls * 5;
};

static ImmaGrGraphProfDev& imma_gr_graph_prof_state(int dev) noexcept {
    static ImmaGrGraphProfDev st[4];
    return st[(dev >= 0 && dev < 4) ? dev : 0];
}

static uint64_t* imma_gr_graph_prof_ensure(int dev) noexcept {
    if (dev < 0 || dev >= 4) return nullptr;
    auto& st = imma_gr_graph_prof_state(dev);
    if (!st.d_ts) {
        int prev_dev = 0;
        (void)cudaGetDevice(&prev_dev);
        (void)cudaSetDevice(dev);
        if (cudaMalloc(&st.d_ts, size_t(ImmaGrGraphProfDev::kTotalMarks) * sizeof(uint64_t)) != cudaSuccess) {
            st.d_ts = nullptr;
        } else {
            (void)cudaMemset(st.d_ts, 0, size_t(ImmaGrGraphProfDev::kTotalMarks) * sizeof(uint64_t));
        }
        (void)cudaSetDevice(prev_dev);
    }
    return st.d_ts;
}

void imma_gr_graph_prof_dump(int dev, void* stream) noexcept {
    if (!imma_gr_graph_prof_enabled() || dev < 0 || dev >= 4) return;
    auto& st = imma_gr_graph_prof_state(dev);
    if (!st.d_ts || st.calls <= 0) return;
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(dev);
    uint64_t h[ImmaGrGraphProfDev::kTotalMarks] = {};
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    (void)cudaMemcpyAsync(h, st.d_ts, sizeof(h), cudaMemcpyDeviceToHost, s);
    (void)cudaStreamSynchronize(s);
    int clk_khz = 0;
    (void)cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, dev);
#if defined(__HIP_PLATFORM_AMD__)
    const double ticks_per_us = 100.0;
#else
    const double ticks_per_us = (clk_khz > 0) ? (double(clk_khz) * 1e-3) : 1800.0;
#endif
    const int n = (st.calls < ImmaGrGraphProfDev::kMaxCalls) ? st.calls : ImmaGrGraphProfDev::kMaxCalls;
    double cal_ticks = 0.0;
    int cal_n = 0;
    for (int i = 1; i < ImmaGrGraphProfDev::kCalMarks; ++i) {
        if (h[i] > h[i - 1]) { cal_ticks += double(h[i] - h[i - 1]); ++cal_n; }
    }
    const double oh_us = (cal_n > 0) ? (cal_ticks / double(cal_n) / ticks_per_us) : 0.0;
    double raw_us[4] = {0.0, 0.0, 0.0, 0.0};
    int valid = 0;
    for (int c = 0; c < n; ++c) {
        const uint64_t* t = h + ImmaGrGraphProfDev::kCalMarks + c * 5;
        if (t[4] > t[0] && t[1] >= t[0] && t[2] >= t[1] && t[3] >= t[2] && t[4] >= t[3]) {
            for (int k = 0; k < 4; ++k) raw_us[k] += double(t[k + 1] - t[k]) / ticks_per_us;
            ++valid;
        }
    }
    if (valid > 0) {
        double deb_us[4] = {};
        double raw_sum = 0.0, deb_sum = 0.0;
        for (int k = 0; k < 4; ++k) {
            raw_sum += raw_us[k];
            deb_us[k] = std::max(0.0, raw_us[k] - oh_us * double(valid));
            deb_sum += deb_us[k];
        }
        std::fprintf(stderr,
                     "[x70-gr-graph-prof] dev=%d clk_khz=%d calls=%d valid=%d mark_oh=%.2fus "
                     "raw_ms(prep=%.3f down=%.3f finish=%.3f up=%.3f sum=%.3f) "
                     "deb_ms(prep=%.3f down=%.3f finish=%.3f up=%.3f sum=%.3f) "
                     "deb_us_per_gr(prep=%.1f down=%.1f finish=%.1f up=%.1f sum=%.1f)\n",
                     dev, clk_khz, n, valid, oh_us,
                     raw_us[0] * 1e-3, raw_us[1] * 1e-3, raw_us[2] * 1e-3, raw_us[3] * 1e-3, raw_sum * 1e-3,
                     deb_us[0] * 1e-3, deb_us[1] * 1e-3, deb_us[2] * 1e-3, deb_us[3] * 1e-3, deb_sum * 1e-3,
                     deb_us[0] / valid, deb_us[1] / valid, deb_us[2] / valid, deb_us[3] / valid, deb_sum / valid);
        std::fflush(stderr);
    }
    (void)cudaSetDevice(prev_dev);
}

// Wave X71 (Item 2a): Forward declaration for N_TILE=8 128-CTA down_prequant launcher.
static void imma_gr_launch_down_128cta_tile(
    const uint4* wd_u4, const uint32_t* seg_u32, const float* seg_sc, const uint32_t* seg_su,
    float* partials, int n_in, int n_pad, int rows, int n_act, bool is_u4, cudaStream_t s) noexcept;

bool imma_gr_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                              float* r_io, const float* block_out, const float* prev_inj,
                                              const float* w_norm, float* gr_xn, float* gr_lo,
                                              float* out_inj, float* out_mixed,
                                              int hc_lr, int n_embd, int hc, int rows, float eps,
                                              bool write_prev, bool fused_inj,
                                              const ImmaGrFusedMoeCombine* moe_combine,
                                              void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 1 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const auto* ar = moe_combine ? moe_combine->tp3 : nullptr;
    if (ar && (rows != 4 || hc_lr != 256 || !fused_inj || !out_inj || !gr_lo ||
               w_down.is_u4 || w_up.is_u4 || w_down.is_u3 || w_up.is_u3 || w_down.smooth_off || w_up.smooth_off ||
               ar->moe == write_prev || ar->inject == out_inj || ar->ao != block_out ||
               (write_prev && ar->inject != prev_inj))) return false;
    const bool do_moe = moe_combine && !ar;
#else
    const bool do_moe = (moe_combine != nullptr);
#endif
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        // Poka-yoke: prev_inj (gr_inj_ffn_) must never alias out_inj (gr_inj_attn_).
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t comb_b = do_moe ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    if (part_b + comb_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    static const bool prof_gr = herd::env_flag_01("HERD_MUSA_PROFILE_GR", false);
    static int prof_gr_cnt[16] = {};
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool uncaptured = prof_gr && (rows == 4 || rows == 8) &&
                            (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess) &&
                            (cap_st == cudaStreamCaptureStatusNone);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (ar && uncaptured) return false;
#endif
    const bool do_pgr = uncaptured && (prof_gr_cnt[rows]++ < 44);
    cudaEvent_t pev0 = nullptr, pev1 = nullptr, pev2 = nullptr;
    if (do_pgr) {
        cudaEventCreate(&pev0); cudaEventCreate(&pev1); cudaEventCreate(&pev2);
        cudaEventRecord(pev0, s);
    }

    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;

    // Wave M6-A: Skip zero-padded tail CTAs beyond n_act (260 vs 320 -> -15% down traffic even at B=1!),
    // while keeping `partials` stride strictly `n_pad`. Share GR weights across rows>=2 by default!
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    constexpr bool share_weights = true;
    constexpr bool decouple_moe_combine = false;
    constexpr int gr_fast_mode = 1;
    static const int gr_fast_min_rows = herd::env_int("HERD_MUSA_GR_FAST_MIN_ROWS", 1, 1, 8);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr bool gr_fuse_finish = true;
#else
    constexpr bool gr_fuse_finish = false;
#endif
    constexpr bool gr_inplace_r = true;
    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t)); // 64 KiB
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    const bool use_fast_down = (gr_fast_mode == 1 || gr_fast_mode == 3) && share_weights && rows >= gr_fast_min_rows && rows <= 8 &&
                               (part_b + comb_b + seg_u32_b + seg_meta_b <= work_bytes);
    const bool use_fast_up = (gr_fast_mode == 1 || gr_fast_mode == 2) && share_weights && rows >= gr_fast_min_rows && rows <= 8 &&
                             (gr_fuse_finish || (part_b + comb_b + 4096u <= work_bytes));
    const bool inplace_r_in_prep = use_fast_down && (gr_fuse_finish || gr_inplace_r) && (do_moe || write_prev);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (ar && (!use_fast_down || !use_fast_up || !gr_fuse_finish)) return false;
#endif

    uint64_t* gp_ts = nullptr;
    if (imma_gr_graph_prof_enabled() && rows == 2 && use_fast_down && use_fast_up && !gr_fuse_finish) {
        int gp_dev = 0;
        if (cudaGetDevice(&gp_dev) == cudaSuccess) {
            if (uint64_t* base_ts = imma_gr_graph_prof_ensure(gp_dev)) {
                auto& pst = imma_gr_graph_prof_state(gp_dev);
                const int slot = pst.calls % ImmaGrGraphProfDev::kMaxCalls;
                ++pst.calls;
                if (slot == 0) {
                    for (int k = 0; k < ImmaGrGraphProfDev::kCalMarks; ++k) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(base_ts + k);
                }
                gp_ts = base_ts + ImmaGrGraphProfDev::kCalMarks + slot * 5;
                imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 0);
            }
        }
    }

    if (use_fast_down) {
        auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
        auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + comb_b + seg_u32_b);
        auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + seg_u32_b + 32u * sizeof(float));
        const dim3 prep_grid(4u, unsigned(rows));
        const bool prep_0shfl = imma_gr_prep_0shfl_enabled();
        const bool prep_t512 = imma_gr_prep_t512_enabled();
        const bool use_noq_4k_r34 = imma_musa_trunk_r34_fast_enabled() && imma_gr_noq_smem4k_enabled()
            && rows >= 3 && rows <= 4 && w_down.n_in == 8192
            && use_fast_up && !gr_fuse_finish && hc_lr == 256 && (!w_down.is_u4 || !wd_sm);
        const bool use_noq_4k = (imma_gr_noq_smem4k_enabled() && rows >= 1 && rows <= 2 && w_down.n_in == 8192
            && use_fast_up && !gr_fuse_finish && hc_lr == 256 && (!w_down.is_u4 || !wd_sm)) || use_noq_4k_r34;
        if (use_noq_4k) {
            static bool logged_noq = false;
            if (!logged_noq) {
                logged_noq = true;
                std::fprintf(stderr, "[herd-gr-noq-smem4k] active (w_down.is_u4=%d, w_up.is_u4=%d, rows=%d)\n",
                             w_down.is_u4 ? 1 : 0, w_up.is_u4 ? 1 : 0, rows);
            }
            const bool prep_noq_0shfl = imma_gr_prep_noq_0shfl_enabled();
            const int prep_noq_bar32 = (rows == 2) ? imma_gr_prep_noq_bar32_mode() : 0;
            uint32_t* prep_bar_buf = nullptr;
            if (prep_noq_bar32 > 0) {
                int pdev = 0;
                if (cudaGetDevice(&pdev) == cudaSuccess) {
                    prep_bar_buf = imma_gr_prep_bar32_buf(pdev, s);
                }
            }
            auto launch_prep_noq = [&](auto t_moe, auto t_wp, auto t_ip,
                                       const float* bo, const float* fo_p, const float* sg_p,
                                       const float* d_p, const float* w_p, const float* inj_p,
                                       float* co_p, int nu) {
                constexpr bool DM = decltype(t_moe)::value;
                constexpr bool WP = decltype(t_wp)::value;
                constexpr bool IP = decltype(t_ip)::value;
                if (prep_bar_buf && ((DM && prep_noq_bar32 >= 1) || (WP && prep_noq_bar32 >= 2))) {
                    imma_gr_prep_noq_bar32_32cta_kernel<DM, WP, IP><<<dim3(16u, 2u), 128, 0, s>>>(
                        r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm, gr_xn, co_p, prep_bar_buf, nu, eps);
                } else if (prep_noq_0shfl) {
                    imma_gr_prep_norm_noq_t512_kernel<DM, WP, IP, true><<<prep_grid, 512, 0, s>>>(
                        r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm, gr_xn, co_p, nu, eps);
                } else {
                    imma_gr_prep_norm_noq_t512_kernel<DM, WP, IP, false><<<prep_grid, 512, 0, s>>>(
                        r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm, gr_xn, co_p, nu, eps);
                }
            };
            if (do_moe) {
                if (inplace_r_in_prep) {
                    launch_prep_noq(std::true_type{}, std::false_type{}, std::true_type{},
                                    nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d,
                                    moe_combine->w, moe_combine->inject, nullptr, moe_combine->n_used);
                    update_r = false;
                } else {
                    launch_prep_noq(std::true_type{}, std::false_type{}, std::false_type{},
                                    nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d,
                                    moe_combine->w, moe_combine->inject, comb_buf, moe_combine->n_used);
                    upd_ao = comb_buf; upd_inj = moe_combine->inject; update_r = true;
                }
            } else if (write_prev) {
                if (inplace_r_in_prep) {
                    launch_prep_noq(std::false_type{}, std::true_type{}, std::true_type{},
                                    block_out, nullptr, nullptr, nullptr, nullptr, prev_inj, nullptr, 0);
                    update_r = false;
                } else {
                    launch_prep_noq(std::false_type{}, std::true_type{}, std::false_type{},
                                    block_out, nullptr, nullptr, nullptr, nullptr, prev_inj, nullptr, 0);
                    upd_ao = block_out; upd_inj = prev_inj; update_r = true;
                }
            } else {
                launch_prep_noq(std::false_type{}, std::false_type{}, std::false_type{},
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
            }
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 1);
            const dim3 dgrid_noq(unsigned(2 * ((n_act + 15) / 16)), 4u, 1u);
            const int noq_dn_v2 = w_down.is_u4 ? 0 : imma_gr_noq_down_v2_mode();
            const bool noq_vec4 = imma_gr_noq_vec4_enabled();
            bool gr_prescale_r2 = false;
#if defined(__MUSA_BUILD__)
            gr_prescale_r2 = imma_gr_down_prescale_r2_enabled() && !use_noq_4k_r34 && !w_down.is_u4 && !w_up.is_u4
                             && noq_vec4 && (noq_dn_v2 == 0) && (rows == 2)
                             && !(imma_gr_pmax_quant_enabled() || imma_musa_gdn_inline_pmax_r2_enabled());
#else
            gr_prescale_r2 = imma_gr_down_prescale_r2_enabled() && !use_noq_4k_r34 && !w_down.is_u4 && !w_up.is_u4
                             && noq_vec4 && (noq_dn_v2 == 0) && (rows == 2);
#endif
            if (use_noq_4k_r34) {
                const dim3 dgrid_noq_r34(unsigned(2 * ((n_act + 15) / 16)), 4u, 2u);
                if (w_down.is_u4) {
                    imma_gr_down_136_f32m_smem4k_r34_kernel<true><<<dgrid_noq_r34, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
                } else if (noq_vec4) {
                    imma_gr_down_136_f32m_smem4k_vec4_r34_kernel<<<dgrid_noq_r34, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
                } else {
                    imma_gr_down_136_f32m_smem4k_r34_kernel<false><<<dgrid_noq_r34, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
                }
            } else if (w_down.is_u4) {
                imma_gr_down_136_f32m_smem4k_r2_kernel<true><<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
            } else if (noq_dn_v2 == 1) {
                imma_gr_down_136_f32m_smem4k_pf_r2_kernel<false><<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
            } else if (noq_dn_v2 == 2) {
                imma_gr_down_136_f32m_smem4k_h16p2_r2_kernel<false><<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
            } else if (noq_dn_v2 == 3) {
                const dim3 dgrid_reg(unsigned((n_act + 15) / 16), 4u, 1u);
                imma_gr_down_68_f32m_reg_r2_kernel<false><<<dgrid_reg, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
            } else if (gr_prescale_r2) {
                imma_gr_down_136_f32m_smem4k_vec4_prescale_r2_kernel<<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, wd_sc, w_down.out_scale, partials, w_down.n_in, n_pad, rows);
            } else if (noq_vec4) {
                if (imma_gr_down_ld128_cache_enabled()) {
                    imma_gr_down_136_f32m_smem4k_vec4_ldg_r2_kernel<<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
                } else {
                    imma_gr_down_136_f32m_smem4k_vec4_r2_kernel<<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
                }
            } else {
                imma_gr_down_136_f32m_smem4k_r2_kernel<false><<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
            }
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 2);
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 3);
#if defined(__MUSA_BUILD__)
            int udev = -1;
            {
                int d_tmp = 0;
                if (cudaGetDevice(&d_tmp) == cudaSuccess && d_tmp >= 0 && d_tmp < 8) {
                    udev = d_tmp;
                    g_last_pmax_x_ptr[udev] = nullptr;
                    g_last_pmax_rows[udev] = 0;
                    g_last_pmax_n[udev] = 0;
                    g_last_pmax_stream[udev] = nullptr;
                }
            }
#endif
            if (use_noq_4k_r34) {
                const dim3 ugrid_r34(128u, 2u);
                if (w_up.is_u4) {
                    if (update_r) imma_gr_up_gate_mean_128cta_f32magic_r34_kernel<true, true><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    else imma_gr_up_gate_mean_128cta_f32magic_r34_kernel<true, false><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                } else if (noq_vec4) {
                    if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r34_kernel<true><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r34_kernel<false><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                } else {
                    if (update_r) imma_gr_up_gate_mean_128cta_f32magic_r34_kernel<false, true><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    else imma_gr_up_gate_mean_128cta_f32magic_r34_kernel<false, false><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                }
            } else if (w_up.is_u4) {
                if (update_r) imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<true, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, false);
                else imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<true, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, false);
            } else if (gr_prescale_r2) {
                if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_prescale_r2_kernel<true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_prescale_r2_kernel<false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            } else if (noq_vec4) {
                float* pmax_buf = nullptr;
#if defined(__MUSA_BUILD__)
                if (rows == 2 && udev >= 0 && (imma_gr_pmax_quant_enabled() || imma_musa_gdn_inline_pmax_r2_enabled())) {
                    pmax_buf = imma_gr_pmax_buf(udev, s);
                }
#endif
                const bool opt_warp = imma_gr_up_opt_warp_enabled();
                if (pmax_buf) {
                    if (imma_gr_pmax_tail_vec_enabled()) {
                        if (opt_warp) {
                            if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel<true, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, pmax_buf);
                            else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel<false, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, pmax_buf);
                        } else {
                            if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel<true, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, pmax_buf);
                            else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel<false, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, pmax_buf);
                        }
                    } else {
                        if (opt_warp) {
                            if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel<true, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, pmax_buf);
                            else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel<false, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, pmax_buf);
                        } else {
                            if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel<true, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, pmax_buf);
                            else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel<false, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, pmax_buf);
                        }
                    }
#if defined(__MUSA_BUILD__)
                    g_last_pmax_x_ptr[udev] = out_mixed;
                    g_last_pmax_rows[udev] = rows;
                    g_last_pmax_n[udev] = 2048;
                    g_last_pmax_stream[udev] = static_cast<void*>(s);
#endif
                } else {
                    if (opt_warp) {
                        if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel<true, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                        else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel<false, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                    } else {
                        if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel<true, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                        else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel<false, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                    }
                }
            } else if (imma_gr_up_f32m_v2_enabled()) {
                if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v2_r2_kernel<false, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                else imma_gr_up_gate_mean_128cta_f32magic_v2_r2_kernel<false, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            } else {
                if (update_r) imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<false, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, false);
                else imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<false, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, false);
            }
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 4);
            if (do_pgr) {
                cudaEventRecord(pev2, s);
                cudaEventSynchronize(pev2);
                float dt_dn = 0.0f, dt_up = 0.0f;
                cudaEventElapsedTime(&dt_dn, pev0, pev1);
                cudaEventElapsedTime(&dt_up, pev1, pev2);
                cudaEventDestroy(pev0); cudaEventDestroy(pev1); cudaEventDestroy(pev2);
                std::fprintf(stderr, "[GR-PROF] rows=%d do_moe=%d wr_prev=%d noq4k=1 dn=%.4fms up=%.4fms tot=%.4fms\n",
                             rows, do_moe ? 1 : 0, write_prev ? 1 : 0, dt_dn, dt_up, dt_dn + dt_up);
            }
            return true;
        }
        auto launch_prep = [&](auto t_moe, auto t_wp, auto t_ip,
                               const float* bo, const float* fo_p, const float* sg_p,
                               const float* d_p, const float* w_p, const float* inj_p,
                               float* co_p, int nu) {
            constexpr bool DM = decltype(t_moe)::value;
            constexpr bool WP = decltype(t_wp)::value;
            constexpr bool IP = decltype(t_ip)::value;
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_kernel<DM, WP, IP, true><<<prep_grid, 256, 0, s>>>(
                    r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm,
                    w_down.is_u4 ? wd_sm : nullptr, gr_xn, co_p,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, nu, eps);
            } else if (prep_t512 && rows <= 8) {
                imma_gr_prep_norm_quant_t512_kernel<DM, WP, IP><<<prep_grid, 512, 0, s>>>(
                    r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm,
                    w_down.is_u4 ? wd_sm : nullptr, gr_xn, co_p,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, nu, eps);
            } else {
                imma_gr_prep_norm_quant_kernel<DM, WP, IP, false><<<prep_grid, 256, 0, s>>>(
                    r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm,
                    w_down.is_u4 ? wd_sm : nullptr, gr_xn, co_p,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, nu, eps);
            }
        };
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (ar) {
            if (prep_0shfl || prep_t512) return false;
            auto p = *ar;
            p.r_io = r_io;
            p.w_norm = w_norm;
            p.gr_xn = gr_xn;
            p.seg_u32 = fast_seg_u32;
            p.seg_sc = fast_seg_sc;
            p.seg_su = fast_seg_su;
            p.eps = eps;
            if (!try_rocm_tp3_gr_u8(p, stream)) return false;
        } else
#endif
        if (do_moe) {
            if (inplace_r_in_prep) {
                launch_prep(std::true_type{}, std::false_type{}, std::true_type{},
                            nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d,
                            moe_combine->w, moe_combine->inject, nullptr, moe_combine->n_used);
                update_r = false;
            } else {
                launch_prep(std::true_type{}, std::false_type{}, std::false_type{},
                            nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d,
                            moe_combine->w, moe_combine->inject, comb_buf, moe_combine->n_used);
                upd_ao = comb_buf;
                upd_inj = moe_combine->inject;
                update_r = true;
            }
        } else if (write_prev) {
            if (inplace_r_in_prep) {
                launch_prep(std::false_type{}, std::true_type{}, std::true_type{},
                            block_out, nullptr, nullptr, nullptr, nullptr, prev_inj, nullptr, 0);
                update_r = false;
            } else {
                launch_prep(std::false_type{}, std::true_type{}, std::false_type{},
                            block_out, nullptr, nullptr, nullptr, nullptr, prev_inj, nullptr, 0);
                upd_ao = block_out;
                upd_inj = prev_inj;
                update_r = true;
            }
        } else {
            launch_prep(std::false_type{}, std::false_type{}, std::false_type{},
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
        }
        if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 1);
        const dim3 dgrid(unsigned((n_act + 15) / 16), 4u, 1u);
        // Wave X71 (Item 2a): Default OFF + fail-closed N_TILE=8 136/72-CTA down_prequant.
        if (imma_gr_down_128cta_tile_enabled()) {
            imma_gr_launch_down_128cta_tile(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su,
                partials, w_down.n_in, n_pad, rows, n_act, w_down.is_u4, s);
        } else if (rows >= 5) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<8, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_rN_kernel<8, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        } else if (rows >= 4) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<4, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                constexpr bool gr_down_fullsmem = true;
                constexpr bool gr_down_splitsm = true;
#else
                constexpr bool gr_down_fullsmem = false;
                constexpr bool gr_down_splitsm = false;
#endif
                if (gr_down_fullsmem && rows == 4 && w_down.n_in == 8192) {
                    if (gr_down_splitsm) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                        constexpr bool gr_down_epi64 = true;
#else
                        constexpr bool gr_down_epi64 = false;
#endif
                        if (gr_down_epi64) {
                            imma_gr_down_prequant_rN_kernel<4, false, true, true, false, false, true><<<dgrid, 256, 0, s>>>(
                                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                        } else {
                            imma_gr_down_prequant_rN_kernel<4, false, true, true, false, false><<<dgrid, 256, 0, s>>>(
                                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                        }
                    } else {
                        imma_gr_down_prequant_rN_kernel<4, false, true, false><<<dgrid, 256, 0, s>>>(
                            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                    }
                } else {
                    imma_gr_down_prequant_rN_kernel<4, false, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                }
            }
        } else if (rows == 3) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<3, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_rN_kernel<3, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        } else {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<2, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_rN_kernel<2, false, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (ar) check_tp3_launch("TP3 U8 GR down launch failed after collective");
#endif
        if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 2);
    } else if (do_moe) {
        if (decouple_moe_combine && share_weights && rows >= 3) {
            imma_gr_moe_combine_only_kernel<256><<<dim3(8u, unsigned(rows)), 256, 0, s>>>(
                moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            }
        } else if (decouple_moe_combine && share_weights && rows == 2) {
            imma_gr_moe_combine_only_kernel<128><<<dim3(16u, 2u), 128, 0, s>>>(
                moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, nullptr, gr_xn, partials, n_pad, eps);
            }
        } else if (share_weights && rows >= 3) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
            if (w_down.is_u4) {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, rows, eps);
            } else {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, rows, eps);
            }
        } else if (share_weights && rows == 2) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);
            if (w_down.is_u4) {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials,
                    n_pad, moe_combine->n_used, eps);
            } else {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf, partials,
                    n_pad, moe_combine->n_used, eps);
            }
        } else {
            const dim3 pgrid(unsigned((n_act + 31) / 32), 4u, unsigned(rows));
            if (w_down.is_u4) {
                imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<true><<<pgrid, 512, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, eps);
            } else {
                imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<false><<<pgrid, 512, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, eps);
            }
        }
        upd_ao = comb_buf;
        upd_inj = moe_combine->inject;
        update_r = true;
    } else if (share_weights && rows >= 3) {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
        if (write_prev) {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        } else {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<true, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<false, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            }
        }
    } else if (share_weights && rows == 2) {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 1) >> 1));
        if (write_prev) {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, n_pad, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        } else {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<true, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<false, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, n_pad, eps);
            }
        }
    } else {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned(rows));
        if (write_prev) {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        } else {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_kernel<true, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_kernel<false, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, eps);
            }
        }
    }

    if (do_pgr) cudaEventRecord(pev1, s);
    constexpr bool gr_up_r4_for_r8 = false;
    if (use_fast_up) {
        if (gr_fuse_finish) {
            if (rows >= 5) {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<8, true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<8, true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<8, false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<8, false, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                }
            } else if (rows == 3) {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<3, true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<3, true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<3, false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<3, false, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                }
            } else if (rows >= 4) {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<4, true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<4, true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<4, false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                        constexpr bool gr_finish_p1_par4 = true;
                        constexpr bool gr_finish_up_splitbuf = true;
#else
                        constexpr bool gr_finish_p1_par4 = false;
                        constexpr bool gr_finish_up_splitbuf = false;
#endif
                        if (gr_finish_p1_par4 && rows == 4 && hc_lr == 256) {
                            if (gr_finish_up_splitbuf) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                constexpr int gr_finish_p1_pf_split = 2;
#else
                                constexpr int gr_finish_p1_pf_split = 0;
#endif
                                if (gr_finish_p1_pf_split == 1) {
                                    imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, true, true, false, false><<<128u, 256, 0, s>>>(
                                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                                } else if (gr_finish_p1_pf_split == 2) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                    constexpr bool gr_finish_p2_pf_meta = true;
#else
                                    constexpr bool gr_finish_p2_pf_meta = false;
#endif
                                    if (gr_finish_p2_pf_meta) {
                                        imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, true, true, false, true, true><<<128u, 256, 0, s>>>(
                                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                                    } else {
                                        imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, true, true, false, true, false><<<128u, 256, 0, s>>>(
                                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                                    }
                                } else
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, false, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else {
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            }
                        } else {
                            imma_gr_finish_up_128cta_rN_kernel<4, false, false, false><<<128u, 256, 0, s>>>(
                                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                        }
                    }
                }
            } else {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<2, true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<2, true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<2, false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<2, false, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                }
            }
        } else {
            auto* lo_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
            auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 2048u);
            auto* lo_su_buf = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + 2048u + 32u);
            // Wave X71 (Item 2b): Default OFF + fail-closed Graph overlap schedule hook.
            // Without an independent side branch + graph-lifecycle-owned aux stream/events,
            // imma_gr_build_overlap_schedule falls back cleanly to serial main_stream execution.
            const bool use_graph_overlap = use_fast_down && imma_gr_graph_overlap_enabled();
            if (use_graph_overlap) {
                struct GrOvCtx {
                    const float* partials; const float* wd_sc; float wd_out_scale; int n_pad;
                    float* gr_lo; float* out_inj; bool fused_inj; uint32_t* lo_u32; float* lo_sc_buf;
                    uint32_t* lo_su_buf; const uint4* wu_u4; const float* wu_sc; const uint32_t* wu_su;
                    const float* gr_xn; float* out_mixed; float* r_io; const float* upd_ao;
                    const float* upd_inj; float wu_out_scale; int hc_lr; int rows; bool wu_u4_flag;
                    bool update_r; uint64_t* gp_ts;
                } ov_ctx{partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                         lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed,
                         r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows, w_up.is_u4,
                         update_r, gp_ts};
                auto noop_fn = +[](void*, void*) {};
                auto finish_fn = +[](void* st, void* c) {
                    auto* o = static_cast<GrOvCtx*>(c);
                    auto cs = static_cast<cudaStream_t>(st);
                    imma_gr_finish_lo_quant_kernel<<<unsigned(o->rows), 256, 0, cs>>>(
                        o->partials, o->wd_sc, o->wd_out_scale, o->n_pad, o->gr_lo, o->out_inj, o->fused_inj,
                        o->lo_u32, o->lo_sc_buf, o->lo_su_buf, o->wu_out_scale, o->hc_lr);
                    if (o->gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, cs>>>(o->gp_ts + 3);
                };
                auto up_fn = +[](void* st, void* c) {
                    auto* o = static_cast<GrOvCtx*>(c);
                    auto cs = static_cast<cudaStream_t>(st);
                    const int up_ctas = imma_gr_up_ctas_mode();
                    auto launch_up = [&](auto tag) {
                        constexpr int R = decltype(tag)::value;
                        auto call_up = [&](auto u4_tag, auto ur_tag) {
                            constexpr bool U4 = decltype(u4_tag)::value;
                            constexpr bool UR = decltype(ur_tag)::value;
                            const float* p_ao = UR ? o->upd_ao : nullptr;
                            const float* p_inj = UR ? o->upd_inj : nullptr;
                            if (up_ctas == 256) {
                                imma_gr_up_gate_mean_ncta_rN_kernel<R, U4, UR, 256><<<256u, 128, 0, cs>>>(o->lo_u32, o->lo_sc_buf, o->lo_su_buf, o->wu_u4, o->wu_sc, o->wu_su, o->gr_xn, o->out_mixed, o->r_io, p_ao, p_inj, o->hc_lr, o->rows);
                            } else if (up_ctas == 512) {
                                imma_gr_up_gate_mean_ncta_rN_kernel<R, U4, UR, 512><<<512u, 64, 0, cs>>>(o->lo_u32, o->lo_sc_buf, o->lo_su_buf, o->wu_u4, o->wu_sc, o->wu_su, o->gr_xn, o->out_mixed, o->r_io, p_ao, p_inj, o->hc_lr, o->rows);
                            } else {
                                imma_gr_up_gate_mean_128cta_rN_kernel<R, U4, UR><<<128u, 256, 0, cs>>>(o->lo_u32, o->lo_sc_buf, o->lo_su_buf, o->wu_u4, o->wu_sc, o->wu_su, o->gr_xn, o->out_mixed, o->r_io, p_ao, p_inj, o->hc_lr, o->rows);
                            }
                        };
                        if (o->wu_u4_flag) {
                            if (o->update_r) call_up(std::true_type{}, std::true_type{});
                            else call_up(std::true_type{}, std::false_type{});
                        } else {
                            if (o->update_r) call_up(std::false_type{}, std::true_type{});
                            else call_up(std::false_type{}, std::false_type{});
                        }
                    };
                    if (o->rows >= 5) launch_up(std::integral_constant<int, 8>{});
                    else if (o->rows == 3) launch_up(std::integral_constant<int, 3>{});
                    else if (o->rows >= 4) launch_up(std::integral_constant<int, 4>{});
                    else launch_up(std::integral_constant<int, 2>{});
                    if (o->gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, cs>>>(o->gp_ts + 4);
                };
                const ImmaGrOverlapSchedule sched =
                    imma_gr_build_overlap_schedule(stream, nullptr, nullptr, nullptr);
                (void)imma_gr_dispatch_overlap_schedule(
                    sched, noop_fn, noop_fn, finish_fn, up_fn, nullptr, &ov_ctx);
                goto gr_fast_up_done;
            }
            if (use_fast_down && imma_gr_up_f32magic_enabled() && hc_lr == 256 && rows >= 1 && rows <= 2) {
                static bool logged_f32m = false;
                const bool qsim = imma_gr_up_f32magic_qsim_enabled();
                if (!logged_f32m) {
                    logged_f32m = true;
                    std::fprintf(stderr, "[herd-gr-f32magic] active (w_up.is_u4=%d, rows=%d, hc_lr=%d, qsim=%d)\n",
                                 w_up.is_u4 ? 1 : 0, rows, hc_lr, qsim ? 1 : 0);
                }
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, qsim);
                    } else {
                        imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, qsim);
                    }
                } else {
                    if (update_r) {
                        imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, qsim);
                    } else {
                        imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<false, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, qsim);
                    }
                }
                if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 4);
                goto gr_fast_up_done;
            }
            imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                lo_u32, lo_sc_buf, lo_su_buf, w_up.out_scale, hc_lr);
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 3);
            {
                const int up_ctas = imma_gr_up_ctas_mode();
                auto launch_up = [&](auto tag) {
                    constexpr int R = decltype(tag)::value;
                    auto call_up = [&](auto u4_tag, auto ur_tag) {
                        constexpr bool U4 = decltype(u4_tag)::value;
                        constexpr bool UR = decltype(ur_tag)::value;
                        const float* p_ao = UR ? upd_ao : nullptr;
                        const float* p_inj = UR ? upd_inj : nullptr;
                        if (up_ctas == 256) {
                            imma_gr_up_gate_mean_ncta_rN_kernel<R, U4, UR, 256><<<256u, 128, 0, s>>>(
                                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, p_ao, p_inj, hc_lr, rows);
                        } else if (up_ctas == 512) {
                            imma_gr_up_gate_mean_ncta_rN_kernel<R, U4, UR, 512><<<512u, 64, 0, s>>>(
                                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, p_ao, p_inj, hc_lr, rows);
                        } else {
                            imma_gr_up_gate_mean_128cta_rN_kernel<R, U4, UR><<<128u, 256, 0, s>>>(
                                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, p_ao, p_inj, hc_lr, rows);
                        }
                    };
                    if (w_up.is_u4) {
                        if (update_r) call_up(std::true_type{}, std::true_type{});
                        else call_up(std::true_type{}, std::false_type{});
                    } else {
                        if (update_r) call_up(std::false_type{}, std::true_type{});
                        else call_up(std::false_type{}, std::false_type{});
                    }
                };
                if (rows >= 5) launch_up(std::integral_constant<int, 8>{});
                else if (rows == 3) launch_up(std::integral_constant<int, 3>{});
                else if (rows >= 4) launch_up(std::integral_constant<int, 4>{});
                else launch_up(std::integral_constant<int, 2>{});
            }
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 4);
gr_fast_up_done:
            (void)0;
        }
    } else if (share_weights && rows >= 5 && !gr_up_r4_for_r8) {
        const dim3 ugrid(64u, unsigned((rows + 7) / 8));
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        }
    } else if (share_weights && rows >= 3) {
        const dim3 ugrid(64u, unsigned((rows + 3) / 4));
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        }
    } else if (share_weights && rows == 2) {
        const dim3 ugrid(64u, 1u);
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        }
    } else {
        const dim3 ugrid(64u, unsigned(rows));
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_kernel<true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr);
            } else {
                imma_gr_finish_up_gate_mean_32x256_kernel<true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_kernel<false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr);
            } else {
                imma_gr_finish_up_gate_mean_32x256_kernel<false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr);
            }
        }
    }
    if (do_pgr) {
        cudaEventRecord(pev2, s);
        cudaEventSynchronize(pev2);
        float dt_dn = 0.0f, dt_up = 0.0f;
        cudaEventElapsedTime(&dt_dn, pev0, pev1);
        cudaEventElapsedTime(&dt_up, pev1, pev2);
        cudaEventDestroy(pev0); cudaEventDestroy(pev1); cudaEventDestroy(pev2);
        std::fprintf(stderr, "[GR-PROF] rows=%d do_moe=%d wr_prev=%d u4_dn=%d u4_up=%d hc_lr=%d dn=%.4fms up=%.4fms tot=%.4fms\n",
                     rows, do_moe ? 1 : 0, write_prev ? 1 : 0, w_down.is_u4 ? 1 : 0, w_up.is_u4 ? 1 : 0, hc_lr,
                     dt_dn, dt_up, dt_dn + dt_up);
    }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (ar) check_tp3_launch("TP3 U8 GR finish launch failed after collective");
#endif
    return true;
}

bool imma_gr_singlepass_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                   float* r_io, const float* block_out, const float* prev_inj,
                                                   const float* w_norm, float* gr_xn, float* gr_lo,
                                                   float* out_inj, float* out_mixed,
                                                   int hc_lr, int n_embd, int hc, int rows, float eps,
                                                   bool write_prev, bool fused_inj,
                                                   const ImmaGrFusedMoeCombine* moe_combine,
                                                   void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 1 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t)); // 64 KiB
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    const size_t lo_scratch_b = (gr_lo == nullptr) ? imma_align16(size_t(rows) * size_t(hc_lr) * sizeof(float)) : 0u;
    if (seg_u32_b + seg_meta_b + lo_scratch_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + seg_u32_b + 32u * sizeof(float));
    float* gr_lo_use = gr_lo ? gr_lo : reinterpret_cast<float*>(sb + seg_u32_b + seg_meta_b);
    if ((reinterpret_cast<uintptr_t>(gr_lo_use) & 15u) != 0u) return false;

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;
    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    // Launch 1: 8-32 CTA prep + in-place r_io update + 4-segment quantize
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
            moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
    } else if (write_prev) {
        imma_gr_prep_norm_quant_kernel<false, true, true><<<prep_grid, 256, 0, s>>>(
            r_io, block_out, nullptr, nullptr, nullptr, nullptr,
            prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    } else {
        imma_gr_prep_norm_quant_kernel<false, false, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    }

    // Launch 2: 32-CTA (1.000 full wave for hc_lr=256) Single-Pass No-Split-K Down -> gr_lo + out_inj
    const unsigned d_ctas = unsigned(hc_lr >> 3);
    auto launch_down_up = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        if (w_down.is_u4) {
            imma_gr_down_singlepass_rN_kernel<R, true><<<d_ctas, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, wd_sc, w_down.out_scale,
                gr_lo_use, out_inj, fused_inj, w_down.n_in, hc_lr, rows);
        } else {
            imma_gr_down_singlepass_rN_kernel<R, false><<<d_ctas, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, wd_sc, w_down.out_scale,
                gr_lo_use, out_inj, fused_inj, w_down.n_in, hc_lr, rows);
        }
        // Launch 3: 128-CTA 0-shfl Inline-Lo-Quant + Up-Gate-Mean (0 finish_lo_quant launch!)
        if (w_up.is_u4) {
            imma_gr_up_inline_lo_128cta_rN_kernel<R, true><<<128u, 256, 0, s>>>(
                gr_lo_use, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        } else {
            imma_gr_up_inline_lo_128cta_rN_kernel<R, false><<<128u, 256, 0, s>>>(
                gr_lo_use, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        }
    };
    if (rows >= 5) launch_down_up(std::integral_constant<int, 8>{});
    else if (rows >= 3) launch_down_up(std::integral_constant<int, 4>{});
    else launch_down_up(std::integral_constant<int, 2>{});
    return true;
}

// Wave X10-C1 + Wave X15-B1: Fail-closed toggle for 2-launch DO_MOE=false 64-CTA fused prep+down (hc_ffn, 40x/beat).
// Default = 1 (R==2 only). The R==4 fused instance is retired: its static SMEM was 4724B > 3072B hard limit
// (sx alone 1024 words = 4096B), so rows>=3 must take the 3-launch fallback below. Explicit "2" is kept only
// as a compatibility alias and now maps to the same R==2-only behavior as "1" (it no longer opens R==4).
// 0 = off (3-launch fallback for all rows), 1 = R==2 only, 2 = compat alias of 1; invalid value aborts.
static inline int imma_musa_gr_fuse_prep_down_mode() noexcept {
    return 1;
}

// Wave X65-D2: Fail-closed opt-in toggle for DO_MOE=false 64-CTA 2-launch fused_prep_down
// on rows in {3, 4} (uses 4-pass imma_gr_fpd_r34_down_64cta_kernel, SMEM = 2,656 B <= 3,072 B).
// Default OFF (0); explicit "1" enables; invalid value aborts (fail-closed).
static inline bool imma_musa_gr_fpd_r34_enabled() noexcept {
    return false;
}

bool imma_gr_64cta_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                    float* r_io, const float* block_out, const float* prev_inj,
                                                    const float* w_norm, float* gr_xn, float* gr_lo,
                                                    float* out_inj, float* out_mixed,
                                                    int hc_lr, int n_embd, int hc, int rows, float eps,
                                                    bool write_prev, bool fused_inj,
                                                    const ImmaGrFusedMoeCombine* moe_combine,
                                                    void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 2 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;
    if (gr_lo != nullptr && (reinterpret_cast<uintptr_t>(gr_lo) & 15u) != 0u) return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t)); // 64 KiB
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    if (part_b + seg_u32_b + seg_meta_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + seg_u32_b + 32u * sizeof(float));

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;
    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const dim3 dgrid(unsigned(hc_lr >> 4), 4u, 1u);
    const int inj_row_base = fused_inj ? hc_lr : 0;

    // Wave X10-C1 split path for DO_MOE=false (hc_ffn 40x/beat + Layer 0/Draft), rows==2 only:
    //   Launch 0: 8-CTA 0-shfl prep (imma_gr_fused_prep_r2_kernel; r_io read-only, writes gr_xn + seg_*)
    //   Launch 1: 64-CTA 0-shfl down (imma_gr_fused_prep_down_64cta; consumes seg_* scratch)
    //   Launch 2: 128-CTA 0-shfl finish_up + optional deferred r_io update (0 cross-CTA race!)
    // (Formerly a single fused prep+down launch; split for VGPR relief -- fused R2 was 75/79.)
    // rows>=3 never enter here (R==4 fused prep+down retired, SMEM 4724B > 3072B); they take the 3-launch fallback.
    const int fpd_mode = imma_musa_gr_fuse_prep_down_mode();
    const bool use_2launch_fpd = (!do_moe) && (fpd_mode > 0) && (rows == 2);
    if (use_2launch_fpd) {
        auto launch_fpd_up = [&](auto r_tag) {
            constexpr int R = decltype(r_tag)::value;
            static_assert(R == 2, "launch_fpd_up: fused prep+down is R==2 only (R==4 retired, SMEM 4724B > 3072B)");
            const dim3 prep_grid(4u, unsigned(rows));
            if (w_down.is_u4) {
                if (write_prev) {
                    imma_gr_fused_prep_r2_kernel<true><<<prep_grid, 256, 0, s>>>(
                        r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn,
                        fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
                } else {
                    imma_gr_fused_prep_r2_kernel<false><<<prep_grid, 256, 0, s>>>(
                        r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn,
                        fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
                }
                imma_gr_fused_prep_down_64cta_rN_kernel<R, true, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                    w_down.n_in, n_pad, rows, inj_row_base);
            } else {
                if (write_prev) {
                    imma_gr_fused_prep_r2_kernel<true><<<prep_grid, 256, 0, s>>>(
                        r_io, block_out, prev_inj, w_norm, nullptr, gr_xn,
                        fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
                } else {
                    imma_gr_fused_prep_r2_kernel<false><<<prep_grid, 256, 0, s>>>(
                        r_io, nullptr, nullptr, w_norm, nullptr, gr_xn,
                        fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
                }
                imma_gr_fused_prep_down_64cta_rN_kernel<R, false, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                    w_down.n_in, n_pad, rows, inj_row_base);
            }
            if (w_up.is_u4) {
                if (write_prev) {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true, true><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                        r_io, block_out, prev_inj);
                } else {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true, false><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
                }
            } else {
                if (write_prev) {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false, true><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                        r_io, block_out, prev_inj);
                } else {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false, false><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
                }
            }
        };
        // use_2launch_fpd already guarantees rows==2; the retired R==4 fused dispatch is gone,
        // so rows>=3 fall through to the 3-launch fallback below.
        launch_fpd_up(std::integral_constant<int, 2>{});
        return true;
    }

    // Wave X65-D2 + X66-D2: opt-in rows in {3, 4} split FPD path (default OFF via musa_gr_fpd_r34=1).
    // Covers both !do_moe (41/80) and do_moe (39/80 -> 80/80 total); do_moe uses in-place prep so finish_up keeps UPDATE_R=false.
    // Uses distinct prep_r34_grid to keep R==2 contract anchors untouched.
    const bool use_fpd_r34 = (fpd_mode > 0) && imma_musa_gr_fpd_r34_enabled() && (rows == 3 || rows == 4);
    if (use_fpd_r34) {
        const dim3 prep_r34_grid(4u, unsigned(rows));
        if (do_moe) {
            imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_r34_grid, 256, 0, s>>>(
                r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
        } else if (write_prev) {
            imma_gr_fused_prep_r2_kernel<true><<<prep_r34_grid, 256, 0, s>>>(
                r_io, block_out, prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn,
                fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
        } else {
            imma_gr_fused_prep_r2_kernel<false><<<prep_r34_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn,
                fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
        }
        if (w_down.is_u4) {
            imma_gr_fpd_r34_down_64cta_kernel<true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        } else {
            imma_gr_fpd_r34_down_64cta_kernel<false><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        }
        const bool upd_r_in_finish = (!do_moe) && write_prev;
        if (w_up.is_u4) {
            if (upd_r_in_finish) {
                imma_gr_finish_up_0shfl_128cta_rN_kernel<4, true, true><<<128u, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                    r_io, block_out, prev_inj);
            } else {
                imma_gr_finish_up_0shfl_128cta_rN_kernel<4, true, false><<<128u, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
            }
        } else {
            if (upd_r_in_finish) {
                imma_gr_finish_up_0shfl_128cta_rN_kernel<4, false, true><<<128u, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                    r_io, block_out, prev_inj);
            } else {
                imma_gr_finish_up_0shfl_128cta_rN_kernel<4, false, false><<<128u, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
            }
        }
        return true;
    }

    // Launch 1: 8-32 CTA prep + in-place r_io update + 4-segment quantize
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
            moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
    } else if (write_prev) {
        imma_gr_prep_norm_quant_kernel<false, true, true><<<prep_grid, 256, 0, s>>>(
            r_io, block_out, nullptr, nullptr, nullptr, nullptr,
            prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    } else {
        imma_gr_prep_norm_quant_kernel<false, false, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    }

    // Launch 2: Zero-Tail 64-CTA (hc_lr=256) / 32-CTA (hc_lr=128) Down Prequant with LPT out_inj
    // Launch 3: 128-CTA 0-shfl/64T-float4/SFU Fused Finish + Lo-Quant + Up-Gate-Mean (0 finish_lo launch!)
    auto launch_down_up = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        if (w_down.is_u4) {
            imma_gr_down_prequant_64cta_rN_kernel<R, true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        } else {
            imma_gr_down_prequant_64cta_rN_kernel<R, false><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        }
        if (w_up.is_u4) {
            imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true><<<128u, 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        } else {
            imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false><<<128u, 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        }
    };
    if (rows >= 5) launch_down_up(std::integral_constant<int, 8>{});
    else if (rows >= 3) launch_down_up(std::integral_constant<int, 4>{});
    else launch_down_up(std::integral_constant<int, 2>{});
    return true;
}

#if defined(__MUSA_BUILD__)
// Wave X23-A: Fail-closed toggle selecting 0-loop 4-Cluster grid 2-half GR R=16 kernels (default ON).
static inline bool musa_gr_r16_2half_grid_enabled() noexcept {
    return true;
}

// Wave X25-A: Fail-closed toggle splitting fused 4 out_inj columns into 8-CTA 16-way kernel
// so down_grid runs an exact 128-CTA single 4-Cluster wave (default OFF; opt-in =1 after dual-S80 A/B).
static inline bool musa_gr_r16_split_inj4_enabled() noexcept {
    return false;
}

// Wave X30-B: Fail-closed toggle selecting 0-shfl SMEM-tree prep_r16 kernel (default ON, 4-Cluster safe).
static inline bool musa_gr_prep_r16_0shfl_enabled() noexcept {
    return true;
}

// Wave X33-E: Fail-closed toggle enabling CTA-uniform piggyback of the 4 fused out_inj columns inside
// down_grid (128 CTAs, V=45/48, +0 B SMEM, strict 0-ULP; default OFF after S80 A/B showed +0.53 ms/beat
// regression from 32-CTA serial 2x K-loop stragglers vs 8-CTA tail wave; retained opt-in).
static inline bool musa_gr_r16_piggyback_inj_enabled() noexcept {
    return false;
}

// Wave X37-A: Fail-closed opt-in toggle selecting 16-row single-pass 4-Cluster GR up_gate_mean (default OFF:
// S80 A/B showed +0.46..+0.97 ms/beat regression from 2-wave 256-CTA -> 1-wave 128-CTA + SH=114 occupancy drop).
static inline bool musa_gr_r16_up_16row_enabled() noexcept {
    return false;
}

// Wave X37-A: Fail-closed opt-in toggle selecting 16-row single-pass 4-Cluster GR down_prequant (default OFF:
// S80 A/B showed +0.52..+0.58 ms/beat regression on b16_16uniq from 68-CTA under-occupancy vs 128-CTA wave).
static inline bool musa_gr_r16_down_16row_enabled() noexcept {
    return false;
}

// Wave X38-3: Fail-closed toggle enabling 128T 4-Cluster native IMMA GR R16 down_prequant (U8 Contig64,
// 2x1024 B DBUF SMEM + 0-bank-conflict XOR swizzle, 1x weight read, 1 barrier/kt, strict 0-ULP). Default ON.
static inline bool musa_gr_r16_imma_down_enabled() noexcept {
    return true;
}

// Wave X38-3 / X39-1: Fail-closed toggle enabling 128T 4-Cluster native IMMA GR R16 up_gate_mean (U8 Contig64,
// 128 CTAs 1.0 full wave, 1x weight read, 3 total barriers, 0 s_mix, 128T parallel epilogue, strict 0-ULP).
// Default OFF after X38 isolated S80 A/B showed -0.98 tok/s vs 256T 2-half path; opt-in via =1.
static inline bool musa_gr_r16_imma_up_enabled() noexcept {
    return false;
}

// Wave X37-A: 16-row Single-Pass 4-Cluster GR Down Prequant.
// Grid = dim3((n_act + 15) / 16, 4, 1) (68 CTAs for hc_lr=256, fused_inj=true), 256T, 0 shfl, 0 atomic.
// Each 64-thread group handles one (half, k_pair): half in {0,1} selects rows 0..7 / 8..15; k_pair in {0,1}
// splits K tiles inside the ks segment. Both halves share the weight tiles and 16x32 activation SMEM;
// strict 0-ULP vs imma_gr_down_prequant_r8_2half_grid_kernel<IS_U4, false>.
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_r16_singlepass_kernel(const uint4* __restrict__ w,
                                            const uint32_t* __restrict__ seg_u32,
                                            const float* __restrict__ seg_sc,
                                            const uint32_t* __restrict__ seg_su,
                                            float* __restrict__ partials,
                                            int n_in, int n_out_padded, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;        // 0..3
    const int half = k_sub >> 1;       // 0 or 1
    const int k_pair = k_sub & 1;      // 0 or 1
    const int k4 = tid & 3;
    const int col = lane64 >> 2;       // 0..15

    __shared__ union {
        uint32_t sx[512];              // 16 rows x 32 u32 = 2,048 B
        unsigned int sr_a[16][32];     // 16 rows x (2 k_pair x 16 cols) = 2,048 B
    } sm;
    __shared__ unsigned int sr_w[32];
    __shared__ volatile int s_ep[8];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_ep) <= 2560u,
                  "gr_down_prequant_r16_singlepass raw SMEM must stay <= 2,560 B");

    constexpr int kStride = 32;

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    if (tid == 0) {
        s_ep[0] = sub_g;
        s_ep[1] = ks;
        s_ep[2] = rows;
        s_ep[3] = n_out_padded;
    }

    auto load_chunk = [&](int p) {
        const int ri = tid >> 4;      // 0..15
        const int wi = tid & 15;      // 0..15
        const int r_half = ri >> 3;
        const int rl = ri & 7;
        const uint32_t* src = seg_u32 + (size_t(r_half) * 32u + size_t(ks) * 8u + size_t(rl)) * 512u;
        const int base = p * 32 + wi;
        sm.sx[ri * 32 + wi]      = (ri < rows) ? src[size_t(base)]      : 0x80808080u;
        sm.sx[ri * 32 + wi + 16] = (ri < rows) ? src[size_t(base + 16)] : 0x80808080u;
    };

    const int k64 = n_in >> 6;
    const int k64_seg = k64 >> 2;
    const int k128 = n_in >> 7;
    const int k128_seg = k128 >> 2;
    const int kPasses = IS_U4 ? k128_seg : (k64_seg >> 1);

    load_chunk(0);
    __syncthreads();

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
        if (p > 0) {
            __syncthreads();
            load_chunk(p);
            __syncthreads();
        }
        if constexpr (IS_U4) {
            const int kt_beg = ks * k128_seg;
            const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                                + size_t(lane64) + size_t(kt_beg + p) * 256u;
            const uint4 wv = wp[0];
            const uint32_t* xp0 = sm.sx + half * 256 + k4;
            auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp[0 * kStride], acc0);
                acc1 = __dp4a(lo, xp[1 * kStride], acc1);
                acc2 = __dp4a(lo, xp[2 * kStride], acc2);
                acc3 = __dp4a(lo, xp[3 * kStride], acc3);
                acc4 = __dp4a(lo, xp[4 * kStride], acc4);
                acc5 = __dp4a(lo, xp[5 * kStride], acc5);
                acc6 = __dp4a(lo, xp[6 * kStride], acc6);
                acc7 = __dp4a(lo, xp[7 * kStride], acc7);
                wsum = __dp4a(lo, 0x01010101u, wsum);
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(hi, xp[0 * kStride + 4], acc0);
                acc1 = __dp4a(hi, xp[1 * kStride + 4], acc1);
                acc2 = __dp4a(hi, xp[2 * kStride + 4], acc2);
                acc3 = __dp4a(hi, xp[3 * kStride + 4], acc3);
                acc4 = __dp4a(hi, xp[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp[7 * kStride + 4], acc7);
                wsum = __dp4a(hi, 0x01010101u, wsum);
            };
            if (k_pair == 0) {
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
            } else {
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
            }
        } else {
            const int kt_beg = ks * k64_seg;
            const int kt = kt_beg + p * 2 + k_pair;
            const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                                + size_t(lane64) + size_t(kt) * 256u;
            const uint4 wv = wp[0];
            const uint32_t* xp0 = sm.sx + half * 256 + k_pair * 16 + k4;
            auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp) {
                acc0 = __dp4a(ww, xp[0 * kStride], acc0);
                acc1 = __dp4a(ww, xp[1 * kStride], acc1);
                acc2 = __dp4a(ww, xp[2 * kStride], acc2);
                acc3 = __dp4a(ww, xp[3 * kStride], acc3);
                acc4 = __dp4a(ww, xp[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp[7 * kStride], acc7);
                wsum = __dp4a(ww, 0x01010101u, wsum);
            };
            dp_u8_w(wv.x, xp0 + 0);
            dp_u8_w(wv.y, xp0 + 4);
            dp_u8_w(wv.z, xp0 + 8);
            dp_u8_w(wv.w, xp0 + 12);
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
    imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int r0 = half * 8;
        const int cr = k_pair * 16 + col;
        sm.sr_a[r0 + 0][cr] = acc0;
        sm.sr_a[r0 + 1][cr] = acc1;
        sm.sr_a[r0 + 2][cr] = acc2;
        sm.sr_a[r0 + 3][cr] = acc3;
        sm.sr_a[r0 + 4][cr] = acc4;
        sm.sr_a[r0 + 5][cr] = acc5;
        sm.sr_a[r0 + 6][cr] = acc6;
        sm.sr_a[r0 + 7][cr] = acc7;
        if (half == 0) sr_w[cr] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const int ep_sub_g = s_ep[0];
        const int ep_ks = s_ep[1];
        const int ep_rows = s_ep[2];
        const int ep_npad = s_ep[3];
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid];
#pragma unroll
        for (int r16 = 0; r16 < 16; ++r16) {
            if (r16 < ep_rows) {
                const uint32_t dot_u = sm.sr_a[r16][tid] + sm.sr_a[r16][16 + tid];
                const size_t seg_idx = size_t(r16 >> 3) * 32u + size_t(ep_ks) * 8u + size_t(r16 & 7);
                const uint32_t xsu_r = seg_su[seg_idx];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(r16) * 4u + size_t(ep_ks)) * size_t(ep_npad) + size_t(ep_sub_g * 16 + tid)] =
                    float(sd) * seg_sc[seg_idx];
            }
        }
    }
}

// Wave X38-3: 128T 4-Cluster Native IMMA GR R16 Down Prequant (U8 Contig64 weights, single-pass 16 rows).
// Grid = dim3((n_act + 15) / 16, 4, 1) (68 CTAs for hc_lr=256, fused_inj=true), 128T, 2048 B DBUF SMEM,
// 0-__shfl, 0-atomic, 0-bank-conflict XOR swizzle, 1 barrier/kt, halves weight traffic vs 2-half grid, strict 0-ULP.
__global__ void __launch_bounds__(128, 4)
imma_gr_down_imma_r16_kernel(const uint4* __restrict__ w,
                             const uint32_t* __restrict__ seg_u32,
                             const float* __restrict__ seg_sc,
                             const uint32_t* __restrict__ seg_su,
                             float* __restrict__ partials,
                             int n_in, int n_out_padded, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;

    const int k64 = n_in >> 6;
    const int k64_seg = k64 >> 2;
    const int kt_beg = ks * k64_seg;
    const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(lane & 63) + size_t(kt_beg) * 256u;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int sw_r = (b_c8 >> 1) & 3;

    const int bx_r = lane >> 2;
    const int bx_q = lane & 3;
    const bool in_tile = (bx_r < 16);
    const bool act_x = in_tile && (bx_r < rows);
    const int bx_r_safe = act_x ? bx_r : 0;
    const int half_x = bx_r_safe >> 3;
    const int ri_x = bx_r_safe & 7;
    const uint4* xp_vec = reinterpret_cast<const uint4*>(
        seg_u32 + (size_t(half_x) * 32u + size_t(ks) * 8u + size_t(ri_x)) * 512u) + size_t(bx_q);
    const int wr_idx = (bx_r << 2) | (bx_q ^ ((bx_r >> 1) & 3));

    __shared__ union {
        uint4 s_x[128];
        uint32_t s_w[64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "gr_down_imma_r16 raw SMEM must stay == 2,048 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(sm.s_x);

    int32_t acc[2] = {0, 0};
    uint32_t wsum = 0u;

    uint4 wc = {0u, 0u, 0u, 0u};
    if (k64_seg > 0 && act_a) wc = wp[0];
    uint4 xc = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
    if (k64_seg > 0 && act_x) xc = xp_vec[0];
    if (k64_seg > 0) {
        if (in_tile) sm.s_x[wr_idx] = xc;
        __syncthreads();
    }

    for (int kt = 0; kt < k64_seg; ++kt) {
        const int cur_off = (kt & 1) * 64;
        uint4 wn = {0u, 0u, 0u, 0u};
        if (kt + 1 < k64_seg && act_a) wn = wp[size_t(kt + 1) * 256u];
        xc = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (kt + 1 < k64_seg && act_x) xc = xp_vec[size_t(kt + 1) * 4u];

        if (act_a) {
            wsum = __dp4a(wc.x, 0x01010101u, wsum);
            wsum = __dp4a(wc.y, 0x01010101u, wsum);
            wsum = __dp4a(wc.z, 0x01010101u, wsum);
            wsum = __dp4a(wc.w, 0x01010101u, wsum);
        }

        int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
            if (act_b) {
                const int rb = cur_off + ((nb * 8 + b_c8) << 2);
                bx = int(sx_u32[((rb | (0 ^ sw_r)) << 2) | b_k4]);
                by = int(sx_u32[((rb | (1 ^ sw_r)) << 2) | b_k4]);
                bz = int(sx_u32[((rb | (2 ^ sw_r)) << 2) | b_k4]);
                bw = int(sx_u32[((rb | (3 ^ sw_r)) << 2) | b_k4]);
            }
            __musa_imma_m16n8k16_mma(&acc[nb], &ax, &bx, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &ay, &by, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &az, &bz, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &aw, &bw, &acc[nb], 0, 0, 0, false, 0, 1);
        }

        if (kt + 1 < k64_seg) {
            const int nxt_off = ((kt & 1) ^ 1) * 64;
            if (in_tile) sm.s_x[nxt_off + wr_idx] = xc;
            __syncthreads();
        }
        wc = wn;
    }

    __syncthreads(); // WAR barrier before reusing sm.s_x for 64-lane weight-sum reduction.
    if (act_a) sm.s_w[lane] = wsum;
    __syncthreads();

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int mr = sub_g * 16 + r16;
    const uint32_t ws_u = sm.s_w[r16 * 4 + 0] + sm.s_w[r16 * 4 + 1]
                        + sm.s_w[r16 * 4 + 2] + sm.s_w[r16 * 4 + 3];
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
        const int r = nb * 8 + c8;
        if (r < rows && mr < n_out_padded) {
            const size_t sc_idx = size_t(nb) * 32u + size_t(ks) * 8u + size_t(c8);
            const int32_t sd = int32_t(uint32_t(acc[nb]) - ((ws_u + seg_su[sc_idx]) << 7) + 2048u * 16384u);
            partials[(size_t(r) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = float(sd) * seg_sc[sc_idx];
        }
    }
}

// Wave X37-A: 16-row Single-Pass 4-Cluster GR Up-Gate-Mean.
// Grid = 128 CTAs (1.000 full 4-Cluster wave), 256T, 0 shfl, 0 atomic; 2 K-passes of 16 rows x 32 u32
// (2,048 B s_lo) halve weight reads vs the 2-half 256-CTA grid; strict 0-ULP vs
// imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<IS_U4_UP, UPDATE_R>.
template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_r16_singlepass_kernel(const uint32_t* __restrict__ lo_u32,
                                                  const float* __restrict__ lo_sc_in,
                                                  const uint32_t* __restrict__ lo_su_in,
                                                  const uint4* __restrict__ w_up,
                                                  const float* __restrict__ wu_scales,
                                                  const uint32_t* __restrict__ wu_sums,
                                                  const float* __restrict__ gr_xn,
                                                  float* __restrict__ out_mixed,
                                                  float* __restrict__ r_io,
                                                  const float* __restrict__ prev_ao,
                                                  const float* __restrict__ prev_inj,
                                                  int hc_lr, int rows) {
    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[16 * 32]; // 2,048 B
        float s_mix[8 * 64];    // 2,048 B
        uint32_t s_red[512];    // 2,048 B
    } buf;
    __shared__ float s_lo_sc[16];
    __shared__ uint32_t s_lo_su[16];
    static_assert(sizeof(buf) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2240u,
                  "gr_up_gate_mean_r16_singlepass raw SMEM must stay <= 2,240 B");

    if (tid < 16) {
        s_lo_sc[tid] = (tid < rows) ? lo_sc_in[tid] : 0.0f;
        s_lo_su[tid] = (tid < rows) ? lo_su_in[tid] : 0u;
    }

    auto load_pass = [&](int kp) {
        const int r16 = tid >> 4;   // 0..15
        const int c32 = tid & 15;   // 0..15
        const int base = kp * 32 + c32;
        buf.s_lo[r16 * 32 + c32]      = (r16 < rows) ? lo_u32[size_t(r16) * 64u + size_t(base)]      : 0x80808080u;
        buf.s_lo[r16 * 32 + c32 + 16] = (r16 < rows) ? lo_u32[size_t(r16) * 64u + size_t(base + 16)] : 0x80808080u;
    };
    load_pass(0);

    if constexpr (UPDATE_R) {
#pragma unroll
        for (int rq = 0; rq < 4; ++rq) {
            const int r = rq * 4 + k4;
            if (r < rows) {
                const int rg = r;
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
                const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    unsigned int a8 = 0u, a9 = 0u, a10 = 0u, a11 = 0u;
    unsigned int a12 = 0u, a13 = 0u, a14 = 0u, a15 = 0u;
    const int n_pass = (hc_lr > 128) ? 2 : 1;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
        auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
            a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
            a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
            a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
            a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
        };
#pragma unroll 1
        for (int kp = 0; kp < n_pass; ++kp) {
            if (kp > 0) {
                __syncthreads();
                load_pass(kp);
                __syncthreads();
            }
            const uint4 wv = wp[size_t(kp) * 256u];
            const uint32_t* xb = buf.s_lo + k4;
            dp_u4_row(wv, xb + 0 * 32,  a0);
            dp_u4_row(wv, xb + 1 * 32,  a1);
            dp_u4_row(wv, xb + 2 * 32,  a2);
            dp_u4_row(wv, xb + 3 * 32,  a3);
            dp_u4_row(wv, xb + 4 * 32,  a4);
            dp_u4_row(wv, xb + 5 * 32,  a5);
            dp_u4_row(wv, xb + 6 * 32,  a6);
            dp_u4_row(wv, xb + 7 * 32,  a7);
            dp_u4_row(wv, xb + 8 * 32,  a8);
            dp_u4_row(wv, xb + 9 * 32,  a9);
            dp_u4_row(wv, xb + 10 * 32, a10);
            dp_u4_row(wv, xb + 11 * 32, a11);
            dp_u4_row(wv, xb + 12 * 32, a12);
            dp_u4_row(wv, xb + 13 * 32, a13);
            dp_u4_row(wv, xb + 14 * 32, a14);
            dp_u4_row(wv, xb + 15 * 32, a15);
        }
    } else {
        const int k64 = hc_lr >> 6;
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
        auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
            a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
            a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
        };
#pragma unroll 1
        for (int kp = 0; kp < n_pass; ++kp) {
            if (kp > 0) {
                __syncthreads();
                load_pass(kp);
                __syncthreads();
            }
            const int kt0 = kp * 2;
            {
                const uint4 wv = wp[size_t(kt0) * 256u];
                const uint32_t* xb = buf.s_lo + k4;
                dp_u8_row(wv, xb + 0 * 32,  a0);
                dp_u8_row(wv, xb + 1 * 32,  a1);
                dp_u8_row(wv, xb + 2 * 32,  a2);
                dp_u8_row(wv, xb + 3 * 32,  a3);
                dp_u8_row(wv, xb + 4 * 32,  a4);
                dp_u8_row(wv, xb + 5 * 32,  a5);
                dp_u8_row(wv, xb + 6 * 32,  a6);
                dp_u8_row(wv, xb + 7 * 32,  a7);
                dp_u8_row(wv, xb + 8 * 32,  a8);
                dp_u8_row(wv, xb + 9 * 32,  a9);
                dp_u8_row(wv, xb + 10 * 32, a10);
                dp_u8_row(wv, xb + 11 * 32, a11);
                dp_u8_row(wv, xb + 12 * 32, a12);
                dp_u8_row(wv, xb + 13 * 32, a13);
                dp_u8_row(wv, xb + 14 * 32, a14);
                dp_u8_row(wv, xb + 15 * 32, a15);
            }
            {
                const uint4 wv = wp[size_t(kt0 + 1) * 256u];
                const uint32_t* xb = buf.s_lo + k4 + 16;
                dp_u8_row(wv, xb + 0 * 32,  a0);
                dp_u8_row(wv, xb + 1 * 32,  a1);
                dp_u8_row(wv, xb + 2 * 32,  a2);
                dp_u8_row(wv, xb + 3 * 32,  a3);
                dp_u8_row(wv, xb + 4 * 32,  a4);
                dp_u8_row(wv, xb + 5 * 32,  a5);
                dp_u8_row(wv, xb + 6 * 32,  a6);
                dp_u8_row(wv, xb + 7 * 32,  a7);
                dp_u8_row(wv, xb + 8 * 32,  a8);
                dp_u8_row(wv, xb + 9 * 32,  a9);
                dp_u8_row(wv, xb + 10 * 32, a10);
                dp_u8_row(wv, xb + 11 * 32, a11);
                dp_u8_row(wv, xb + 12 * 32, a12);
                dp_u8_row(wv, xb + 13 * 32, a13);
                dp_u8_row(wv, xb + 14 * 32, a14);
                dp_u8_row(wv, xb + 15 * 32, a15);
            }
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
    imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);
    imma_reduce4_u32_pair_smem(a8, a9, buf.s_red);
    imma_reduce4_u32_pair_smem(a10, a11, buf.s_red);
    imma_reduce4_u32_pair_smem(a12, a13, buf.s_red);
    imma_reduce4_u32_pair_smem(a14, a15, buf.s_red);

    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const int rg = r;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        store_stream(2, a2);
        store_stream(3, a3);
        store_stream(4, a4);
        store_stream(5, a5);
        store_stream(6, a6);
        store_stream(7, a7);
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
    __syncthreads();
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream_hi = [&](int r8, uint32_t dot) {
            const int r = 8 + r8;
            if (r >= rows) return;
            const int rg = r;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r8 * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r8 * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream_hi(0, a8);
        store_stream_hi(1, a9);
        store_stream_hi(2, a10);
        store_stream_hi(3, a11);
        store_stream_hi(4, a12);
        store_stream_hi(5, a13);
        store_stream_hi(6, a14);
        store_stream_hi(7, a15);
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r8 = 0; r8 < 8; ++r8) {
            const int r = 8 + r8;
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r8 * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

// Wave X38-3: 128T 4-Cluster Native IMMA GR R16 Up-Gate-Mean (U8 Contig64 weights, single-pass 16 rows).
// Grid = 128 CTAs (1.000 full wave), 128T, 2176 B SMEM, 0-__shfl, 0-atomic, 0 s_mix, 3 total barriers (hc_lr=256),
// 1x weight read, 128T full-parallel epilogue with exact fmaf order (strict 0-ULP vs 2half_grid).
template <bool UPDATE_R>
__global__ void __launch_bounds__(128, 4)
imma_gr_up_gate_mean_imma_r16_kernel(const uint32_t* __restrict__ lo_u32,
                                     const float* __restrict__ lo_sc_in,
                                     const uint32_t* __restrict__ lo_su_in,
                                     const uint4* __restrict__ w_up,
                                     const float* __restrict__ wu_scales,
                                     const uint32_t* __restrict__ wu_sums,
                                     const float* __restrict__ gr_xn,
                                     float* __restrict__ out_mixed,
                                     float* __restrict__ r_io,
                                     const float* __restrict__ prev_ao,
                                     const float* __restrict__ prev_inj,
                                     int hc_lr, int rows) {
    const int b16 = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;

    const int k64 = hc_lr >> 6;
    const int n_pass = hc_lr >> 7;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    const int bx_r = lane >> 3;
    const int bx_q = lane & 7;
    const bool act_x = (bx_r < rows);
    const int bx_r_safe = act_x ? bx_r : 0;
    const uint4* xp_vec = reinterpret_cast<const uint4*>(lo_u32) + size_t(bx_r_safe) * 16u + size_t(bx_q);
    const int wr_idx = (bx_r << 3) | (bx_q ^ (bx_r & 7));

    __shared__ uint4 s_lo[128];
    __shared__ float s_lo_sc[16];
    __shared__ uint32_t s_lo_su[16];
    static_assert(sizeof(s_lo) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2240u,
                  "gr_up_gate_mean_imma_r16 raw SMEM must stay <= 2,240 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(s_lo);

    if (lane < 16) {
        s_lo_sc[lane] = (lane < rows) ? lo_sc_in[lane] : 0.0f;
        s_lo_su[lane] = (lane < rows) ? lo_su_in[lane] : 0u;
    }

    int32_t a00 = 0, a01 = 0, a10 = 0, a11 = 0;
    int32_t a20 = 0, a21 = 0, a30 = 0, a31 = 0;

    const size_t w_c_stride = size_t(32) * size_t(k64) * 256u;
    const uint4* w_base = w_up + size_t(b64) * size_t(k64) * 256u + size_t(sub16 * 64 + (lane & 63));
    const int rb0 = b_c8 << 3;
    const int rb1 = (8 + b_c8) << 3;

#pragma unroll 1
    for (int kp = 0; kp < n_pass; ++kp) {
        if (kp > 0) __syncthreads();
        uint4 xv = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (act_x) xv = xp_vec[size_t(kp) * 8u];
        s_lo[wr_idx] = xv;
        __syncthreads();

#pragma unroll 1
        for (int kt_sub = 0; kt_sub < 2; ++kt_sub) {
            const int kt = kp * 2 + kt_sub;
            const int q0 = kt_sub * 4;
            const uint4* wkt = w_base + size_t(kt) * 256u;
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                uint4 wc = {0u, 0u, 0u, 0u};
                if (act_a) wc = wkt[size_t(c) * w_c_stride];
                int32_t x0 = (c == 0) ? a00 : (c == 1) ? a10 : (c == 2) ? a20 : a30;
                int32_t x1 = (c == 0) ? a01 : (c == 1) ? a11 : (c == 2) ? a21 : a31;
#pragma unroll 1
                for (int q = 0; q < 4; ++q) {
                    int ax = int((q == 0) ? wc.x : (q == 1) ? wc.y : (q == 2) ? wc.z : wc.w);
                    int b0 = int(0x80808080u), b1 = int(0x80808080u);
                    if (act_b) {
                        const int qi = (q0 + q) ^ b_c8;
                        b0 = int(sx_u32[((rb0 | qi) << 2) | b_k4]);
                        b1 = int(sx_u32[((rb1 | qi) << 2) | b_k4]);
                    }
                    __musa_imma_m16n8k16_mma(&x0, &ax, &b0, &x0, 0, 0, 0, false, 0, 1);
                    __musa_imma_m16n8k16_mma(&x1, &ax, &b1, &x1, 0, 0, 0, false, 0, 1);
                }
                if (c == 0)      { a00 = x0; a01 = x1; }
                else if (c == 1) { a10 = x0; a11 = x1; }
                else if (c == 2) { a20 = x0; a21 = x1; }
                else             { a30 = x0; a31 = x1; }
            }
        }
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int d = b16 * 16 + r16;

    if constexpr (UPDATE_R) {
#pragma unroll 1
        for (int nb = 0; nb < 2; ++nb) {
            const int rg = nb * 8 + c8;
            if (rg < rows) {
                const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
#pragma unroll 1
                for (int c = 0; c < 4; ++c) {
#if defined(__MUSA_ARCH__)
                    const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
                    const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
                    const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
                    r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
                }
            }
        }
    }

    const uint32_t bias_u = uint32_t(hc_lr) * 16384u;
#pragma unroll 1
    for (int nb = 0; nb < 2; ++nb) {
        const int rg = nb * 8 + c8;
        if (rg < rows) {
            const float lo_sc = s_lo_sc[rg];
            const uint32_t lo_su = s_lo_su[rg];
            auto eval_sig = [&](int c, int32_t a) -> float {
                const int mr = c * 2048 + d;
                const int32_t sd = int32_t(uint32_t(a) - ((wu_sums[mr] + lo_su) << 7) + bias_u);
                const float gate = float(sd) * (wu_scales[mr] * lo_sc);
#if defined(__MUSA_ARCH__)
                return herd::musa_math::sigmoidf_fast(gate);
#else
                return 1.0f / (1.0f + __expf(-gate));
#endif
            };
            const float m0 = fmaf(gr_xn[(size_t(rg) * 4u + 0u) * 2048u + size_t(d)], eval_sig(0, nb == 0 ? a00 : a01), 0.0f);
            const float mh01 = fmaf(gr_xn[(size_t(rg) * 4u + 1u) * 2048u + size_t(d)], eval_sig(1, nb == 0 ? a10 : a11), m0);
            const float m2 = fmaf(gr_xn[(size_t(rg) * 4u + 2u) * 2048u + size_t(d)], eval_sig(2, nb == 0 ? a20 : a21), 0.0f);
            const float mh23 = fmaf(gr_xn[(size_t(rg) * 4u + 3u) * 2048u + size_t(d)], eval_sig(3, nb == 0 ? a30 : a31), m2);
            out_mixed[size_t(rg) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
        }
    }
}

bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                          float* r_io, const float* block_out, const float* prev_inj,
                                                          const float* w_norm, float* gr_xn, float* gr_lo,
                                                          float* out_inj, float* out_mixed,
                                                          int hc_lr, int n_embd, int hc, int rows, float eps,
                                                          bool write_prev, bool fused_inj,
                                                          const ImmaGrFusedMoeCombine* moe_combine,
                                                          void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 9 || rows > 16) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    constexpr bool gr_inplace_r = true;

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t comb_b = do_moe ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    const size_t seg_u32_b = imma_align16(2u * 4u * 8u * 512u * sizeof(uint32_t)); // 128 KiB (2 halves)
    const size_t seg_meta_b = imma_align16(2u * 4u * 8u * (sizeof(float) + sizeof(uint32_t))); // 512 B
    const size_t lo_buf_b = 4096u + 64u + 64u; // 16 rows x 64 u32 + 16 floats + 16 u32 = 4,224 B
    const size_t tail_b = (seg_u32_b + seg_meta_b > lo_buf_b) ? (seg_u32_b + seg_meta_b) : lo_buf_b;
    if (part_b + comb_b + tail_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + comb_b + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + seg_u32_b + 64u * sizeof(float));

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;
    const bool inplace_r_in_prep = gr_inplace_r && (do_moe || write_prev);

    // Wave X30-B: optional uncaptured 4-stage profiling + 0-shfl prep selection.
    static const bool prof_gr = herd::env_flag_01("HERD_MUSA_PROFILE_GR", false);
    static int prof_r16_cnt = 0;
    cudaEvent_t pev[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool do_pgr = prof_gr &&
                        (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess) &&
                        (cap_st == cudaStreamCaptureStatusNone) &&
                        (prof_r16_cnt++ < 44);
    if (do_pgr) {
        for (int pi = 0; pi < 5; ++pi) cudaEventCreate(&pev[pi]);
        cudaEventRecord(pev[0], s);
    }
    const bool prep_0shfl = musa_gr_prep_r16_0shfl_enabled();

    // Launch 1: 64-CTA Single-Launch Prep for all rows in [9..16] (Wave X30-B 0-shfl toggle)
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        if (inplace_r_in_prep) {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<true, false, true, true><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<true, false, true, false><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            }
            update_r = false;
        } else {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<true, false, false, true><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, comb_buf,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<true, false, false, false><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, comb_buf,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            }
            upd_ao = comb_buf;
            upd_inj = moe_combine->inject;
            update_r = true;
        }
    } else if (write_prev) {
        if (inplace_r_in_prep) {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<false, true, true, true><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<false, true, true, false><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            }
            update_r = false;
        } else {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<false, true, false, true><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<false, true, false, false><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        }
    } else {
        if (prep_0shfl) {
            imma_gr_prep_norm_quant_r16_kernel<false, false, false, true><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
        } else {
            imma_gr_prep_norm_quant_r16_kernel<false, false, false, false><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
        }
    }
    if (do_pgr) cudaEventRecord(pev[1], s);

    // Launch 2: Single-Launch 2-Half Down Prequant (Wave X23-A 4-Cluster grid default, X22-C loop fallback;
    // Wave X25-A splits 4 fused out_inj columns into an 8-CTA 16-way kernel to eliminate the 8-CTA tail wave!)
    const bool gr_r16_2half_grid = musa_gr_r16_2half_grid_enabled();
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const dim3 dgrid(unsigned((n_act + 15) / 16), 4u, 1u);
    if (gr_r16_2half_grid) {
        const dim3 dgrid_2half_notail(2u * unsigned(hc_lr / 16), 4u, 1u);
        if (musa_gr_r16_split_inj4_enabled() && fused_inj) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_r8_2half_grid_kernel<true, false><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
                imma_gr_down_inj4_r8_2half_kernel<true><<<dim3(2u, 4u, 1u), 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, hc_lr, rows);
            } else {
                imma_gr_down_prequant_r8_2half_grid_kernel<false, false><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
                imma_gr_down_inj4_r8_2half_kernel<false><<<dim3(2u, 4u, 1u), 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, hc_lr, rows);
            }
        } else if (musa_gr_r16_piggyback_inj_enabled() && fused_inj) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_r8_2half_grid_kernel<true, true><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    wd_u4, fast_seg_u32, w_down.n_in);
            } else {
                imma_gr_down_prequant_r8_2half_grid_kernel<false, true><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    wd_u4, fast_seg_u32, w_down.n_in);
            }
        } else if (musa_gr_r16_down_16row_enabled()) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_r16_singlepass_kernel<true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_r16_singlepass_kernel<false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        } else if (!w_down.is_u4 && ((reinterpret_cast<uintptr_t>(fast_seg_u32) & 15u) == 0u) &&
                   musa_gr_r16_imma_down_enabled()) {
            imma_gr_down_imma_r16_kernel<<<dgrid, 128, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
        } else {
            const dim3 dgrid_2half_grid(2u * unsigned((n_act + 15) / 16), 4u, 1u);
            if (w_down.is_u4) {
                imma_gr_down_prequant_r8_2half_grid_kernel<true, false><<<dgrid_2half_grid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
            } else {
                imma_gr_down_prequant_r8_2half_grid_kernel<false, false><<<dgrid_2half_grid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
            }
        }
    } else {
        if (w_down.is_u4) {
            imma_gr_down_prequant_r8_2half_kernel<true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
        } else {
            imma_gr_down_prequant_r8_2half_kernel<false><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
        }
    }
    if (do_pgr) cudaEventRecord(pev[2], s);

    // Launch 3: 16-CTA Finish + Lo-Quant (reuses sb + part_b + comb_b with 4,096 B lo_u32 stride)
    auto* lo_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
    auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 4096u);
    auto* lo_su_buf = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + 4096u + 64u);
    imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(
        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
        lo_u32, lo_sc_buf, lo_su_buf, w_up.out_scale, hc_lr);
    if (do_pgr) cudaEventRecord(pev[3], s);

    // Launch 4: Single-Launch 2-Half Up-Gate-Mean (Wave X23-A 256-CTA 4-Cluster grid default, X22-C loop fallback)
    if (gr_r16_2half_grid && musa_gr_r16_up_16row_enabled()) {
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<true, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<true, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<false, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<false, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        }
    } else if (gr_r16_2half_grid && !w_up.is_u4 && ((reinterpret_cast<uintptr_t>(lo_u32) & 15u) == 0u) &&
               musa_gr_r16_imma_up_enabled()) {
        if (update_r) {
            imma_gr_up_gate_mean_imma_r16_kernel<true><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
        } else {
            imma_gr_up_gate_mean_imma_r16_kernel<false><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
        }
    } else if (gr_r16_2half_grid) {
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<true, true><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<true, false><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<false, true><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<false, false><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        }
    } else {
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<true, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<true, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<false, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<false, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        }
    }
    if (do_pgr) {
        cudaEventRecord(pev[4], s);
        cudaEventSynchronize(pev[4]);
        float t_prep = 0.0f, t_down = 0.0f, t_fin = 0.0f, t_up = 0.0f, t_tot = 0.0f;
        cudaEventElapsedTime(&t_prep, pev[0], pev[1]);
        cudaEventElapsedTime(&t_down, pev[1], pev[2]);
        cudaEventElapsedTime(&t_fin, pev[2], pev[3]);
        cudaEventElapsedTime(&t_up, pev[3], pev[4]);
        cudaEventElapsedTime(&t_tot, pev[0], pev[4]);
        std::fprintf(stderr,
                     "[herd-prof-gr-r16] rows=%d do_moe=%d write_prev=%d split_inj4=%d prep0shfl=%d: "
                     "tot=%.3fms (prep=%.3fms down=%.3fms finish=%.3fms up=%.3fms)\n",
                     rows, do_moe ? 1 : 0, write_prev ? 1 : 0,
                     (musa_gr_r16_split_inj4_enabled() && fused_inj) ? 1 : 0,
                     prep_0shfl ? 1 : 0, t_tot, t_prep, t_down, t_fin, t_up);
        for (int pi = 0; pi < 5; ++pi) cudaEventDestroy(pev[pi]);
    }
    return true;
}

// ============================================================================
// Wave X39-1b: 128T 4-Cluster Native IMMA GR for rows in [2..8] (U8 Contig64)
//   - musa_gr_r8_imma_enabled():             musa_gr_r8_imma (default ON)
//   - musa_gr_r8_imma_fuse_finish_mode():    musa_gr_r8_imma_fuse_finish (0|1|2|3, default 0; explicit 1/2/3 opt-in rows<=2/4/8)
//   - musa_gr_r8_imma_down_enabled():        musa_gr_r8_imma_down (default OFF)
//   - Standalone host entry imma_gr_r8_imma_norm_down_and_up_gate_mean() leaves
//     imma_gr_fused_norm_down_and_up_gate_mean() 100% untouched.
// ============================================================================
static inline bool musa_gr_r8_imma_enabled() noexcept {
    return true;
}

static inline int musa_gr_r8_imma_fuse_finish_mode() noexcept {
    return 0;
}

static inline bool musa_gr_r8_imma_down_enabled() noexcept {
    return false;
}

// Wave X39-1b: 128T 4-Cluster 4-kt-per-pass Native IMMA GR R8 Down Prequant (U8 Contig64, opt-in).
// Grid = dim3((n_act + 15) / 16, 4, 1), 128T, 2048 B union SMEM (s_x[128] / s_w[64]),
// 0-bank-conflict XOR swizzle, 0-__shfl, 0-atomic, strict 0-ULP vs imma_gr_down_prequant_rN_kernel.
__global__ void __launch_bounds__(128, 4)
imma_gr_down_imma_r8_kernel(const uint4* __restrict__ w,
                            const uint32_t* __restrict__ seg_u32,
                            const float* __restrict__ seg_sc,
                            const uint32_t* __restrict__ seg_su,
                            float* __restrict__ partials,
                            int n_in, int n_out_padded, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;

    const int k64 = n_in >> 6;
    const int k64_seg = k64 >> 2;
    const int k_u4_seg = k64_seg << 2;
    const int kt_beg = ks * k64_seg;
    const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(lane & 63) + size_t(kt_beg) * 256u;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int rb = b_c8 << 4;

    const int bx_r = lane >> 4;
    const int bx_q = lane & 15;
    const bool act_x = (bx_r < rows);
    const int bx_r_safe = act_x ? bx_r : 0;
    const uint4* xp_row = reinterpret_cast<const uint4*>(
        seg_u32 + (size_t(ks) * 8u + size_t(bx_r_safe)) * 512u);
    const int wr_idx = (bx_r << 4) | (bx_q ^ (bx_r & 7));

    __shared__ union {
        uint4 s_x[128];
        uint32_t s_w[64];
    } sm;
    static_assert(sizeof(sm) <= 2048u, "gr_down_imma_r8 raw SMEM must stay <= 2,048 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(sm.s_x);

    int32_t acc = 0;
    uint32_t wsum = 0u;

    uint4 wc = {0u, 0u, 0u, 0u};
    if (k64_seg > 0 && act_a) wc = wp[0];

#pragma unroll 1
    for (int kt0 = 0; kt0 < k64_seg; kt0 += 4) {
        if (kt0 > 0) __syncthreads(); // WAR barrier before refilling sm.s_x for the next 4-kt pass.
        const int q_abs = (kt0 << 2) + bx_q;
        uint4 xv = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (act_x && q_abs < k_u4_seg) xv = xp_row[size_t(q_abs)];
        sm.s_x[wr_idx] = xv;
        __syncthreads(); // RAW barrier before IMMA B-operand reads.

        const int kt_rem = k64_seg - kt0;
        const int kt_cnt = (kt_rem < 4) ? kt_rem : 4;
#pragma unroll 1
        for (int ks_i = 0; ks_i < kt_cnt; ++ks_i) {
            const int kt = kt0 + ks_i;
            uint4 wn = {0u, 0u, 0u, 0u};
            if (kt + 1 < k64_seg && act_a) wn = wp[size_t(kt + 1) * 256u];

            if (act_a) {
                wsum = __dp4a(wc.x, 0x01010101u, wsum);
                wsum = __dp4a(wc.y, 0x01010101u, wsum);
                wsum = __dp4a(wc.z, 0x01010101u, wsum);
                wsum = __dp4a(wc.w, 0x01010101u, wsum);
            }

            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
            if (act_b) {
                const int q0 = ks_i << 2;
                bx = int(sx_u32[((rb | ((q0 | 0) ^ b_c8)) << 2) | b_k4]);
                by = int(sx_u32[((rb | ((q0 | 1) ^ b_c8)) << 2) | b_k4]);
                bz = int(sx_u32[((rb | ((q0 | 2) ^ b_c8)) << 2) | b_k4]);
                bw = int(sx_u32[((rb | ((q0 | 3) ^ b_c8)) << 2) | b_k4]);
            }
            __musa_imma_m16n8k16_mma(&acc, &ax, &bx, &acc, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc, &ay, &by, &acc, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc, &az, &bz, &acc, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc, &aw, &bw, &acc, 0, 0, 0, false, 0, 1);
            wc = wn;
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.s_x as sm.s_w for 64-lane weight-sum reduction.
    if (act_a) sm.s_w[lane] = wsum;
    __syncthreads();

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int mr = sub_g * 16 + r16;
    const uint32_t ws_u = sm.s_w[r16 * 4 + 0] + sm.s_w[r16 * 4 + 1]
                        + sm.s_w[r16 * 4 + 2] + sm.s_w[r16 * 4 + 3];
    if (c8 < rows && mr < n_out_padded) {
        const size_t sc_idx = size_t(ks) * 8u + size_t(c8);
        const int32_t sd = int32_t(uint32_t(acc) - ((ws_u + seg_su[sc_idx]) << 7) + 2048u * 16384u);
        partials[(size_t(c8) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = float(sd) * seg_sc[sc_idx];
    }
}

// Wave X39-1b: 128T 4-Cluster Native IMMA GR R8 Up-Gate-Mean (U8 Contig64, 1-pass s_lo, 1 barrier total).
// Grid = 128 CTAs (1.000 full 4-Cluster wave), 128T, 2,112 B SMEM (<= 2,176 B), 0 s_mix, 0-__shfl,
// 0-atomic, 0-bank-conflict XOR swizzle, 4 int32_t accumulators, 128T parallel exact fmaf epilogue, 0-ULP.
template <bool UPDATE_R>
__global__ void __launch_bounds__(128, 4)
imma_gr_up_gate_mean_imma_r8_kernel(const uint32_t* __restrict__ lo_u32,
                                    const float* __restrict__ lo_sc_in,
                                    const uint32_t* __restrict__ lo_su_in,
                                    const uint4* __restrict__ w_up,
                                    const float* __restrict__ wu_scales,
                                    const uint32_t* __restrict__ wu_sums,
                                    const float* __restrict__ gr_xn,
                                    float* __restrict__ out_mixed,
                                    float* __restrict__ r_io,
                                    const float* __restrict__ prev_ao,
                                    const float* __restrict__ prev_inj,
                                    int hc_lr, int rows) {
    const int b16 = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int k64 = hc_lr >> 6;
    const int q_lim = hc_lr >> 4;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int rb = b_c8 << 4;

    const int bx_r = lane >> 4;
    const int bx_q = lane & 15;
    const bool act_x = (bx_r < rows) && (bx_q < q_lim);
    const int bx_r_safe = act_x ? bx_r : 0;
    const int bx_q_safe = act_x ? bx_q : 0;
    const uint4* xp_vec = reinterpret_cast<const uint4*>(lo_u32) + size_t(bx_r_safe) * 16u + size_t(bx_q_safe);
    const int wr_idx = (bx_r << 4) | (bx_q ^ (bx_r & 7));

    __shared__ uint4 s_lo[128];
    __shared__ float s_lo_sc[8];
    __shared__ uint32_t s_lo_su[8];
    static_assert(sizeof(s_lo) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2176u,
                  "gr_up_gate_mean_imma_r8 raw SMEM must stay <= 2,176 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(s_lo);

    uint4 xv = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
    if (act_x) xv = xp_vec[0];
    s_lo[wr_idx] = xv;
    if (lane < 8) {
        s_lo_sc[lane] = (lane < rows) ? lo_sc_in[lane] : 0.0f;
        s_lo_su[lane] = (lane < rows) ? lo_su_in[lane] : 0u;
    }
    __syncthreads();

    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    const size_t w_c_stride = size_t(32) * size_t(k64) * 256u;
    const uint4* w_base = w_up + size_t(b64) * size_t(k64) * 256u + size_t(sub16 * 64 + (lane & 63));

#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const int q0 = kt << 2;
        int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
        if (act_b) {
            bx = int(sx_u32[((rb | ((q0 | 0) ^ b_c8)) << 2) | b_k4]);
            by = int(sx_u32[((rb | ((q0 | 1) ^ b_c8)) << 2) | b_k4]);
            bz = int(sx_u32[((rb | ((q0 | 2) ^ b_c8)) << 2) | b_k4]);
            bw = int(sx_u32[((rb | ((q0 | 3) ^ b_c8)) << 2) | b_k4]);
        }
        const uint4* wkt = w_base + size_t(kt) * 256u;
        uint4 wc = {0u, 0u, 0u, 0u};
        if (act_a) wc = wkt[0];
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            uint4 wn = {0u, 0u, 0u, 0u};
            if (c + 1 < 4 && act_a) wn = wkt[size_t(c + 1) * w_c_stride];
            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            int32_t acc_c = (c == 0) ? a0 : (c == 1) ? a1 : (c == 2) ? a2 : a3;
            __musa_imma_m16n8k16_mma(&acc_c, &ax, &bx, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &ay, &by, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &az, &bz, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &aw, &bw, &acc_c, 0, 0, 0, false, 0, 1);
            if (c == 0)      a0 = acc_c;
            else if (c == 1) a1 = acc_c;
            else if (c == 2) a2 = acc_c;
            else             a3 = acc_c;
            wc = wn;
        }
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int d = b16 * 16 + r16;

    if constexpr (UPDATE_R) {
        if (c8 < rows) {
            const float ao = prev_ao[size_t(c8) * 2048u + size_t(d)];
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f)));
#endif
                const size_t r_off = (size_t(c8) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }

    const uint32_t bias_u = uint32_t(hc_lr) * 16384u;
    if (c8 < rows) {
        const float lo_sc = s_lo_sc[c8];
        const uint32_t lo_su = s_lo_su[c8];
        auto eval_sig = [&](int c, int32_t a) -> float {
            const int mr = c * 2048 + d;
            const int32_t sd = int32_t(uint32_t(a) - ((wu_sums[mr] + lo_su) << 7) + bias_u);
            const float gate = float(sd) * (wu_scales[mr] * lo_sc);
#if defined(__MUSA_ARCH__)
            return herd::musa_math::sigmoidf_fast(gate);
#else
            return 1.0f / (1.0f + __expf(-gate));
#endif
        };
        const float m0 = fmaf(gr_xn[(size_t(c8) * 4u + 0u) * 2048u + size_t(d)], eval_sig(0, a0), 0.0f);
        const float mh01 = fmaf(gr_xn[(size_t(c8) * 4u + 1u) * 2048u + size_t(d)], eval_sig(1, a1), m0);
        const float m2 = fmaf(gr_xn[(size_t(c8) * 4u + 2u) * 2048u + size_t(d)], eval_sig(2, a2), 0.0f);
        const float mh23 = fmaf(gr_xn[(size_t(c8) * 4u + 3u) * 2048u + size_t(d)], eval_sig(3, a3), m2);
        out_mixed[size_t(c8) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
    }
}

// Wave X39-1b: 128T 4-Cluster Fused Finish + Lo-Quant + Native IMMA GR R8 Up-Gate-Mean.
// Phase 1 writes packed uint32_t directly into XOR-swizzled s_lo[128] (0 extra copy, 0 extra barrier).
// Grid = 128 CTAs, 128T, 2,656 B SMEM (<= 2,700 B), 0-__shfl, 0-atomic, strict 0-ULP vs finish_lo + up.
template <bool UPDATE_R>
__global__ void __launch_bounds__(128, 4)
imma_gr_finish_up_imma_r8_kernel(const float* __restrict__ partials,
                                 const float* __restrict__ wd_scales,
                                 float down_out_scale, int down_n_pad,
                                 float* __restrict__ gr_lo,
                                 float* __restrict__ out_inj, bool fused_inj,
                                 const uint4* __restrict__ w_up,
                                 const float* __restrict__ wu_scales,
                                 const uint32_t* __restrict__ wu_sums,
                                 const float* __restrict__ gr_xn,
                                 float* __restrict__ out_mixed,
                                 float up_out_scale, int hc_lr, int rows,
                                 float* __restrict__ r_io = nullptr,
                                 const float* __restrict__ prev_ao = nullptr,
                                 const float* __restrict__ prev_inj = nullptr) {
    if (rows <= 0) return;
    const int b16 = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int k64 = hc_lr >> 6;
    const int n4 = hc_lr >> 2;

    __shared__ uint4 s_lo[128];
    __shared__ float s_qf[64];
    __shared__ uint32_t s_qu[64];
    __shared__ float s_q8[8];
    __shared__ float s_lo_sc[8];
    __shared__ uint32_t s_lo_su[8];
    static_assert(sizeof(s_lo) + sizeof(s_qf) + sizeof(s_qu) + sizeof(s_q8) +
                  sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2700u,
                  "gr_finish_up_imma_r8 raw SMEM must stay <= 2,700 B");
    uint32_t* const sx_u32 = reinterpret_cast<uint32_t*>(s_lo);

    // Initialize full s_lo/meta before Sync A so inactive rows (r >= rows) and hc_lr=128 upper half are clean.
    s_lo[lane] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    if (lane < 8) {
        s_lo_sc[lane] = 0.0f;
        s_lo_su[lane] = 0u;
    }

    const size_t pad_s = size_t(down_n_pad);
    float4 wds4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane < n4) {
        const float4 raw_wds = reinterpret_cast<const float4*>(wd_scales)[lane];
        wds4 = make_float4(raw_wds.x * down_out_scale, raw_wds.y * down_out_scale,
                           raw_wds.z * down_out_scale, raw_wds.w * down_out_scale);
    }
    const float wds_inj = (b16 == 0 && fused_inj && out_inj && lane < 4)
                              ? (wd_scales[hc_lr + lane] * down_out_scale)
                              : 0.0f;

    auto silu_eval = [](float v) -> float {
#if defined(__MUSA_ARCH__)
        return v * herd::musa_math::sigmoidf_fast(v);
#else
        return v / (1.0f + __expf(-v));
#endif
    };

    // Phase 1: 64T float4 0-shfl fused finish_lo_quant writing directly into XOR-swizzled s_lo.
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const float* pbase = partials + size_t(r) * 4u * pad_s;
        if (b16 == 0 && fused_inj && out_inj && lane < 4) {
            const size_t mr = size_t(hc_lr + lane);
            const float sum4_inj = ((pbase[0u * pad_s + mr] + pbase[1u * pad_s + mr])
                                  + pbase[2u * pad_s + mr]) + pbase[3u * pad_s + mr];
            out_inj[size_t(r) * 4u + size_t(lane)] = sum4_inj * wds_inj;
        }
        float4 y4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane < n4) {
            const float4 p0 = reinterpret_cast<const float4*>(pbase + 0u * pad_s)[lane];
            const float4 p1 = reinterpret_cast<const float4*>(pbase + 1u * pad_s)[lane];
            const float4 p2 = reinterpret_cast<const float4*>(pbase + 2u * pad_s)[lane];
            const float4 p3 = reinterpret_cast<const float4*>(pbase + 3u * pad_s)[lane];
            const float vx = ((((p0.x + p1.x) + p2.x) + p3.x) * wds4.x) * 0.25f;
            const float vy = ((((p0.y + p1.y) + p2.y) + p3.y) * wds4.y) * 0.25f;
            const float vz = ((((p0.z + p1.z) + p2.z) + p3.z) * wds4.z) * 0.25f;
            const float vw = ((((p0.w + p1.w) + p2.w) + p3.w) * wds4.w) * 0.25f;
            y4 = make_float4(silu_eval(vx), silu_eval(vy), silu_eval(vz), silu_eval(vw));
            if (b16 == 0 && gr_lo) {
                reinterpret_cast<float4*>(gr_lo + size_t(r) * size_t(hc_lr))[lane] = y4;
            }
            s_qf[lane] = fmaxf(fmaxf(fabsf(y4.x), fabsf(y4.y)), fmaxf(fabsf(y4.z), fabsf(y4.w)));
        }
        __syncthreads(); // Sync A: s_lo zero-init done (r==0), s_qf ready, previous s_qu ready.
        if (lane < 8) {
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = lane * 8 + k;
                if (idx < n4) m = fmaxf(m, s_qf[idx]);
            }
            s_q8[lane] = m;
        }
        if (r > 0 && lane == 0) {
            uint32_t prev_su = 0u;
#pragma unroll 1
            for (int k = 0; k < n4; ++k) prev_su += s_qu[k];
            s_lo_su[r - 1] = prev_su;
        }
        __syncthreads(); // Sync B: s_q8 ready, s_qf retired, previous s_qu retired.
        const float row_amax = fmaxf(fmaxf(fmaxf(s_q8[0], s_q8[1]), fmaxf(s_q8[2], s_q8[3])),
                                     fmaxf(fmaxf(s_q8[4], s_q8[5]), fmaxf(s_q8[6], s_q8[7])));
        if (lane < n4) {
            uint32_t lsum = 0u;
            uint32_t packed = 0x80808080u;
            if (row_amax > 0.0f) {
                const float lo_inv = 127.0f / row_amax;
                packed = pack4_u8_from_f4(y4, lo_inv, lsum);
            } else {
                lsum = 4u * 128u;
            }
            const int sw_idx = ((((r << 4) | ((lane >> 2) ^ (r & 7))) << 2) | (lane & 3));
            sx_u32[sw_idx] = packed;
            s_qu[lane] = lsum;
        }
        if (lane == 0) {
            s_lo_sc[r] = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        }
    }
    __syncthreads(); // Final row s_lo + s_qu ready.
    if (lane == 0) {
        uint32_t last_su = 0u;
#pragma unroll 1
        for (int k = 0; k < n4; ++k) last_su += s_qu[k];
        s_lo_su[rows - 1] = last_su;
    }
    __syncthreads(); // Ensure s_lo_su[rows - 1] visible to all lanes.

    // Phase 2: 128T Native IMMA w_up + exact fmaf gate_mean epilogue.
    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int rb = b_c8 << 4;

    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    const size_t w_c_stride = size_t(32) * size_t(k64) * 256u;
    const uint4* w_base = w_up + size_t(b64) * size_t(k64) * 256u + size_t(sub16 * 64 + (lane & 63));

#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const int q0 = kt << 2;
        int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
        if (act_b) {
            bx = int(sx_u32[((rb | ((q0 | 0) ^ b_c8)) << 2) | b_k4]);
            by = int(sx_u32[((rb | ((q0 | 1) ^ b_c8)) << 2) | b_k4]);
            bz = int(sx_u32[((rb | ((q0 | 2) ^ b_c8)) << 2) | b_k4]);
            bw = int(sx_u32[((rb | ((q0 | 3) ^ b_c8)) << 2) | b_k4]);
        }
        const uint4* wkt = w_base + size_t(kt) * 256u;
        uint4 wc = {0u, 0u, 0u, 0u};
        if (act_a) wc = wkt[0];
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            uint4 wn = {0u, 0u, 0u, 0u};
            if (c + 1 < 4 && act_a) wn = wkt[size_t(c + 1) * w_c_stride];
            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            int32_t acc_c = (c == 0) ? a0 : (c == 1) ? a1 : (c == 2) ? a2 : a3;
            __musa_imma_m16n8k16_mma(&acc_c, &ax, &bx, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &ay, &by, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &az, &bz, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &aw, &bw, &acc_c, 0, 0, 0, false, 0, 1);
            if (c == 0)      a0 = acc_c;
            else if (c == 1) a1 = acc_c;
            else if (c == 2) a2 = acc_c;
            else             a3 = acc_c;
            wc = wn;
        }
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int d = b16 * 16 + r16;

    if constexpr (UPDATE_R) {
        if (c8 < rows) {
            const float ao = prev_ao[size_t(c8) * 2048u + size_t(d)];
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f)));
#endif
                const size_t r_off = (size_t(c8) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }

    const uint32_t bias_u = uint32_t(hc_lr) * 16384u;
    if (c8 < rows) {
        const float lo_sc = s_lo_sc[c8];
        const uint32_t lo_su = s_lo_su[c8];
        auto eval_sig = [&](int c, int32_t a) -> float {
            const int mr = c * 2048 + d;
            const int32_t sd = int32_t(uint32_t(a) - ((wu_sums[mr] + lo_su) << 7) + bias_u);
            const float gate = float(sd) * (wu_scales[mr] * lo_sc);
#if defined(__MUSA_ARCH__)
            return herd::musa_math::sigmoidf_fast(gate);
#else
            return 1.0f / (1.0f + __expf(-gate));
#endif
        };
        const float m0 = fmaf(gr_xn[(size_t(c8) * 4u + 0u) * 2048u + size_t(d)], eval_sig(0, a0), 0.0f);
        const float mh01 = fmaf(gr_xn[(size_t(c8) * 4u + 1u) * 2048u + size_t(d)], eval_sig(1, a1), m0);
        const float m2 = fmaf(gr_xn[(size_t(c8) * 4u + 2u) * 2048u + size_t(d)], eval_sig(2, a2), 0.0f);
        const float mh23 = fmaf(gr_xn[(size_t(c8) * 4u + 3u) * 2048u + size_t(d)], eval_sig(3, a3), m2);
        out_mixed[size_t(c8) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
    }
}

bool imma_gr_r8_imma_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                               float* r_io, const float* block_out, const float* prev_inj,
                                               const float* w_norm, float* gr_xn, float* gr_lo,
                                               float* out_inj, float* out_mixed,
                                               int hc_lr, int n_embd, int hc, int rows, float eps,
                                               bool write_prev, bool fused_inj,
                                               const ImmaGrFusedMoeCombine* moe_combine,
                                               void* work_scratch, size_t work_bytes, void* stream) {
    if (!musa_gr_r8_imma_enabled()) return false;
    if (w_down.is_u4 || w_up.is_u4) return false;
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 2 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn) | reinterpret_cast<uintptr_t>(work_scratch)) & 15u) != 0u)
        return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    constexpr bool gr_inplace_r = true;

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t comb_b = do_moe ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t));
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    if (part_b + comb_b + seg_u32_b + seg_meta_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + comb_b + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + seg_u32_b + 32u * sizeof(float));

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;
    const bool inplace_r_in_prep = gr_inplace_r && (do_moe || write_prev);

    // Launch 1: 4*rows-CTA Prep + Norm + Segmented Quant (U8 weights -> no smooth scale).
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        if (inplace_r_in_prep) {
            imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            update_r = false;
        } else {
            imma_gr_prep_norm_quant_kernel<true, false, false><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf,
                fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            upd_ao = comb_buf;
            upd_inj = moe_combine->inject;
            update_r = true;
        }
    } else if (write_prev) {
        if (inplace_r_in_prep) {
            imma_gr_prep_norm_quant_kernel<false, true, true><<<prep_grid, 256, 0, s>>>(
                r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                prev_inj, w_norm, nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            update_r = false;
        } else {
            imma_gr_prep_norm_quant_kernel<false, true, false><<<prep_grid, 256, 0, s>>>(
                r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                prev_inj, w_norm, nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        }
    } else {
        imma_gr_prep_norm_quant_kernel<false, false, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, w_norm, nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    }

    // Launch 2: Down Prequant (opt-in 128T 4-kt IMMA down vs proven 256T down_prequant_rN<2/4/8>).
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const dim3 dgrid(unsigned((n_act + 15) / 16), 4u, 1u);
    if (musa_gr_r8_imma_down_enabled() && ((reinterpret_cast<uintptr_t>(fast_seg_u32) & 15u) == 0u)) {
        imma_gr_down_imma_r8_kernel<<<dgrid, 128, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else if (rows <= 2) {
        imma_gr_down_prequant_rN_kernel<2, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else if (rows == 3) {
        imma_gr_down_prequant_rN_kernel<3, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else if (rows <= 4) {
        imma_gr_down_prequant_rN_kernel<4, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else {
        imma_gr_down_prequant_rN_kernel<8, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    }

    // Launch 3 (fused) or Launch 3+4 (split): Finish + Lo-Quant + 128T Native IMMA Up-Gate-Mean.
    const int fuse_mode = musa_gr_r8_imma_fuse_finish_mode();
    const bool fuse_fin = ((fuse_mode == 1 && rows <= 2) ||
                           (fuse_mode == 2 && rows <= 4) ||
                           (fuse_mode == 3 && rows <= 8)) &&
                          (!gr_lo || ((reinterpret_cast<uintptr_t>(gr_lo) & 15u) == 0u)) &&
                          ((reinterpret_cast<uintptr_t>(wd_sc) & 15u) == 0u);
    if (fuse_fin) {
        if (update_r) {
            imma_gr_finish_up_imma_r8_kernel<true><<<128u, 128, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                r_io, upd_ao, upd_inj);
        } else {
            imma_gr_finish_up_imma_r8_kernel<false><<<128u, 128, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                nullptr, nullptr, nullptr);
        }
    } else {
        auto* lo_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
        auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 2048u);
        auto* lo_su_buf = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + 2048u + 32u);
        imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(
            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
            lo_u32, lo_sc_buf, lo_su_buf, w_up.out_scale, hc_lr);
        if (update_r) {
            imma_gr_up_gate_mean_imma_r8_kernel<true><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed,
                r_io, upd_ao, upd_inj, hc_lr, rows);
        } else {
            imma_gr_up_gate_mean_imma_r8_kernel<false><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed,
                r_io, nullptr, nullptr, hc_lr, rows);
        }
    }
    return true;
}
#else
bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean(const ImmaGrMatDesc&, const ImmaGrMatDesc&,
                                                          float*, const float*, const float*, const float*,
                                                          float*, float*, float*, float*, int, int, int, int,
                                                          float, bool, bool, const ImmaGrFusedMoeCombine*,
                                                          void*, size_t, void*) {
    return false;
}
bool imma_gr_r8_imma_norm_down_and_up_gate_mean(const ImmaGrMatDesc&, const ImmaGrMatDesc&,
                                                float*, const float*, const float*, const float*,
                                                float*, float*, float*, float*, int, int, int, int,
                                                float, bool, bool, const ImmaGrFusedMoeCombine*,
                                                void*, size_t, void*) {
    return false;
}
#endif // defined(__MUSA_BUILD__)

bool imma_mixed_u4u8_decode(const ImmaGrMatDesc* mats, float* const* ys, int count,
                            const float* x, int rows, void* stream) {
    if (!mats || !ys || !x || !stream) return false;
    if (rows < 1 || rows > 8) return false;
    if (count < 2 || count > 5) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return false;
    int nb[5]{};
    int total_nb = 0;
    bool any_u3 = false;
    for (int i = 0; i < count; ++i) {
        const auto& m = mats[i];
        if (!m.base || !ys[i] || m.n_in != 2048 || m.n_out < 1) return false;
        const int np = (m.n_out_padded > 0) ? m.n_out_padded : m.n_out;
        if ((np & 63) != 0 || np < m.n_out) return false;
        nb[i] = np >> 6;
        total_nb += nb[i];
        if (m.is_u3) any_u3 = true;
    }
    if (total_nb <= 0) return false;
    auto s = static_cast<cudaStream_t>(stream);
    if (any_u3) {
        // Wave I: Dedicated 0-LMEM U3_g256 + U8 2-matrix kernel (GDN wqkv_gate U3 + ssm_beta_alpha U8).
        // Any other U3 combination (or rows > 2) fails closed cleanly to prequant loop.
        if (rows <= 2 && count == 2 && mats[0].is_u3 && !mats[1].is_u3 && !mats[1].is_u4) {
            if (rows == 1) {
                imma_mixed2_u3u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    x,
                    mats[0].base, mats[0].scales_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale,
                    mats[1].base, mats[1].scales_off, mats[1].wsums_off, ys[1], mats[1].n_out, nb[1], mats[1].out_scale);
            } else {
                imma_mixed2_u3u8_r2_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    x, rows,
                    mats[0].base, mats[0].scales_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale,
                    mats[1].base, mats[1].scales_off, mats[1].wsums_off, ys[1], mats[1].n_out, nb[1], mats[1].out_scale);
            }
            return true;
        }
        return false;
    }
    // Wave L5 (P0-3): Stable host-side U8-first partition for non-U3 mixed projections.
    // Places 32-step U8 small matrices (GDN ba, QSA wk/wv) at blk 0.. so the final partial wave
    // on 32 MPs executes 2x shorter 16-step U4 blocks (wqkv_gate/wq) instead of a lone slow U8 CTA!
    ImmaGrMatDesc om[5]{};
    float* oy[5]{};
    int onb[5]{};
    {
        int k = 0;
        for (int i = 0; i < count; ++i) {
            if (!mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
        for (int i = 0; i < count; ++i) {
            if (mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
    }
    if (rows == 1) {
        if (count == 2) {
            imma_mixed2_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
            return true;
        }
        if (count == 3) {
            imma_mixed3_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
            return true;
        }
        if (count == 4) {
            imma_mixed4_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
            return true;
        }
        imma_mixed5_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
            x,
            om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
            om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
            om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
            om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
            om[4].base, om[4].scales_off, om[4].wsums_off, oy[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
        return true;
    }
    auto launch_rN = [&](auto r_tag, const float* xp, float* const* yp) {
        constexpr int R = decltype(r_tag)::value;
        const dim3 grid_rN(unsigned(total_nb), (R == 4) ? unsigned((rows + 3) >> 2) : 1u);
        if constexpr (R == 1) {
            if (count == 2) {
                imma_mixed2_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    xp,
                    om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
                return true;
            }
            if (count == 3) {
                imma_mixed3_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    xp,
                    om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
                return true;
            }
            if (count == 4) {
                imma_mixed4_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    xp,
                    om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                    om[3].base, om[3].scales_off, om[3].wsums_off, yp[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
                return true;
            }
            imma_mixed5_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                xp,
                om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, yp[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
                om[4].base, om[4].scales_off, om[4].wsums_off, yp[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
            return true;
        } else if (count == 2) {
            imma_mixed2_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
                xp, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
            return true;
        } else if (count == 3) {
            imma_mixed3_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
                xp, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
            return true;
        } else if (count == 4) {
            imma_mixed4_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
                xp, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, yp[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
            return true;
        } else {
            imma_mixed5_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
                xp, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, yp[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
                om[4].base, om[4].scales_off, om[4].wsums_off, yp[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
            return true;
        }
    };
    if (rows == 3) {
        // 2+1 decomposition: rows 0..1 via the R2 kernel (only 2 accumulators are
        // emitted there), row 2 via the R1 kernel on offset pointers (input row 2,
        // output row 2 at +2*n_out). Weight tiles are re-read by the tail leg
        // (SLC-hot on the same stream); per-row quantize/dot order matches the
        // r2/r1 paths exactly.
        launch_rN(std::integral_constant<int, 2>{}, x, oy);
        float* toy[5]{};
        for (int i = 0; i < count; ++i) toy[i] = oy[i] + size_t(2) * size_t(om[i].n_out);
        return launch_rN(std::integral_constant<int, 1>{}, x + size_t(2) * 2048, toy);
    }
    if (rows == 2) return launch_rN(std::integral_constant<int, 2>{}, x, oy);
    return launch_rN(std::integral_constant<int, 4>{}, x, oy);
}

bool imma_mixed_u4u8_decode_r1(const ImmaGrMatDesc* mats, float* const* ys, int count,
                               const float* x, void* stream) {
    return imma_mixed_u4u8_decode(mats, ys, count, x, 1, stream);
}

bool imma_mixed_u4u8_decode_prequant(const ImmaGrMatDesc* mats, float* const* ys, int count,
                                     const ImmaCompactX& cx, void* stream) {
    if (!mats || !ys || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !stream) return false;
    if (cx.n_in != 2048 || cx.rows < 1 || cx.rows > 16) return false;
    if (count < 2 || count > 5) return false;
    int nb[5]{};
    int total_nb = 0;
    for (int i = 0; i < count; ++i) {
        const auto& m = mats[i];
        if (!m.base || !ys[i] || m.n_in != 2048 || m.n_out < 1 || m.is_u3) return false;
        const int np = (m.n_out_padded > 0) ? m.n_out_padded : m.n_out;
        if ((np & 63) != 0 || np < m.n_out) return false;
        nb[i] = np >> 6;
        total_nb += nb[i];
    }
    if (total_nb <= 0) return false;
    ImmaGrMatDesc om[5]{};
    float* oy[5]{};
    int onb[5]{};
    {
        int k = 0;
        for (int i = 0; i < count; ++i) {
            if (!mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
        for (int i = 0; i < count; ++i) {
            if (mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
    }
    auto s = static_cast<cudaStream_t>(stream);
#if defined(__MUSA_BUILD__)
    if (cx.rows >= 9 && cx.rows <= 16 && count <= 4 && imma_musa_mixed_r16_souter_enabled()) {
        const int ns[4] = {onb[0] * 4, onb[1] * 4, onb[2] * 4, onb[3] * 4};
        const unsigned total_ns = unsigned(total_nb * 4);
        if (count == 2) {
            if (cx.rows == 16) {
                imma_mixed2_u4u8_souter_n8_2_kernel<true><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4);
            } else {
                imma_mixed2_u4u8_souter_n8_2_kernel<false><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4);
            }
            return true;
        }
        if (count == 3) {
            if (cx.rows == 16) {
                imma_mixed3_u4u8_souter_n8_2_kernel<true><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, ns[2], om[2].out_scale, om[2].is_u4);
            } else {
                imma_mixed3_u4u8_souter_n8_2_kernel<false><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, ns[2], om[2].out_scale, om[2].is_u4);
            }
            return true;
        }
        if (count == 4) {
            if (cx.rows == 16) {
                imma_mixed4_u4u8_souter_n8_2_kernel<true><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, ns[2], om[2].out_scale, om[2].is_u4,
                    om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, ns[3], om[3].out_scale, om[3].is_u4);
            } else {
                imma_mixed4_u4u8_souter_n8_2_kernel<false><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, ns[2], om[2].out_scale, om[2].is_u4,
                    om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, ns[3], om[3].out_scale, om[3].is_u4);
            }
            return true;
        }
    }
#endif
    auto launch_preq = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        const dim3 grid(unsigned(total_nb), unsigned((cx.rows + R - 1) / R));
        if (count == 2) {
            imma_mixed2_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
            return true;
        }
        if (count == 3) {
            imma_mixed3_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
            return true;
        }
        if (count == 4) {
            if constexpr (R == 2) {
                if (cx.x_part_sums && cx.n_part_sums == 16) {
                    if (total_nb > 128 && imma_mixed_persist128_enabled()) {
                        const dim3 pgrid(128u, grid.y);
                        imma_mixed4_u4u8_prequant_pxsum_r2_persist128_kernel<<<pgrid, 256, 0, s>>>(
                            cx.x_u32, cx.x_scales, cx.x_part_sums, cx.rows,
                            om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                            om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                            om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                            om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
                        return true;
                    }
                    imma_mixed4_u4u8_prequant_pxsum_r2_kernel<<<grid, 256, 0, s>>>(
                        cx.x_u32, cx.x_scales, cx.x_part_sums, cx.rows,
                        om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                        om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                        om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                        om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
                    return true;
                }
                if (total_nb > 128 && imma_mixed_persist128_enabled()) {
                    const dim3 pgrid(128u, grid.y);
                    imma_mixed4_u4u8_prequant_r2_persist128_kernel<<<pgrid, 256, 0, s>>>(
                        cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                        om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                        om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                        om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                        om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
                    return true;
                }
                if (imma_mixed4_1pass_4k_r2_enabled()) {
                    imma_mixed4_u4u8_prequant_r2_1pass4k_kernel<<<grid, 256, 0, s>>>(
                        cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                        om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                        om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                        om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                        om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
                    return true;
                }
            }
            imma_mixed4_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
            return true;
        }
        imma_mixed5_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
            om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
            om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
            om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
            om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
            om[4].base, om[4].scales_off, om[4].wsums_off, oy[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
        return true;
    };
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (cx.rows >= 9) return launch_preq(std::integral_constant<int, 16>{});
#endif
    if (cx.rows >= 5) return launch_preq(std::integral_constant<int, 8>{});
#if defined(__MUSA_BUILD__)
    if (cx.rows == 3) return launch_preq(std::integral_constant<int, 3>{});
#endif
    if (cx.rows >= 3) return launch_preq(std::integral_constant<int, 4>{});
    return launch_preq(std::integral_constant<int, 2>{});
}

// Wave M10-S4A: GDN O-07 serpentine grouping toggle (musa_gdn_mixed2_group):
//   0 = legacy 192-CTA 4-lane ba fallback
//   1 = 192-CTA + Warp-0 32T 8x-parallel ba (default: 30/58 VGPR on r1/r2, 2x S80 verified winner)
//   2 =  96-CTA (G=2) serpentine + Warp-0 32T ba (opt-in)
//   3 =  64-CTA (G=3) serpentine + 1:1 symmetric Warp-0 32T ba (opt-in)
static inline int imma_musa_gdn_mixed2_group() noexcept {
    return 1;
}

static inline bool imma_launch_gdn_mixed2_conv_gates_serp_r1(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads,
    float* snap_past, size_t snap_stride, unsigned sn_p, cudaStream_t s) {
    const int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) return false;
    if ((nb_wqkv % grp) != 0) return false;
    const int grid_cta = nb_wqkv / grp;
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out) || grid_cta <= 0) return false;
    if (grp == 3) {
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<3><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else if (grp == 2) {
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<2><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<1><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

static inline bool imma_launch_gdn_mixed2_conv_gates_serp_r2(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads,
    float* snap_past, size_t snap_stride, unsigned sn_p, cudaStream_t s) {
    const int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) return false;
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) return false;
    const int grid_cta = nb_wqkv / grp;
    if (grid_cta <= 0) return false;
    if (grp == 3) {
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<3><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else if (grp == 2) {
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<2><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<1><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

static inline bool imma_launch_gdn_mixed2_conv_gates_serp_rN(
    int rows, const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads,
    float* snap_past, size_t snap_stride, unsigned sn_p, cudaStream_t s) {
    const int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) return false;
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) return false;
    const int grid_cta = nb_wqkv / grp;
    if (grid_cta <= 0) return false;
    if (rows == 3) {
        if (grp == 3) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 3><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else if (grp == 2) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 2><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 1><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
    } else if (rows == 4) {
        if (grp == 3) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 3><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else if (grp == 2) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 2><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 1><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
    } else {
        return false;
    }
    return true;
}

bool imma_mixed2_gdn_conv_gates_r1(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    if (imma_launch_gdn_mixed2_conv_gates_serp_r1(
            wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
        return true;
    }
    imma_mixed2_gdn_conv_gates_r1_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        x,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        conv_dim, v_heads, snap_past, snap_stride, sn_p);
    return true;
}

bool imma_mixed2_u4u8_prequant_gdn_conv_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream) {
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !past || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    if (cx.rows != 2 || cx.n_in != 2048) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    if (cx.x_part_sums && cx.n_part_sums == 16) {
        if (imma_musa_gdn_pxsum_smem_reduce_r2_enabled()) {
            imma_mixed2_u4u8_prequant_gdn_conv_smemred_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_part_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_u4u8_prequant_gdn_conv_pxsum_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_part_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
    } else {
        if (imma_musa_gdn_prequant_1pass_4k_r2_enabled()) {
            imma_mixed2_u4u8_prequant_gdn_conv_1pass_4k_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
    }
    return true;
}

bool imma_mixed2_u4u8_prequant_gdn_conv_rN(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream) {
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !past || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    if ((cx.rows != 3 && cx.rows != 4) || cx.n_in != 2048) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    if (imma_gdn_conv_sibling_tree_armed_match(cx.rows, snap_past, sn_p)) {
        if (cx.rows == 3) {
            imma_mixed2_u4u8_prequant_gdn_conv_sibling_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_u4u8_prequant_gdn_conv_sibling_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
        return true;
    }
    if (cx.rows == 3) {
        imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

#if defined(__MUSA_BUILD__)
// Wave X40-2a: Host dispatch for single-seq 192-CTA SLC-Direct fused GDN U4/U8 + conv4 + snaps (rows in [5..8]).
bool imma_mixed2_u4u8_prequant_gdn_conv_r8(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream) {
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !past || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    if (cx.rows < 5 || cx.rows > 8 || cx.n_in != 2048) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        conv_dim, v_heads, snap_past, snap_stride, sn_p);
    return true;
}

bool imma_mixed2_gdn_conv_gates_r8(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, int rows, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (rows < 5 || rows > 8 || !x || !stream) return false;
    if (!wqkv.base || !ba.base || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8_gdn_scratch(x, 2048, rows, stream, &cx)) return false;
    return imma_mixed2_u4u8_prequant_gdn_conv_r8(
        wqkv, ba, cx, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}
#else
bool imma_mixed2_u4u8_prequant_gdn_conv_r8(const ImmaGrMatDesc&, const ImmaGrMatDesc&,
                                           const ImmaCompactX&, float*, const float*, float*,
                                           float*, const float*, const float*, float*, float*,
                                           int, int, float*, size_t, unsigned, void*) {
    return false;
}
bool imma_mixed2_gdn_conv_gates_r8(const ImmaGrMatDesc&, const ImmaGrMatDesc&,
                                   const float*, int, float*, const float*, float*, float*,
                                   const float*, const float*, float*, float*,
                                   int, int, float*, size_t, unsigned, void*) {
    return false;
}
#endif // defined(__MUSA_BUILD__)

bool imma_mixed2_gdn_conv_gates_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    if (imma_musa_gdn_prequant_r2_enabled()) {
#if defined(__MUSA_BUILD__)
        if (imma_musa_gdn_inline_pmax_r2_enabled() &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
            auto s = static_cast<cudaStream_t>(stream);
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 8 &&
                g_last_pmax_x_ptr[dev] == x && g_last_pmax_rows[dev] == 2 &&
                g_last_pmax_n[dev] == 2048 &&
                g_last_pmax_stream[dev] == static_cast<void*>(s)) {
                float* partial_amax = imma_gr_pmax_buf(dev, s);
                if (partial_amax &&
                    ((reinterpret_cast<uintptr_t>(partial_amax) & 15u) == 0u)) {
                    g_last_pmax_x_ptr[dev] = nullptr;
                    g_last_pmax_rows[dev] = 0;
                    g_last_pmax_n[dev] = 0;
                    g_last_pmax_stream[dev] = nullptr;
                    imma_mixed2_u4u8_pmax_inline_gdn_conv_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                        x, partial_amax,
                        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                        conv_dim, v_heads, snap_past, snap_stride, sn_p);
                    return true;
                }
            }
        }
#endif
        if (imma_musa_gdn_inline_0shfl_mode() >= 1 &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
            auto s = static_cast<cudaStream_t>(stream);
            imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                x,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
            return true;
        }
        if (imma_musa_gdn_inline_r2_enabled() &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
            auto s = static_cast<cudaStream_t>(stream);
            imma_mixed2_u4u8_inline_gdn_conv_r2_kernel<<<unsigned(nb_wqkv + 1), 256, 0, s>>>(
                x,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
            return true;
        }
        ImmaCompactX cx{};
        if (imma_quant_compact_u8_gdn_scratch(x, 2048, 2, stream, &cx) &&
            imma_mixed2_u4u8_prequant_gdn_conv_r2(
                wqkv, ba, cx, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, k_heads, v_heads,
                snap_past, snap_stride, sn_p, stream)) {
            return true;
        }
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (imma_launch_gdn_mixed2_conv_gates_serp_r2(
            wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
        return true;
    }
    imma_mixed2_gdn_conv_gates_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        x,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        conv_dim, v_heads, snap_past, snap_stride, sn_p);
    return true;
}

bool imma_mixed2_gdn_conv_gates_rN(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, int rows, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (rows == 1) {
        return imma_mixed2_gdn_conv_gates_r1(
            wqkv, ba, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, k_heads, v_heads,
            snap_past, snap_stride, snaps, stream);
    }
    if (rows == 2) {
        return imma_mixed2_gdn_conv_gates_r2(
            wqkv, ba, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, k_heads, v_heads,
            snap_past, snap_stride, snaps, stream);
    }
    if (rows != 3 && rows != 4) return false;
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    if (imma_musa_gdn_prequant_r2_enabled()) {
        ImmaCompactX cx{};
        if (imma_quant_compact_u8_gdn_scratch(x, 2048, rows, stream, &cx) &&
            imma_mixed2_u4u8_prequant_gdn_conv_rN(
                wqkv, ba, cx, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, k_heads, v_heads,
                snap_past, snap_stride, sn_p, stream)) {
            return true;
        }
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (imma_gdn_conv_sibling_tree_armed_match(rows, snap_past, sn_p)) {
        if (rows == 3) {
            imma_mixed2_gdn_conv_gates_sibling_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>(
                x,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_gdn_conv_gates_sibling_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
                x,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
        return true;
    }
    if (rows == 3) {
        if (imma_launch_gdn_mixed2_conv_gates_serp_rN(
                3, wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
            return true;
        }
        imma_mixed2_gdn_conv_gates_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>(
            x,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        if (imma_launch_gdn_mixed2_conv_gates_serp_rN(
                4, wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
            return true;
        }
        imma_mixed2_gdn_conv_gates_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
            x,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

template <int R>
static inline bool imma_launch_gdn_mixed2_conv_gates_seqs4_typed(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv, int grp,
    const float* x, float* qkv_gate_out, const float* conv_w,
    const ImmaGdnSeqConv4& sc, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads, cudaStream_t s) {
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) return false;
    const int grid_cta = nb_wqkv / grp;
    if (grid_cta <= 0) return false;
    if (grp == 3) {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 3><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    } else if (grp == 2) {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 2><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    } else {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 1><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    }
    return true;
}

bool imma_mixed2_gdn_conv_gates_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                      const float* x, int rows, float* qkv_gate_out,
                                      const float* conv_w,
                                      const ImmaGdnSeqConv4& sc,
                                      float* qkv_out,
                                      const float* dt, const float* a,
                                      float* alpha_out, float* beta_out,
                                      int k_heads, int v_heads,
                                      void* stream) {
    if (rows < 2 || rows > 4 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;

    // Validate exact disjoint partition of [0..rows) across sc.n_seq sequences (fail-closed)
    unsigned covered = 0u;
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = (i == 0) ? sc.first0 : (i == 1) ? sc.first1 : (i == 2) ? sc.first2 : sc.first3;
        const int c = (i == 0) ? sc.rows0  : (i == 1) ? sc.rows1  : (i == 2) ? sc.rows2  : sc.rows3;
        float* p    = (i == 0) ? sc.past0  : (i == 1) ? sc.past1  : (i == 2) ? sc.past2  : sc.past3;
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) grp = 1;
    while (grp > 1 && !((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) --grp;

    auto s = static_cast<cudaStream_t>(stream);
    if (rows == 2) {
        return imma_launch_gdn_mixed2_conv_gates_seqs4_typed<2>(
            wqkv, ba, nb_wqkv, grp, x, qkv_gate_out, conv_w, sc, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, s);
    }
    if (rows == 3) {
        return imma_launch_gdn_mixed2_conv_gates_seqs4_typed<3>(
            wqkv, ba, nb_wqkv, grp, x, qkv_gate_out, conv_w, sc, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, s);
    }
    return imma_launch_gdn_mixed2_conv_gates_seqs4_typed<4>(
        wqkv, ba, nb_wqkv, grp, x, qkv_gate_out, conv_w, sc, qkv_out,
        dt, a, alpha_out, beta_out, conv_dim, v_heads, s);
}

bool imma_quant_compact_u8_gdn_scratch(const float* x, int n_in, int rows,
                                       void* stream, ImmaCompactX* out_cx) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kMaxGdnScratchRows = 16;
#else
    constexpr int kMaxGdnScratchRows = 8;
#endif
    if (!x || !stream || !out_cx || n_in != 2048 || rows < 1 || rows > kMaxGdnScratchRows) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* sb = imma_repack_gdn_cx_scratch(dev, static_cast<cudaStream_t>(stream));
    if (!sb) return false;
    return imma_quant_compact_u8(x, nullptr, n_in, rows, sb, kRepackGdnCxScratchBytes, stream, out_cx);
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static bool imma_pack_gdn_seq_conv8_groups(const ImmaGdnSeqConv8& sc, int rows,
                                           ImmaGdnSeqConv8Groups* out_groups) noexcept {
    if (!out_groups || rows < 2 || rows > 16 || sc.n_seq < 1 || sc.n_seq > 8) return false;

    unsigned covered = 0u;
    float* seen_past[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int order[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = sc.first[i];
        const int c = sc.rows[i];
        float* p = sc.past[i];
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (seen_past[prev] == p) return false;
        }
        seen_past[i] = p;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
        order[i] = i;
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    // Sort sequences by ascending first row so group partitioning follows strict contiguous sequence boundaries.
    bool reordered = false;
    for (int i = 1; i < sc.n_seq; ++i) {
        const int key = order[i];
        const int key_f = sc.first[key];
        int j = i - 1;
        while (j >= 0 && sc.first[order[j]] > key_f) {
            order[j + 1] = order[j];
            --j;
            reordered = true;
        }
        order[j + 1] = key;
    }
    if (sc.d_parity != nullptr && reordered) return false;

    ImmaGdnSeqConv8Groups groups{};
    auto push_seq = [](ImmaGdnSeqConv4& dst, int loc_f, int c, float* past_p, float* snap_p) -> bool {
        const int idx = dst.n_seq;
        if (idx < 0 || idx >= 4) return false;
        if (idx == 0)      { dst.first0 = loc_f; dst.rows0 = c; dst.past0 = past_p; dst.snap0 = snap_p; }
        else if (idx == 1) { dst.first1 = loc_f; dst.rows1 = c; dst.past1 = past_p; dst.snap1 = snap_p; }
        else if (idx == 2) { dst.first2 = loc_f; dst.rows2 = c; dst.past2 = past_p; dst.snap2 = snap_p; }
        else               { dst.first3 = loc_f; dst.rows3 = c; dst.past3 = past_p; dst.snap3 = snap_p; }
        ++dst.n_seq;
        return true;
    };

    bool in_grp1 = false;
    for (int k = 0; k < sc.n_seq; ++k) {
        const int idx = order[k];
        const int f = sc.first[idx];
        const int c = sc.rows[idx];
        float* p = sc.past[idx];
        float* sn = sc.snap[idx];
        if (!in_grp1 && groups.grp0.n_seq < 4 && groups.grp_rows0 + c <= 8) {
            if (groups.grp0.n_seq == 0) {
                if (f != 0) return false;
                groups.row_base0 = 0;
            } else if (f != groups.row_base0 + groups.grp_rows0) {
                return false;
            }
            const int loc_f = f - groups.row_base0;
            if (loc_f < 0 || loc_f + c > 8) return false;
            if (!push_seq(groups.grp0, loc_f, c, p, sn)) return false;
            groups.grp_rows0 += c;
        } else {
            in_grp1 = true;
            if (groups.grp1.n_seq >= 4 || groups.grp_rows1 + c > 8) return false;
            if (groups.grp1.n_seq == 0) {
                if (f != groups.row_base0 + groups.grp_rows0) return false;
                groups.row_base1 = f;
            } else if (f != groups.row_base1 + groups.grp_rows1) {
                return false;
            }
            const int loc_f = f - groups.row_base1;
            if (loc_f < 0 || loc_f + c > 8) return false;
            if (!push_seq(groups.grp1, loc_f, c, p, sn)) return false;
            groups.grp_rows1 += c;
        }
    }
    if (groups.grp0.n_seq <= 0 || groups.grp_rows0 + groups.grp_rows1 != rows) return false;
    groups.n_groups = (groups.grp1.n_seq > 0) ? 2 : 1;
    if (sc.d_parity != nullptr) {
        groups.grp0.d_parity = sc.d_parity;
        if (groups.grp1.n_seq > 0) {
            groups.grp1.d_parity = sc.d_parity + groups.grp0.n_seq;
        }
    }
    *out_groups = groups;
    return true;
}
#endif // STRATA_USE_HIP || __HIP_PLATFORM_AMD__

bool imma_mixed2_u4u8_prequant_gdn_conv_seqs8(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                              const ImmaCompactX& cx, float* qkv_gate_out,
                                              const float* conv_w,
                                              const ImmaGdnSeqConv8& sc,
                                              float* qkv_out,
                                              const float* dt, const float* a,
                                              float* alpha_out, float* beta_out,
                                              int k_heads, int v_heads,
                                              void* stream) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    const int rows = cx.rows;
    if (rows < 2 || rows > 16 || cx.n_in != 2048 || sc.n_seq < 1 || sc.n_seq > 8) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0) return false;

    ImmaGdnSeqConv8Groups groups{};
    if (!imma_pack_gdn_seq_conv8_groups(sc, rows, &groups)) return false;

    auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(unsigned(nb_wqkv + 1), unsigned(groups.n_groups));
    const int max_grp_rows =
        (groups.n_groups > 1 && groups.grp_rows1 > groups.grp_rows0) ? groups.grp_rows1 : groups.grp_rows0;
    if (max_grp_rows <= 4) {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<4><<<grid, 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, groups, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    } else {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<8><<<grid, 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, groups, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    }
    return true;
#else
    (void)wqkv; (void)ba; (void)cx; (void)qkv_gate_out; (void)conv_w; (void)sc;
    (void)qkv_out; (void)dt; (void)a; (void)alpha_out; (void)beta_out;
    (void)k_heads; (void)v_heads; (void)stream;
    return false;
#endif
}

bool imma_mixed2_u4u8_prequant_gdn_conv_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                              const ImmaCompactX& cx, float* qkv_gate_out,
                                              const float* conv_w,
                                              const ImmaGdnSeqConv4& sc,
                                              float* qkv_out,
                                              const float* dt, const float* a,
                                              float* alpha_out, float* beta_out,
                                              int k_heads, int v_heads,
                                              void* stream) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (cx.rows < 2 || cx.rows > 8 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    ImmaGdnSeqConv8 sc8{};
    sc8.n_seq = sc.n_seq;
    sc8.d_parity = sc.d_parity;
    if (sc.n_seq > 0) { sc8.first[0] = sc.first0; sc8.rows[0] = sc.rows0; sc8.past[0] = sc.past0; sc8.snap[0] = sc.snap0; }
    if (sc.n_seq > 1) { sc8.first[1] = sc.first1; sc8.rows[1] = sc.rows1; sc8.past[1] = sc.past1; sc8.snap[1] = sc.snap1; }
    if (sc.n_seq > 2) { sc8.first[2] = sc.first2; sc8.rows[2] = sc.rows2; sc8.past[2] = sc.past2; sc8.snap[2] = sc.snap2; }
    if (sc.n_seq > 3) { sc8.first[3] = sc.first3; sc8.rows[3] = sc.rows3; sc8.past[3] = sc.past3; sc8.snap[3] = sc.snap3; }
    return imma_mixed2_u4u8_prequant_gdn_conv_seqs8(
        wqkv, ba, cx, qkv_gate_out, conv_w, sc8,
        qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream);
#else
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    const int rows = cx.rows;
    if (rows < 2 || rows > 8 || cx.n_in != 2048 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0) return false;

    unsigned covered = 0u;
    float* seen_past[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = (i == 0) ? sc.first0 : (i == 1) ? sc.first1 : (i == 2) ? sc.first2 : sc.first3;
        const int c = (i == 0) ? sc.rows0  : (i == 1) ? sc.rows1  : (i == 2) ? sc.rows2  : sc.rows3;
        float* p    = (i == 0) ? sc.past0  : (i == 1) ? sc.past1  : (i == 2) ? sc.past2  : sc.past3;
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (seen_past[prev] == p) return false;
        }
        seen_past[i] = p;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    auto s = static_cast<cudaStream_t>(stream);
    if (imma_musa_gdn_slc_direct_enabled()) {
        if (rows <= 4) {
            imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, rows,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
        } else {
            imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<8><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, rows,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
        }
    } else if (rows <= 4) {
        if (rows <= 2 && imma_gdn_seqs4_r2_enabled()) {
            imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<2><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, rows,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
        } else {
            imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, rows,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
        }
    } else {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<8><<<unsigned(nb_wqkv), 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, rows,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    }
    return true;
#endif
}

bool imma_mixed2_u4u8_inline_gdn_conv_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                            const float* x, int rows, float* qkv_gate_out,
                                            const float* conv_w,
                                            const ImmaGdnSeqConv4& sc,
                                            float* qkv_out,
                                            const float* dt, const float* a,
                                            float* alpha_out, float* beta_out,
                                            int k_heads, int v_heads,
                                            void* stream) {
    if (imma_musa_gdn_inline_0shfl_mode() < 2) return false;
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return false;
    if (rows < 1 || rows > 4 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;

    unsigned covered = 0u;
    float* seen_past[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = (i == 0) ? sc.first0 : (i == 1) ? sc.first1 : (i == 2) ? sc.first2 : sc.first3;
        const int c = (i == 0) ? sc.rows0  : (i == 1) ? sc.rows1  : (i == 2) ? sc.rows2  : sc.rows3;
        float* p    = (i == 0) ? sc.past0  : (i == 1) ? sc.past1  : (i == 2) ? sc.past2  : sc.past3;
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (seen_past[prev] == p) return false;
        }
        seen_past[i] = p;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    auto s = static_cast<cudaStream_t>(stream);
    imma_mixed2_u4u8_inline_gdn_conv_seqs4_192_0shfl_r4_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        x, rows,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    return true;
}

bool imma_u8_decode(const ImmaU8Meta& w, const float* x, float* y, int rows, void* stream,
                    void* x_scratch, size_t x_scratch_bytes,
                    const ImmaU8Meta* w2, float* y2, const void* xq,
                    float scale1, float scale2) {
    if (!w.base || (!x && !xq) || !y || rows < 1 || rows > 32 || !x_scratch) return false;
    // Wave F4/F5.1/J2: Single-matrix inline 8 KiB/row FP32 quant for rows in {1..4}, n_in==2048.
    // For rows in {3, 4}, restrict to small matrices (n_pad <= 512, <= 8 CTAs, e.g. idx_k_proj) so large
    // projections use 1x fast_quant + Native IMMA Tensor Core m16n8k16 instead of redundant inline quant.
    if (rows >= 1 && rows <= 4 && !xq && x && !w2 && w.n_in == 2048 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
        if ((n_pad & 63) == 0 && n_pad >= w.n_out && (rows <= 2 || n_pad <= 512)) {
            auto st = static_cast<cudaStream_t>(stream);
            if (rows == 1) {
                imma_u8_c64_fw256_inline_q2048_r1_kernel<<<unsigned(n_pad >> 6), 256, 0, st>>>(
                    w.base, w.scales_off, w.wsums_off, x, y, w.n_out, scale1);
            } else if (rows == 2) {
                imma_u8_c64_fw256_inline_q2048_rN_kernel<2><<<unsigned(n_pad >> 6), 256, 0, st>>>(
                    w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
            } else {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                constexpr bool u8_fw256_sn8_on = true;
#else
                constexpr bool u8_fw256_sn8_on = false;
#endif
                if (u8_fw256_sn8_on && n_pad == 64) {
                    imma_u8_c64_fw256_inline_q2048_r4_sn8_sk8_kernel<<<unsigned(n_pad >> 3), 256, 0, st>>>(
                        w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
                } else {
                    imma_u8_c64_fw256_inline_q2048_rN_kernel<4><<<unsigned(n_pad >> 6), 256, 0, st>>>(
                        w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
                }
            }
            return true;
        }
    }
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, xq, w.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    if (!imma_u8_decode_prequant(w, cx, y, stream, scale1)) return false;
    if (w2 && y2 && w2->base && w2->n_in == w.n_in) {
        if (!imma_u8_decode_prequant(*w2, cx, y2, stream, scale2)) return false;
    }
    return true;
}

bool imma_u8_decode_mixed(const ImmaU8Meta* const* ws, float* const* ys, int count,
                          const float* x, int rows, void* stream,
                          void* x_scratch, size_t x_scratch_bytes, const void* xq,
                          const float* out_scales) {
    if (!ws || !ys || count < 1 || count > 8 || (!x && !xq) || rows < 1 || rows > 32 || !x_scratch) {
        return false;
    }
    const int k = ws[0] ? ws[0]->n_in : 0;
    if (k < kImmaGroupK || k > kImmaMaxK || (k % kImmaGroupK) != 0) return false;
    for (int i = 0; i < count; ++i) {
        if (!ws[i] || !ws[i]->base || !ys[i] || ws[i]->n_in != k) return false;
    }
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, xq, k, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    for (int i = 0; i < count; ++i) {
        if (!imma_u8_decode_prequant(*ws[i], cx, ys[i], stream, out_scales ? out_scales[i] : 1.0f)) return false;
    }
    return true;
}

bool imma_u8_prefill_multi(const ImmaU8Meta* const* ws, float* const* ys, int count,
                           const float* x, int rows, void* scratch, size_t scratch_bytes,
                           void* stream, const float* out_scales) {
    if (!ws || !ys || count < 1 || count > 8 || !x || !scratch || !stream || rows < 1) return false;
    const int k = ws[0] ? ws[0]->n_in : 0;
    if (k < kImmaGroupK || k > kImmaMaxK || (k % kImmaGroupK) != 0) return false;
    for (int i = 0; i < count; ++i) {
        if (!ws[i] || !ws[i]->base || !ys[i] || ws[i]->n_in != k) return false;
    }

#if defined(__MUSA_BUILD__)
    const size_t need = imma_u8_x_scratch_bytes(k, rows);
    if (need == 0 || need > scratch_bytes) return false;

    const int n_b64 = (rows + 63) / 64;
    const size_t codes_b = imma_align16(size_t(n_b64 * 64) * size_t(k));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));

    auto* base = static_cast<uint8_t*>(scratch);
    auto* x64 = reinterpret_cast<uint4*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);

    auto s = static_cast<cudaStream_t>(stream);
    quantize_x_perrow_pack_kernel<true><<<n_b64 * 64, 256, 0, s>>>(
        x, nullptr, 0, x64, x_scales, x_sums, k, rows);

    for (int i = 0; i < count; ++i) {
        launch_prefill_one(*ws[i], x64, x_scales, x_sums, ys[i],
                           out_scales ? out_scales[i] : 1.0f, rows, s);
    }
#else
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, nullptr, k, rows, scratch, scratch_bytes, stream, &cx)) return false;
    auto s = static_cast<cudaStream_t>(stream);
    const bool use_sx = (k <= 4096);
    for (int i = 0; i < count; ++i) {
        const ImmaU8Meta& w = *ws[i];
        const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w64 = reinterpret_cast<const uint4*>(wb);
        const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        const float oscale = out_scales ? out_scales[i] : 1.0f;
        if (rows == 1) {
            if (n_pad >= 2048) {
                if (use_sx) {
                    imma_u8_c64_fw_r1_kernel<256, true><<<n_pad / 64, 256, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                } else {
                    imma_u8_c64_fw_r1_kernel<256, false><<<n_pad / 64, 256, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                }
            } else {
                if (use_sx) {
                    imma_u8_c64_fw_r1_kernel<128, true><<<n_pad / 32, 128, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                } else {
                    imma_u8_c64_fw_r1_kernel<128, false><<<n_pad / 32, 128, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                }
            }
        } else {
            launch_u8_c64_fw_rocm(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
                                  ys[i], oscale, w.n_out, n_pad, k, rows, s);
        }
    }
#endif

    if (const auto err = cudaGetLastError(); err != cudaSuccess) {
        std::fprintf(stderr, "grouped-moe: imma_u8_prefill: %s\n", cudaGetErrorString(err));
        std::abort();
    }
    return true;
}

bool imma_u8_prefill(const ImmaU8Meta& w, const float* x, float* y, int rows,
                     void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
    const ImmaU8Meta* wp = &w;
    float* yp = y;
    return imma_u8_prefill_multi(&wp, &yp, 1, x, rows, scratch, scratch_bytes, stream, &out_scale);
}

// =============================================================================
// Wave M6-C: 1-Launch Zero-Barrier QSA Mixed3/4 Projection + q4_prep_5in1 Fusion
// (rows in {1, 2}, 87/86-CTA U8-first, Pass-Outer 2-Pass, 2,080 B static SMEM,
//  0-LMEM, 0-atomic, 0-ballot, 0-ULP bit-exact vs 2-kernel path)
// =============================================================================
namespace {

constexpr float kQsaInvSqrt128 = 0.08838834764831845f;
constexpr float kQsaRmsStepMult = 0.3356f;

__device__ __constant__ int8_t kQsaSign1[128] = {
 -1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,
 -1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,
 -1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,
 -1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1
};
__device__ __constant__ int8_t kQsaSign2[128] = {
  1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,
  1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,
  1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
  1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1
};

__device__ __forceinline__ int qsa_quantize_s4(float y, float stored_scale) {
    const float mag = fminf(fabsf(y) / stored_scale, 7.0f);
    const int q = min(7, __float2int_rn(mag));
    return (y < 0.0f) ? -q : q;
}

// Wave M8-A: Slim kernel-internal parameter carrier (252 B vs 392 B ImmaQsaMixedPrepDesc -> -35 SGPR,
// zero changes to host ImmaQsaMixedPrepDesc ABI in imma_repack.hpp!).
struct QsaMatSlim {
    const void* base;
    uint32_t scales_off;
    uint32_t wsums_off;
    float out_scale;
    uint32_t is_u4;
};

struct QsaKernelArgs {
    QsaMatSlim wq, wk, wv, widx;
    const float* x;
    float* qg_out;
    float* q_out;
    const float* q_norm;
    const float* k_norm;
    uint8_t* k_codes;
    uint16_t* k_scales;
    uint8_t* v_codes;
    uint16_t* v_scales;
    const float* idx_k_norm;
    float* idx_raw_ring;
    float* idx_pool;
    const long long* at;
    uint16_t* hot_k;
    uint16_t* hot_v;
    long long pos;
    long long turn0;
    float theta_scale;
    float eps;
    uint32_t cfg; // bit 0: has_idx, bits 1..3: idx_pool_fmt, bits 8..15: idx_block, bits 16..31: n_rot
};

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
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (w.n_in == 2048) {
        if (!w.base || !att || !qg || !y || !stream || rows < 1 || rows > 32) return false;
        const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
        if (n_pad < 1024 || (n_pad & 63) != 0 || n_pad < w.n_out) return false;
        if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (!x_scratch || codes_b + sc_b + su_b > x_scratch_bytes) return false;
        auto* sb = static_cast<uint8_t*>(x_scratch);
        auto* xu = reinterpret_cast<uint32_t*>(sb);
        auto* xsc = reinterpret_cast<float*>(sb + codes_b);
        auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
        auto st = static_cast<cudaStream_t>(stream);
        imma_u8_quant_compact_mulsig_2048_kernel<<<unsigned(rows), 256, 0, st>>>(att, qg, xu, xsc, xsu);
        ImmaCompactX cx{xu, xsc, xsu, 2048, rows};
        return imma_u8_decode_prequant(w, cx, y, stream, out_scale);
    }
#else
    (void)x_scratch;
    (void)x_scratch_bytes;
#endif
    if (!imma_musa_u8_mulsig_sk4_enabled()) return false;
    if (!w.base || !att || !qg || !y || !stream || rows < 1 || rows > 4) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (w.n_in != 4096 || n_pad < 1024 || (n_pad & 63) != 0 || n_pad < w.n_out) return false;
    if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    auto st = static_cast<cudaStream_t>(stream);
    if (rows == 1) {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, out_scale);
    } else if (rows == 2) {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
    } else {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
    }
    return true;
}

// --- S2B: Full-Wave 32x256T SK4 U8 Shared GU+SwiGLU (2048->512) & Inline-q512 U8 Shared Down (512->2048) ---
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel(const uint4* __restrict__ wg64,
                                                    const float* __restrict__ wg_scales,
                                                    const uint32_t* __restrict__ wg_sums,
                                                    const uint4* __restrict__ wu64,
                                                    const float* __restrict__ wu_scales,
                                                    const uint32_t* __restrict__ wu_sums,
                                                    const uint32_t* __restrict__ x_u32,
                                                    const float* __restrict__ x_scales,
                                                    const uint32_t* __restrict__ x_sums,
                                                    float* __restrict__ h_buf,
                                                    int logical_n_out, int rows,
                                                    float clamp_limit, float gate_scale, float up_scale) {
    static_assert(R == 1 || R == 2 || R == 4);
    constexpr int kPass = R;
    constexpr int kWordsPerPass = 512 / R;
    constexpr int kTilesPerPass = 32 / R;
    constexpr int kKtPerSub = kTilesPerPass / 4;

    const int b16 = int(blockIdx.x);
    const int b64 = b16 >> 2;
    const int sub4 = b16 & 3;
    const int tid = int(threadIdx.x);
    const int k_sub = tid >> 6;
    const int l64 = tid & 63;
    const int col = l64 >> 2;
    const int k4 = l64 & 3;
    const int lane256 = sub4 * 64 + l64;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int g[R * 48];
            unsigned int u[R * 48];
        } sp;
    } sm;

    const uint4* wg_base = wg64 + size_t(b64) * 32u * 256u + size_t(lane256);
    const uint4* wu_base = wu64 + size_t(b64) * 32u * 256u + size_t(lane256);

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    const size_t first_tile = size_t(k_sub * kKtPerSub);
    uint4 wg_cur = wg_base[first_tile * 256u];
    uint4 wu_cur = wu_base[first_tile * 256u];

#pragma unroll 1
    for (int pass = 0; pass < kPass; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 256 + tid;
            const int rr_i = idx / kWordsPerPass;
            const int wi = idx & (kWordsPerPass - 1);
            const int r_src = (rr_i < rows) ? rr_i : 0;
            sm.sx[idx] = x_u32[size_t(r_src) * 512u + size_t(pass * kWordsPerPass + wi)];
        }
        __syncthreads();
        const uint4* wgp = wg_base + size_t(pass * kTilesPerPass + k_sub * kKtPerSub) * 256u;
        const uint4* wup = wu_base + size_t(pass * kTilesPerPass + k_sub * kKtPerSub) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < kKtPerSub; ++kt) {
            const uint32_t* xp = sm.sx + (k_sub * kKtPerSub + kt) * 16 + k4;
            auto acc_vec = [&](const uint4& w, unsigned int& a0, unsigned int& a1,
                               unsigned int& a2, unsigned int& a3) {
                auto dp_w = [&](uint32_t ww, int off) {
                    a0 = __dp4a(ww, xp[off], a0);
                    if constexpr (R >= 2) a1 = __dp4a(ww, xp[kWordsPerPass + off], a1);
                    if constexpr (R == 4) {
                        a2 = __dp4a(ww, xp[2 * kWordsPerPass + off], a2);
                        a3 = __dp4a(ww, xp[3 * kWordsPerPass + off], a3);
                    }
                };
                dp_w(w.x, 0);
                asm volatile("" ::: "memory");
                dp_w(w.y, 4);
                asm volatile("" ::: "memory");
                dp_w(w.z, 8);
                asm volatile("" ::: "memory");
                dp_w(w.w, 12);
            };
            acc_vec(wg_cur, ag0, ag1, ag2, ag3);
            if (kt + 1 < kKtPerSub) wg_cur = wgp[size_t(kt + 1) * 256u];
            else if (pass + 1 < kPass) wg_cur = wg_base[size_t((pass + 1) * kTilesPerPass + k_sub * kKtPerSub) * 256u];
            acc_vec(wu_cur, au0, au1, au2, au3);
            if (kt + 1 < kKtPerSub) wu_cur = wup[size_t(kt + 1) * 256u];
            else if (pass + 1 < kPass) wu_cur = wu_base[size_t((pass + 1) * kTilesPerPass + k_sub * kKtPerSub) * 256u];
        }
    }

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };
    ag0 = shfl4(ag0); au0 = shfl4(au0);
    if constexpr (R >= 2) { ag1 = shfl4(ag1); au1 = shfl4(au1); }
    if constexpr (R == 4) { ag2 = shfl4(ag2); au2 = shfl4(au2); ag3 = shfl4(ag3); au3 = shfl4(au3); }

    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int s_off = (k_sub - 1) * 16 + col;
        sm.sp.g[0 * 48 + s_off] = ag0; sm.sp.u[0 * 48 + s_off] = au0;
        if constexpr (R >= 2) { sm.sp.g[1 * 48 + s_off] = ag1; sm.sp.u[1 * 48 + s_off] = au1; }
        if constexpr (R == 4) {
            sm.sp.g[2 * 48 + s_off] = ag2; sm.sp.u[2 * 48 + s_off] = au2;
            sm.sp.g[3 * 48 + s_off] = ag3; sm.sp.u[3 * 48 + s_off] = au3;
        }
    }
    __syncthreads();

    if (k_sub == 0 && k4 == 0) {
        const int row = b16 * 16 + col;
        if (row < logical_n_out) {
            const float wgs_c = wg_scales[row] * gate_scale;
            const float wus_c = wu_scales[row] * up_scale;
            const uint32_t wgs = wg_sums[row];
            const uint32_t wus = wu_sums[row];
            auto emit_row = [&](int rr_idx, unsigned int dg, unsigned int du) {
                if (rr_idx >= rows) return;
                const uint32_t xsu = x_sums[rr_idx];
                const float xs = x_scales[rr_idx];
                const uint32_t tot_g = dg + sm.sp.g[rr_idx * 48 + col] + sm.sp.g[rr_idx * 48 + 16 + col] + sm.sp.g[rr_idx * 48 + 32 + col];
                const uint32_t tot_u = du + sm.sp.u[rr_idx * 48 + col] + sm.sp.u[rr_idx * 48 + 16 + col] + sm.sp.u[rr_idx * 48 + 32 + col];
                const int32_t sg_i = static_cast<int32_t>(tot_g - ((wgs + xsu) << 7) + 2048u * 16384u);
                const int32_t su_i = static_cast<int32_t>(tot_u - ((wus + xsu) << 7) + 2048u * 16384u);
                float gv = float(sg_i) * (wgs_c * xs);
                float uv = float(su_i) * (wus_c * xs);
                if (clamp_limit > 0.0f) {
                    gv = fminf(gv, clamp_limit);
                    uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                }
                h_buf[size_t(rr_idx) * size_t(logical_n_out) + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
            };
            emit_row(0, ag0, au0);
            if constexpr (R >= 2) emit_row(1, ag1, au1);
            if constexpr (R == 4) { emit_row(2, ag2, au2); emit_row(3, ag3, au3); }
        }
    }
}

// Wave CDM-9B (B3): 64-CTA (8-row/CTA, 2 full waves on 32-MP S80) low-VGPR U8 Shared GU+SwiGLU for R in {2, 4}.
// Drops VGPR 75/95 -> <=56 (4-CTA/MP) by capping per-thread accumulators to 4 (ag0, ag1, au0, au1) and
// using 0-extra-VGPR gate/up ping-pong with union-aliased SMEM <= 2,048 B raw (0 LMEM, 0 atomic, 0-ULP).
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel(const uint4* __restrict__ wg64,
                                                  const float* __restrict__ wg_scales,
                                                  const uint32_t* __restrict__ wg_sums,
                                                  const uint4* __restrict__ wu64,
                                                  const float* __restrict__ wu_scales,
                                                  const uint32_t* __restrict__ wu_sums,
                                                  const uint32_t* __restrict__ x_u32,
                                                  const float* __restrict__ x_scales,
                                                  const uint32_t* __restrict__ x_sums,
                                                  float* __restrict__ h_buf,
                                                  int logical_n_out, int rows,
                                                  float clamp_limit, float gate_scale, float up_scale) {
    static_assert(R == 2 || R == 4);
    constexpr int kPass = R;
    constexpr int kWordsPerPass = 512 / R;
    constexpr int kTilesPerPass = 32 / R;
    constexpr int kSplitK = (R == 2) ? 8 : 4;
    constexpr int kKtPerSub = kTilesPerPass / kSplitK; // 2 for both R=2 and R=4
    constexpr int kSubStride = (kSplitK - 1) * 8;

    const int b8 = int(blockIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int tid = int(threadIdx.x);
    const int r_grp = (R == 4) ? (tid >> 7) : 0;
    const int r_base = r_grp * 2;
    const int k_sub = (R == 4) ? ((tid >> 5) & 3) : (tid >> 5);
    const int l32 = tid & 31;
    const int col = l32 >> 2;
    const int k4 = l32 & 3;
    const int lane256 = sub8 * 32 + l32;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int g[R * kSubStride];
            unsigned int u[R * kSubStride];
        } sp;
    } sm;
    static_assert(sizeof(sm) == 512u * sizeof(uint32_t), "b8 shared_gu SMEM must stay <= 2,048 B");

    const uint4* wg_base = wg64 + size_t(b64) * 32u * 256u + size_t(lane256);
    const uint4* wu_base = wu64 + size_t(b64) * 32u * 256u + size_t(lane256);

    unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
    uint4 w_cur = wg_base[size_t(k_sub * kKtPerSub) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < kPass; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 256 + tid;
            const int rr_i = idx / kWordsPerPass;
            const int wi = idx & (kWordsPerPass - 1);
            const int r_src = (rr_i < rows) ? rr_i : 0;
            sm.sx[idx] = x_u32[size_t(r_src) * 512u + size_t(pass * kWordsPerPass + wi)];
        }
        __syncthreads();
#pragma unroll 1
        for (int kt = 0; kt < kKtPerSub; ++kt) {
            const int tile_idx = pass * kTilesPerPass + k_sub * kKtPerSub + kt;
            const uint4 wu = wu_base[size_t(tile_idx) * 256u];
            const uint32_t* xp = sm.sx + r_base * kWordsPerPass + (k_sub * kKtPerSub + kt) * 16 + k4;
            auto acc_vec = [&](const uint4& w, unsigned int& a0, unsigned int& a1) {
                a0 = __dp4a(w.x, xp[0],  a0); a1 = __dp4a(w.x, xp[kWordsPerPass + 0],  a1);
                asm volatile("" ::: "memory");
                a0 = __dp4a(w.y, xp[4],  a0); a1 = __dp4a(w.y, xp[kWordsPerPass + 4],  a1);
                asm volatile("" ::: "memory");
                a0 = __dp4a(w.z, xp[8],  a0); a1 = __dp4a(w.z, xp[kWordsPerPass + 8],  a1);
                asm volatile("" ::: "memory");
                a0 = __dp4a(w.w, xp[12], a0); a1 = __dp4a(w.w, xp[kWordsPerPass + 12], a1);
            };
            acc_vec(w_cur, ag0, ag1);
            if (kt + 1 < kKtPerSub) {
                w_cur = wg_base[size_t(tile_idx + 1) * 256u];
            } else if (pass + 1 < kPass) {
                w_cur = wg_base[size_t((pass + 1) * kTilesPerPass + k_sub * kKtPerSub) * 256u];
            }
            acc_vec(wu, au0, au1);
        }
    }

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };
    ag0 = shfl4(ag0); ag1 = shfl4(ag1);
    au0 = shfl4(au0); au1 = shfl4(au1);

    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int s_off = (k_sub - 1) * 8 + col;
        sm.sp.g[(r_base + 0) * kSubStride + s_off] = ag0;
        sm.sp.g[(r_base + 1) * kSubStride + s_off] = ag1;
        sm.sp.u[(r_base + 0) * kSubStride + s_off] = au0;
        sm.sp.u[(r_base + 1) * kSubStride + s_off] = au1;
    }
    __syncthreads();

    if (k_sub == 0 && k4 == 0) {
        const int row = b8 * 8 + col;
        if (row < logical_n_out) {
            const float wgs_c = wg_scales[row] * gate_scale;
            const float wus_c = wu_scales[row] * up_scale;
            const uint32_t wgs = wg_sums[row];
            const uint32_t wus = wu_sums[row];
            auto emit_row = [&](int rr_idx, unsigned int dg, unsigned int du) {
                if (rr_idx >= rows) return;
                uint32_t tot_g = dg;
                uint32_t tot_u = du;
#pragma unroll
                for (int ks = 0; ks < kSplitK - 1; ++ks) {
                    tot_g += sm.sp.g[rr_idx * kSubStride + ks * 8 + col];
                    tot_u += sm.sp.u[rr_idx * kSubStride + ks * 8 + col];
                }
                const uint32_t xsu = x_sums[rr_idx];
                const float xs = x_scales[rr_idx];
                const int32_t sg_i = static_cast<int32_t>(tot_g - ((wgs + xsu) << 7) + 2048u * 16384u);
                const int32_t su_i = static_cast<int32_t>(tot_u - ((wus + xsu) << 7) + 2048u * 16384u);
                float gv = float(sg_i) * (wgs_c * xs);
                float uv = float(su_i) * (wus_c * xs);
                if (clamp_limit > 0.0f) {
                    gv = fminf(gv, clamp_limit);
                    uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                }
                h_buf[size_t(rr_idx) * size_t(logical_n_out) + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
            };
            emit_row(r_base + 0, ag0, au0);
            emit_row(r_base + 1, ag1, au1);
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel(const uint4* __restrict__ w64,
                                                    const float* __restrict__ w_scales,
                                                    const uint32_t* __restrict__ w_sums,
                                                    const float* __restrict__ h_buf,
                                                    float* __restrict__ y,
                                                    int logical_n_out, int rows, float out_scale) {
    static_assert(R == 1 || R == 2 || R == 4);
    const int bx = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sh[R * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[R];
    __shared__ uint32_t s_hsu[R];

    {
        float hsc = 0.0f;
        uint32_t hsu = 0u;
        u8_quant_h512_256t(h_buf + 0u, sh + 0 * 128, s_wmax, s_wsum, tid, hsc, hsu);
        if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
        if constexpr (R >= 2) {
            const int r1 = (1 < rows) ? 1 : 0;
            u8_quant_h512_256t(h_buf + size_t(r1) * 512u, sh + 1 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
        }
        if constexpr (R == 4) {
            const int r2 = (2 < rows) ? 2 : 0;
            const int r3 = (3 < rows) ? 3 : 0;
            u8_quant_h512_256t(h_buf + size_t(r2) * 512u, sh + 2 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[2] = hsc; s_hsu[2] = hsu; }
            u8_quant_h512_256t(h_buf + size_t(r3) * 512u, sh + 3 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[3] = hsc; s_hsu[3] = hsu; }
        }
    }
    __syncthreads();

    const uint4* const wp = w64 + size_t(bx) * 8u * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 8) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 16 + k4;
        const uint32_t* xp0 = sh + ko;
        acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
        acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
        if constexpr (R >= 2) {
            const uint32_t* xp1 = sh + 128 + ko;
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
        }
        if constexpr (R == 4) {
            const uint32_t* xp2 = sh + 256 + ko;
            const uint32_t* xp3 = sh + 384 + ko;
            acc2 = __dp4a(w_cur.x, xp2[0],  acc2); acc2 = __dp4a(w_cur.y, xp2[4],  acc2);
            acc2 = __dp4a(w_cur.z, xp2[8],  acc2); acc2 = __dp4a(w_cur.w, xp2[12], acc2);
            acc3 = __dp4a(w_cur.x, xp3[0],  acc3); acc3 = __dp4a(w_cur.y, xp3[4],  acc3);
            acc3 = __dp4a(w_cur.z, xp3[8],  acc3); acc3 = __dp4a(w_cur.w, xp3[12], acc3);
        }
        w_cur = w_nxt;
    }

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };
    acc0 = shfl4(acc0);
    if constexpr (R >= 2) acc1 = shfl4(acc1);
    if constexpr (R == 4) { acc2 = shfl4(acc2); acc3 = shfl4(acc3); }

    if (k4 == 0) {
        const int mr = bx * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit_one = [&](int rr_idx, unsigned int acc) {
                if (rr_idx >= rows) return;
                const int32_t d = static_cast<int32_t>(acc - ((wsu + s_hsu[rr_idx]) << 7) + 512u * 16384u);
                y[size_t(rr_idx) * ldo + size_t(mr)] = float(d) * (ws * s_hsc[rr_idx]);
            };
            emit_one(0, acc0);
            if constexpr (R >= 2) emit_one(1, acc1);
            if constexpr (R == 4) { emit_one(2, acc2); emit_one(3, acc3); }
        }
    }
}

static inline bool imma_musa_u8_shexp_fused_enabled() noexcept {
    return true;
}

bool imma_u8_shared_gate_up_swiglu(const ImmaU8Meta& w_gate, const ImmaU8Meta& w_up,
                                   const float* x, const void* xq, float* h_buf,
                                   int rows, float clamp_limit,
                                   void* x_scratch, size_t x_scratch_bytes, void* stream,
                                   float gate_scale, float up_scale,
                                   const ImmaCompactX* prequant_x) {
    if (!imma_musa_u8_shexp_fused_enabled()) return false;
    if (!w_gate.base || !w_up.base || (!x && !xq && !prequant_x) || !h_buf || !stream) return false;
    if (rows < 1 || rows > 4 || w_gate.n_in != 2048 || w_up.n_in != 2048 ||
        w_gate.n_out != 512 || w_up.n_out != 512) return false;

    ImmaCompactX cx{};
    if (prequant_x && prequant_x->x_u32 && prequant_x->n_in == 2048 && prequant_x->rows == rows) {
        cx = *prequant_x;
    } else {
        if (!x_scratch) return false;
        if (!imma_quant_compact_u8(x, xq, 2048, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    }

    const auto* gb = static_cast<const uint8_t*>(w_gate.base);
    const auto* ub = static_cast<const uint8_t*>(w_up.base);
    const auto* wg64 = reinterpret_cast<const uint4*>(gb);
    const auto* wg_sc = reinterpret_cast<const float*>(gb + w_gate.scales_off);
    const auto* wg_su = reinterpret_cast<const uint32_t*>(gb + w_gate.wsums_off);
    const auto* wu64 = reinterpret_cast<const uint4*>(ub);
    const auto* wu_sc = reinterpret_cast<const float*>(ub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(ub + w_up.wsums_off);
    auto st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel<1><<<32u, 256, 0, st>>>(
            wg64, wg_sc, wg_su, wu64, wu_sc, wu_su,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, 512, 1, clamp_limit, gate_scale, up_scale);
    } else if (rows == 2) {
        imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel<2><<<64u, 256, 0, st>>>(
            wg64, wg_sc, wg_su, wu64, wu_sc, wu_su,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, 512, rows, clamp_limit, gate_scale, up_scale);
    } else {
        imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel<4><<<64u, 256, 0, st>>>(
            wg64, wg_sc, wg_su, wu64, wu_sc, wu_su,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, 512, rows, clamp_limit, gate_scale, up_scale);
    }
    return true;
}

bool imma_u8_shared_down_inline_q512(const ImmaU8Meta& w_down, const float* h_buf, float* y,
                                     int rows, void* stream, float out_scale) {
    if (!imma_musa_u8_shexp_fused_enabled()) return false;
    if (!w_down.base || !h_buf || !y || !stream || rows < 1 || rows > 4) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (w_down.n_in != 512 || n_pad <= 0 || (n_pad & 63) != 0 || n_pad < w_down.n_out) return false;
    if ((reinterpret_cast<uintptr_t>(h_buf) & 7u) != 0u) return false;

    const auto* db = static_cast<const uint8_t*>(w_down.base);
    const auto* wd64 = reinterpret_cast<const uint4*>(db);
    const auto* wd_sc = reinterpret_cast<const float*>(db + w_down.scales_off);
    const auto* wd_su = reinterpret_cast<const uint32_t*>(db + w_down.wsums_off);
    auto st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<1><<<unsigned(n_pad / 64), 256, 0, st>>>(
            wd64, wd_sc, wd_su, h_buf, y, w_down.n_out, 1, out_scale);
    } else if (rows == 2) {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<2><<<unsigned(n_pad / 64), 256, 0, st>>>(
            wd64, wd_sc, wd_su, h_buf, y, w_down.n_out, rows, out_scale);
    } else {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<4><<<unsigned(n_pad / 64), 256, 0, st>>>(
            wd64, wd_sc, wd_su, h_buf, y, w_down.n_out, rows, out_scale);
    }
    return true;
}

// --- S2C + Wave CDM-9B (B2) + Wave CDM-15C: 1-Pass 16-Scalar-Register 0-ULP MTP eh_concat + CompactX(4096) ---
// Single DRAM read of er/hr/w_enorm/wh (-60% read traffic, 0 local arrays, 64 B SMEM, <= 48 VGPR 4-Cluster).
__device__ __forceinline__ void
imma_u8_eh_concat_compact_4096_body(const float* __restrict__ er,
                                    const float* __restrict__ hr,
                                    const float* __restrict__ w_enorm,
                                    const float* __restrict__ wh,
                                    uint32_t* __restrict__ dst,
                                    float* __restrict__ x_scales,
                                    uint32_t* __restrict__ x_sums,
                                    int b, float eps) {
    __shared__ float s_part[8];
    __shared__ uint32_t s_sum[8];
    const int tid = int(threadIdx.x);

    float e0 = er[tid +    0], e1 = er[tid +  256], e2 = er[tid +  512], e3 = er[tid +  768];
    float e4 = er[tid + 1024], e5 = er[tid + 1280], e6 = er[tid + 1536], e7 = er[tid + 1792];
    float h0 = hr[tid +    0], h1 = hr[tid +  256], h2 = hr[tid +  512], h3 = hr[tid +  768];
    float h4 = hr[tid + 1024], h5 = hr[tid + 1280], h6 = hr[tid + 1536], h7 = hr[tid + 1792];

    float sse = fmaf(e0, e0, 0.0f);
    sse = fmaf(e1, e1, sse); sse = fmaf(e2, e2, sse); sse = fmaf(e3, e3, sse);
    sse = fmaf(e4, e4, sse); sse = fmaf(e5, e5, sse); sse = fmaf(e6, e6, sse); sse = fmaf(e7, e7, sse);

    float ssh = fmaf(h0, h0, 0.0f);
    ssh = fmaf(h1, h1, ssh); ssh = fmaf(h2, h2, ssh); ssh = fmaf(h3, h3, ssh);
    ssh = fmaf(h4, h4, ssh); ssh = fmaf(h5, h5, ssh); ssh = fmaf(h6, h6, ssh); ssh = fmaf(h7, h7, ssh);

    const float inv_e = rsqrtf(u8_block_fsum_256_shfl(sse, s_part) / 2048.0f + eps);
    const float inv_h = rsqrtf(u8_block_fsum_256_shfl(ssh, s_part) / 2048.0f + eps);

    e0 = e0 * inv_e * w_enorm[tid +    0]; h0 = h0 * inv_h * wh[tid +    0];
    e1 = e1 * inv_e * w_enorm[tid +  256]; h1 = h1 * inv_h * wh[tid +  256];
    e2 = e2 * inv_e * w_enorm[tid +  512]; h2 = h2 * inv_h * wh[tid +  512];
    e3 = e3 * inv_e * w_enorm[tid +  768]; h3 = h3 * inv_h * wh[tid +  768];
    e4 = e4 * inv_e * w_enorm[tid + 1024]; h4 = h4 * inv_h * wh[tid + 1024];
    e5 = e5 * inv_e * w_enorm[tid + 1280]; h5 = h5 * inv_h * wh[tid + 1280];
    e6 = e6 * inv_e * w_enorm[tid + 1536]; h6 = h6 * inv_h * wh[tid + 1536];
    e7 = e7 * inv_e * w_enorm[tid + 1792]; h7 = h7 * inv_h * wh[tid + 1792];

    float am = fmaxf(fabsf(e0), fabsf(h0));
    am = fmaxf(am, fmaxf(fabsf(e1), fabsf(h1)));
    am = fmaxf(am, fmaxf(fabsf(e2), fabsf(h2)));
    am = fmaxf(am, fmaxf(fabsf(e3), fabsf(h3)));
    am = fmaxf(am, fmaxf(fabsf(e4), fabsf(h4)));
    am = fmaxf(am, fmaxf(fabsf(e5), fabsf(h5)));
    am = fmaxf(am, fmaxf(fabsf(e6), fabsf(h6)));
    am = fmaxf(am, fmaxf(fabsf(e7), fabsf(h7)));
    const float row_amax = u8_block_max_256_shfl(am, s_part);

    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;

    auto emit_u8_lane = [&](float v, uint32_t* out_base, int d_idx) {
        uint32_t ub = 128u;
        if (row_amax > 0.0f) {
            int q = __float2int_rn(v * inv);
            q = max(-127, min(127, q));
            ub = uint32_t(q + 128);
        }
        lsum += ub;
        const uint32_t b1 = __shfl_xor_sync(0xffffffffu, ub, 1);
        const uint32_t p16 = ub | (b1 << 8);
        const uint32_t hi16 = __shfl_xor_sync(0xffffffffu, p16, 2);
        if ((tid & 3) == 0) out_base[d_idx >> 2] = p16 | (hi16 << 16);
    };

    emit_u8_lane(e0, dst, tid +    0); emit_u8_lane(h0, dst + 512, tid +    0);
    emit_u8_lane(e1, dst, tid +  256); emit_u8_lane(h1, dst + 512, tid +  256);
    emit_u8_lane(e2, dst, tid +  512); emit_u8_lane(h2, dst + 512, tid +  512);
    emit_u8_lane(e3, dst, tid +  768); emit_u8_lane(h3, dst + 512, tid +  768);
    emit_u8_lane(e4, dst, tid + 1024); emit_u8_lane(h4, dst + 512, tid + 1024);
    emit_u8_lane(e5, dst, tid + 1280); emit_u8_lane(h5, dst + 512, tid + 1280);
    emit_u8_lane(e6, dst, tid + 1536); emit_u8_lane(h6, dst + 512, tid + 1536);
    emit_u8_lane(e7, dst, tid + 1792); emit_u8_lane(h7, dst + 512, tid + 1792);

    const uint32_t xsu = u8_block_sum_256_shfl(lsum, s_sum);
    if (tid == 0) {
        x_scales[b] = scale;
        x_sums[b] = xsu;
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_kernel(const float* __restrict__ e,
                                      const float* __restrict__ h,
                                      const float* __restrict__ w_enorm,
                                      const float* __restrict__ w_hnorm,
                                      uint32_t* __restrict__ x_u32_out,
                                      float* __restrict__ x_scales,
                                      uint32_t* __restrict__ x_sums,
                                      int hc, float eps) {
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    imma_u8_eh_concat_compact_4096_body(
        e + size_t(t) * 2048u,
        h + (size_t(t) * size_t(hc) + size_t(c)) * 2048u,
        w_enorm,
        w_hnorm + size_t(c) * 2048u,
        x_u32_out + size_t(b) * 1024u,
        x_scales, x_sums, b, eps);
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_dptrs_kernel(const float* __restrict__ e,
                                            const float* const* __restrict__ d_h_ptrs,
                                            const float* __restrict__ w_enorm,
                                            const float* __restrict__ w_hnorm,
                                            uint32_t* __restrict__ x_u32_out,
                                            float* __restrict__ x_scales,
                                            uint32_t* __restrict__ x_sums,
                                            int hc, float eps) {
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    imma_u8_eh_concat_compact_4096_body(
        e + size_t(t) * 2048u,
        d_h_ptrs[t] + size_t(c) * 2048u,
        w_enorm,
        w_hnorm + size_t(c) * 2048u,
        x_u32_out + size_t(b) * 1024u,
        x_scales, x_sums, b, eps);
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_ptrs_kernel(const float* __restrict__ e,
                                           ImmaEhHPtrs4 h_ptrs,
                                           const float* __restrict__ w_enorm,
                                           const float* __restrict__ w_hnorm,
                                           uint32_t* __restrict__ x_u32_out,
                                           float* __restrict__ x_scales,
                                           uint32_t* __restrict__ x_sums,
                                           int hc, float eps) {
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const float* hr_base = (t == 0) ? h_ptrs.p[0]
                         : (t == 1) ? h_ptrs.p[1]
                         : (t == 2) ? h_ptrs.p[2]
                                    : h_ptrs.p[3];
    imma_u8_eh_concat_compact_4096_body(
        e + size_t(t) * 2048u,
        hr_base + size_t(c) * 2048u,
        w_enorm,
        w_hnorm + size_t(c) * 2048u,
        x_u32_out + size_t(b) * 1024u,
        x_scales, x_sums, b, eps);
}

static inline bool imma_musa_u8_eh_compact_enabled() noexcept {
    return true;
}

bool imma_u8_eh_concat_compact_4096(const float* e, const float* h,
                                    const float* w_enorm, const float* w_hnorm,
                                    int n_embd, int hc, int rows, float eps,
                                    void* x_scratch, size_t x_scratch_bytes,
                                    void* stream, ImmaCompactX* out_cx) {
    if (!imma_musa_u8_eh_compact_enabled()) return false;
    if (!e || !h || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1) return false;
    const int total_rows = rows * hc;
    if (total_rows < 1 || total_rows > 32) return false;

    const size_t need = imma_compact_x_bytes(4096, total_rows);
    if (need == 0 || need > x_scratch_bytes) return false;

    const size_t codes_b = imma_align16(size_t(total_rows) * 4096u);
    const size_t scales_b = imma_align16(size_t(total_rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(x_scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto st = static_cast<cudaStream_t>(stream);

    imma_u8_eh_concat_compact_4096_kernel<<<unsigned(total_rows), 256, 0, st>>>(
        e, h, w_enorm, w_hnorm, x_u32, x_scales, x_sums, hc, eps);

    out_cx->x_u32 = x_u32;
    out_cx->x_scales = x_scales;
    out_cx->x_sums = x_sums;
    out_cx->n_in = 4096;
    out_cx->rows = total_rows;
    return true;
}

bool imma_u8_eh_concat_compact_4096_dptrs(const float* e, const float* const* d_h_ptrs,
                                          const float* w_enorm, const float* w_hnorm,
                                          int n_embd, int hc, int rows, float eps,
                                          void* x_scratch, size_t x_scratch_bytes,
                                          void* stream, ImmaCompactX* out_cx) {
    if (!imma_musa_u8_eh_compact_enabled()) return false;
    if (!e || !d_h_ptrs || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1 || rows > 16) return false;
    const int total_rows = rows * hc;
    if (total_rows < 1 || total_rows > 64) return false;

    const size_t need = imma_compact_x_bytes(4096, total_rows);
    if (need == 0 || need > x_scratch_bytes) return false;

    const size_t codes_b = imma_align16(size_t(total_rows) * 4096u);
    const size_t scales_b = imma_align16(size_t(total_rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(x_scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto st = static_cast<cudaStream_t>(stream);

    imma_u8_eh_concat_compact_4096_dptrs_kernel<<<unsigned(total_rows), 256, 0, st>>>(
        e, d_h_ptrs, w_enorm, w_hnorm, x_u32, x_scales, x_sums, hc, eps);

    out_cx->x_u32 = x_u32;
    out_cx->x_scales = x_scales;
    out_cx->x_sums = x_sums;
    out_cx->n_in = 4096;
    out_cx->rows = total_rows;
    return true;
}

bool imma_u8_eh_concat_compact_4096_ptrs(const float* e, ImmaEhHPtrs4 h_ptrs,
                                         const float* w_enorm, const float* w_hnorm,
                                         int n_embd, int hc, int rows, float eps,
                                         void* x_scratch, size_t x_scratch_bytes,
                                         void* stream, ImmaCompactX* out_cx) {
    if (!imma_musa_u8_eh_compact_enabled()) return false;
    if (!e || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1 || rows > 4) return false;
    for (int k = 0; k < rows; ++k) {
        if (!h_ptrs.p[k]) return false;
    }
    const int total_rows = rows * hc;
    if (total_rows < 1 || total_rows > 32) return false;

    const size_t need = imma_compact_x_bytes(4096, total_rows);
    if (need == 0 || need > x_scratch_bytes) return false;

    const size_t codes_b = imma_align16(size_t(total_rows) * 4096u);
    const size_t scales_b = imma_align16(size_t(total_rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(x_scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto st = static_cast<cudaStream_t>(stream);

    imma_u8_eh_concat_compact_4096_ptrs_kernel<<<unsigned(total_rows), 256, 0, st>>>(
        e, h_ptrs, w_enorm, w_hnorm, x_u32, x_scales, x_sums, hc, eps);

    out_cx->x_u32 = x_u32;
    out_cx->x_scales = x_scales;
    out_cx->x_sums = x_sums;
    out_cx->n_in = 4096;
    out_cx->rows = total_rows;
    return true;
}

// ============================================================================
// Wave X71 (Item 2a): Template-isolated N_TILE=8 128-CTA GR down_prequant prototype
// - Splits N_TILE=16 into two N_TILE=8 CTAs (34x4=136 CTA for n_act=260, 18x4=72 CTA for n_act=132).
// - Keeps EXACT partials[(ri*4+ks)*n_out_padded + col] layout (0 changes to finish_lo_quant).
// - 0-atomic, 0-shfl, static SMEM <= 2,304 B (<= 2,560 B budget), tail OOB guard on n_out_padded.
// - Default OFF + fail-closed via musa_gr_down_128cta_tile (does NOT alter default dispatch).
// ============================================================================
bool imma_gr_down_128cta_tile_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

static bool imma_gr_down_t8_prefetch_enabled() noexcept {
    return false;
}

template <int R, bool IS_U4, bool PREFETCH = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_128cta_tile_rN_kernel(const uint4* __restrict__ w,
                                             const uint32_t* __restrict__ seg_u32,
                                             const float* __restrict__ seg_sc,
                                             const uint32_t* __restrict__ seg_su,
                                             float* __restrict__ partials,
                                             int n_in, int n_out_padded, int rows) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    const int sub_g8 = int(blockIdx.x);   // 0..(2 * ((n_act+15)/16) - 1)
    const int ks = int(blockIdx.y);       // 0..3
    const int tid = int(threadIdx.x);     // 0..255
    const int sub_g16 = sub_g8 >> 1;
    const int half = sub_g8 & 1;
    const int b64 = sub_g16 >> 2;
    const int sub = sub_g16 & 3;
    const int lane32 = tid & 31;
    const int row8 = lane32 >> 2;         // 0..7
    const int k4 = lane32 & 3;            // 0..3
    const int lane64 = (half * 8 + row8) * 4 + k4;
    const int k_sub = tid >> 5;           // 0..7

    __shared__ union {
        uint32_t x_u32[512];
        unsigned int ra[R][64];
    } sbuf;
    __shared__ unsigned int sr_w[64];
    static_assert(sizeof(sbuf) + sizeof(sr_w) <= 2560u,
                  "imma_gr_down_prequant_128cta_tile_rN_kernel static SMEM exceeds 2560 B");

    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sbuf.x_u32[tid]       = (0 < rows) ? seg_base[size_t(off)]        : 0x80808080u;
            sbuf.x_u32[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 3 || R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sbuf.x_u32[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sbuf.x_u32[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sbuf.x_u32[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sbuf.x_u32[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    constexpr int kStride = (R == 2) ? 256 : ((R == 3 || R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 3 || R == 4) ? 4 : 8);

    load_chunk(0);
    __syncthreads();

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses;
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            if constexpr (R >= 3) acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
            if constexpr (R >= 4) acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            if constexpr (R == 8) {
                acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            if constexpr (R >= 3) acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
            if constexpr (R >= 4) acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            if constexpr (R == 8) {
                acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
            }
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        auto prefetch_chunk = [&](int p, uint32_t& n0, uint32_t& n1) {
            if constexpr (R == 2) {
                const int off = p * 256 + tid;
                n0 = (0 < rows) ? seg_base[size_t(off)]        : 0x80808080u;
                n1 = (1 < rows) ? seg_base[512u + size_t(off)] : 0x80808080u;
            } else if constexpr (R == 3 || R == 4) {
                const int ri = tid >> 7;
                const int wi = tid & 127;
                const int off = p * 128 + wi;
                n0 = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
                n1 = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
            } else {
                const int ri = tid >> 6;
                const int wi = tid & 63;
                const int off = p * 64 + wi;
                n0 = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
                n1 = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
            }
        };
        auto store_chunk = [&](uint32_t n0, uint32_t n1) {
            if constexpr (R == 2) {
                sbuf.x_u32[tid]       = n0;
                sbuf.x_u32[256 + tid] = n1;
            } else if constexpr (R == 3 || R == 4) {
                const int ri = tid >> 7;
                const int wi = tid & 127;
                sbuf.x_u32[ri * 128 + wi]       = n0;
                sbuf.x_u32[(ri + 2) * 128 + wi] = n1;
            } else {
                const int ri = tid >> 6;
                const int wi = tid & 63;
                sbuf.x_u32[ri * 64 + wi]       = n0;
                sbuf.x_u32[(ri + 4) * 64 + wi] = n1;
            }
        };
        if constexpr (PREFETCH) {
            const uint4* wp_p = wp;
            const size_t kp_stride = size_t(k_p) * 256u;
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
                uint32_t n0 = 0x80808080u, n1 = 0x80808080u;
                if (p + 1 < kPasses) prefetch_chunk(p + 1, n0, n1);
                const uint4* wp_cur = wp_p;
                uint4 w_cur = (k_sub < k_p) ? *wp_cur : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 w_nxt = (kt + 8 < k_p) ? wp_cur[2048u] : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t* xp0 = sbuf.x_u32 + kt * 32 + k4;
                    dp_u4_w(w_cur.x, xp0 + 0);
                    dp_u4_w(w_cur.y, xp0 + 8);
                    dp_u4_w(w_cur.z, xp0 + 16);
                    dp_u4_w(w_cur.w, xp0 + 24);
                    w_cur = w_nxt;
                    wp_cur += 2048u;
                }
                wp_p += kp_stride;
                if (p + 1 < kPasses) {
                    __syncthreads();
                    store_chunk(n0, n1);
                    __syncthreads();
                }
            }
        } else {
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                    const uint32_t* xp0 = sbuf.x_u32 + kt * 32 + k4;
                    dp_u4_w(wv.x, xp0 + 0);
                    dp_u4_w(wv.y, xp0 + 8);
                    dp_u4_w(wv.z, xp0 + 16);
                    dp_u4_w(wv.w, xp0 + 24);
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1);
                    __syncthreads();
                }
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses;
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            if constexpr (R >= 3) acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
            if constexpr (R >= 4) acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        auto prefetch_chunk = [&](int p, uint32_t& n0, uint32_t& n1) {
            if constexpr (R == 2) {
                const int off = p * 256 + tid;
                n0 = (0 < rows) ? seg_base[size_t(off)]        : 0x80808080u;
                n1 = (1 < rows) ? seg_base[512u + size_t(off)] : 0x80808080u;
            } else if constexpr (R == 3 || R == 4) {
                const int ri = tid >> 7;
                const int wi = tid & 127;
                const int off = p * 128 + wi;
                n0 = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
                n1 = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
            } else {
                const int ri = tid >> 6;
                const int wi = tid & 63;
                const int off = p * 64 + wi;
                n0 = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
                n1 = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
            }
        };
        auto store_chunk = [&](uint32_t n0, uint32_t n1) {
            if constexpr (R == 2) {
                sbuf.x_u32[tid]       = n0;
                sbuf.x_u32[256 + tid] = n1;
            } else if constexpr (R == 3 || R == 4) {
                const int ri = tid >> 7;
                const int wi = tid & 127;
                sbuf.x_u32[ri * 128 + wi]       = n0;
                sbuf.x_u32[(ri + 2) * 128 + wi] = n1;
            } else {
                const int ri = tid >> 6;
                const int wi = tid & 63;
                sbuf.x_u32[ri * 64 + wi]       = n0;
                sbuf.x_u32[(ri + 4) * 64 + wi] = n1;
            }
        };
        if constexpr (PREFETCH) {
            const uint4* wp_p = wp;
            const size_t kp_stride = size_t(k_p) * 256u;
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
                uint32_t n0 = 0x80808080u, n1 = 0x80808080u;
                if (p + 1 < kPasses) prefetch_chunk(p + 1, n0, n1);
                const uint4* wp_cur = wp_p;
                uint4 w_cur = (k_sub < k_p) ? *wp_cur : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 w_nxt = (kt + 8 < k_p) ? wp_cur[2048u] : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t* xp0 = sbuf.x_u32 + kt * 16 + k4;
                    dp_u8_w(w_cur.x, xp0 + 0);
                    dp_u8_w(w_cur.y, xp0 + 4);
                    dp_u8_w(w_cur.z, xp0 + 8);
                    dp_u8_w(w_cur.w, xp0 + 12);
                    w_cur = w_nxt;
                    wp_cur += 2048u;
                }
                wp_p += kp_stride;
                if (p + 1 < kPasses) {
                    __syncthreads();
                    store_chunk(n0, n1);
                    __syncthreads();
                }
            }
        } else {
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                    const uint32_t* xp0 = sbuf.x_u32 + kt * 16 + k4;
                    dp_u8_w(wv.x, xp0 + 0);
                    dp_u8_w(wv.y, xp0 + 4);
                    dp_u8_w(wv.z, xp0 + 8);
                    dp_u8_w(wv.w, xp0 + 12);
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1);
                    __syncthreads();
                }
            }
        }
    }

    __syncthreads(); // WAR barrier before reusing sbuf.x_u32[512] for 0-shfl 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sbuf.x_u32);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sbuf.x_u32); }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sbuf.x_u32);
        imma_reduce4_u32_pair_smem(acc6, acc7, sbuf.x_u32);
    }
    if constexpr (R == 3) { imma_reduce4_u32_smem(acc2, sbuf.x_u32); }
    imma_reduce4_u32_smem(wsum, sbuf.x_u32);

    if (k4 == 0) {
        const int rslot = k_sub * 8 + row8;
        sbuf.ra[0][rslot] = acc0;
        sbuf.ra[1][rslot] = acc1;
        if constexpr (R >= 3) sbuf.ra[2][rslot] = acc2;
        if constexpr (R >= 4) sbuf.ra[3][rslot] = acc3;
        if constexpr (R == 8) {
            sbuf.ra[4][rslot] = acc4;
            sbuf.ra[5][rslot] = acc5;
            sbuf.ra[6][rslot] = acc6;
            sbuf.ra[7][rslot] = acc7;
        }
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 8) {
        const int col = sub_g8 * 8 + tid;
        if (col < n_out_padded) {
            uint32_t ws_u = 0u;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) ws_u += sr_w[kk * 8 + tid];
            const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) dot_u += sbuf.ra[ri][kk * 8 + tid];
                    const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                    int32_t sd;
                    if constexpr (IS_U4) {
                        sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                    } else {
                        sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                    }
                    partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(col)] =
                        float(sd) * seg_sc[sc_base + size_t(ri)];
                }
            }
        }
    }
}

static void imma_gr_launch_down_128cta_tile(
    const uint4* wd_u4, const uint32_t* seg_u32, const float* seg_sc, const uint32_t* seg_su,
    float* partials, int n_in, int n_pad, int rows, int n_act, bool is_u4, cudaStream_t s) noexcept {
    const dim3 dgrid_t8(unsigned(2 * ((n_act + 15) / 16)), 4u, 1u);
    const bool use_pf = imma_gr_down_t8_prefetch_enabled();
    auto launch = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        if (is_u4) {
            if (use_pf) {
                imma_gr_down_prequant_128cta_tile_rN_kernel<R, true, true><<<dgrid_t8, 256, 0, s>>>(
                    wd_u4, seg_u32, seg_sc, seg_su, partials, n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_128cta_tile_rN_kernel<R, true, false><<<dgrid_t8, 256, 0, s>>>(
                    wd_u4, seg_u32, seg_sc, seg_su, partials, n_in, n_pad, rows);
            }
        } else {
            if (use_pf) {
                imma_gr_down_prequant_128cta_tile_rN_kernel<R, false, true><<<dgrid_t8, 256, 0, s>>>(
                    wd_u4, seg_u32, seg_sc, seg_su, partials, n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_128cta_tile_rN_kernel<R, false, false><<<dgrid_t8, 256, 0, s>>>(
                    wd_u4, seg_u32, seg_sc, seg_su, partials, n_in, n_pad, rows);
            }
        }
    };
    if (rows >= 5) launch(std::integral_constant<int, 8>{});
    else if (rows >= 4) launch(std::integral_constant<int, 4>{});
    else if (rows == 3) launch(std::integral_constant<int, 3>{});
    else launch(std::integral_constant<int, 2>{});
}

// ============================================================================
// Wave X71 (Item 2b): Standalone Graph horizontal overlap schedule prototype for 2xGR
// - Default OFF + fail-closed via musa_gr_graph_overlap.
// - Preserves prep -> down -> finish -> up as 4 DISTINCT kernel launches (NO register-file merge).
// - Uses cudaEventRecord + cudaStreamWaitEvent only (0-atomic) to fence an independent side
//   branch on aux_stream overlapping low-CTA micro-kernels (prep 8 CTA, finish 2 CTA).
// - Null aux_stream / fork_event / join_event safely fall back to serial main_stream execution.
// ============================================================================
bool imma_gr_graph_overlap_enabled() noexcept {
    return false;
}

ImmaGrOverlapSchedule imma_gr_build_overlap_schedule(
    void* main_stream, void* aux_stream, void* fork_event, void* join_event) noexcept {
    ImmaGrOverlapSchedule sched{};
    sched.main_stream = main_stream;
    sched.aux_stream = aux_stream;
    sched.fork_event = fork_event;
    sched.join_event = join_event;
    const bool handles_ok = (main_stream != nullptr && aux_stream != nullptr &&
                             aux_stream != main_stream &&
                             fork_event != nullptr && join_event != nullptr &&
                             fork_event != join_event);
    if (imma_gr_graph_overlap_enabled() && handles_ok) {
        sched.use_aux_overlap = true;
        sched.serial_fallback = false;
    } else {
        sched.use_aux_overlap = false;
        sched.serial_fallback = true;
    }
    return sched;
}

bool imma_gr_dispatch_overlap_schedule(
    const ImmaGrOverlapSchedule& sched,
    ImmaGrStageFn prep_fn,
    ImmaGrStageFn down_fn,
    ImmaGrStageFn finish_fn,
    ImmaGrStageFn up_fn,
    ImmaGrStageFn side_fn,
    void* ctx) noexcept {
    if (!sched.main_stream || !prep_fn || !down_fn || !finish_fn || !up_fn) {
        return false;
    }
    if (sched.use_aux_overlap && side_fn && sched.aux_stream &&
        sched.fork_event && sched.join_event) {
        auto main_s = static_cast<cudaStream_t>(sched.main_stream);
        auto aux_s = static_cast<cudaStream_t>(sched.aux_stream);
        auto fork_e = static_cast<cudaEvent_t>(sched.fork_event);
        auto join_e = static_cast<cudaEvent_t>(sched.join_event);
        cudaEventRecord(fork_e, main_s);
        cudaStreamWaitEvent(aux_s, fork_e, 0u);
        prep_fn(sched.main_stream, ctx);
        side_fn(sched.aux_stream, ctx);
        cudaEventRecord(join_e, aux_s);
        down_fn(sched.main_stream, ctx);
        finish_fn(sched.main_stream, ctx);
        cudaStreamWaitEvent(main_s, join_e, 0u);
        up_fn(sched.main_stream, ctx);
        return true;
    }
    prep_fn(sched.main_stream, ctx);
    down_fn(sched.main_stream, ctx);
    finish_fn(sched.main_stream, ctx);
    up_fn(sched.main_stream, ctx);
    if (side_fn) side_fn(sched.main_stream, ctx);
    return true;
}

