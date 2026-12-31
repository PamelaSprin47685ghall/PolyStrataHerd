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
