// ============================================================================
// 1. Lock-free / spin-guarded registries for U4 routed expert layers & U4 dense
// ============================================================================

struct U4ExpertRegistry {
    static constexpr int kMaxEngines = 32;
    std::atomic<bool> lock{false};
    ImmaU4ExpertLayer entries[kMaxEngines]{};
    std::atomic<int> count{0};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    void insert(const ImmaU4ExpertLayer& info) noexcept {
        if (!info.engine_key) return;
        acq();
        const int n = count.load(std::memory_order_relaxed);
        int same_idx = -1;
        int free_idx = -1;
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == info.engine_key) {
                if (entries[i].is_u3 == info.is_u3) {
                    same_idx = i;
                } else {
                    // Zero-overlap invariant: strip any layer bits claimed by the incoming
                    // format from the opposite-format entry for the same engine_key.
                    entries[i].layer_mask &= ~info.layer_mask;
                }
            }
            if (entries[i].layer_mask == 0 && free_idx < 0 && i != same_idx) {
                free_idx = i;
            }
        }
        if (same_idx >= 0) {
            entries[same_idx] = info;
            rel();
            return;
        }
        if (info.layer_mask == 0) {
            rel();
            return;
        }
        if (free_idx >= 0) {
            entries[free_idx] = info;
            rel();
            return;
        }
        if (n < kMaxEngines) {
            entries[n] = info;
            count.store(n + 1, std::memory_order_release);
        }
        rel();
    }

    const ImmaU4ExpertLayer* find(const void* engine_key, int il) const noexcept {
        if (!engine_key || il < 0 || il >= 64) return nullptr;
        const int n = count.load(std::memory_order_acquire);
        const uint64_t bit = uint64_t(1) << unsigned(il);
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == engine_key && (entries[i].layer_mask & bit)) {
                return &entries[i];
            }
        }
        return nullptr;
    }

    void clear_engine(const void* engine_key) noexcept {
        acq();
        const int n = count.load(std::memory_order_relaxed);
        int dst = 0;
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key != engine_key) {
                if (dst != i) entries[dst] = entries[i];
                ++dst;
            }
        }
        count.store(dst, std::memory_order_release);
        for (int i = dst; i < n; ++i) {
            entries[i] = {};
        }
        rel();
    }
};

U4ExpertRegistry& u4_expert_registry() noexcept {
    static U4ExpertRegistry reg;
    return reg;
}

struct U4DenseRegistry {
    static constexpr int kMaxEntries = 4096;
    std::atomic<bool> lock{false};
    ImmaU4DenseMeta entries[kMaxEntries]{};
    std::atomic<int> count{0};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    void insert(const ImmaU4DenseMeta& meta) noexcept {
        acq();
        const int n = count.load(std::memory_order_relaxed);
        for (int i = 0; i < n; ++i) {
            if (entries[i].base == meta.base) {
                entries[i] = meta;
                rel();
                return;
            }
        }
        if (n < kMaxEntries) {
            entries[n] = meta;
            count.store(n + 1, std::memory_order_release);
        }
        rel();
    }

    const ImmaU4DenseMeta* find(const void* ptr) const noexcept {
        if (!ptr) return nullptr;
        const int n = count.load(std::memory_order_acquire);
        for (int i = 0; i < n; ++i) {
            if (entries[i].base == ptr) return &entries[i];
        }
        return nullptr;
    }

    void clear_range(const void* base, size_t bytes) noexcept {
        if (!base || bytes == 0) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        const uintptr_t hi = lo + bytes;
        acq();
        int n = count.load(std::memory_order_relaxed);
        int dst = 0;
        for (int i = 0; i < n; ++i) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(entries[i].base);
            if (p < lo || p >= hi) {
                if (dst != i) entries[dst] = entries[i];
                ++dst;
            }
        }
        count.store(dst, std::memory_order_release);
        rel();
    }
};

U4DenseRegistry& u4_dense_registry() noexcept {
    static U4DenseRegistry reg;
    return reg;
}

// ============================================================================
// 2. Per-Row U8 activation packing (1-pass register cached, 2 barriers, 0 alloc)
// ============================================================================

struct U4XTiledLayout {
    int n_in;
    int rows;
    int rows_pad8;
    int k128;
    size_t scales_off;
    size_t sums_off;
    size_t total_bytes;
};

inline U4XTiledLayout make_u4_x_tiled_layout(int n_in, int rows) noexcept {
    const int n8 = (rows + 7) / 8;
    const int rp8 = n8 * 8;
    const int k128 = n_in / 128;
    const size_t tiles_bytes = imma_u4_align16(size_t(rp8) * size_t(n_in));
    const size_t scales_off = tiles_bytes;
    const size_t sums_off = imma_u4_align16(scales_off + size_t(rp8) * sizeof(float));
    const size_t total = imma_u4_align16(sums_off + size_t(rp8) * sizeof(uint32_t));
    return {n_in, rows, rp8, k128, scales_off, sums_off, total};
}

struct U4XRowLayout {
    int n_in;
    int rows;
    size_t scales_off;
    size_t sums_off;
    size_t total_bytes;
};

inline U4XRowLayout make_u4_x_row_layout(int n_in, int rows) noexcept {
    const size_t codes_bytes = imma_u4_align16(size_t(rows) * size_t(n_in));
    const size_t scales_off = codes_bytes;
    const size_t sums_off = imma_u4_align16(scales_off + size_t(rows) * sizeof(float));
    const size_t total = imma_u4_align16(sums_off + size_t(rows) * sizeof(uint32_t));
    return {n_in, rows, scales_off, sums_off, total};
}

struct U4Q81Block {
    half2 ds;
    int8_t qs[32];
};

// 1-pass per-row U8 quantize + direct B-tile pack:
//   Grid: (rows_pad8), Block: 128 threads (1 CTA per row, 1-pass register cache for K <= 4096).
//   Every valid/pad row writes its own [col8*4 + 0..3] lanes across all (kt, half) tiles.
template <bool FROM_Q81>
__global__ void __launch_bounds__(128)
quantize_x_u4_perrow_tiled_kernel(const float* __restrict__ x_f32, const void* __restrict__ x_q8,
                                  uint4* __restrict__ x_tiles, float* __restrict__ x_scales,
                                  uint32_t* __restrict__ x_sums,
                                  int n_in, int rows, int k128,
                                  const uint16_t* __restrict__ w_smooth = nullptr) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int nb = r >> 3;
    const int col8 = r & 7;
    const bool valid = (r < rows);

    __shared__ float s_max[128];
    __shared__ uint32_t s_sum[128];
    __shared__ float s_x[4096];
    __shared__ uint8_t s_q[4096];

    const int n_out_u4 = k128 * 8; // k128 * 2 halves * 4 k4-lanes

    if (!valid) {
        if (tid == 0) {
            x_scales[r] = 0.0f;
            x_sums[r] = uint32_t(n_in) * 128u;
        }
        const uint4 z = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        for (int idx = tid; idx < n_out_u4; idx += 128) {
            const int kt = idx >> 3;
            const int half = (idx >> 2) & 1;
            const int k4 = idx & 3;
            const int lane32 = (col8 << 2) | k4;
            const size_t dst = (((size_t(nb) * size_t(k128) + size_t(kt)) * 2u + size_t(half)) * 32u) + size_t(lane32);
            x_tiles[dst] = z;
        }
        return;
    }

    if (n_in <= 4096) {
        const int per = n_in >> 7; // 2 for 256, 4 for 512, 16 for 2048, 32 for 4096
        const int base_i = tid * per;
        float amax = 0.0f;
        if constexpr (!FROM_Q81) {
            const float* rp = x_f32 + size_t(r) * size_t(n_in);
            const int total_v4 = n_in >> 2;
            const float4* rp4 = reinterpret_cast<const float4*>(rp);
            for (int v = tid; v < total_v4; v += 128) {
                float4 f4 = rp4[v];
                const int g0 = v * 4;
                if (w_smooth) {
                    f4.x *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[g0 + 0]));
                    f4.y *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[g0 + 1]));
                    f4.z *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[g0 + 2]));
                    f4.w *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[g0 + 3]));
                }
                s_x[g0 + 0] = f4.x; s_x[g0 + 1] = f4.y;
                s_x[g0 + 2] = f4.z; s_x[g0 + 3] = f4.w;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f4.z), fabsf(f4.w))));
            }
        } else {
            const auto* blks = reinterpret_cast<const U4Q81Block*>(x_q8) + size_t(r) * size_t(n_in >> 5);
            for (int i = 0; i < per; ++i) {
                const int gi = base_i + i;
                const U4Q81Block& blk = blks[gi >> 5];
                const float val = float(blk.qs[gi & 31]) * __low2float(blk.ds);
                s_x[base_i + i] = val;
                amax = fmaxf(amax, fabsf(val));
            }
        }
        s_max[tid] = amax;
        __syncthreads();

        // 2-step 8x16 reduction -> only 2 barriers instead of 7!
        if (tid < 8) {
            float m = s_max[tid * 16];
#pragma unroll
            for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
            s_max[tid] = m;
        }
        __syncthreads();
        float row_amax = s_max[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) row_amax = fmaxf(row_amax, s_max[i]);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (scale > 0.0f) ? (127.0f / row_amax) : 0.0f;

        uint32_t lsum = 0u;
        if (scale > 0.0f) {
            for (int i = 0; i < per; ++i) {
                int q = __float2int_rn(s_x[base_i + i] * inv);
                q = max(-127, min(127, q));
                const uint8_t u = uint8_t(q + 128);
                s_q[base_i + i] = u;
                lsum += uint32_t(u);
            }
        } else {
            for (int i = 0; i < per; ++i) s_q[base_i + i] = 128u;
            lsum = uint32_t(per) * 128u;
        }
        s_sum[tid] = lsum;
        __syncthreads();

        if (tid < 8) {
            uint32_t acc = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) acc += s_sum[tid * 16 + i];
            s_sum[tid] = acc;
        }
        for (int idx = tid; idx < n_out_u4; idx += 128) {
            const int kt = idx >> 3;
            const int half = (idx >> 2) & 1;
            const int k4 = idx & 3;
            const uint8_t* src = &s_q[kt * 128 + half * 64 + k4 * 4];
            uint4 out_u4;
            out_u4.x = *reinterpret_cast<const uint32_t*>(src + 0);
            out_u4.y = *reinterpret_cast<const uint32_t*>(src + 16);
            out_u4.z = *reinterpret_cast<const uint32_t*>(src + 32);
            out_u4.w = *reinterpret_cast<const uint32_t*>(src + 48);
            const int lane32 = (col8 << 2) | k4;
            const size_t dst = (((size_t(nb) * size_t(k128) + size_t(kt)) * 2u + size_t(half)) * 32u) + size_t(lane32);
            x_tiles[dst] = out_u4;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t total = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) total += s_sum[i];
            x_scales[r] = scale;
            x_sums[r] = total;
        }
        return;
    }

    // Fallback for K > 4096 (streaming 2-pass; supports SmoothQuant w_smooth for hc_*_down K=8192!)
    float amax = 0.0f;
    if constexpr (!FROM_Q81) {
        const float* rp = x_f32 + size_t(r) * size_t(n_in);
        for (int i = tid; i < n_in; i += 128) {
            float v = rp[i];
            if (w_smooth) v *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[i]));
            amax = fmaxf(amax, fabsf(v));
        }
    } else {
        const auto* blks = reinterpret_cast<const U4Q81Block*>(x_q8) + size_t(r) * size_t(n_in >> 5);
        for (int i = tid; i < n_in; i += 128) {
            const U4Q81Block& blk = blks[i >> 5];
            float v = float(blk.qs[i & 31]) * __low2float(blk.ds);
            if (w_smooth) v *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[i]));
            amax = fmaxf(amax, fabsf(v));
        }
    }
    s_max[tid] = amax;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        __syncthreads();
    }
    const float row_amax = s_max[0];
    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (scale > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    for (int idx = tid; idx < n_out_u4; idx += 128) {
        const int kt = idx >> 3;
        const int half = (idx >> 2) & 1;
        const int k4 = idx & 3;
        const int base_k = kt * 128 + half * 64 + k4 * 4;
        uint32_t ws[4];
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint32_t pack = 0u;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int gi = base_k + st * 16 + bi;
                uint32_t u = 128u;
                if (scale > 0.0f) {
                    float val = 0.0f;
                    if constexpr (!FROM_Q81) val = x_f32[size_t(r) * size_t(n_in) + size_t(gi)];
                    else {
                        const auto& blk = reinterpret_cast<const U4Q81Block*>(x_q8)[size_t(r) * size_t(n_in >> 5) + size_t(gi >> 5)];
                        val = float(blk.qs[gi & 31]) * __low2float(blk.ds);
                    }
                    if (w_smooth) val *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[gi]));
                    int q = __float2int_rn(val * inv);
                    q = max(-127, min(127, q));
                    u = uint32_t(q + 128);
                }
                pack |= (u << (8 * bi));
                lsum += u;
            }
            ws[st] = pack;
        }
        const int lane32 = (col8 << 2) | k4;
        const size_t dst = (((size_t(nb) * size_t(k128) + size_t(kt)) * 2u + size_t(half)) * 32u) + size_t(lane32);
        x_tiles[dst] = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    }
    s_sum[tid] = lsum;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        x_scales[r] = scale;
        x_sums[r] = s_sum[0];
    }
}

// (Wave F: compact row-major U8 quantization unified into imma_quant_compact_u8 in imma_repack.hip!)

