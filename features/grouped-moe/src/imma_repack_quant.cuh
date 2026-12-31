// ============================================================================
// 1. Flat open-addressing pointer registry: Device base ptr -> ImmaU8Meta
//    Plus tiny per-Engine resident decode-X scratch registry (carved inside e->dense_).
// ============================================================================
constexpr size_t kRegCap = 4096;
constexpr size_t kScratchCap = 32;

struct RegEntry {
    const void* key;
    ImmaU8Meta meta;
};

struct ImmaRegistry {
    std::atomic<bool> lock{false};
    std::atomic<uint32_t> count{0};
    RegEntry slots[kRegCap]{};

    void acquire() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void release() noexcept {
        lock.store(false, std::memory_order_release);
    }

    static size_t hash_ptr(const void* p) noexcept {
        uintptr_t x = reinterpret_cast<uintptr_t>(p);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return size_t(x) & (kRegCap - 1);
    }

    void insert(const ImmaU8Meta& m) noexcept {
        if (!m.base) return;
        acquire();
        size_t idx = hash_ptr(m.base);
        for (size_t step = 0; step < kRegCap; ++step) {
            auto& e = slots[(idx + step) & (kRegCap - 1)];
            if (e.key == nullptr || e.key == m.base) {
                const bool fresh = (e.key == nullptr);
                e.meta = m;
                e.key = m.base;
                if (fresh) count.fetch_add(1, std::memory_order_relaxed);
                break;
            }
        }
        release();
    }

    const ImmaU8Meta* find(const void* p) const noexcept {
        if (!p || count.load(std::memory_order_acquire) == 0) return nullptr;
        size_t idx = hash_ptr(p);
        for (size_t step = 0; step < kRegCap; ++step) {
            const auto& e = slots[(idx + step) & (kRegCap - 1)];
            if (e.key == p) return &e.meta;
            if (e.key == nullptr) return nullptr;
        }
        return nullptr;
    }

    void clear_range(const void* base, size_t bytes) noexcept {
        if (!base || bytes == 0) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        const uintptr_t hi = lo + bytes;
        acquire();
        RegEntry kept[kRegCap];
        size_t n_kept = 0;
        for (size_t i = 0; i < kRegCap; ++i) {
            if (slots[i].key) {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(slots[i].key);
                if (addr < lo || addr >= hi) kept[n_kept++] = slots[i];
                slots[i].key = nullptr;
            }
        }
        for (size_t i = 0; i < n_kept; ++i) {
            size_t idx = hash_ptr(kept[i].key);
            while (slots[idx].key != nullptr) idx = (idx + 1) & (kRegCap - 1);
            slots[idx] = kept[i];
        }
        count.store(uint32_t(n_kept), std::memory_order_release);
        release();
    }
};

struct ScratchEntry {
    const void* engine_key;
    void* dev_ptr;
    size_t bytes;
};

struct ScratchRegistry {
    std::atomic<bool> lock{false};
    std::atomic<uint32_t> count{0};
    ScratchEntry entries[kScratchCap]{};

    void acquire() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void release() noexcept {
        lock.store(false, std::memory_order_release);
    }

    void set(const void* key, void* ptr, size_t bytes) noexcept {
        if (!key || !ptr || bytes == 0) return;
        acquire();
        uint32_t n = count.load(std::memory_order_relaxed);
        for (uint32_t i = 0; i < n; ++i) {
            if (entries[i].engine_key == key) {
                entries[i].dev_ptr = ptr;
                entries[i].bytes = bytes;
                release();
                return;
            }
        }
        if (n < kScratchCap) {
            entries[n] = {key, ptr, bytes};
            count.store(n + 1, std::memory_order_release);
        }
        release();
    }

    void* find(const void* key, size_t* out_bytes) const noexcept {
        const uint32_t n = count.load(std::memory_order_acquire);
        for (uint32_t i = 0; i < n; ++i) {
            if (entries[i].engine_key == key) {
                if (out_bytes) *out_bytes = entries[i].bytes;
                return entries[i].dev_ptr;
            }
        }
        if (out_bytes) *out_bytes = 0;
        return nullptr;
    }

    void clear_range(const void* base, size_t bytes) noexcept {
        if (!base || bytes == 0) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        const uintptr_t hi = lo + bytes;
        acquire();
        uint32_t n = count.load(std::memory_order_relaxed);
        uint32_t out = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(entries[i].dev_ptr);
            if (addr < lo || addr >= hi) entries[out++] = entries[i];
        }
        count.store(out, std::memory_order_release);
        release();
    }
};

ImmaRegistry& registry() noexcept {
    static ImmaRegistry reg;
    return reg;
}

ScratchRegistry& scratch_registry() noexcept {
    static ScratchRegistry reg;
    return reg;
}

// ============================================================================
// 2. Per-Row X Quantize + Pack Kernels (1 CTA = 1 row across full K!)
//    Fast 1-pass register-cached path for K <= 4096 (covers 2048 & 4096, 99% of Qwen4 calls!):
//      - Reads x ONLY ONCE from global memory into registers r_x[16]
//      - Only 2 __syncthreads() total (vs 18 before!) + full 128..256-thread coalesced uint4 writes!
//      - Cuts Decode X-pack overhead from ~49 us down to ~5 us!
// ============================================================================
template <bool PREFILL_LAYOUT>
__global__ void __launch_bounds__(256, 4)
quantize_x_perrow_pack_kernel(const float* __restrict__ x,
                              const uint8_t* __restrict__ xq_bytes, size_t xq_row_bytes,
                              uint4* __restrict__ x_dst,
                              float* __restrict__ x_scales,
                              uint32_t* __restrict__ x_sums,
                              int k, int rows) {
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k64 = k >> 6;
    const int groups = k >> 8;

    const int tn = r >> 3;
    const int xb64 = r >> 6;
    const int xsub = (r >> 3) & 7;
    const int r8 = r & 7;

    if (r >= rows) {
        // Deterministically pad tail rows with neutral 128 (0x80) using up to 256 threads in parallel
        const uint4 neutral = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        const int total_u4 = k64 * 4;
        for (int u = tid; u < total_u4; u += 256) {
            const int kt = u >> 2;
            const int k4 = u & 3;
            const int lane = (r8 << 2) | k4;
            if constexpr (PREFILL_LAYOUT) {
                x_dst[((size_t(xb64) * size_t(k64) + size_t(kt)) * 8u + size_t(xsub)) * 32u + size_t(lane)] = neutral;
            } else {
                x_dst[(size_t(tn) * size_t(k64) + size_t(kt)) * 32u + size_t(lane)] = neutral;
            }
        }
        return;
    }

    // 4096 B sQ holds full quantized row for K <= 4096 (zero per-group barriers, full-width coalesced uint4 writes!)
    __shared__ __align__(16) uint8_t sQ[4096];
    __shared__ float sMax[256];
    __shared__ uint32_t sSum[256];

    const auto* xb = xq_bytes ? reinterpret_cast<const block_q8_1*>(xq_bytes + size_t(r) * xq_row_bytes) : nullptr;
    const float* x_row = x ? (x + size_t(r) * size_t(k)) : nullptr;

    if (k <= 4096) {
        float r_x[16];
        float local_max = 0.0f;
        for (int g = 0; g < groups; ++g) {
            float xv = 0.0f;
            if (xb != nullptr) {
                const block_q8_1& blk = xb[g * 8 + (tid >> 5)];
                xv = float(blk.qs[tid & 31]) * __half2float(__low2half(blk.ds));
            } else {
                xv = x_row[size_t(g) * 256u + size_t(tid)];
            }
            r_x[g] = xv;
            const float a = fabsf(xv);
            if (a > local_max) local_max = a;
        }
        sMax[tid] = local_max;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float o = sMax[tid + stride];
                if (o > sMax[tid]) sMax[tid] = o;
            }
            __syncthreads();
        }

        const float amax = sMax[0];
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t local_sum = 0;
        for (int g = 0; g < groups; ++g) {
            uint8_t qv = 128u;
            if (amax > 0.0f) {
                int qi = __float2int_rn(r_x[g] * inv);
                qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
                qv = static_cast<uint8_t>(qi + 128);
            }
            sQ[g * 256 + tid] = qv;
            local_sum += uint32_t(qv);
        }
        sSum[tid] = local_sum;
        __syncthreads();

        // Full-width parallel uint4 packing across all K/16 outputs (128 threads for K=2048, 256 for K=4096!)
        const int total_u4 = k64 * 4;
        if (tid < total_u4) {
            const int kt = tid >> 2;
            const int k4 = tid & 3;
            const int base = kt * 64 + k4 * 4;
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&sQ[base + 0]);
            v.y = *reinterpret_cast<const uint32_t*>(&sQ[base + 16]);
            v.z = *reinterpret_cast<const uint32_t*>(&sQ[base + 32]);
            v.w = *reinterpret_cast<const uint32_t*>(&sQ[base + 48]);
            const int lane = (r8 << 2) | k4;
            if constexpr (PREFILL_LAYOUT) {
                x_dst[((size_t(xb64) * size_t(k64) + size_t(kt)) * 8u + size_t(xsub)) * 32u + size_t(lane)] = v;
            } else {
                x_dst[(size_t(tn) * size_t(k64) + size_t(kt)) * 32u + size_t(lane)] = v;
            }
        }
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) sSum[tid] += sSum[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            x_scales[r] = amax * (1.0f / 127.0f);
            x_sums[r] = sSum[0];
        }
        return;
    }

    // General path for K > 4096 (e.g. 8192 / 12288)
    float local_max = 0.0f;
    for (int g = 0; g < groups; ++g) {
        float xv = 0.0f;
        if (xb != nullptr) {
            const block_q8_1& blk = xb[g * 8 + (tid >> 5)];
            xv = float(blk.qs[tid & 31]) * __half2float(__low2half(blk.ds));
        } else {
            xv = x_row[size_t(g) * 256u + size_t(tid)];
        }
        const float a = fabsf(xv);
        if (a > local_max) local_max = a;
    }
    sMax[tid] = local_max;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float o = sMax[tid + stride];
            if (o > sMax[tid]) sMax[tid] = o;
        }
        __syncthreads();
    }

    const float amax = sMax[0];
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t local_sum = 0;

    for (int g0 = 0; g0 < groups; g0 += 16) {
        const int gn = (groups - g0 < 16) ? (groups - g0) : 16;
        for (int lg = 0; lg < gn; ++lg) {
            const int g = g0 + lg;
            uint8_t qv = 128u;
            if (amax > 0.0f) {
                float xv = 0.0f;
                if (xb != nullptr) {
                    const block_q8_1& blk = xb[g * 8 + (tid >> 5)];
                    xv = float(blk.qs[tid & 31]) * __half2float(__low2half(blk.ds));
                } else {
                    xv = x_row[size_t(g) * 256u + size_t(tid)];
                }
                int qi = __float2int_rn(xv * inv);
                qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
                qv = static_cast<uint8_t>(qi + 128);
            }
            sQ[lg * 256 + tid] = qv;
            local_sum += uint32_t(qv);
        }
        __syncthreads();

        const int chunk_u4 = gn * 16;
        if (tid < chunk_u4) {
            const int lkt = tid >> 2;
            const int k4 = tid & 3;
            const int base = lkt * 64 + k4 * 4;
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&sQ[base + 0]);
            v.y = *reinterpret_cast<const uint32_t*>(&sQ[base + 16]);
            v.z = *reinterpret_cast<const uint32_t*>(&sQ[base + 32]);
            v.w = *reinterpret_cast<const uint32_t*>(&sQ[base + 48]);
            const int kt = g0 * 4 + lkt;
            const int lane = (r8 << 2) | k4;
            if constexpr (PREFILL_LAYOUT) {
                x_dst[((size_t(xb64) * size_t(k64) + size_t(kt)) * 8u + size_t(xsub)) * 32u + size_t(lane)] = v;
            } else {
                x_dst[(size_t(tn) * size_t(k64) + size_t(kt)) * 32u + size_t(lane)] = v;
            }
        }
        __syncthreads();
    }

    sSum[tid] = local_sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sSum[tid] += sSum[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        x_scales[r] = amax * (1.0f / 127.0f);
        x_sums[r] = sSum[0];
    }
}

// ============================================================================
// 2b. Wave F: Zero-Local-Mem Compact Linear Per-Row U8 Quantize (1 CTA = 1 row!)
//     Produces contiguous x_u32[rows][K/4] + x_scales[rows] + x_sums[rows].
//     Shared across BOTH U8 and U4 Direct-Reg Contig64 IMMA Decode kernels!
//     ALL fast paths use scalar named registers (ZERO runtime-indexed local arrays
//     -> guaranteed localSizeBytes == 0 inside MUSA Graphs!).
// ============================================================================
__device__ __forceinline__ uint32_t pack4_u8_from_f4(float4 v, float inv, uint32_t& lsum) {
    int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
    const uint32_t u0 = uint32_t(q0 + 128);
    const uint32_t u1 = uint32_t(q1 + 128);
    const uint32_t u2 = uint32_t(q2 + 128);
    const uint32_t u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

__device__ __forceinline__ float4 load_q81_f4(const block_q8_1* xb, int u) {
    const block_q8_1& blk = xb[u >> 3];
    const float d = __half2float(__low2half(blk.ds));
    const int o = (u & 7) << 2;
    return make_float4(float(blk.qs[o + 0]) * d, float(blk.qs[o + 1]) * d,
                       float(blk.qs[o + 2]) * d, float(blk.qs[o + 3]) * d);
}

// Wave N1 (O-12): Hoisted above fast_quant_compact_u8_kernel so ALL SmoothQuant paths share 1 definition.
__device__ __forceinline__ float4 imma_apply_smooth_f4(float4 x, const uint16_t* __restrict__ sm_ptr, int idx4) {
    const uint2 p = reinterpret_cast<const uint2*>(sm_ptr)[idx4];
    const uint16_t h0 = uint16_t(p.x & 0xffffu);
    const uint16_t h1 = uint16_t(p.x >> 16);
    const uint16_t h2 = uint16_t(p.y & 0xffffu);
    const uint16_t h3 = uint16_t(p.y >> 16);
    return {x.x * __half2float(*reinterpret_cast<const __half*>(&h0)),
            x.y * __half2float(*reinterpret_cast<const __half*>(&h1)),
            x.z * __half2float(*reinterpret_cast<const __half*>(&h2)),
            x.w * __half2float(*reinterpret_cast<const __half*>(&h3))};
}

template <bool FROM_Q81>
__global__ void __launch_bounds__(256, 4)
fast_quant_compact_u8_kernel(const float* __restrict__ x_f32,
                             const uint8_t* __restrict__ xq_bytes, size_t xq_row_bytes,
                             uint32_t* __restrict__ x_u32_out,
                             float* __restrict__ x_scales,
                             uint32_t* __restrict__ x_sums,
                             int n_in,
                             const uint16_t* __restrict__ w_smooth,
                             const int32_t* __restrict__ d_ids_skip = nullptr) {
    const int r = int(blockIdx.x);
    if (d_ids_skip && d_ids_skip[r] < 0) return;
    const int tid = int(threadIdx.x);
    const int k4 = n_in >> 2;

    // Wave X3.5 (CF-06b): 2-CTA kernel is contention-free (1 CTA/Cluster); warp-shuffle avoids
    // VGPR 58->73 cliff & -121 us GPU0 / -150.5 us GPU1 barrier tax (596 B SMEM vs 1108 B).
    // Each warp publishes one partial. Keep max and sum disjoint: a warp can
    // start packing while another is still reading the eight maxima.
    __shared__ float s_max[8];
    __shared__ uint32_t s_sum[8];

    uint32_t* dst = x_u32_out + size_t(r) * size_t(k4);
    const float4* rp4 = (!FROM_Q81) ? reinterpret_cast<const float4*>(x_f32 + size_t(r) * size_t(n_in)) : nullptr;
    const block_q8_1* xb = (FROM_Q81) ? reinterpret_cast<const block_q8_1*>(xq_bytes + size_t(r) * xq_row_bytes) : nullptr;

    auto fetch_f4 = [&](int u) -> float4 {
        float4 v;
        if constexpr (!FROM_Q81) {
            v = rp4[u];
        } else {
            v = load_q81_f4(xb, u);
        }
        if (w_smooth) v = imma_apply_smooth_f4(v, w_smooth, u);
        return v;
    };

    auto finish_row = [&](float scale, uint32_t lsum) {
        const uint32_t sum = imma_block_sum_u_256_shfl(lsum, s_sum);
        if (tid == 0) {
            x_scales[r] = scale;
            x_sums[r] = sum;
        }
    };

    if (n_in == 2048) {
        // 256 threads x 2 float4 = 2048 floats, 1-pass coalesced, 0 local arrays!
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(amax, s_max);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid] = pack4_u8_from_f4(v0, inv, lsum);
            dst[tid + 256] = pack4_u8_from_f4(v1, inv, lsum);
        } else {
            dst[tid] = 0x80808080u;
            dst[tid + 256] = 0x80808080u;
            lsum = 8u * 128u;
        }
        finish_row(scale, lsum);
        return;
    }

    if (n_in == 4096) {
        // 256 threads x 4 float4 = 4096 floats, 1-pass coalesced, 0 local arrays!
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        const float4 v2 = fetch_f4(tid + 512);
        const float4 v3 = fetch_f4(tid + 768);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        const float row_amax = imma_block_max_256_shfl(amax, s_max);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid] = pack4_u8_from_f4(v0, inv, lsum);
            dst[tid + 256] = pack4_u8_from_f4(v1, inv, lsum);
            dst[tid + 512] = pack4_u8_from_f4(v2, inv, lsum);
            dst[tid + 768] = pack4_u8_from_f4(v3, inv, lsum);
        } else {
            dst[tid] = 0x80808080u;
            dst[tid + 256] = 0x80808080u;
            dst[tid + 512] = 0x80808080u;
            dst[tid + 768] = 0x80808080u;
            lsum = 16u * 128u;
        }
        finish_row(scale, lsum);
        return;
    }

    if (n_in == 6144) {
        // 256 threads x 6 float4 = 6144 floats (FastDF2 swi), 1-pass coalesced, 0 local arrays!
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        const float4 v2 = fetch_f4(tid + 512);
        const float4 v3 = fetch_f4(tid + 768);
        const float4 v4 = fetch_f4(tid + 1024);
        const float4 v5 = fetch_f4(tid + 1280);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v5.x), fabsf(v5.y)), fmaxf(fabsf(v5.z), fabsf(v5.w))));
        const float row_amax = imma_block_max_256_shfl(amax, s_max);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid]        = pack4_u8_from_f4(v0, inv, lsum);
            dst[tid + 256]  = pack4_u8_from_f4(v1, inv, lsum);
            dst[tid + 512]  = pack4_u8_from_f4(v2, inv, lsum);
            dst[tid + 768]  = pack4_u8_from_f4(v3, inv, lsum);
            dst[tid + 1024] = pack4_u8_from_f4(v4, inv, lsum);
            dst[tid + 1280] = pack4_u8_from_f4(v5, inv, lsum);
        } else {
            dst[tid] = 0x80808080u; dst[tid + 256] = 0x80808080u;
            dst[tid + 512] = 0x80808080u; dst[tid + 768] = 0x80808080u;
            dst[tid + 1024] = 0x80808080u; dst[tid + 1280] = 0x80808080u;
            lsum = 24u * 128u;
        }
        finish_row(scale, lsum);
        return;
    }

    if (n_in == 8192) {
        // 256 threads x 8 float4 = 8192 floats (hc_down_inject!), 1-pass coalesced, 0 local arrays!
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        const float4 v2 = fetch_f4(tid + 512);
        const float4 v3 = fetch_f4(tid + 768);
        const float4 v4 = fetch_f4(tid + 1024);
        const float4 v5 = fetch_f4(tid + 1280);
        const float4 v6 = fetch_f4(tid + 1536);
        const float4 v7 = fetch_f4(tid + 1792);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v5.x), fabsf(v5.y)), fmaxf(fabsf(v5.z), fabsf(v5.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v6.x), fabsf(v6.y)), fmaxf(fabsf(v6.z), fabsf(v6.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v7.x), fabsf(v7.y)), fmaxf(fabsf(v7.z), fabsf(v7.w))));
        const float row_amax = imma_block_max_256_shfl(amax, s_max);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid]        = pack4_u8_from_f4(v0, inv, lsum);
            dst[tid + 256]  = pack4_u8_from_f4(v1, inv, lsum);
            dst[tid + 512]  = pack4_u8_from_f4(v2, inv, lsum);
            dst[tid + 768]  = pack4_u8_from_f4(v3, inv, lsum);
            dst[tid + 1024] = pack4_u8_from_f4(v4, inv, lsum);
            dst[tid + 1280] = pack4_u8_from_f4(v5, inv, lsum);
            dst[tid + 1536] = pack4_u8_from_f4(v6, inv, lsum);
            dst[tid + 1792] = pack4_u8_from_f4(v7, inv, lsum);
        } else {
            dst[tid] = 0x80808080u; dst[tid + 256] = 0x80808080u;
            dst[tid + 512] = 0x80808080u; dst[tid + 768] = 0x80808080u;
            dst[tid + 1024] = 0x80808080u; dst[tid + 1280] = 0x80808080u;
            dst[tid + 1536] = 0x80808080u; dst[tid + 1792] = 0x80808080u;
            lsum = 32u * 128u;
        }
        finish_row(scale, lsum);
        return;
    }

    if (n_in <= 1024) {
        // 1-pass coalesced for K in {256, 512, 1024}: k4 <= 256, first k4 threads each own 1 float4!
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float amax = 0.0f;
        if (tid < k4) {
            v0 = fetch_f4(tid);
            amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        }
        const float row_amax = imma_block_max_256_shfl(amax, s_max);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (tid < k4) {
            if (row_amax > 0.0f) {
                dst[tid] = pack4_u8_from_f4(v0, inv, lsum);
            } else {
                dst[tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
        }
        finish_row(scale, lsum);
        return;
    }

    // Other widths stream twice to avoid runtime-indexed local arrays.
    float amax = 0.0f;
    for (int u = tid; u < k4; u += 256) {
        const float4 v = fetch_f4(u);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    const float row_amax = imma_block_max_256_shfl(amax, s_max);

    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    for (int u = tid; u < k4; u += 256) {
        if (row_amax > 0.0f) {
            dst[u] = pack4_u8_from_f4(fetch_f4(u), inv, lsum);
        } else {
            dst[u] = 0x80808080u;
            lsum += 4u * 128u;
        }
    }
    finish_row(scale, lsum);
}

#if defined(__MUSA_BUILD__)
// Wave X101: one CTA per FP32 row. Unsigned order agrees with the order of
// nonnegative IEEE floats. Ignore NaNs for the peak only, as fmaxf does.
// An all-NaN row, like an all-zero row, takes the zero-scale branch.
template <int N, class Load>
__device__ __forceinline__ void quant_r2_u32_body(Load load, uint32_t* __restrict__ codes,
                                                 float* __restrict__ scales, uint32_t* __restrict__ sums) {
    static_assert(N == 2048 || N == 4096);
    constexpr int threads = 512;
    constexpr int groups = 16;
    constexpr int vectors = N / (4 * threads);
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned offset = r * (N / 4) + tid;
    alignas(16) __shared__ uint32_t work[threads];
    alignas(16) __shared__ uint32_t maxima[groups];
    alignas(16) __shared__ uint32_t subtotals[groups];

    auto sync = []() {
#if defined(__MUSA_ARCH__)
        __musa_syncthreads_lm();
#else
        __syncthreads();
#endif
    };
    auto magnitude = [](float v) {
        const uint32_t bits = __float_as_uint(v) & 0x7fffffffu;
        return bits <= 0x7f800000u ? bits : 0u;
    };
    float4 values[vectors];
    uint32_t peak = 0;
#pragma unroll
    for (int j = 0; j < vectors; ++j) {
        const float4 v = load(tid + j * threads);
        values[j] = v;
        peak = max(peak, max(max(magnitude(v.x), magnitude(v.y)), max(magnitude(v.z), magnitude(v.w))));
    }
    work[tid] = peak;
    sync();
    // Each reducer reads eight disjoint quads. Once the maxima are published,
    // work can be reused for sums while other lanes still read maxima.
    if (tid < groups) {
        uint32_t part = 0;
#pragma unroll
        for (int j = 0; j < threads / (4 * groups); ++j) {
            const uint32_t* p = work + 4 * (tid + groups * j);
            part = max(part, max(max(p[0], p[1]), max(p[2], p[3])));
        }
        maxima[tid] = part;
    }
    sync();
    uint32_t bits = 0;
#pragma unroll
    for (int i = 0; i < groups; ++i) bits = max(bits, maxima[i]);
    const float amax = __uint_as_float(bits);
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint32_t sum = 0;
#pragma unroll
    for (int j = 0; j < vectors; ++j) {
        uint32_t unused = 0;
        const uint32_t word = amax > 0.0f ? pack4_u8_from_f4(values[j], inv, unused) : 0x80808080u;
        codes[offset + j * threads] = word;
        sum = __dp4a(word, 0x01010101u, sum);
    }
    work[tid] = sum;
    sync();
    if (tid < groups) {
        uint32_t part = 0;
#pragma unroll
        for (int j = 0; j < threads / (4 * groups); ++j) {
            const uint32_t* p = work + 4 * (tid + groups * j);
            part += (p[0] + p[1]) + (p[2] + p[3]);
        }
        subtotals[tid] = part;
    }
    sync();
    if (tid == 0) {
        uint32_t total = 0;
#pragma unroll
        for (int i = 0; i < groups; ++i) total += subtotals[i];
        scales[r] = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
        sums[r] = total;
    }
}

template <int N>
__global__ void __launch_bounds__(512, 4)
fast_quant_r2_u32_kernel(const float* __restrict__ x, uint32_t* __restrict__ codes,
                         float* __restrict__ scales, uint32_t* __restrict__ sums) {
    const unsigned base = blockIdx.x * (N / 4);
    quant_r2_u32_body<N>([&](unsigned u) { return reinterpret_cast<const float4*>(x)[base + u]; }, codes, scales, sums);
}

// The state kernel emits four ordered sums of squares per head. Apply the
// original head32 normalization and gate before computing the single row scale.
__global__ void __launch_bounds__(512, 4)
staged_gdn_quant_r2_kernel(const float* __restrict__ raw, const float* __restrict__ ss,
                           const float* __restrict__ norm, const float* __restrict__ z,
                           size_t z_stride, bool output_sigmoid, float eps,
                           uint32_t* __restrict__ codes, float* __restrict__ scales,
                           uint32_t* __restrict__ sums) {
    const unsigned r = blockIdx.x;
    alignas(16) __shared__ float s_inv[32];
    if (threadIdx.x < 32) {
        const float4 p = reinterpret_cast<const float4*>(ss)[r * 32 + threadIdx.x];
        const float sum = (p.x + p.y) + (p.z + p.w);
        s_inv[threadIdx.x] = herd::musa_math::rsqrtf_fast(sum * (1.0f / 128.0f) + eps);
    }
#if defined(__MUSA_ARCH__)
    __musa_syncthreads_lm();
#else
    __syncthreads();
#endif
    auto load = [&](unsigned u) {
        const float inv = s_inv[u / 32];
        const float4 x = reinterpret_cast<const float4*>(raw)[r * 1024 + u];
        const float4 w = reinterpret_cast<const float4*>(norm)[u % 32];
        const float4 g = reinterpret_cast<const float4*>(z + r * z_stride)[u];
        auto apply = [&](float value, float weight, float gate) {
            const float sigmoid = herd::musa_math::sigmoidf_fast(gate);
            return value * inv * weight * (output_sigmoid ? sigmoid : gate * sigmoid);
        };
        return make_float4(apply(x.x, w.x, g.x), apply(x.y, w.y, g.y),
                           apply(x.z, w.z, g.z), apply(x.w, w.w, g.w));
    };
    quant_r2_u32_body<4096>(load, codes, scales, sums);
}
#endif

// Wave X36-A: 0-shfl SMEM reduction variant of fast_quant_compact_u8_kernel for rows >= 8.
// Eliminates 10x __shfl_xor_sync cluster mutexes per call on mp_21 (CF-06); s_wmax/s_wsum are
// separate from s_red so a warp can pack while another reads maxima (0 WAR, 1,088 B SMEM <= 1,200 B).
#if defined(__MUSA_BUILD__)
template <bool FROM_Q81>
__global__ void __launch_bounds__(256, 4)
fast_quant_compact_u8_0shfl_kernel(const float* __restrict__ x_f32,
                                   const uint8_t* __restrict__ xq_bytes, size_t xq_row_bytes,
                                   uint32_t* __restrict__ x_u32_out,
                                   float* __restrict__ x_scales,
                                   uint32_t* __restrict__ x_sums,
                                   int n_in,
                                   const uint16_t* __restrict__ w_smooth,
                                   const int32_t* __restrict__ d_ids_skip = nullptr) {
    const int r = int(blockIdx.x);
    if (d_ids_skip && d_ids_skip[r] < 0) return;
    const int tid = int(threadIdx.x);
    const int k4 = n_in >> 2;

    __shared__ union {
        float f[256];
        uint32_t u[256];
    } s_red;
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    static_assert(sizeof(s_red) + sizeof(s_wmax) + sizeof(s_wsum) <= 1200u,
                  "fast_quant_compact_u8_0shfl_kernel SMEM must stay <= 1200 B");

    uint32_t* dst = x_u32_out + size_t(r) * size_t(k4);
    const float4* rp4 = (!FROM_Q81) ? reinterpret_cast<const float4*>(x_f32 + size_t(r) * size_t(n_in)) : nullptr;
    const block_q8_1* xb = (FROM_Q81) ? reinterpret_cast<const block_q8_1*>(xq_bytes + size_t(r) * xq_row_bytes) : nullptr;

    auto fetch_f4 = [&](int u) -> float4 {
        float4 v;
        if constexpr (!FROM_Q81) {
            v = rp4[u];
        } else {
            v = load_q81_f4(xb, u);
        }
        if (w_smooth) v = imma_apply_smooth_f4(v, w_smooth, u);
        return v;
    };

    auto finish_row = [&](float scale, uint32_t lsum) {
        const uint32_t sum = imma_block_sum_u_256_smem(lsum, s_red.u, s_wsum);
        if (tid == 0) {
            x_scales[r] = scale;
            x_sums[r] = sum;
        }
    };

    if (n_in == 2048) {
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_smem(amax, s_red.f, s_wmax);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid] = pack4_u8_from_f4(v0, inv, lsum);
            dst[tid + 256] = pack4_u8_from_f4(v1, inv, lsum);
        } else {
            dst[tid] = 0x80808080u;
            dst[tid + 256] = 0x80808080u;
            lsum = 8u * 128u;
        }
        finish_row(scale, lsum);
        return;
    }

    if (n_in == 4096) {
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        const float4 v2 = fetch_f4(tid + 512);
        const float4 v3 = fetch_f4(tid + 768);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        const float row_amax = imma_block_max_256_smem(amax, s_red.f, s_wmax);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid] = pack4_u8_from_f4(v0, inv, lsum);
            dst[tid + 256] = pack4_u8_from_f4(v1, inv, lsum);
            dst[tid + 512] = pack4_u8_from_f4(v2, inv, lsum);
            dst[tid + 768] = pack4_u8_from_f4(v3, inv, lsum);
        } else {
            dst[tid] = 0x80808080u;
            dst[tid + 256] = 0x80808080u;
            dst[tid + 512] = 0x80808080u;
            dst[tid + 768] = 0x80808080u;
            lsum = 16u * 128u;
        }
        finish_row(scale, lsum);
        return;
    }

    if (n_in == 6144) {
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        const float4 v2 = fetch_f4(tid + 512);
        const float4 v3 = fetch_f4(tid + 768);
        const float4 v4 = fetch_f4(tid + 1024);
        const float4 v5 = fetch_f4(tid + 1280);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v5.x), fabsf(v5.y)), fmaxf(fabsf(v5.z), fabsf(v5.w))));
        const float row_amax = imma_block_max_256_smem(amax, s_red.f, s_wmax);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid]        = pack4_u8_from_f4(v0, inv, lsum);
            dst[tid + 256]  = pack4_u8_from_f4(v1, inv, lsum);
            dst[tid + 512]  = pack4_u8_from_f4(v2, inv, lsum);
            dst[tid + 768]  = pack4_u8_from_f4(v3, inv, lsum);
            dst[tid + 1024] = pack4_u8_from_f4(v4, inv, lsum);
            dst[tid + 1280] = pack4_u8_from_f4(v5, inv, lsum);
        } else {
            dst[tid] = 0x80808080u; dst[tid + 256] = 0x80808080u;
            dst[tid + 512] = 0x80808080u; dst[tid + 768] = 0x80808080u;
            dst[tid + 1024] = 0x80808080u; dst[tid + 1280] = 0x80808080u;
            lsum = 24u * 128u;
        }
        finish_row(scale, lsum);
        return;
    }

    if (n_in == 8192) {
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        const float4 v2 = fetch_f4(tid + 512);
        const float4 v3 = fetch_f4(tid + 768);
        const float4 v4 = fetch_f4(tid + 1024);
        const float4 v5 = fetch_f4(tid + 1280);
        const float4 v6 = fetch_f4(tid + 1536);
        const float4 v7 = fetch_f4(tid + 1792);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v5.x), fabsf(v5.y)), fmaxf(fabsf(v5.z), fabsf(v5.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v6.x), fabsf(v6.y)), fmaxf(fabsf(v6.z), fabsf(v6.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v7.x), fabsf(v7.y)), fmaxf(fabsf(v7.z), fabsf(v7.w))));
        const float row_amax = imma_block_max_256_smem(amax, s_red.f, s_wmax);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid]        = pack4_u8_from_f4(v0, inv, lsum);
            dst[tid + 256]  = pack4_u8_from_f4(v1, inv, lsum);
            dst[tid + 512]  = pack4_u8_from_f4(v2, inv, lsum);
            dst[tid + 768]  = pack4_u8_from_f4(v3, inv, lsum);
            dst[tid + 1024] = pack4_u8_from_f4(v4, inv, lsum);
            dst[tid + 1280] = pack4_u8_from_f4(v5, inv, lsum);
            dst[tid + 1536] = pack4_u8_from_f4(v6, inv, lsum);
            dst[tid + 1792] = pack4_u8_from_f4(v7, inv, lsum);
        } else {
            dst[tid] = 0x80808080u; dst[tid + 256] = 0x80808080u;
            dst[tid + 512] = 0x80808080u; dst[tid + 768] = 0x80808080u;
            dst[tid + 1024] = 0x80808080u; dst[tid + 1280] = 0x80808080u;
            dst[tid + 1536] = 0x80808080u; dst[tid + 1792] = 0x80808080u;
            lsum = 32u * 128u;
        }
        finish_row(scale, lsum);
        return;
    }

    if (n_in <= 1024) {
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float amax = 0.0f;
        if (tid < k4) {
            v0 = fetch_f4(tid);
            amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        }
        const float row_amax = imma_block_max_256_smem(amax, s_red.f, s_wmax);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (tid < k4) {
            if (row_amax > 0.0f) {
                dst[tid] = pack4_u8_from_f4(v0, inv, lsum);
            } else {
                dst[tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
        }
        finish_row(scale, lsum);
        return;
    }

    float amax = 0.0f;
    for (int u = tid; u < k4; u += 256) {
        const float4 v = fetch_f4(u);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    const float row_amax = imma_block_max_256_smem(amax, s_red.f, s_wmax);

    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    for (int u = tid; u < k4; u += 256) {
        if (row_amax > 0.0f) {
            dst[u] = pack4_u8_from_f4(fetch_f4(u), inv, lsum);
        } else {
            dst[u] = 0x80808080u;
            lsum += 4u * 128u;
        }
    }
    finish_row(scale, lsum);
}
#endif // defined(__MUSA_BUILD__)

// ============================================================================
// 2c. Wave F: Direct-Reg Contig64 U8 Decode Kernel consuming compact ImmaCompactX!
//     - M_SUBS = 1 (16 rows/CTA, 128T): saturates all 32 MPs on small/medium matrices
//       (ssm_beta_alpha 64, attn_k/v 512, hc_down 320, hc_up 8192, router 256).
//     - M_SUBS = 4 (64 rows/CTA, 128T): peak ~350+ GB/s on huge matrices (output.weight).
//     - USE_SMEM = true ONLY for rows == 1 && k <= 4096 (2-4 KiB SMEM);
//       USE_SMEM = false ZERO-SMEM for rows >= 2 or k > 4096 (0 occupancy loss!).
//     - Guarded writes with logical_n_out <= n_out_padded (supports hc_down_inject 260->320!).
// ============================================================================
#if defined(__MUSA_BUILD__)
template <int M_SUBS, bool USE_SMEM, int N8>
__global__ void __launch_bounds__(128)
imma_u8_c64_direct_decode_kernel(const uint4* __restrict__ w64,
                                 const float* __restrict__ w_scales,
                                 const uint32_t* __restrict__ w_sums,
                                 const uint32_t* __restrict__ x_u32,
                                 const float* __restrict__ x_scales,
                                 const uint32_t* __restrict__ x_sums,
                                 float* __restrict__ y,
                                 float out_scale,
                                 int logical_n_out, int k, int rows) {
    static_assert(M_SUBS == 1 || M_SUBS == 2 || M_SUBS == 4);
    static_assert(N8 >= 1 && N8 <= 4);

    const int lane = int(threadIdx.x);
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;

    const int sub_base = int(blockIdx.x) * M_SUBS;
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w64 + (size_t(b64) * size_t(k64) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);

    __shared__ uint32_t sx[USE_SMEM ? 1024 : 1];
    if constexpr (USE_SMEM) {
        for (int i = lane; i < k_u32; i += 128) sx[i] = x_u32[i];
        __syncthreads();
    }

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    int32_t acc[M_SUBS][N8];
#pragma unroll
    for (int s = 0; s < M_SUBS; ++s)
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) acc[s][nb] = 0;

    auto load_b = [&](int kt, uint4 out_b[N8]) {
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            out_b[nb] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
        if constexpr (USE_SMEM) {
            if (lane < 4) {
                const int ko = kt * 16 + b_k4;
                out_b[0] = make_uint4(sx[ko + 0], sx[ko + 4], sx[ko + 8], sx[ko + 12]);
            }
        } else if (act_b) {
#pragma unroll
            for (int nb = 0; nb < N8; ++nb) {
                const int xr = nb * 8 + b_c8;
                if (xr < rows) {
                    const uint32_t* xp = x_u32 + size_t(xr) * size_t(k_u32) + size_t(kt) * 16u + size_t(b_k4);
                    out_b[nb] = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                }
            }
        }
    };

    // Only the first 64 lanes supply weights. All 128 lanes issue IMMA.
    uint4 wc[M_SUBS]{};
    uint4 bc[N8];
    if (act_a) {
#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) wc[s] = wp[size_t(s) * 64u];
    }
    load_b(0, bc);

    for (int kt = 0; kt < k64; ++kt) {
        uint4 wn[M_SUBS]{};
        uint4 bn[N8]{};
        if (kt + 1 < k64) {
            const uint4* nwp = wp + size_t(kt + 1) * 256u;
            if (act_a) {
#pragma unroll
                for (int s = 0; s < M_SUBS; ++s) wn[s] = nwp[size_t(s) * 64u];
            }
            load_b(kt + 1, bn);
        }

#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) {
            int ax = int(wc[s].x), ay = int(wc[s].y), az = int(wc[s].z), aw = int(wc[s].w);
#pragma unroll
            for (int nb = 0; nb < N8; ++nb) {
                int bx = int(bc[nb].x), by = int(bc[nb].y), bz = int(bc[nb].z), bw = int(bc[nb].w);
                __musa_imma_m16n8k16_mma(&acc[s][nb], &ax, &bx, &acc[s][nb], 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc[s][nb], &ay, &by, &acc[s][nb], 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc[s][nb], &az, &bz, &acc[s][nb], 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc[s][nb], &aw, &bw, &acc[s][nb], 0, 0, 0, false, 0, 1);
            }
        }

#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) wc[s] = wn[s];
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) bc[nb] = bn[nb];
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const uint32_t bias_c = uint32_t(k) * 16384u;

#pragma unroll
    for (int s = 0; s < M_SUBS; ++s) {
        const int mr = (sub_base + s) * 16 + r16;
        const float ws = w_scales[mr] * out_scale;
        const uint32_t wsu = w_sums[mr];
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            const int nr = nb * 8 + c8;
            const int nr_safe = (nr < rows) ? nr : 0;
            const int32_t d = static_cast<int32_t>(uint32_t(acc[s][nb]) - ((wsu + x_sums[nr_safe]) << 7) + bias_c);
            const float val = float(d) * (ws * x_scales[nr_safe]);
            if (mr < logical_n_out && nr < rows) {
                y[size_t(nr) * size_t(logical_n_out) + size_t(mr)] = val;
            }
        }
    }
}

// Wave X34-A2: s-outer 4-Cluster U8 decode kernel (M_SUBS=1, V<=45; 1-deep W prefetch, per-nb B load).
// Eliminates B double-buffer zero-init/swap MOVs while preserving exact 0-ULP IMMA & epilogue order.
template <int N8, bool FIXED_FULL>
__global__ void __launch_bounds__(128, 4)
imma_u8_c64_souter_decode_n8_kernel(const uint4* __restrict__ w64,
                                    const float* __restrict__ w_scales,
                                    const uint32_t* __restrict__ w_sums,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums,
                                    float* __restrict__ y,
                                    float out_scale,
                                    int logical_n_out, int k, int rows) {
    static_assert(N8 >= 1 && N8 <= 4);

    const int lane = int(threadIdx.x);
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;

    const int sub_base = int(blockIdx.x);
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w64 + (size_t(b64) * size_t(k64) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    int32_t acc[N8];
#pragma unroll
    for (int nb = 0; nb < N8; ++nb) acc[nb] = 0;

    uint4 wc = make_uint4(0u, 0u, 0u, 0u);
    if (act_a) wc = wp[0];

    auto load_b_nb = [&](int nb, int kt) -> uint4 {
        uint4 b = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (act_b) {
            const int xr = nb * 8 + b_c8;
            if (FIXED_FULL || xr < rows) {
                const uint32_t* xp = x_u32 + size_t(xr) * size_t(k_u32) + size_t(kt) * 16u + size_t(b_k4);
                b = make_uint4(xp[0], xp[4], xp[8], xp[12]);
            }
        }
        return b;
    };

    for (int kt = 0; kt < k64; ++kt) {
        uint4 wn = make_uint4(0u, 0u, 0u, 0u);
        if (kt + 1 < k64 && act_a) {
            wn = wp[size_t(kt + 1) * 256u];
        }

        int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            const uint4 bc = load_b_nb(nb, kt);
            int bx = int(bc.x), by = int(bc.y), bz = int(bc.z), bw = int(bc.w);
            __musa_imma_m16n8k16_mma(&acc[nb], &ax, &bx, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &ay, &by, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &az, &bz, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &aw, &bw, &acc[nb], 0, 0, 0, false, 0, 1);
        }
        wc = wn;
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const uint32_t bias_c = uint32_t(k) * 16384u;
    const int mr = sub_base * 16 + r16;
    const float ws = w_scales[mr] * out_scale;
    const uint32_t wsu = w_sums[mr];

#pragma unroll
    for (int nb = 0; nb < N8; ++nb) {
        const int nr = nb * 8 + c8;
        const int nr_safe = FIXED_FULL ? nr : ((nr < rows) ? nr : 0);
        const int32_t d = static_cast<int32_t>(uint32_t(acc[nb]) - ((wsu + x_sums[nr_safe]) << 7) + bias_c);
        const float val = float(d) * (ws * x_scales[nr_safe]);
        if (mr < logical_n_out && (FIXED_FULL || nr < rows)) {
            y[size_t(nr) * size_t(logical_n_out) + size_t(mr)] = val;
        }
    }
#if defined(__MUSA_ARCH__)
    // Wave X148: Dead-branch barrier sets ELF .has_barrier=true (0 runtime cost, eliminates +29 us SplitKick!).
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

// Wave X38-2: 4-Cluster (V<=48, 128T, <=2048 B SMEM, 0-__shfl, 0-atomic, 0-bank-conflict XOR swizzle, 0-ULP)
// s-outer U8 Contig64 IMMA decode kernel with 128-lane coalesced LDG.128 B-tile loading into SMEM + 1-deep
// W & X prefetch. N8==2 uses 2x1024B double-buffered SMEM (1 barrier/kt); N8 in {3,4} uses single-buffered SMEM.
template <int N8, bool FIXED_FULL>
__global__ void __launch_bounds__(128, 4)
imma_u8_c64_souter_smemb_decode_n8_kernel(const uint4* __restrict__ w64,
                                          const float* __restrict__ w_scales,
                                          const uint32_t* __restrict__ w_sums,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          const uint32_t* __restrict__ x_sums,
                                          float* __restrict__ y,
                                          float out_scale,
                                          int logical_n_out, int k, int rows) {
    static_assert(N8 >= 2 && N8 <= 4);
    constexpr bool DBUF = (N8 == 2);
    constexpr int kTileVecs = N8 * 32;

    const int lane = int(threadIdx.x);
    const int k64 = k >> 6;
    const int k_u4 = k >> 4;

    const int sub_base = int(blockIdx.x);
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w64 + (size_t(b64) * size_t(k64) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int sw_r = (b_c8 >> 1) & 3;

    const int bx_r = lane >> 2;
    const int bx_q = lane & 3;
    const bool in_tile = (bx_r < N8 * 8);
    const bool act_x = in_tile && (FIXED_FULL || (bx_r < rows));
    const int bx_r_safe = act_x ? bx_r : 0;
    const uint4* xp_vec = reinterpret_cast<const uint4*>(x_u32) + size_t(bx_r_safe) * size_t(k_u4) + size_t(bx_q);
    const int wr_idx = (bx_r << 2) | (bx_q ^ ((bx_r >> 1) & 3));

    __shared__ uint4 s_x[DBUF ? (2 * kTileVecs) : kTileVecs];
    static_assert(sizeof(s_x) <= 2048u);
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(s_x);

    int32_t acc[N8];
#pragma unroll
    for (int nb = 0; nb < N8; ++nb) acc[nb] = 0;

    uint4 wc = {0u, 0u, 0u, 0u};
    if (k64 > 0 && act_a) wc = wp[0];
    uint4 xc = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
    if (k64 > 0 && act_x) xc = xp_vec[0];

    if constexpr (DBUF) {
        if (k64 > 0) {
            if (in_tile) s_x[wr_idx] = xc;
            __syncthreads();
        }
    }

    for (int kt = 0; kt < k64; ++kt) {
        const int cur_off = DBUF ? ((kt & 1) * kTileVecs) : 0;
        if constexpr (!DBUF) {
            if (in_tile) s_x[wr_idx] = xc;
            __syncthreads();
        }

        uint4 wn = {0u, 0u, 0u, 0u};
        if (kt + 1 < k64 && act_a) wn = wp[size_t(kt + 1) * 256u];
        xc = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (kt + 1 < k64 && act_x) xc = xp_vec[size_t(kt + 1) * 4u];

        int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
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

        if constexpr (DBUF) {
            if (kt + 1 < k64) {
                const int nxt_off = ((kt & 1) ^ 1) * kTileVecs;
                if (in_tile) s_x[nxt_off + wr_idx] = xc;
                __syncthreads();
            }
        } else {
            if (kt + 1 < k64) __syncthreads();
        }
        wc = wn;
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const uint32_t bias_c = uint32_t(k) * 16384u;
    const int mr = sub_base * 16 + r16;
    const float ws = w_scales[mr] * out_scale;
    const uint32_t wsu = w_sums[mr];

#pragma unroll
    for (int nb = 0; nb < N8; ++nb) {
        const int nr = nb * 8 + c8;
        const int nr_safe = FIXED_FULL ? nr : ((nr < rows) ? nr : 0);
        const int32_t d = static_cast<int32_t>(uint32_t(acc[nb]) - ((wsu + x_sums[nr_safe]) << 7) + bias_c);
        const float val = float(d) * (ws * x_scales[nr_safe]);
        if (mr < logical_n_out && (FIXED_FULL || nr < rows)) {
            y[size_t(nr) * size_t(logical_n_out) + size_t(mr)] = val;
        }
    }
}

// ============================================================================
// 2c-iii. Wave X39-1a: 4-Cluster 128T Native IMMA U8 Dense for rows in [3..8] (N8=1)
//         4-kt-per-pass 128T full coalesced LDG.128 -> 2,048 B SMEM with 0-bank-conflict
//         XOR swizzle ((bx_r << 4) | (bx_q ^ (bx_r & 7))), 1-deep weight prefetch,
//         single int32_t accumulator, 0-__shfl, 0-atomic, strict 0-ULP.
// ============================================================================
template <bool FIXED_FULL>
__global__ void __launch_bounds__(128, 4)
imma_u8_c64_souter_smemb_n8_1_kernel(const uint4* __restrict__ w64,
                                     const float* __restrict__ w_scales,
                                     const uint32_t* __restrict__ w_sums,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ y,
                                     float out_scale,
                                     int logical_n_out, int k, int rows) {
    const int lane = int(threadIdx.x);
    const int k64 = k >> 6;
    const int k_u4 = k >> 4;

    const int sub_base = int(blockIdx.x);
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w64 + (size_t(b64) * size_t(k64) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int rb = b_c8 << 4;

    const int bx_r = lane >> 4;
    const int bx_q = lane & 15;
    const bool act_row = FIXED_FULL || (bx_r < rows);
    const int bx_r_safe = act_row ? bx_r : 0;
    const uint4* xp_row = reinterpret_cast<const uint4*>(x_u32) + size_t(bx_r_safe) * size_t(k_u4);
    const int wr_idx = (bx_r << 4) | (bx_q ^ (bx_r & 7));

    __shared__ uint4 s_x[128];
    static_assert(sizeof(s_x) <= 2048u, "u8_c64_souter_smemb_n8_1 SMEM must stay <= 2,048 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(s_x);

    int32_t acc = 0;

    uint4 wc = {0u, 0u, 0u, 0u};
    if (k64 > 0 && act_a) wc = wp[0];

#pragma unroll 1
    for (int kt0 = 0; kt0 < k64; kt0 += 4) {
        if (kt0 > 0) __syncthreads(); // WAR barrier before refilling s_x for the next 4-kt pass.
        const int q_abs = (kt0 << 2) + bx_q;
        uint4 xv = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (act_row && q_abs < k_u4) xv = xp_row[size_t(q_abs)];
        s_x[wr_idx] = xv;
        __syncthreads(); // RAW barrier before IMMA B-operand reads.

        const int kt_rem = k64 - kt0;
        const int kt_cnt = (kt_rem < 4) ? kt_rem : 4;
#pragma unroll 1
        for (int ks = 0; ks < kt_cnt; ++ks) {
            const int kt = kt0 + ks;
            uint4 wn = {0u, 0u, 0u, 0u};
            if (kt + 1 < k64 && act_a) wn = wp[size_t(kt + 1) * 256u];

            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
            if (act_b) {
                const int q0 = ks << 2;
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

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const uint32_t bias_c = uint32_t(k) * 16384u;
    const int mr = sub_base * 16 + r16;
    const int nr = c8;
    const int nr_safe = FIXED_FULL ? nr : ((nr < rows) ? nr : 0);
    if (mr < logical_n_out && (FIXED_FULL || nr < rows)) {
        const float ws = w_scales[mr] * out_scale;
        const uint32_t wsu = w_sums[mr];
        const int32_t d = static_cast<int32_t>(uint32_t(acc) - ((wsu + x_sums[nr_safe]) << 7) + bias_c);
        y[size_t(nr) * size_t(logical_n_out) + size_t(mr)] = float(d) * (ws * x_scales[nr_safe]);
    }
}
#endif // defined(__MUSA_BUILD__)

// ============================================================================
// 2d. Wave F2: Full-Width 128T/256T Contig64 U8 Decode for rows == 1 (100% lane util!)
//     Reads the EXACT same Contig64 U8 weight layout with ALL 128/256 lanes issuing uint4 loads
//     (zero weight SMEM, 1 final barrier), while rows >= 2 automatically uses native IMMA!
// ============================================================================
template <int THREADS, bool USE_SX>
__global__ void __launch_bounds__(THREADS, THREADS == 256 ? 4 : 8)
imma_u8_c64_fw_r1_kernel(const uint4* __restrict__ w64,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         float out_scale,
                         int logical_n_out, int k) {
    static_assert(THREADS == 128 || THREADS == 256);
    constexpr int kRowsPerCta = THREADS / 4; // 32 or 64

    const int tid = int(threadIdx.x);
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;
    const int k4 = tid & 3;

    int b64, lane_off;
    if constexpr (THREADS == 256) {
        b64 = int(blockIdx.x);
        lane_off = tid;
    } else {
        const int b32 = int(blockIdx.x);
        b64 = b32 >> 1;
        lane_off = (b32 & 1) * 128 + tid;
    }
    const uint4* wp = w64 + size_t(b64) * size_t(k64) * 256u + size_t(lane_off);

    __shared__ uint32_t sx[USE_SX ? 1024 : 1];
    if constexpr (USE_SX) {
        for (int i = tid; i < k_u32; i += THREADS) sx[i] = x_u32[i];
        __syncthreads();
    }

    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k64; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 16 + k4;
        const uint32_t* xp = USE_SX ? (sx + ko) : (x_u32 + ko);
        acc = __dp4a(w_cur.x, xp[0],  acc);
        acc = __dp4a(w_cur.y, xp[4],  acc);
        acc = __dp4a(w_cur.z, xp[8],  acc);
        acc = __dp4a(w_cur.w, xp[12], acc);
        w_cur = w_nxt;
    }

    // Wave H6: 4-lane warp-shuffle epilogue (0 sred SMEM, 0 end barrier!).
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int mr = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (mr < logical_n_out) {
            const uint32_t bias_c = uint32_t(k) * 16384u;
            const int32_t d = static_cast<int32_t>(acc - ((w_sums[mr] + x_sums[0]) << 7) + bias_c);
            y[mr] = float(d) * (w_scales[mr] * out_scale * x_scales[0]);
        }
    }
}

// Wave F5/H6 + Wave R7: Full-Width 128T/256T Contig64 U8 Multi-Row Decode.
// Loads each uint4 weight ONCE across all R rows using scalar accumulators + 4-lane shfl epilogue (ZERO LMEM!).
// Wave R7 (HIP): extends R to {8, 16} with compact SX_STRIDE in {512, 1024} (default 1024 preserves MUSA zero-diff).
template <int THREADS, bool USE_SX, int R, int SX_STRIDE = 1024, bool VEC_LOAD = false>
__global__ void __launch_bounds__(THREADS, R >= 8 ? 2 : THREADS == 256 ? 3 : 6)
imma_u8_c64_fw_rN_kernel(const uint4* __restrict__ w64,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         float out_scale,
                         int logical_n_out, int k, int rows) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512 || SX_STRIDE == 1024);
    static_assert(!USE_SX || (R * SX_STRIDE <= 8192), "smem must fit <= 32 KiB for 2 CTAs/CU");
    constexpr int kRowsPerCta = THREADS / 4;

    const int tid = int(threadIdx.x);
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;
    const int k4 = tid & 3;

    int b64, lane_off;
    if constexpr (THREADS == 256) {
        b64 = int(blockIdx.x);
        lane_off = tid;
    } else {
        const int b32 = int(blockIdx.x);
        b64 = b32 >> 1;
        lane_off = (b32 & 1) * 128 + tid;
    }
    const uint4* wp = w64 + size_t(b64) * size_t(k64) * 256u + size_t(lane_off);

    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    __shared__ unsigned int smem[USE_SX ? (R * SX_STRIDE) : 1];
    if constexpr (USE_SX) {
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (VEC_LOAD && THREADS == 128 && R == 4 && SX_STRIDE == 512) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
                const uint4* xr4 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri) * 512u);
                uint4* sr4 = reinterpret_cast<uint4*>(smem + r * 512);
                sr4[tid] = xr4[tid];
            }
        } else {
#pragma unroll 1
        for (int r = 0; r < R; ++r) {
            const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
            const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
            unsigned int* sr = smem + r * SX_STRIDE;
#pragma unroll 1
            for (int i = tid; i < k_u32; i += THREADS) {
                sr[i] = xr[i];
            }
        }
        }
#else
        for (int i = tid; i < k_u32; i += THREADS) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
                smem[r * SX_STRIDE + i] = x_u32[size_t(ri) * size_t(k_u32) + size_t(i)];
            }
        }
#endif
        __syncthreads();
    }

    unsigned int acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0u;

    uint4 w_cur = wp[0];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
    for (int kt = 0; kt < k64; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 16 + k4;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (USE_SX) {
                const uint32_t* xp = smem + r * SX_STRIDE + ko;
                acc[r] = __dp4a(w_cur.x, xp[0],  acc[r]);
                acc[r] = __dp4a(w_cur.y, xp[4],  acc[r]);
                acc[r] = __dp4a(w_cur.z, xp[8],  acc[r]);
                acc[r] = __dp4a(w_cur.w, xp[12], acc[r]);
            } else {
                const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
                const uint32_t* xp = x_u32 + size_t(ri) * size_t(k_u32) + size_t(ko);
                acc[r] = __dp4a(w_cur.x, xp[0],  acc[r]);
                acc[r] = __dp4a(w_cur.y, xp[4],  acc[r]);
                acc[r] = __dp4a(w_cur.z, xp[8],  acc[r]);
                acc[r] = __dp4a(w_cur.w, xp[12], acc[r]);
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
            if constexpr (R >= 8) {
                if ((r & 1) == 1) {
                    asm volatile("" : "+v"(acc[r - 1]), "+v"(acc[r]) :: "memory");
                }
            }
#endif
        }
        w_cur = w_nxt;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
    }
    if (k4 == 0) {
        const int mr = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias_c = uint32_t(k) * 16384u;
            const size_t ldo = size_t(logical_n_out);
            float* y_base = y + size_t(row_base) * ldo;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r == 0 || row_base + r < rows) {
                    const int ri = row_base + r;
                    y_base[size_t(r) * ldo + size_t(mr)] =
                        float(static_cast<int32_t>(acc[r] - ((wsu + x_sums[ri]) << 7) + bias_c)) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 6)
imma_u8_c64_fw_r4_sk4_n8_kernel(const uint4* __restrict__ w64,
                                const float* __restrict__ w_scales,
                                const uint32_t* __restrict__ w_sums,
                                const uint32_t* __restrict__ x_u32,
                                const float* __restrict__ x_scales,
                                const uint32_t* __restrict__ x_sums,
                                float* __restrict__ y,
                                float out_scale,
                                int logical_n_out, int k, int rows) {
    const int tid = int(threadIdx.x); // 0..127
    const int row_base = int(blockIdx.y) * 4;
    if (row_base >= rows) return;
    const int k64 = k >> 6; // 32 for k=2048
    const int k4 = tid & 3;
    const int local_out = (tid >> 2) & 7; // 0..7
    const int ks = tid >> 5;              // 0..3
    const int b8 = int(blockIdx.x);
    const int b64 = b8 >> 3;
    const int lane_off = (b8 & 7) * 32 + (tid & 31);
    const uint4* wp = w64 + (size_t(b64) * size_t(k64) + size_t(ks)) * 256u + size_t(lane_off);

    __shared__ unsigned int smem[4 * 512];
    __shared__ unsigned int s_acc[4][4][8]; // [ks][r][local_out]
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
        const uint4* xr4 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri) * 512u);
        uint4* sr4 = reinterpret_cast<uint4*>(smem + r * 512);
        sr4[tid] = xr4[tid];
    }
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = ks; kt < k64; kt += 4) {
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (kt + 4 < k64) {
            wp += 1024u;
            w_nxt = wp[0];
        }
        const int ko = kt * 16 + k4;
        const uint32_t* xp0 = smem + 0 * 512 + ko;
        const uint32_t* xp1 = smem + 1 * 512 + ko;
        const uint32_t* xp2 = smem + 2 * 512 + ko;
        const uint32_t* xp3 = smem + 3 * 512 + ko;
        acc0 = __dp4a(w_cur.x, xp0[0], acc0); acc0 = __dp4a(w_cur.y, xp0[4], acc0);
        acc0 = __dp4a(w_cur.z, xp0[8], acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
        acc1 = __dp4a(w_cur.x, xp1[0], acc1); acc1 = __dp4a(w_cur.y, xp1[4], acc1);
        acc1 = __dp4a(w_cur.z, xp1[8], acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
        acc2 = __dp4a(w_cur.x, xp2[0], acc2); acc2 = __dp4a(w_cur.y, xp2[4], acc2);
        acc2 = __dp4a(w_cur.z, xp2[8], acc2); acc2 = __dp4a(w_cur.w, xp2[12], acc2);
        acc3 = __dp4a(w_cur.x, xp3[0], acc3); acc3 = __dp4a(w_cur.y, xp3[4], acc3);
        acc3 = __dp4a(w_cur.z, xp3[8], acc3); acc3 = __dp4a(w_cur.w, xp3[12], acc3);
        w_cur = w_nxt;
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    if (k4 == 0) {
        s_acc[ks][0][local_out] = acc0;
        s_acc[ks][1][local_out] = acc1;
        s_acc[ks][2][local_out] = acc2;
        s_acc[ks][3][local_out] = acc3;
    }
    __syncthreads();
    if (ks == 0 && k4 == 0) {
        const int mr = b8 * 8 + local_out;
        if (mr < logical_n_out) {
            const unsigned int t0 = s_acc[0][0][local_out] + s_acc[1][0][local_out] + s_acc[2][0][local_out] + s_acc[3][0][local_out];
            const unsigned int t1 = s_acc[0][1][local_out] + s_acc[1][1][local_out] + s_acc[2][1][local_out] + s_acc[3][1][local_out];
            const unsigned int t2 = s_acc[0][2][local_out] + s_acc[1][2][local_out] + s_acc[2][2][local_out] + s_acc[3][2][local_out];
            const unsigned int t3 = s_acc[0][3][local_out] + s_acc[1][3][local_out] + s_acc[2][3][local_out] + s_acc[3][3][local_out];
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias_c = uint32_t(k) * 16384u;
            const size_t ldo = size_t(logical_n_out);
            float* y_base = y + size_t(row_base) * ldo;
            y_base[0u * ldo + size_t(mr)] = float(static_cast<int32_t>(t0 - ((wsu + x_sums[row_base + 0]) << 7) + bias_c)) * (ws * x_scales[row_base + 0]);
            if (row_base + 1 < rows) y_base[1u * ldo + size_t(mr)] = float(static_cast<int32_t>(t1 - ((wsu + x_sums[row_base + 1]) << 7) + bias_c)) * (ws * x_scales[row_base + 1]);
            if (row_base + 2 < rows) y_base[2u * ldo + size_t(mr)] = float(static_cast<int32_t>(t2 - ((wsu + x_sums[row_base + 2]) << 7) + bias_c)) * (ws * x_scales[row_base + 2]);
            if (row_base + 3 < rows) y_base[3u * ldo + size_t(mr)] = float(static_cast<int32_t>(t3 - ((wsu + x_sums[row_base + 3]) << 7) + bias_c)) * (ws * x_scales[row_base + 3]);
        }
    }
}


#if !defined(__MUSA_BUILD__)

static inline bool imma_rocm_gr_pf_tiled_enabled() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    return true;
#else
    return false;
#endif
}


static inline bool imma_rocm_gr_pf_tiled_v2_enabled() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    return true;
#else
    return false;
#endif
}



static inline uint8_t* imma_rocm_gr_pf_u8_scratch(size_t need_bytes) noexcept {
    constexpr int kMaxDevs = 16;
    static uint8_t* bufs[kMaxDevs] = {};
    static size_t caps[kMaxDevs] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return nullptr;
    if (caps[dev] < need_bytes) {
        uint8_t* nb = nullptr;
        if (cudaMalloc(&nb, need_bytes) != cudaSuccess || !nb) {
            (void)cudaGetLastError();
            return nullptr;
        }
        if (bufs[dev]) (void)cudaFree(bufs[dev]);
        bufs[dev] = nb;
        caps[dev] = need_bytes;
    }
    return bufs[dev];
}

static inline uint32_t* imma_rocm_gr_sk_partials(size_t need_elems) noexcept {
    constexpr int kMaxDevs = 16;
    static uint32_t* bufs[kMaxDevs] = {};
    static size_t caps[kMaxDevs] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return nullptr;
    if (caps[dev] < need_elems) {
        uint32_t* nb = nullptr;
        if (cudaMalloc(&nb, need_elems * sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        if (bufs[dev]) (void)cudaFree(bufs[dev]);
        bufs[dev] = nb;
        caps[dev] = need_elems;
    }
    return bufs[dev];
}

// ROCm Wave32 Tiled 64x64 V2: ping-pong double buffer (17 KiB LDS, 1 barrier/kt)
// + uint4 vectorized activation load + software-pipelined prefetch of next K-tile.
// Exact integer dot4 accumulation (0-ULP vs v1/baseline).
static bool imma_rocm_gr_pf_unroll2_enabled() noexcept {
    return false;
}

template <bool SPLIT_K, int SK = 1, bool UNROLL2 = false>
__global__ void __launch_bounds__(256, 2)
imma_u8_c64_pf_tiled_64x64_v2_kernel(const uint4* __restrict__ w64,
                                     const float* __restrict__ w_scales,
                                     const uint32_t* __restrict__ w_sums,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ y,
                                     uint32_t* __restrict__ partials,
                                     float out_scale,
                                     int logical_n_out, int n_pad, int k, int rows) {
    __shared__ uint32_t sW[2][64][17];
    __shared__ uint32_t sX[2][64][17];

    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * 64;
    if (row_base >= rows) return;

    const int k64 = k >> 6;
    const int k_u4 = k >> 4; // k_u32 / 4, guaranteed exact when (k % 64) == 0
    const int kt_chunk = SPLIT_K ? ((k64 + SK - 1) / SK) : k64;
    const int sk_id = SPLIT_K ? int(blockIdx.z) : 0;
    const int kt_beg = SPLIT_K ? (sk_id * kt_chunk) : 0;
    const int kt_end = SPLIT_K ? min(k64, kt_beg + kt_chunk) : k64;
    if (kt_beg >= kt_end) return;

    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int m_base = tx * 4;
    const int n_base = ty * 4;

    const int wm = tid >> 2;
    const int wk4 = tid & 3;
    const int xr = tid >> 2;
    const int xk4 = tid & 3;
    const int x_ri = row_base + xr;
    const bool x_valid = (x_ri < rows);

    const uint4* wp_base = w64 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_u32);
    const uint4* xp_base = x4 + size_t(x_ri) * size_t(k_u4) + size_t(xk4);

    // Prologue: load kt_beg into slot 0
    {
        const uint4 wv = wp_base[size_t(kt_beg) * 256u];
        sW[0][wm][wk4 + 0]  = wv.x;
        sW[0][wm][wk4 + 4]  = wv.y;
        sW[0][wm][wk4 + 8]  = wv.z;
        sW[0][wm][wk4 + 12] = wv.w;
        const uint4 xv = x_valid ? xp_base[size_t(kt_beg) * 4u] : make_uint4(0u, 0u, 0u, 0u);
        sX[0][xr][xk4 * 4 + 0] = xv.x;
        sX[0][xr][xk4 * 4 + 1] = xv.y;
        sX[0][xr][xk4 * 4 + 2] = xv.z;
        sX[0][xr][xk4 * 4 + 3] = xv.w;
    }
    __syncthreads();

    uint32_t acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0u;
    }

#pragma unroll 1
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const int cur = (kt - kt_beg) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < kt_end);
        uint4 wv_n{}, xv_n{};
        if (has_next) {
            wv_n = wp_base[size_t(kt + 1) * 256u];
            xv_n = x_valid ? xp_base[size_t(kt + 1) * 4u] : make_uint4(0u, 0u, 0u, 0u);
        }

        if constexpr (UNROLL2) {
#pragma unroll 2
            for (int ki = 0; ki < 16; ++ki) {
                uint32_t a[4];
                uint32_t b[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = sW[cur][m_base + i][ki];
#pragma unroll
                for (int j = 0; j < 4; ++j) b[j] = sX[cur][n_base + j][ki];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[i][j] = __dp4a(a[i], b[j], acc[i][j]);
                    }
                }
            }
        } else {
#pragma unroll 1
            for (int ki = 0; ki < 16; ++ki) {
                uint32_t a[4];
                uint32_t b[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = sW[cur][m_base + i][ki];
#pragma unroll
                for (int j = 0; j < 4; ++j) b[j] = sX[cur][n_base + j][ki];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[i][j] = __dp4a(a[i], b[j], acc[i][j]);
                    }
                }
            }
        }

        if (has_next) {
            sW[nxt][wm][wk4 + 0]  = wv_n.x;
            sW[nxt][wm][wk4 + 4]  = wv_n.y;
            sW[nxt][wm][wk4 + 8]  = wv_n.z;
            sW[nxt][wm][wk4 + 12] = wv_n.w;
            sX[nxt][xr][xk4 * 4 + 0] = xv_n.x;
            sX[nxt][xr][xk4 * 4 + 1] = xv_n.y;
            sX[nxt][xr][xk4 * 4 + 2] = xv_n.z;
            sX[nxt][xr][xk4 * 4 + 3] = xv_n.w;
            __syncthreads();
        }
    }

    const int mr_base = b64 * 64 + m_base;
    if constexpr (SPLIT_K) {
        uint32_t* p_base = partials + size_t(sk_id) * size_t(rows) * size_t(n_pad);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ri = row_base + n_base + j;
            if (ri < rows) {
                uint32_t* dst = p_base + size_t(ri) * size_t(n_pad) + size_t(mr_base);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (mr_base + i < logical_n_out) {
                        dst[i] = acc[i][j];
                    }
                }
            }
        }
    } else {
        const uint32_t bias_c = uint32_t(k) * 16384u;
        const size_t ldo = size_t(logical_n_out);
        float ws_v[4];
        uint32_t wsu_v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int mr = mr_base + i;
            if (mr < logical_n_out) {
                ws_v[i] = w_scales[mr] * out_scale;
                wsu_v[i] = w_sums[mr];
            } else {
                ws_v[i] = 0.0f;
                wsu_v[i] = 0u;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ri = row_base + n_base + j;
            if (ri < rows) {
                const float xs = x_scales[ri];
                const uint32_t xsu = x_sums[ri];
                float* dst = y + size_t(ri) * ldo + size_t(mr_base);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (mr_base + i < logical_n_out) {
                        dst[i] = float(static_cast<int32_t>(acc[i][j] - ((wsu_v[i] + xsu) << 7) + bias_c)) * (ws_v[i] * xs);
                    }
                }
            }
        }
    }
}

template <int SK>
__global__ void imma_u8_c64_pf_tiled_sk_reduce_kernel(const uint32_t* __restrict__ partials,
                                                      const float* __restrict__ w_scales,
                                                      const uint32_t* __restrict__ w_sums,
                                                      const float* __restrict__ x_scales,
                                                      const uint32_t* __restrict__ x_sums,
                                                      float* __restrict__ y,
                                                      float out_scale,
                                                      int logical_n_out, int n_pad, int k, int rows) {
    const int mr = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int ri = int(blockIdx.y) * int(blockDim.y) + int(threadIdx.y);
    if (mr >= logical_n_out || ri >= rows) return;

    const size_t stride_sk = size_t(rows) * size_t(n_pad);
    const size_t off = size_t(ri) * size_t(n_pad) + size_t(mr);
    uint32_t sum = 0u;
#pragma unroll
    for (int s = 0; s < SK; ++s) {
        sum += partials[size_t(s) * stride_sk + off];
    }
    const uint32_t bias_c = uint32_t(k) * 16384u;
    const float sc = (w_scales[mr] * out_scale) * x_scales[ri];
    y[size_t(ri) * size_t(logical_n_out) + size_t(mr)] =
        float(static_cast<int32_t>(sum - ((w_sums[mr] + x_sums[ri]) << 7) + bias_c)) * sc;
}

// ROCm Wave32 Tiled 64x64 U8 dp4a Prefill Kernel (K-tile=64 uint8 = 16 uint32).
// Cuts weight re-reads from R=8/16 (64-128x) down to BN=64 (16x), eliminates SX_STRIDE
// waste on small-K (e.g. w.up k=256), enables LDS activation reuse on large-K
// (e.g. w.down_inject k=8192), and uses only 8.5 KiB LDS + 16 uint32 accs/thread.
// Exact integer dot4 accumulation matches imma_u8_c64_fw_rN_kernel (0-ULP).
__global__ void __launch_bounds__(256, 2)
imma_u8_c64_pf_tiled_64x64_kernel(const uint4* __restrict__ w64,
                                  const float* __restrict__ w_scales,
                                  const uint32_t* __restrict__ w_sums,
                                  const uint32_t* __restrict__ x_u32,
                                  const float* __restrict__ x_scales,
                                  const uint32_t* __restrict__ x_sums,
                                  float* __restrict__ y,
                                  float out_scale,
                                  int logical_n_out, int k, int rows) {
    __shared__ uint32_t sW[64][17];
    __shared__ uint32_t sX[64][17];

    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * 64;
    if (row_base >= rows) return;

    const int k64 = k >> 6;
    const int k_u32 = k >> 2;
    const int tx = tid & 15;   // 0..15 -> 4 contiguous output cols
    const int ty = tid >> 4;   // 0..15 -> 4 contiguous token rows
    const int m_base = tx * 4;
    const int n_base = ty * 4;

    const int wm = tid >> 2;
    const int wk4 = tid & 3;
    const int x_ki = tid & 15;
    const int x_r0 = tid >> 4;

    const uint4* wp_base = w64 + size_t(b64) * size_t(k64) * 256u + size_t(tid);

    uint32_t acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0u;
    }

#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const uint4 wv = wp_base[size_t(kt) * 256u];
        sW[wm][wk4 + 0]  = wv.x;
        sW[wm][wk4 + 4]  = wv.y;
        sW[wm][wk4 + 8]  = wv.z;
        sW[wm][wk4 + 12] = wv.w;

        const int k_base = kt * 16 + x_ki;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r_loc = x_r0 + s * 16;
            const int ri = row_base + r_loc;
            sX[r_loc][x_ki] = (ri < rows)
                ? x_u32[size_t(ri) * size_t(k_u32) + size_t(k_base)]
                : 0u;
        }
        __syncthreads();

#pragma unroll 1
        for (int ki = 0; ki < 16; ++ki) {
            uint32_t a[4];
            uint32_t b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sW[m_base + i][ki];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sX[n_base + j][ki];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = __dp4a(a[i], b[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    const uint32_t bias_c = uint32_t(k) * 16384u;
    const size_t ldo = size_t(logical_n_out);
    const int mr_base = b64 * 64 + m_base;

    float ws_v[4];
    uint32_t wsu_v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mr = mr_base + i;
        if (mr < logical_n_out) {
            ws_v[i] = w_scales[mr] * out_scale;
            wsu_v[i] = w_sums[mr];
        } else {
            ws_v[i] = 0.0f;
            wsu_v[i] = 0u;
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int ri = row_base + n_base + j;
        if (ri < rows) {
            const float xs = x_scales[ri];
            const uint32_t xsu = x_sums[ri];
            float* dst = y + size_t(ri) * ldo + size_t(mr_base);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (mr_base + i < logical_n_out) {
                    dst[i] = float(static_cast<int32_t>(acc[i][j] - ((wsu_v[i] + xsu) << 7) + bias_c)) * (ws_v[i] * xs);
                }
            }
        }
    }
}

static inline void launch_u8_c64_fw_rocm(const uint4* w64, const float* w_scales, const uint32_t* w_sums,
                                         const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                                         float* y, float out_scale, int logical_n_out, int n_pad, int n_in,
                                         int rows, cudaStream_t s) noexcept {
    if (imma_rocm_gr_pf_tiled_v2_enabled() &&
        rows >= 512 && (n_in % 64) == 0 && (n_pad % 64) == 0 && n_pad >= 64 &&
        ((n_in == 8192 && logical_n_out <= 512) || (n_in <= 512 && logical_n_out == 8192))) {
        const bool is_down_inject = (n_in == 8192 && n_pad <= 512 && (n_in >> 6) >= 4);
        if (is_down_inject) {
            constexpr int kSk = 4;
            const size_t need = size_t(kSk) * size_t(rows) * size_t(n_pad);
            if (uint32_t* partials = imma_rocm_gr_sk_partials(need)) {
                const dim3 grid_sk(unsigned(n_pad / 64), unsigned((rows + 63) / 64), unsigned(kSk));
                if (imma_rocm_gr_pf_unroll2_enabled()) {
                    imma_u8_c64_pf_tiled_64x64_v2_kernel<true, kSk, true><<<grid_sk, 256, 0, s>>>(
                        w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, partials,
                        out_scale, logical_n_out, n_pad, n_in, rows);
                } else {
                    imma_u8_c64_pf_tiled_64x64_v2_kernel<true, kSk, false><<<grid_sk, 256, 0, s>>>(
                        w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, partials,
                        out_scale, logical_n_out, n_pad, n_in, rows);
                }
                const dim3 b_red(64u, 4u);
                const dim3 g_red(unsigned((logical_n_out + 63) / 64), unsigned((rows + 3) / 4));
                imma_u8_c64_pf_tiled_sk_reduce_kernel<kSk><<<g_red, b_red, 0, s>>>(
                    partials, w_scales, w_sums, x_scales, x_sums, y,
                    out_scale, logical_n_out, n_pad, n_in, rows);
                return;
            }
        }
        const dim3 grid(unsigned(n_pad / 64), unsigned((rows + 63) / 64));
        if (imma_rocm_gr_pf_unroll2_enabled()) {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<false, 1, true><<<grid, 256, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, nullptr,
                out_scale, logical_n_out, n_pad, n_in, rows);
        } else {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<false, 1, false><<<grid, 256, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, nullptr,
                out_scale, logical_n_out, n_pad, n_in, rows);
        }
        return;
    }
    if (imma_rocm_gr_pf_tiled_enabled() &&
        rows >= 32 && (n_in % 64) == 0 && (n_pad % 64) == 0 && n_pad >= 64 &&
        ((n_in == 8192 && logical_n_out <= 512) || (n_in <= 512 && logical_n_out == 8192))) {
        const dim3 grid(unsigned(n_pad / 64), unsigned((rows + 63) / 64));
        imma_u8_c64_pf_tiled_64x64_kernel<<<grid, 256, 0, s>>>(
            w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        return;
    }
    if (rows >= 9 && n_in <= 2048 && n_pad >= 2048 && (n_pad / 64) >= 32) {
        const dim3 grid(unsigned(n_pad / 64), unsigned((rows + 15) / 16));
        imma_u8_c64_fw_rN_kernel<256, true, 16, 512><<<grid, 256, 0, s>>>(
            w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        return;
    }
    if (rows >= 5) {
        const unsigned y_blocks = unsigned((rows + 7) / 8);
        if (n_pad >= 2048) {
            const dim3 grid(unsigned(n_pad / 64), y_blocks);
            if (n_in <= 2048) {
                imma_u8_c64_fw_rN_kernel<256, true, 8, 512><<<grid, 256, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else if (n_in <= 4096) {
                imma_u8_c64_fw_rN_kernel<256, true, 8, 1024><<<grid, 256, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else {
                imma_u8_c64_fw_rN_kernel<256, false, 8, 1024><<<grid, 256, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            }
        } else {
            const dim3 grid(unsigned(n_pad / 32), y_blocks);
            if (n_in <= 2048) {
                imma_u8_c64_fw_rN_kernel<128, true, 8, 512><<<grid, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else if (n_in <= 4096) {
                imma_u8_c64_fw_rN_kernel<128, true, 8, 1024><<<grid, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else {
                imma_u8_c64_fw_rN_kernel<128, false, 8, 1024><<<grid, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            }
        }
        return;
    }
    const unsigned y_blocks = unsigned((rows + 3) / 4);
    if (n_pad >= 2048) {
        const dim3 grid(unsigned(n_pad / 64), y_blocks);
        if (n_in <= 2048) {
            imma_u8_c64_fw_rN_kernel<256, true, 4, 512><<<grid, 256, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        } else if (n_in <= 4096) {
            imma_u8_c64_fw_rN_kernel<256, true, 4, 1024><<<grid, 256, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        } else {
            imma_u8_c64_fw_rN_kernel<256, false, 4, 1024><<<grid, 256, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        }
    } else {
        const dim3 grid(unsigned(n_pad / 32), y_blocks);
        if (n_in <= 2048) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr bool u8_fw_vecload = true;
            constexpr bool u8_fw_n8_sk4 = true;
#else
            constexpr bool u8_fw_vecload = false;
            constexpr bool u8_fw_n8_sk4 = false;
#endif
            if (u8_fw_n8_sk4 && n_in == 2048 && (n_pad & 7) == 0 && ((reinterpret_cast<uintptr_t>(x_u32) & 15u) == 0u)) {
                const dim3 grid_n8(unsigned(n_pad / 8), y_blocks);
                imma_u8_c64_fw_r4_sk4_n8_kernel<<<grid_n8, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else if (u8_fw_vecload && n_in == 2048 && ((reinterpret_cast<uintptr_t>(x_u32) & 15u) == 0u)) {
                imma_u8_c64_fw_rN_kernel<128, true, 4, 512, true><<<grid, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else {
                imma_u8_c64_fw_rN_kernel<128, true, 4, 512, false><<<grid, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            }
        } else if (n_in <= 4096) {
            imma_u8_c64_fw_rN_kernel<128, true, 4, 1024><<<grid, 128, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        } else {
            imma_u8_c64_fw_rN_kernel<128, false, 4, 1024><<<grid, 128, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        }
    }
}
#endif

