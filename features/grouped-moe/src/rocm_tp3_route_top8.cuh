#pragma once

// Included in imma_repack.hip's anonymous namespace. The original router
// remains a separate kernel, including when both experiments are disabled.
__device__ __forceinline__ RocmRouteSlot tp3_route_slot(const int32_t* ids, int a) {
    const int eid = ids[a];
    const int row = a >> 3;
    RocmRouteSlot out{eid, 1, uint32_t(a), uint32_t(row)};
    if (eid < 0) return {-1, 0, 0, 0};
    // A repeat within the same row has its own output. Only the first
    // occurrence in a row participates in cross-row deduplication.
    int first[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int pos = 32;
#pragma unroll
        for (int s = 7; s >= 0; --s) {
            if (ids[r * 8 + s] == eid) pos = r * 8 + s;
        }
        first[r] = pos;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (row == r && first[r] != a) return out;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (first[r] == 32) continue;
        if (r < row) return {-1, 0, 0, 0};
        if (r > row) {
            out.dst_pack |= uint32_t(first[r]) << (8 * out.count);
            out.tok_pack |= uint32_t(r) << (8 * out.count);
            ++out.count;
        }
    }
    return out;
}

#if defined(__HIP_DEVICE_COMPILE__)
template<bool FAST>
__device__ __forceinline__ void tp3_route_select(const float* lg, int lane, int& my_id, float& my_v, float& top0) {
    // Contiguous ownership makes first-set lane, then first-set offset,
    // equivalent to the old low word (255-id). Keep the entire high word.
    uint32_t scores[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int id = FAST ? lane * 8 + i : lane + i * 32;
        scores[i] = imma_route_float_to_sortable_u32(*HERD_AS_GLOBAL(const volatile float, lg + id));
    }
    uint32_t valid = 255u;
#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        uint32_t hi = 0;
        int id;
        if constexpr (FAST) {
#pragma unroll
            for (int i = 0; i < 8; ++i) hi = max(hi, scores[i]);
            const uint32_t local = hi;
#pragma unroll
            for (int off = 16; off; off >>= 1)
                hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, off));
            const int owner = __ffs(__ballot_sync(0xffffffffu, local == hi)) - 1;
            // Every lane still owns at least one entry before round eight.
            // A real sortable zero (NaN payload) must survive erasures.
            uint32_t mask = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) mask |= uint32_t(scores[i] == local) << i;
            const int offset = __ffs(mask & valid) - 1;
            id = owner * 8 + __shfl_sync(0xffffffffu, offset, owner);
        } else {
            uint64_t key = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint64_t k = (uint64_t(scores[i]) << 32) | uint32_t(255 - (lane + 32 * i));
                if ((valid & (1u << i)) && k > key) key = k;
            }
            hi = uint32_t(key >> 32);
            uint32_t lo = uint32_t(key);
#pragma unroll
            for (int off = 16; off; off >>= 1) {
                const uint32_t h = __shfl_xor_sync(0xffffffffu, hi, off);
                const uint32_t l = __shfl_xor_sync(0xffffffffu, lo, off);
                if (h > hi || (h == hi && l > lo)) { hi = h; lo = l; }
            }
            id = 255 - int(lo);
        }
        const float v = (hi || id != 255) ? imma_route_sortable_u32_to_float(hi) : -3.4e38f;
        if (!j) top0 = v;
        if (lane == j) { my_id = id; my_v = v; }
        const int slot = FAST ? (id & 7) : (id >> 5);
        if (lane == (FAST ? (id >> 3) : (id & 31))) {
            valid &= ~(1u << slot);
            if constexpr (FAST) {
#pragma unroll
                for (int i = 0; i < 8; ++i) if (slot == i) scores[i] = 0;
            }
        }
    }
}
#endif

template<bool FAST, bool PLAN>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_tp3_r4_kernel(const uint4* __restrict__ w64, const float* __restrict__ scales,
                                    const uint32_t* __restrict__ sums, const void* __restrict__ gate,
                                    const float* __restrict__ xn, uint32_t* __restrict__ codes,
                                    float* __restrict__ xsc, uint32_t* __restrict__ xsu,
                                    float* __restrict__ logits, float* __restrict__ sg,
                                    float router_scale, int n_expert, int rows,
                                    int32_t* __restrict__ ids, float* __restrict__ weights,
                                    int parity_rank, uint32_t* __restrict__ done,
                                    RocmRouteSlot* __restrict__ plan) {
    if (rows != 4 || n_expert != 256) return;
    const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, wave = t >> 5;
    __shared__ union {
        float gate_part[8];
        struct { uint32_t x[2048]; float peak[8]; uint32_t sum[8]; } q;
        uint32_t part[4][64];
        struct { uint32_t last; int32_t filtered[32]; } tail;
    } sm;
    const float4* x4 = reinterpret_cast<const float4*>(xn);
    if (b < 4) {
        const uint4 p = reinterpret_cast<const uint4*>(gate)[t];
        const float4 a = x4[b * 512 + t * 2], c = x4[b * 512 + t * 2 + 1];
        float v = fmaf(__uint_as_float(p.x << 16), a.x, 0.0f);
        v = fmaf(__uint_as_float(p.x & 0xffff0000u), a.y, v);
        v = fmaf(__uint_as_float(p.y << 16), a.z, v);
        v = fmaf(__uint_as_float(p.y & 0xffff0000u), a.w, v);
        v = fmaf(__uint_as_float(p.z << 16), c.x, v);
        v = fmaf(__uint_as_float(p.z & 0xffff0000u), c.y, v);
        v = fmaf(__uint_as_float(p.w << 16), c.z, v);
        v = fmaf(__uint_as_float(p.w & 0xffff0000u), c.w, v);
        const float total = imma_block_sum_f_256_shfl(v, sm.gate_part);
        if (!t) sg[b] = total;
        __syncthreads();
    }
    const int row = t >> 6, pos = row * 512 + (t & 63);
    float4 vec[8];
    float peak = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = vec[i] = x4[pos + i * 64];
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
    if (!lane) sm.q.peak[wave] = peak;
    __syncthreads();
    peak = fmaxf(sm.q.peak[row * 2], sm.q.peak[row * 2 + 1]);
    uint32_t sum = peak > 0 ? 0u : 4096u;
    const float inv = peak > 0 ? 127.0f / peak : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        sm.q.x[pos + i * 64] = peak > 0 ? pack4_u8_from_f4(vec[i], inv, sum) : 0x80808080u;
#pragma unroll
    for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (!lane) sm.q.sum[wave] = sum;
    __syncthreads();
    float sc[4];
    uint32_t su[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float m = fmaxf(sm.q.peak[r * 2], sm.q.peak[r * 2 + 1]);
        sc[r] = m > 0 ? m * (1.0f / 127.0f) : 0.0f;
        su[r] = sm.q.sum[r * 2] + sm.q.sum[r * 2 + 1];
        if (b == r + 4) {
            const int i = r * 512 + t;
            codes[i] = sm.q.x[i]; codes[i + 256] = sm.q.x[i + 256];
            if (!t) { xsc[r] = sc[r]; xsu[r] = su[r]; }
        }
    }
    const uint4* w = w64 + (b >> 3) * 8192 + (b & 7) * 32 + lane;
    uint32_t acc[4] = {};
    // Keep at most two K tiles in the unrolled body. Full unrolling on
    // gfx1030 (clang 23) hoists the LDS reads of all four rows past 64 VGPR.
#pragma unroll 2
    for (int i = 0; i < 4; ++i) {
        const int k = wave + 8 * i;
        const uint4 p = w[k * 256];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int x = r * 512 + k * 16 + (t & 3);
            acc[r] = __dp4a(p.x, sm.q.x[x], acc[r]);
            acc[r] = __dp4a(p.y, sm.q.x[x + 4], acc[r]);
            acc[r] = __dp4a(p.z, sm.q.x[x + 8], acc[r]);
            acc[r] = __dp4a(p.w, sm.q.x[x + 12], acc[r]);
        }
    }
    __syncthreads(); // Retire CompactX readers before reusing LDS.
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
        if (!(t & 3)) sm.part[r][t >> 2] = acc[r];
    }
    __syncthreads();
    if (t < 8) {
        const int id = b * 8 + t;
        const float ws = scales[id] * router_scale;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t dot = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) dot += sm.part[r][k * 8 + t];
            logits[r * 256 + id] = float(int32_t(dot - ((sums[id] + su[r]) << 7) + 2048u * 16384u)) * (ws * sc[r]);
        }
        __threadfence();
    }
    __syncthreads(); // All eight writers publish before lane zero votes.
    if (!t) sm.tail.last = atomicInc(done, 31u) == 31u;
    __syncthreads();
    if (!sm.tail.last) return;
#if defined(__HIP_DEVICE_COMPILE__)
    if (wave < 4) {
        int id = 0;
        float v = -3.4e38f, top0 = v;
        tp3_route_select<FAST>(logits + wave * 256, lane, id, v, top0);
        const float ev = lane < 8 ? expf(v - top0) : 0.0f;
        float z = ev;
        z += __shfl_xor_sync(0xffffffffu, z, 1);
        z += __shfl_xor_sync(0xffffffffu, z, 2);
        z += __shfl_xor_sync(0xffffffffu, z, 4);
        if (lane < 8) {
            const int a = wave * 8 + lane;
            const bool own = id % 3 == (parity_rank & 15);
            ids[a] = own ? id : -1;
            weights[a] = own ? ev / fmaxf(z, 6.103515625e-5f) : 0.0f;
            if constexpr (PLAN) sm.tail.filtered[a] = own ? id : -1;
        }
    }
    if constexpr (PLAN) {
        __syncthreads();
        if (t < 32) plan[t] = tp3_route_slot(sm.tail.filtered, t);
    }
#endif
}
