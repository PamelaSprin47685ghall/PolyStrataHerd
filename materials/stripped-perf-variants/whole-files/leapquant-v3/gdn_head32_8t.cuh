#pragma once

// Included inside gdn_leap.hip with the raw FP16 device helpers in scope.
// Isolated 128-CTA x 256T (8T/row, 32 v-rows/CTA) prototype for X104.
__global__ void __launch_bounds__(256, 4)
leap_q4_gdn_raw_fp16_head32_8t_r2_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state_fp16, float* __restrict__ out, float* __restrict__ ss_out,
    int k_heads, float eps, float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    // Each CTA owns 32 consecutive v rows of one head (4 CTAs/head, 128 CTAs total).
    // 8 threads cooperate per row; each lane owns 2 uint4 fragments (16 FP16 elems)
    // across both tokens, halving live state VGPRs vs. the 4T/row staged baseline.
    static_assert(kHeadDim == 128 && kRawFp16HeadFloats == 8192);
    alignas(16) __shared__ float q[128], k[128];
    __shared__ float v[32], y[32], warp[8];
    // Fetch each argument only in the phase that uses it to preserve register
    // pressure headroom on mp_21.
    struct Args {
        const float *qkv, *decay, *share;
        float *state, *out, *ss, *snap;
        std::size_t stride;
        unsigned mask;
        int keys;
        float eps;
    };
    __shared__ volatile Args a;
    if (threadIdx.x == 0) {
        a.qkv = qkv;
        a.decay = decay;
        a.share = share;
        a.state = state_fp16;
        a.out = out;
        a.ss = ss_out;
        a.snap = snap_state;
        a.stride = snap_stride;
        a.mask = snaps;
        a.keys = k_heads;
        a.eps = eps;
    }
    __syncthreads();

    // Recompute lane offsets after each phase instead of keeping derived
    // addresses live across updates.
    const auto index = []() {
        int tid = int(threadIdx.x);
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(tid));
#endif
        return tid;
    };
    const auto state_offset = [&]() {
        const int tid = index();
        return int(blockIdx.x) * (32 * 16) + (tid >> 3) * 16 + (tid & 7);
    };

    uint4 s0, s1;
    {
        const uint4* src = reinterpret_cast<const uint4*>(a.state) + state_offset();
        s0 = src[0];
        s1 = src[8];
    }
    const auto store = [&](float* base) {
        uint4* dst = reinterpret_cast<uint4*>(base) + state_offset();
        dst[0] = s0;
        dst[8] = s1;
    };

    // Keep unroll 1 to avoid the suspected mcc unroll-2 codegen issue seen in X102.
#pragma unroll 1
    for (int t = 0; t < 2; ++t) {
        {
            const int h = int(blockIdx.x) >> 2;
            const int tid = index();
            const int kh = a.keys;
            const float* src = a.qkv + t * (2 * kh + 32) * 128;
            const float z = src[((h & (kh - 1)) + (tid >> 7) * kh) * 128 + (tid & 127)];
            float sq = z * z;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if ((tid & 31) == 0) warp[tid >> 5] = sq;
            __syncthreads();
            const int w = (tid >> 7) * 4;
            const float norm = (warp[w] + warp[w + 1]) + (warp[w + 2] + warp[w + 3]);
            const float z_norm = z * herd::musa_math::rsqrtf_fast(norm + a.eps);
            if (tid < 128) q[tid] = z_norm * 0.08838834764831845f;
            else k[tid - 128] = z_norm;
            if (tid < 32) v[tid] = src[2 * kh * 128 + int(blockIdx.x) * 32 + tid];
        }
        __syncthreads();
        {
            const int h = int(blockIdx.x) >> 2;
            const int tid = index();
            const int local_r = tid >> 3;
            const int g = tid & 7;
            int col = g * 8;
            const float dc = a.decay[t * 32 + h];
            const float p0 = raw_fp16_dot8_decay(s0, dc, k + col);
            const float p1 = raw_fp16_dot8_decay(s1, dc, k + col + 64);
            // Order-preserving 0-ULP reduction matching 4T/row:
            // ((p0 + p1_4t) + p2_4t) + p3_4t, then xor 1, xor 2.
            const float p0_hi = __shfl_xor_sync(0xffffffffu, p0, 4);
            const float p1_hi = __shfl_xor_sync(0xffffffffu, p1, 4);
            float pred = ((p0 + p0_hi) + p1) + p1_hi;
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);
            pred = __shfl_sync(0xffffffffu, pred, (tid & ~7) | (g & 3));
            const float delta = (v[local_r] - pred) * a.share[t * 32 + h];

            float o0 = 0.0f;
            float o1 = 0.0f;
            // Retire one unpacked fragment before expanding the next.
            const auto update = [&](uint4 state, int offset, float& acc) {
#if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(state.x), "+R"(state.y), "+R"(state.z), "+R"(state.w), "+R"(acc) :: "memory");
                asm volatile("" : "+R"(col));
#endif
                return raw_fp16_update8_dotq(state, dc, delta, k + col + offset, q + col + offset, acc);
            };
            s0 = update(s0, 0, o0);
            s1 = update(s1, 64, o1);

            const float o0_hi = __shfl_xor_sync(0xffffffffu, o0, 4);
            const float o1_hi = __shfl_xor_sync(0xffffffffu, o1, 4);
            float o = ((o0 + o0_hi) + o1) + o1_hi;
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            if (g == 0) y[local_r] = o;
        }
        __syncthreads();
        {
            const int tid = index();
            if (tid < 32) {
                const float o = y[tid];
                const int tile = t * 128 + int(blockIdx.x);
                a.out[tile * 32 + tid] = o;
                float sq = o * o;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if (tid == 0) a.ss[tile] = sq;
            }
        }
        const unsigned mask = a.mask;
        if (a.snap && leap_snap_hit(mask, t)) {
            store(a.snap + leap_snap_off(a.stride, mask, t));
        }
    }
    store(a.state);
}
