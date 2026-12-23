#pragma once

// Included inside gdn_leap.hip with the raw FP16 device helpers in scope.
__global__ void __launch_bounds__(256, 4)
leap_q4_gdn_raw_fp16_head32_staged_r2_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state_fp16, float* __restrict__ out, float* __restrict__ ss_out,
    int k_heads, float eps, float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    // Each CTA owns 64 consecutive v rows of one head. A lane owns the
    // same four interleaved uint4s for both tokens, including the FP16 round-trip.
    static_assert(kHeadDim == 128 && kRawFp16HeadFloats == 8192);
    alignas(16) __shared__ float q[128], k[128];
    __shared__ float v[64], y[64], warp[8];
    // Fetch each argument only in the phase that uses it. Hoisting all pointers
    // across the recurrence loses the register saving on mp_21.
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
    // addresses live across all four updates.
    const auto index = []() {
        int tid = int(threadIdx.x);
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(tid));
#endif
        return tid;
    };
    const auto state_offset = [&]() {
        const int tid = index();
        return int(blockIdx.x) * (64 * 16) + (tid >> 2) * 16 + (tid & 3);
    };
    uint4 s0, s1, s2, s3;
    {
        const uint4* src = reinterpret_cast<const uint4*>(a.state) + state_offset();
        s0 = src[0];
        s1 = src[4];
        s2 = src[8];
        s3 = src[12];
    }
    const auto store = [&](float* base) {
        uint4* dst = reinterpret_cast<uint4*>(base) + state_offset();
        dst[0] = s0;
        dst[4] = s1;
        dst[8] = s2;
        dst[12] = s3;
    };
#pragma unroll 2
    for (int t = 0; t < 2; ++t) {
        {
            const int h = int(blockIdx.x) >> 1;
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
            // The 64-lane load also keeps the two LM barriers in separate
            // machine basic blocks on mp_21. The next barrier publishes q/k/v.
            if (tid < 64) v[tid] = src[2 * kh * 128 + int(blockIdx.x) * 64 + tid];
        }
        __syncthreads();
        {
            const int h = int(blockIdx.x) >> 1;
            int col = (index() & 3) * 8;
            const float dc = a.decay[t * 32 + h];
            float pred = raw_fp16_dot8_decay(s0, dc, k + col);
            pred += raw_fp16_dot8_decay(s1, dc, k + col + 32);
            pred += raw_fp16_dot8_decay(s2, dc, k + col + 64);
            pred += raw_fp16_dot8_decay(s3, dc, k + col + 96);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);
            const float delta = (v[index() >> 2] - pred) * a.share[t * 32 + h];
            float o = 0.0f;
            // Retire one unpacked fragment before expanding the next. The
            // accumulator stays FP32 and the updates keep the original FMA order.
            const auto update = [&](uint4 state, int offset) {
#if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(state.x), "+R"(state.y), "+R"(state.z), "+R"(state.w), "+R"(o) :: "memory");
                asm volatile("" : "+R"(col));
#endif
                return raw_fp16_update8_dotq(state, dc, delta, k + col + offset, q + col + offset, o);
            };
            s0 = update(s0, 0);
            s1 = update(s1, 32);
            s2 = update(s2, 64);
            s3 = update(s3, 96);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            if ((index() & 3) == 0) y[index() >> 2] = o;
        }
        __syncthreads();
        {
            const int tid = index();
            if (tid < 64) {
                const float o = y[tid];
                const int tile = t * 64 + int(blockIdx.x);
                a.out[tile * 64 + tid] = o;
                float sq = o * o;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if ((tid & 31) == 0) a.ss[tile * 2 + (tid >> 5)] = sq;
            }
        }
        const unsigned mask = a.mask;
        if (a.snap && leap_snap_hit(mask, t)) {
            store(a.snap + leap_snap_off(a.stride, mask, t));
        }
        // Next token writes v and warp, not y. Its first barrier precedes
        // reuse of q/k, and the previous update finished before the y read.
    }
    store(a.state);
}
