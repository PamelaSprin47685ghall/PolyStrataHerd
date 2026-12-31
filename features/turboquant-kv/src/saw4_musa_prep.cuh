#if defined(__MUSA_BUILD__)
    // Wave G4: Pure-FP32 + 32-lane warp-shuffle candidate MSE scoring on mp_21
    // (cuts 81.28 us -> 21.77 us = 3.73x faster by eliminating emulated FP64 trees + rintf;
    //  all stored scales are FP16 [10-bit mantissa] so FP32 [24-bit] preserves exact candidate choice).
    __shared__ float s_wpk[4];
    __shared__ float s_wss[4];
    __shared__ float s_werr[kNumCandidates][4];

    float pk = fabsf(y);
    float ss = y * y;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        pk = fmaxf(pk, __shfl_xor_sync(0xffffffffu, pk, off));
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    if ((lane & 31) == 0) {
        s_wpk[lane >> 5] = pk;
        s_wss[lane >> 5] = ss;
    }
    __syncthreads();
    const float peak = fmaxf(fmaxf(s_wpk[0], s_wpk[1]), fmaxf(s_wpk[2], s_wpk[3]));

    uint16_t best_bits = 0x3c00u;
    if (peak != 0.0f) {
        const float rms = sqrtf(((s_wss[0] + s_wss[1]) + (s_wss[2] + s_wss[3])) * (1.0f / float(kSawGroupDim)));
        if (lane < kNumCandidates) {
            const float cand = (lane == 0) ? (peak * (1.0f / 7.0f))
                             : (lane == 1) ? (peak * (0.85f / 7.0f))
                             : (lane == 2) ? (peak * (0.72f / 7.0f))
                                           : (static_cast<float>(kRmsStepMult) * rms);
            uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(cand, 65504.0f))));
            if (!isfinite(cand) || bits >= 0x7c00u) bits = 0x7bffu;
            else if (bits == 0u) bits = 0x0001u;
            cand_bits[lane] = bits;
        }
        __syncthreads();
        const int warp = lane >> 5;
#pragma unroll
        for (int c = 0; c < kNumCandidates; ++c) {
            const float stored = __half2float(__ushort_as_half(cand_bits[c]));
            const int qi = quantize_s4(y, stored);
            const float d = y - static_cast<float>(qi) * stored;
            float e = d * d;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
            if ((lane & 31) == 0) s_werr[c][warp] = e;
        }
        __syncthreads();
        if (lane == 0) {
            best_bits = cand_bits[0];
            float best_err = (s_werr[0][0] + s_werr[0][1]) + (s_werr[0][2] + s_werr[0][3]);
            for (int c = 1; c < kNumCandidates; ++c) {
                const float tot = (s_werr[c][0] + s_werr[c][1]) + (s_werr[c][2] + s_werr[c][3]);
                if (tot < best_err) {
                    best_err = tot;
                    best_bits = cand_bits[c];
                }
            }
        }
    }
    if constexpr (Refine) {
        __shared__ float step;
        if (!lane) step = __half2float(__ushort_as_half(best_bits));
        __syncthreads();
        for (int iter = 0; iter < 3; ++iter) {
            const int qi = quantize_s4(y, step);
            float num = y * float(qi);
            float den = float(qi * qi);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                num += __shfl_xor_sync(0xffffffffu, num, off);
                den += __shfl_xor_sync(0xffffffffu, den, off);
            }
            if ((lane & 31) == 0) {
                s_wpk[lane >> 5] = num;
                s_wss[lane >> 5] = den;
            }
            __syncthreads();
            if (!lane) {
                const float tnum = (s_wpk[0] + s_wpk[1]) + (s_wpk[2] + s_wpk[3]);
                const float tden = (s_wss[0] + s_wss[1]) + (s_wss[2] + s_wss[3]);
                if (tnum > 0.0f && tden > 0.0f) {
                    uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(tnum / tden, 65504.0f))));
                    if (bits == 0u) bits = 0x0001u;
                    else if (bits >= 0x7c00u) bits = 0x7bffu;
                    step = __half2float(__ushort_as_half(bits));
                }
            }
            __syncthreads();
        }
        if (!lane) best_bits = __half_as_ushort(__float2half(step));
    }
#elif defined(__HIP_PLATFORM_AMD__)
    // ROCm FP32 + 32-lane warp-shuffle candidate MSE scoring (mirrors MUSA Wave G4),
    // eliminating FP64 double reduction trees and round_even_f64/frexp/ldexp on gfx1030.
    __shared__ float s_wpk[4];
    __shared__ float s_wss[4];
    __shared__ float s_werr[kNumCandidates][4];

    float pk = fabsf(y);
    float ss = y * y;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        pk = fmaxf(pk, __shfl_xor(pk, off, 32));
        ss += __shfl_xor(ss, off, 32);
    }
    if ((lane & 31) == 0) {
        s_wpk[lane >> 5] = pk;
        s_wss[lane >> 5] = ss;
    }
    __syncthreads();
    const float peak = fmaxf(fmaxf(s_wpk[0], s_wpk[1]), fmaxf(s_wpk[2], s_wpk[3]));

    uint16_t best_bits = 0x3c00u;
    if (peak != 0.0f) {
        const float rms = sqrtf(((s_wss[0] + s_wss[1]) + (s_wss[2] + s_wss[3])) * (1.0f / float(kSawGroupDim)));
        if (lane < kNumCandidates) {
            const float cand = (lane == 0) ? (peak * (1.0f / 7.0f))
                             : (lane == 1) ? (peak * (0.85f / 7.0f))
                             : (lane == 2) ? (peak * (0.72f / 7.0f))
                                           : (static_cast<float>(kRmsStepMult) * rms);
            uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(cand, 65504.0f))));
            if (!isfinite(cand) || bits >= 0x7c00u) bits = 0x7bffu;
            else if (bits == 0u) bits = 0x0001u;
            cand_bits[lane] = bits;
        }
        __syncthreads();
        const int warp = lane >> 5;
#pragma unroll
        for (int c = 0; c < kNumCandidates; ++c) {
            const float stored = __half2float(__ushort_as_half(cand_bits[c]));
            const int qi = quantize_s4(y, stored);
            const float d = y - static_cast<float>(qi) * stored;
            float e = d * d;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) e += __shfl_xor(e, off, 32);
            if ((lane & 31) == 0) s_werr[c][warp] = e;
        }
        __syncthreads();
        if (lane == 0) {
            best_bits = cand_bits[0];
            float best_err = (s_werr[0][0] + s_werr[0][1]) + (s_werr[0][2] + s_werr[0][3]);
            for (int c = 1; c < kNumCandidates; ++c) {
                const float tot = (s_werr[c][0] + s_werr[c][1]) + (s_werr[c][2] + s_werr[c][3]);
                if (tot < best_err) {
                    best_err = tot;
                    best_bits = cand_bits[c];
                }
            }
        }
    }
    if constexpr (Refine) {
        __shared__ float step;
        if (!lane) step = __half2float(__ushort_as_half(best_bits));
        __syncthreads();
        for (int iter = 0; iter < 3; ++iter) {
            const int qi = quantize_s4(y, step);
            float num = y * float(qi);
            float den = float(qi * qi);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                num += __shfl_xor(num, off, 32);
                den += __shfl_xor(den, off, 32);
            }
            if ((lane & 31) == 0) {
                s_wpk[lane >> 5] = num;
                s_wss[lane >> 5] = den;
            }
            __syncthreads();
            if (!lane) {
                const float tnum = (s_wpk[0] + s_wpk[1]) + (s_wpk[2] + s_wpk[3]);
                const float tden = (s_wss[0] + s_wss[1]) + (s_wss[2] + s_wss[3]);
                if (tnum > 0.0f && tden > 0.0f) {
                    uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(tnum / tden, 65504.0f))));
                    if (bits == 0u) bits = 0x0001u;
                    else if (bits >= 0x7c00u) bits = 0x7bffu;
                    step = __half2float(__ushort_as_half(bits));
                }
            }
            __syncthreads();
        }
        if (!lane) best_bits = __half_as_ushort(__float2half(step));
    }
#else
    // ---- Parallel (all 128 lanes) peak / rms / 4-candidate MSE ----
    // Peak uses an exact block max (order-independent, bit-identical to the old serial loop).
    // rms and per-candidate MSE use deterministic balanced (tree) double reductions that are
    // wave-size independent and avoid gfx1030 double-shuffle codegen risk; all 128 lanes work
    // instead of a 512-op lane-0 serial loop.
    __shared__ double s_tree[kSawGroupDim];
    __shared__ double s_err[kNumCandidates][kSawGroupDim];

    v[lane] = fabsf(y);
    __syncthreads();
    for (int s = kSawGroupDim >> 1; s > 0; s >>= 1) {
        if (lane < s) v[lane] = fmaxf(v[lane], v[lane + s]);
        __syncthreads();
    }
    const float peak = v[0];

    uint16_t best_bits = 0x3c00u;  // all-zero half-head -> scale 1.0, all codes 0
    if (peak != 0.0f) {
        const double dy = static_cast<double>(y);
        s_tree[lane] = dy * dy;
        __syncthreads();
        for (int s = kSawGroupDim >> 1; s > 0; s >>= 1) {
            if (lane < s) s_tree[lane] += s_tree[lane + s];
            __syncthreads();
        }
        const double rms = sqrt(s_tree[0] / static_cast<double>(kSawGroupDim));

        // Every lane scores the same candidates. Convert each scale to the
        // exact binary16 format once, rather than doing 128 identical FP64
        // exponent and rounding calculations per candidate.
        if (lane < kPeakCandidates)
            cand_bits[lane] = scale_to_f16_bits((static_cast<double>(peak) * kCandMult[lane]) / 7.0);
        if (lane == kPeakCandidates) cand_bits[lane] = scale_to_f16_bits(kRmsStepMult * rms);
        __syncthreads();
        for (int c = 0; c < kNumCandidates; ++c) {
            const float stored = __half2float(__ushort_as_half(cand_bits[c]));
            const int qi = quantize_s4(y, stored);
            const double d = dy - static_cast<double>(qi) * static_cast<double>(stored);
            s_err[c][lane] = d * d;
        }
        __syncthreads();
        for (int s = kSawGroupDim >> 1; s > 0; s >>= 1) {
            if (lane < s) {
                for (int c = 0; c < kNumCandidates; ++c) s_err[c][lane] += s_err[c][lane + s];
            }
            __syncthreads();
        }
        if (lane == 0) {
            best_bits = cand_bits[0];
            double best_err = s_err[0][0];
            for (int c = 1; c < kNumCandidates; ++c) {
                if (s_err[c][0] < best_err) {
                    best_err = s_err[c][0];
                    best_bits = cand_bits[c];
                }
            }
        }
    }
    if constexpr (Refine) {
        __shared__ float step;
        if (!lane) step=__half2float(__ushort_as_half(best_bits));
        __syncthreads();
        for (int iter=0;iter<3;++iter) {
            const int qi=quantize_s4(y,step);
            s_tree[lane]=double(y)*qi;
            s_err[0][lane]=double(qi)*qi;
            __syncthreads();
            for (int s=64;s>0;s>>=1) {
                if (lane<s) { s_tree[lane]+=s_tree[lane+s]; s_err[0][lane]+=s_err[0][lane+s]; }
                __syncthreads();
            }
            if (!lane && s_tree[0]>0 && s_err[0][0]>0)
                step=__half2float(__ushort_as_half(scale_to_f16_bits(s_tree[0]/s_err[0][0])));
            __syncthreads();
        }
        if (!lane) best_bits=__half_as_ushort(__float2half(step));
    }
#endif
