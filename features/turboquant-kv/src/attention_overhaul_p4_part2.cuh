template<bool Exact, bool ColdDp4a = false>
__global__ void __launch_bounds__(128, 8) ov_saw_skinny(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, float* rec, int kv_heads, int64_t pos, const long long* at,
    int room, int delta, float scale, int splits, int stride,
    int window = 0, int ring = 0) {
#if defined(__MUSA_BUILD__)
    ov_saw_regq_scan<false, ColdDp4a>(query, kc, ks, vc, vs, rec, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, blockIdx.x, blockIdx.y,
        nullptr, INT_MAX, nullptr, window, ring);
#else
    ov_saw_skinny_scan<Exact>(query, kc, ks, vc, vs, rec, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, blockIdx.x, blockIdx.y,
        nullptr, INT_MAX, nullptr, 8, window, ring);
#endif
}

template<bool ColdDp4a = false>
__global__ void __launch_bounds__(128, 8) ov_saw_selected(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ counts, int capacity, float* __restrict__ rec,
    int heads, int kv_heads, int first_tok, int splits, int stride, float scale) {
    const int row = blockIdx.z, token = first_tok + row;
    const int32_t cnt = counts[token];
    const int visible = cnt < 0 ? 0 : (cnt > capacity ? capacity : cnt);
    const int32_t* tok_ids = ids + size_t(token) * capacity;
#if defined(__MUSA_BUILD__)
    ov_saw_regq_scan<true, ColdDp4a>(
        query + size_t(token) * heads * 256, kc, ks, vc, vs,
        rec + size_t(row) * heads * stride, kv_heads,
        0, visible, visible, scale, splits, stride, blockIdx.x, blockIdx.y,
        nullptr, INT_MAX, tok_ids);
#else
    ov_saw_skinny_scan<false, true, false, true>(
        query + size_t(token) * heads * 256, kc, ks, vc, vs,
        rec + size_t(row) * heads * stride, kv_heads,
        0, visible, visible, scale, splits, stride, blockIdx.x, blockIdx.y,
        nullptr, INT_MAX, tok_ids, heads / kv_heads);
#endif
}

// A workgroup shares each packed KV load across the eight heads and up to four
// adjacent query tokens. Keep the 4-bit data packed in LDS; a wave evaluates
// four queries over 32 keys, and each value lane accumulates four channels.
template<int Tokens>
__global__ void __launch_bounds__(256, 2) ov_saw_split(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, float* rec, int heads, int kv_heads, int64_t pos,
    const long long* at, int room, int tokens, int first, int total, bool whole,
    float scale, int splits, int stride) {
    constexpr int Q = Tokens * 8, Groups = Q / 4, Tile = 256 / Groups;
    constexpr int Shares = 4 / Tokens;
    union SharedQueryReduce {
        float query[256][Q];
        float reduce[(Shares - 1) * Q * 256 + 1];
    };
    alignas(16) __shared__ SharedQueryReduce shared;
    auto& q = shared.query;
    auto& reduce = shared.reduce;
    __shared__ uint32_t codes[Tile][33];
    __shared__ float scales[Tile][2], scores[Q][Tile + 1], weights[Tile][Q], shrink[Q];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int kh = blockIdx.x, split = blockIdx.y, head0 = kh * 8;
    const int64_t p = at ? *at : pos;
    const int delta = whole ? total : first + tokens;
    const int64_t n = ov_visible(p, delta, room);
    const int64_t span = (n + splits - 1) / splits;
    const int64_t begin = split * span, end = min(n, begin + span);
    for (int i = tid; i < Q * 256; i += 256) {
        const int t = i / 2048, h = (i >> 8) & 7, d = i & 255;
        q[d][t * 8 + h] = t < tokens ? query[(size_t(first + t) * heads + head0 + h) * 256 + d] : 0.f;
    }
    __syncthreads();
    const int dg = tid & 63, tg = (tid >> 6) % Tokens, share = (tid >> 6) / Tokens;
    float acc[8][4]{};
    float mx[Tokens], sum[Tokens]{};
#pragma unroll
    for (int t = 0; t < Tokens; ++t) mx[t] = -INFINITY;
    auto stage = [&](const uint8_t* c, const uint16_t* s, int64_t start, int count) {
        for (int i = tid; i < count * 8; i += 256) {
            const int r = i >> 3, j = i & 7;
            const uint4 x = reinterpret_cast<const uint4*>(c)[(size_t(start + r) * kv_heads + kh) * 8 + j];
            auto* dst = codes[r] + 4 * j;
            dst[0] = x.x; dst[1] = x.y; dst[2] = x.z; dst[3] = x.w;
        }
        for (int i = tid; i < count; i += 256) {
            const auto* src = s + (size_t(start + i) * kv_heads + kh) * 2;
            scales[i][0] = __half2float(__ushort_as_half(src[0]));
            scales[i][1] = __half2float(__ushort_as_half(src[1]));
        }
    };
    const int token = w % Groups >> 1;
    const int64_t visible = ov_visible(p, whole ? total : first + token + 1, room);
    for (int64_t base = begin; base < end; base += Tile) {
        const int count = int(min(int64_t(Tile), end - base));
        stage(kc, ks, base, count);
        __syncthreads();
        const int r = (w / Groups) * 32 + lane, group = w % Groups;
        float dot[4]{};
        if (r < count) {
            for (int half = 0; half < 2; ++half) {
                float partial[4]{};
                for (int j = 0; j < 16; ++j) {
                    const uint32_t x = codes[r][half * 16 + j];
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        const float k = float(ov_s4_unpack_nib(x >> (4 * d)));
                        const float4 v = *reinterpret_cast<const float4*>(&q[half * 128 + j * 8 + d][group * 4]);
                        partial[0] = fmaf(k, v.x, partial[0]); partial[1] = fmaf(k, v.y, partial[1]);
                        partial[2] = fmaf(k, v.z, partial[2]); partial[3] = fmaf(k, v.w, partial[3]);
                    }
                }
#pragma unroll
                for (int h = 0; h < 4; ++h) dot[h] = fmaf(partial[h], scales[r][half], dot[h]);
            }
        }
        const bool valid = token < tokens && r < count && base + r < visible;
#pragma unroll
        for (int h = 0; h < 4; ++h) scores[group * 4 + h][r] = valid ? dot[h] * scale : -INFINITY;
        __syncthreads();
        stage(vc, vs, base, count);
#if defined(__MUSA_BUILD__)
        __shared__ float s_sm[256];
        const int rbase = int(threadIdx.x) - lane;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int h = t * 8 + w;
            float peak = mx[t];
            for (int j = lane; j < count; j += 32) peak = fmaxf(peak, scores[h][j]);
            s_sm[threadIdx.x] = peak;
            __syncthreads();
            if (lane < 8) {
                s_sm[rbase + lane] = fmaxf(fmaxf(s_sm[rbase + lane], s_sm[rbase + lane + 8]),
                                           fmaxf(s_sm[rbase + lane + 16], s_sm[rbase + lane + 24]));
            }
            __syncthreads();
            if (lane == 0) {
                const float* p = s_sm + rbase;
                s_sm[rbase] = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])),
                                    fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7])));
            }
            __syncthreads();
            peak = s_sm[rbase];
            __syncthreads();
            const float f = peak == -INFINITY ? 1.f : expf(mx[t] - peak);
            float z = 0.f;
            for (int j = lane; j < count; j += 32) {
                const float v = peak == -INFINITY ? 0.f : expf(scores[h][j] - peak);
                weights[j][h] = v;
                z += v;
            }
            s_sm[threadIdx.x] = z;
            __syncthreads();
            if (lane < 8) {
                s_sm[rbase + lane] = (s_sm[rbase + lane] + s_sm[rbase + lane + 8]) +
                                     (s_sm[rbase + lane + 16] + s_sm[rbase + lane + 24]);
            }
            __syncthreads();
            if (lane == 0) {
                const float* p = s_sm + rbase;
                s_sm[rbase] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
            }
            __syncthreads();
            z = s_sm[rbase];
            __syncthreads();
            sum[t] = fmaf(sum[t], f, z);
            mx[t] = peak;
            if (lane == 0) shrink[h] = f;
        }
#else
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int h = t * 8 + w;
            float peak = mx[t];
            for (int j = lane; j < count; j += 32) peak = fmaxf(peak, scores[h][j]);
            for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
            const float f = peak == -INFINITY ? 1.f : expf(mx[t] - peak);
            float z = 0.f;
            for (int j = lane; j < count; j += 32) {
                const float v = peak == -INFINITY ? 0.f : expf(scores[h][j] - peak);
                weights[j][h] = v;
                z += v;
            }
            for (int d = 16; d; d >>= 1) z += __shfl_xor(z, d, 32);
            sum[t] = fmaf(sum[t], f, z);
            mx[t] = peak;
            if (lane == 0) shrink[h] = f;
        }
#endif
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[h][d] *= shrink[tg * 8 + h];
        for (int j = share; j < count; j += Shares) {
            const uint32_t packed = codes[j][dg >> 1] >> ((dg & 1) * 16);
            const float s = scales[j][dg >> 5];
            float v[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) v[d] = float(ov_s4_unpack_nib(packed >> (4 * d))) * s;
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int d = 0; d < 4; ++d) acc[h][d] = fmaf(weights[j][tg * 8 + h], v[d], acc[h][d]);
        }
        __syncthreads();
    }
    if constexpr (Shares > 1) {
        if (share) {
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int d = 0; d < 4; ++d)
                    reduce[((share - 1) * Q + tg * 8 + h) * 256 + 4 * dg + d] = acc[h][d];
        }
        __syncthreads();
    }
    if (share == 0 && tg < tokens) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float* dst = rec + (size_t(tg) * heads + head0 + h) * stride + split * kRecord + 2 + 4 * dg;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                float x = acc[h][d];
#pragma unroll
                for (int s = 1; s < Shares; ++s) x += reduce[((s - 1) * Q + tg * 8 + h) * 256 + 4 * dg + d];
                dst[d] = x;
            }
        }
    }
    if (lane == 0) {
        for (int t = 0; t < tokens; ++t) {
            float* dst = rec + (size_t(t) * heads + head0 + w) * stride + split * kRecord;
            dst[0] = mx[t]; dst[1] = sum[t];
        }
    }
}

// ---- decode ------------------------------------------------------------------

// A split's record is its maximum, its exponential sum and 256 rotated value sums.
// One block owns every query head that reads the same kv head, so a key's K row
// and its Turbo3 V blocks are read once for all of them; the softmax recurrence
// stays per head in its original order.
template<bool Selected = false>
__device__ void ov_split_core(const float* query, const int8_t* k_codes,
                              const uint16_t* k_scales, const unsigned char* v_blocks,
                              float* workspace, int heads, int kv_heads, int64_t p,
                              int64_t delta, int room, int stride, int first, int total,
                              int split_width, float scale, bool q8_values, int split,
                              int kh, int row, const uint16_t* v_scales, int codec_id,
                              const int32_t* ids = nullptr) {
    (void) total;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int hpb = heads / kv_heads, head0 = kh * hpb;
    const int width = kv_heads * 256;
    const int per_head = width / 128;   // 50-byte groups a row: kv_heads * 2
    const int64_t n = ov_visible(p, delta, room);
    const int64_t begin = int64_t(split) * split_width;
    const int64_t end = begin + split_width < n ? begin + split_width : n;
    __shared__ float scores[8][kHeadsPerKvMax], weights[8][kHeadsPerKvMax];
    __shared__ float old_weight[kHeadsPerKvMax], running_max[kHeadsPerKvMax];
    __shared__ float denominator[kHeadsPerKvMax];
    // The queries stay in shared memory for the whole key loop.  Reading them from
    // global once a key cost eight floats a head a key of L1 traffic that competed
    // with the K row, on the one path where every block is short of work already.
    __shared__ float q_sh[kHeadsPerKvMax][256];
    float acc[kHeadsPerKvMax];
    if (tid < hpb) { running_max[tid] = -INFINITY; denominator[tid] = 0.0f; }
    for (int h = 0; h < hpb; ++h) acc[h] = 0.0f;
    for (int h = 0; h < hpb; ++h)
        q_sh[h][tid] = query[(int64_t(first + row) * heads + head0 + h) * 256 + tid];
    __syncthreads();
    for (int64_t base = begin; base < end; base += 8) {
        const int64_t cell = base + warp;
        const bool live = cell < end;
        const int64_t key = Selected && live ? ids[cell] : cell;
        float kreg[8], sreg[8];
        if (live) {
            // A warp is one key of the batch, and a lane's eight values are the eight
            // 32-element groups, so the scale of group t is exactly scales[t]: the row
            // is read straight from the cache with no staging copy and no barrier.
            if (codec_id == int(KvCodec::kSaw4K4V)) {
                const unsigned char* krow = reinterpret_cast<const unsigned char*>(k_codes) +
                                            (key * kv_heads + kh) * 128;
                const uint16_t* ks_pair = k_scales + (key * kv_heads + kh) * 2;
                const float ks0 = __half2float(*reinterpret_cast<const __half*>(ks_pair));
                const float ks1 = __half2float(*reinterpret_cast<const __half*>(ks_pair + 1));
                for (int t = 0; t < 8; ++t) {
                    const int d = lane + t * 32;
                    const unsigned nib = (krow[d >> 1] >> ((d & 1) << 2)) & 15u;
                    kreg[t] = float(ov_s4_unpack_nib(nib));
                    sreg[t] = (t < 4) ? ks0 : ks1;
                }
            } else if (codec_id == int(KvCodec::kTurbo4K3V)) {
                // A lane's eight values are lane + t*32, so they span both of the kv
                // head's 128-value blocks.  The block scale is folded into kreg and
                // sreg stays 1.0f, which keeps the three-way multiply below in the
                // same shape as the Q8 path.
                const unsigned char* krow = reinterpret_cast<const unsigned char*>(k_codes) +
                                            key * (long long) ((width / 128) * 66);
                for (int t = 0; t < 8; ++t) {
                    kreg[t] = ov_unpack4(krow, int64_t(kh) * 256 + lane + t * 32);
                    sreg[t] = 1.0f;
                }
            } else {
                const int8_t* codes = k_codes + key * (long long) width + int64_t(kh) * 256;
                const uint16_t* scales = k_scales + key * (long long)(width / 32) + int64_t(kh) * 8;
                for (int t = 0; t < 8; ++t) kreg[t] = float(codes[lane + t * 32]);
                for (int t = 0; t < 8; ++t) sreg[t] = __half2float(*reinterpret_cast<const __half*>(scales + t));
            }
        }
        float dots[kHeadsPerKvMax];
        for (int h = 0; h < hpb; ++h) {
            float dot = 0.0f;
            if (live) {
                for (int t = 0; t < 8; ++t) dot += (q_sh[h][lane + t * 32] * kreg[t]) * sreg[t];
                for (int off = 16; off; off >>= 1) dot += __shfl_xor(dot, off, 32);
            }
            dots[h] = dot;
        }
        // Lanes 0..hpb-1 each write one head's score, so the block stops serialising
        // eight stores through lane 0.  The lane-per-head layout that made the fast
        // path's score kernel cheap was measured here too and is a loss: D9 reverted it.
        if (lane < hpb) scores[warp][lane] = live ? dots[lane] * scale : -INFINITY;
        __syncthreads();
        if (tid < hpb) {
            const int h = tid;
            float mx = running_max[h];
            for (int i = 0; i < 8; ++i) mx = fmaxf(mx, scores[i][h]);
            old_weight[h] = running_max[h] == -INFINITY ? 0.0f : expf(running_max[h] - mx);
            float sum = denominator[h] * old_weight[h];
            for (int i = 0; i < 8; ++i) {
                weights[i][h] = scores[i][h] == -INFINITY ? 0.0f : expf(scores[i][h] - mx);
                sum += weights[i][h];
            }
            running_max[h] = mx;
            denominator[h] = sum;
        }
        // The eight warps above read stage[warp][...] as K codes; every other thread
        // has already run past its own reads and would start writing V values into
        // the same shared rows. Without this barrier a warp could pick up another
        // key's decoded V float where it expects an int8 code, which poisons the
        // score and, through the softmax recurrence, every later batch.
        __syncthreads();
        float value[8];
        for (int i = 0; i < 8 && base + i < end; ++i) {
            const int64_t key_id = Selected ? ids[base + i] : base + i;
            if (q8_values) {
                // The diagnostic Q8 value row: width codes then width/32 scales.
                const unsigned char* vrow = v_blocks + key_id * (long long)(width + width / 16);
                const int8_t* vc = reinterpret_cast<const int8_t*>(vrow) + int64_t(kh) * 256;
                const __half* vs = reinterpret_cast<const __half*>(vrow + width) + int64_t(kh) * 8;
                value[i] = float(vc[tid]) * __half2float(vs[tid >> 5]);
            } else if (codec_id == int(KvCodec::kSaw4K4V)) {
                value[i] = ov_unpack_saw4_at(v_blocks, v_scales, key_id, kv_heads, kh, tid);
            } else {
                value[i] = ov_unpack(v_blocks + (key_id * kv_heads + kh) * (per_head / kv_heads) * 50 +
                                     int64_t(tid / 128) * 50, tid & 127);
            }
        }
        for (int h = 0; h < hpb; ++h) acc[h] *= old_weight[h];
        for (int i = 0; i < 8 && base + i < end; ++i)
            for (int h = 0; h < hpb; ++h) acc[h] += weights[i][h] * value[i];
        __syncthreads();
    }
    if (tid < hpb) {
        float* record = workspace + (int64_t(row) * heads + head0 + tid) * stride + int64_t(split) * kRecord;
        record[0] = running_max[tid];
        record[1] = denominator[tid];
    }
    for (int h = 0; h < hpb; ++h) {
        float* record = workspace + (int64_t(row) * heads + head0 + h) * stride + int64_t(split) * kRecord;
        record[2 + tid] = acc[h];
    }
}

// Merge split states with the log-sum-exp identity, then one inverse rotation per
// 128-value group of the output row rather than one per key or per split.
__device__ void ov_merge_core(const float* records, float* out, int splits, bool skip_wht) {
    const int tid = threadIdx.x;
    __shared__ float mx, denom, rotated[256];
    // One warp scans the splits and shfl-reduces, so a long-context merge walks its
    // sixty-four records two-deep instead of serially on a single thread.  This is
    // the cost that made a shorter kSplitTarget a net loss when it was measured.
    float m = -INFINITY, total = 0.0f;
    if (tid < 32) {
        for (int s = tid; s < splits; s += 32) m = fmaxf(m, records[int64_t(s) * kRecord]);
        for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        for (int s = tid; s < splits; s += 32) {
            const float* r = records + int64_t(s) * kRecord;
            if (r[1] > 0.0f) total += r[1] * expf(r[0] - m);
        }
        for (int off = 16; off; off >>= 1) total += __shfl_xor(total, off, 32);
    }
    if (tid == 0) {
        mx = m;
        denom = total;
    }
    __syncthreads();
    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float* r = records + int64_t(s) * kRecord;
        if (r[1] > 0.0f) acc += r[2 + tid] * expf(r[0] - mx);
    }
    if (skip_wht) {
        out[tid] = denom > 0.0f ? acc / denom : 0.0f;
        return;
    }
    rotated[tid] = ov_signed(acc, ov_sign2, tid & 127);
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float a = rotated[tid], b = rotated[tid ^ step];
        __syncthreads();
        rotated[tid] = (tid & step) ? b - a : a + b;
        __syncthreads();
    }
    // One reciprocal for the block, and a finite one: a denormal denominator would make
    // kUnit / denom infinite and a zero accumulator row would then be 0 * inf.
    const float inv = denom > 1e-30f ? kUnit / denom : 0.0f;
    out[tid] = ov_signed(rotated[tid] * inv, ov_sign1, tid & 127);
}

// Normalize split weights once. Two waves form a worker, with one wave per
// H128 group. Fewer workers carry more independent split stripes per lane;
// the stripe-local FMAs and the final sum are still in the original order.
template<int Parts, int Workers = Parts>
__device__ __forceinline__ void ov_saw_skinny_merge_row(
    const float* rec, float* out, int stride, int splits, int head,
    const float* qg_gate = nullptr, void* ph128_out = nullptr,
    int heads = 0, int ph128_total_rows = 0, int ph128_row_idx = 0) {
    constexpr int Local = Parts / Workers;
    // Wave M8-B1: factors[] is strictly dead once the split-accumulation loop finishes;
    // aliasing factors[] and partial[] in a shared union + convergent WAR barrier keeps
    // Parts=4, Workers=2 static SMEM at 2,056 B (mp_21 ELF ~2,592 B <= 3,072 B cliff, 0-ULP!).
    __shared__ union {
#if 0 // Wave X3.5 (CF-06b): 32-CTA merge is contention-free; warp-shuffle WHT128 beats 7-barrier SMEM by -31.7 us/GPU & -512 B SMEM
        struct {
            float factors[kSkinnySplits];
            float red[32];
            float mx;
        } init;
        float wht[2][256];
#endif
        float factors[kSkinnySplits];
        float partial[(Workers - 1) * Local * 256 + 1];
    } smem_m;
    __shared__ float denom;
    const int tid = threadIdx.x, lane = tid & 31, group = (tid >> 5) & 1, part = tid >> 6;
    const float* base = rec + size_t(head) * stride;
#if 0 // Wave X3.5 (CF-06b): 32-CTA merge is contention-free (1 CTA/Cluster); warp-shuffle WHT128 + native SFU ov_saw_expf wins by -31.7 us/GPU & -512 B SMEM.
    if (tid < 32) {
        float m_loc = -INFINITY;
        for (int s = lane; s < splits; s += 32) m_loc = fmaxf(m_loc, base[s * kRecord]);
        smem_m.init.red[lane] = m_loc;
    }
    __syncthreads();
    if (tid == 0) {
        smem_m.init.mx = herd::musa_reduce::reduce32_max_tree(smem_m.init.red);
    }
    __syncthreads();
    if (tid < 32) {
        const float m = smem_m.init.mx;
        float total_loc = 0.f;
        for (int s = lane; s < splits; s += 32) {
            const float* r = base + s * kRecord;
            const float f = r[1] > 0.f ? ov_saw_expf(r[0] - m) : 0.f;
            smem_m.init.factors[s] = f;
            total_loc = fmaf(f, r[1], total_loc);
        }
        smem_m.init.red[lane] = total_loc;
    }
    __syncthreads();
    if (tid == 0) {
        const float total = herd::musa_reduce::reduce32_sum_tree(smem_m.init.red);
        denom = total > 0.f ? kUnit / total : 0.f;
    }
    __syncthreads();
    const bool active_worker = (Parts == 1) ? (tid < 64) : true;
    float sums[Local][4]{};
    if (active_worker) {
        if constexpr (Local == 1) {
#pragma unroll 4
            for (int s = part; s < splits; s += Parts) {
                const float f = smem_m.init.factors[s];
                if (f == 0.f) continue;
                const float* src = base + s * kRecord + 2 + group * 128 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) sums[0][j] = fmaf(f, src[j * 32], sums[0][j]);
            }
        } else {
#pragma unroll 2
            for (int s = part * Local; s < splits; s += Parts) {
#pragma unroll
                for (int k = 0; k < Local; ++k) if (s + k < splits) {
                    const float f = smem_m.init.factors[s + k];
                    if (f == 0.f) continue;
                    const float* src = base + (s + k) * kRecord + 2 + group * 128 + lane;
#pragma unroll
                    for (int j = 0; j < 4; ++j) sums[k][j] = fmaf(f, src[j * 32], sums[k][j]);
                }
            }
        }
    }
    auto& acc = sums[0];
    if constexpr (Parts > 1) {
        if constexpr (Workers > 1) __syncthreads();
        if (part) {
#pragma unroll
            for (int k = 0; k < Local; ++k)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    smem_m.partial[((part - 1) * Local + k) * 256 + group * 128 + j * 32 + lane] = sums[k][j];
        }
        if constexpr (Workers > 1) __syncthreads();
        if (part == 0) {
#pragma unroll
            for (int k = 1; k < Local; ++k)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] += sums[k][j];
#pragma unroll
            for (int k = 0; k < Parts - Local; ++k)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[j] += smem_m.partial[k * 256 + group * 128 + j * 32 + lane];
        }
        // Convergent WAR guard: part==0 finishes reading smem_m.partial before writing smem_m.wht[0].
        __syncthreads();
    } else {
        // Convergent WAR guard: finishes reading smem_m.init.factors before writing smem_m.wht[0].
        __syncthreads();
    }
    if ((Parts == 1 && tid < 64) || (Parts > 1 && part == 0)) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            smem_m.wht[0][group * 128 + j * 32 + lane] = ov_signed(acc[j], ov_sign2, j * 32 + lane);
        }
    }
    __syncthreads();
    if constexpr (Workers == 2) {
        ov_saw_wht128_store_smem_128t(smem_m.wht, denom, out, head, tid);
    } else {
        ov_saw_wht128_store_smem_64t(smem_m.wht, denom, out, head, tid);
    }
#else
    if (tid < 32) {
        float m = -INFINITY;
        for (int s = lane; s < splits; s += 32) m = fmaxf(m, base[s * kRecord]);
        for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        float total = 0.f;
        for (int s = lane; s < splits; s += 32) {
            const float* r = base + s * kRecord;
            const float f = r[1] > 0.f ? ov_saw_expf(r[0] - m) : 0.f;
            smem_m.factors[s] = f;
            total = fmaf(f, r[1], total);
        }
        for (int off = 16; off; off >>= 1) total += __shfl_xor(total, off, 32);
        if (lane == 0) denom = total > 0.f ? kUnit / total : 0.f;
    }
    __syncthreads();
    if constexpr (Parts == 1) if (tid >= 64) return;
    float sums[Local][4]{};
    if constexpr (Local == 1) {
#pragma unroll 4
        for (int s = part; s < splits; s += Parts) {
            const float f = smem_m.factors[s];
            if (f == 0.f) continue;
            const float* src = base + s * kRecord + 2 + group * 128 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) sums[0][j] = fmaf(f, src[j * 32], sums[0][j]);
        }
    } else {
#pragma unroll 2
        for (int s = part * Local; s < splits; s += Parts) {
#pragma unroll
            for (int k = 0; k < Local; ++k) if (s + k < splits) {
                const float f = smem_m.factors[s + k];
                if (f == 0.f) continue;
                const float* src = base + (s + k) * kRecord + 2 + group * 128 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) sums[k][j] = fmaf(f, src[j * 32], sums[k][j]);
            }
        }
    }
    auto& acc = sums[0];
    if constexpr (Parts > 1) {
        // Convergent WAR guard: ensure all workers finish reading smem_m.factors before
        // any worker writes smem_m.partial (strictly outside `if (part)` -> zero divergence!).
        if constexpr (Workers > 1) __syncthreads();
        if (part)
#pragma unroll
            for (int k = 0; k < Local; ++k)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    smem_m.partial[((part - 1) * Local + k) * 256 + group * 128 + j * 32 + lane] = sums[k][j];
        if constexpr (Workers > 1) __syncthreads();
        if (part) return;
#pragma unroll
        for (int k = 1; k < Local; ++k)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += sums[k][j];
#pragma unroll
        for (int k = 0; k < Parts - Local; ++k)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[j] += smem_m.partial[k * 256 + group * 128 + j * 32 + lane];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = ov_signed(acc[j], ov_sign2, j * 32 + lane);
    ov_wht128_wave(acc, lane);
    if (ph128_out != nullptr && qg_gate != nullptr) {
        // Wave X4-A: Fuse QSA sigmoid(qg_gate) + 2x128 independent per-head compact U8 quantization
        // directly into e->q8_ and skip FP32 `att_`/`out` write (+0 B SMEM, 0 divergent barriers).
        const int grp = group; // 0 -> dims [0..127], 1 -> dims [128..255]
        const float* g_ptr = qg_gate + size_t(head) * 512u + 256u + size_t(grp * 128 + lane);
        float v0 = ov_signed(acc[0] * denom, ov_sign1, 0 * 32 + lane);
        float v1 = ov_signed(acc[1] * denom, ov_sign1, 1 * 32 + lane);
        float v2 = ov_signed(acc[2] * denom, ov_sign1, 2 * 32 + lane);
        float v3 = ov_signed(acc[3] * denom, ov_sign1, 3 * 32 + lane);
#if defined(__MUSA_ARCH__)
        v0 *= herd::musa_math::sigmoidf_fast(g_ptr[0 * 32]);
        v1 *= herd::musa_math::sigmoidf_fast(g_ptr[1 * 32]);
        v2 *= herd::musa_math::sigmoidf_fast(g_ptr[2 * 32]);
        v3 *= herd::musa_math::sigmoidf_fast(g_ptr[3 * 32]);
#else
        auto sig_f = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };
        v0 *= sig_f(g_ptr[0 * 32]);
        v1 *= sig_f(g_ptr[1 * 32]);
        v2 *= sig_f(g_ptr[2 * 32]);
        v3 *= sig_f(g_ptr[3 * 32]);
#endif
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = fmaxf(am, __shfl_xor(am, 16, 32));
        am = fmaxf(am, __shfl_xor(am, 8, 32));
        am = fmaxf(am, __shfl_xor(am, 4, 32));
        am = fmaxf(am, __shfl_xor(am, 2, 32));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        const float inv = (am > 0.f) ? (127.f / am) : 0.f;
        const float hsc = (am > 0.f) ? (am * (1.f / 127.f)) : 0.f;
        auto q_u8 = [&](float x) -> uint32_t {
            if (!(am > 0.f)) return 128u;
#if defined(__MUSA_ARCH__)
            int q = __float2int_rn(x * inv);
#else
            int q = int(rintf(x * inv));
#endif
            q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
            return uint32_t(q + 128);
        };
        const uint32_t b0 = q_u8(v0), b1 = q_u8(v1), b2 = q_u8(v2), b3 = q_u8(v3);
        const size_t n_in_ph = size_t(heads) * 256u;
        auto* base_u8 = static_cast<uint8_t*>(ph128_out);
        uint8_t* dst_u8 = base_u8 + size_t(ph128_row_idx) * n_in_ph + size_t(head) * 256u + size_t(grp * 128 + lane);
        dst_u8[0 * 32] = static_cast<uint8_t>(b0);
        dst_u8[1 * 32] = static_cast<uint8_t>(b1);
        dst_u8[2 * 32] = static_cast<uint8_t>(b2);
        dst_u8[3 * 32] = static_cast<uint8_t>(b3);
        uint32_t lsum = b0 + b1 + b2 + b3;
        lsum += __shfl_xor(lsum, 16, 32);
        lsum += __shfl_xor(lsum, 8, 32);
        lsum += __shfl_xor(lsum, 4, 32);
        lsum += __shfl_xor(lsum, 2, 32);
        lsum += __shfl_xor(lsum, 1, 32);
        if (lane == 0) {
            const size_t n_heads_ph = size_t(heads) * 2u;
            auto* h_scale = reinterpret_cast<float*>(base_u8 + size_t(ph128_total_rows) * n_in_ph);
            auto* h_bias = reinterpret_cast<int32_t*>(
                base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
            const size_t head_base = size_t(ph128_row_idx) * n_heads_ph + size_t(head * 2);
            h_scale[head_base + grp] = hsc;
            h_bias[head_base + grp] = int32_t(131072u - (lsum << 3));
        }
        return;
    } else {
        float* dst = out + size_t(head) * 256 + group * 128 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j * 32] = ov_signed(acc[j] * denom, ov_sign1, j * 32 + lane);
    }
#endif
}

template<int Parts, int Workers = Parts>
__global__ void ov_saw_skinny_merge(const float* rec, float* out, int stride, int splits,
                                    const float* qg_gate = nullptr, void* ph128_out = nullptr,
                                    int heads = 0, int ph128_total_rows = 0, int ph128_row_idx = 0) {
    ov_saw_skinny_merge_row<Parts, Workers>(
        rec, out, stride, splits, blockIdx.x,
        qg_gate, ph128_out, heads, ph128_total_rows, ph128_row_idx);
}

#if defined(__MUSA_BUILD__)
template<int Parts, int Workers = Parts>
__global__ void ov_saw_skinny_merge_window(const float* rec, float* out, int heads, int first,
                                           int stride, int splits,
                                           const float* qg_gate = nullptr, void* ph128_out = nullptr,
                                           int ph128_total_rows = 0) {
    const int t = int(blockIdx.y);
    const int row_idx = first + t;
    ov_saw_skinny_merge_row<Parts, Workers>(
        rec + size_t(t) * size_t(heads) * size_t(stride),
        out + size_t(row_idx) * size_t(heads) * 256u,
        stride, splits, blockIdx.x,
        qg_gate ? (qg_gate + size_t(row_idx) * size_t(heads) * 512u) : nullptr,
        ph128_out, heads, ph128_total_rows, row_idx);
}
#endif

#if defined(__MUSA_BUILD__)
// Two-stage fuse merge: the scan kernels above run with
// FuseMode == kFusedMulti but only write rec (exact kSplit header+values layout); this
// stream-ordered kernel then merges each (token, kv-head) group of 2..16 split records.
// Math is line-for-line the former in-scan last-arriver epilogue: tid0 serially computes
// m = max(top_s over sum_s>0), fac[s] = sum_s>0 ? exp(top_s-m) : 0, total = sum(fac*sum),
// shrink = total>0 ? kUnit/total : 0; every thread accumulates v0/v1 over splits in
// ascending s order and the 128T ping-pong WHT128 store applies ov_signed(..., ov_sign2).
// No warp shuffle/ballot/global atomic: stream order makes rec visible, no arrival needed.
// Static SMEM: union{ float smem_v[2][256] (2048 B); fuse{fac[16]} (64 B) }
//   => sizeof(smem_u) == 2048 B <= 3072 B (4-Cluster cliff). done_shrink is an
//   independent __shared__ float (4 B) outside the union: aliasing it at
//   smem_v[0][16] let the smem_v[0][tid] store clobber it before the WHT use.
__device__ __forceinline__ void ov_saw_skinny_fuse_merge_kh(
    const float* __restrict__ rec, float* __restrict__ out, int stride, int splits, int kh) {
    alignas(16) __shared__ union {
        float smem_v[2][256];  // 2048 B
        struct {
            float fac[kMusaQsaFuseMaxSplits];  // 64 B
        } fuse;
    } smem_u;
    __shared__ float s_shrink;
    static_assert(sizeof(smem_u) + sizeof(s_shrink) <= 3072u,
                  "ov_saw_skinny_fuse_merge_kh SMEM must stay <= 3072 B (4-Cluster cliff)");
    static_assert(sizeof(smem_u) == sizeof(smem_u.smem_v),
                  "fuse scratch must alias inside smem_v without growing SMEM");
    if (splits < 1 || splits > kMusaQsaFuseMaxSplits) return;  // Launch gate guarantees 2..16.
    const int tid = int(threadIdx.x);
    float (*smem_v)[256] = smem_u.smem_v;
#pragma unroll 1
    for (int hh = 0; hh < 8; ++hh) {
        const int head = kh * 8 + hh;
        const float* vrec = rec + size_t(head) * size_t(stride);
        if (tid == 0) {
            float m = -INFINITY;
            for (int s = 0; s < splits; ++s) {
                const float sum_s = vrec[size_t(s) * size_t(kRecord) + 1u];
                if (sum_s > 0.f) m = fmaxf(m, vrec[size_t(s) * size_t(kRecord)]);
            }
            float total = 0.f;
            for (int s = 0; s < splits; ++s) {
                const float top_s = vrec[size_t(s) * size_t(kRecord)];
                const float sum_s = vrec[size_t(s) * size_t(kRecord) + 1u];
                const float f = sum_s > 0.f ? ov_saw_expf(top_s - m) : 0.f;
                smem_u.fuse.fac[s] = f;
                total += f * sum_s;
            }
            s_shrink = total > 0.f ? kUnit / total : 0.f;
        }
        __syncthreads();

        float v0 = 0.f, v1 = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float f = smem_u.fuse.fac[s];
            if (f == 0.f) continue;
            const float* src = vrec + size_t(s) * size_t(kRecord) + 2u;
            v0 = fmaf(f, src[tid], v0);
            v1 = fmaf(f, src[128 + tid], v1);
        }
        __syncthreads();
        smem_v[0][tid]       = ov_signed(v0, ov_sign2, tid);
        smem_v[0][128 + tid] = ov_signed(v1, ov_sign2, tid);
        __syncthreads();
        ov_saw_wht128_store_smem_128t(smem_v, s_shrink, out, head, tid);
        if (hh < 7) __syncthreads();
    }
}

// grid: (kv_heads, tokens); rec token t lives at rec + t*heads*stride, out row first+t.
__global__ void __launch_bounds__(128, 8) ov_saw_skinny_fuse_merge_window(
    const float* rec, float* out, int heads, int first, int stride, int splits, int tokens) {
    const int t = int(blockIdx.y);
    if (t >= tokens) return;
    const int kh = int(blockIdx.x);
    ov_saw_skinny_fuse_merge_kh(rec + size_t(t) * size_t(heads) * size_t(stride),
                                out + size_t(first + t) * size_t(heads) * 256u,
                                stride, splits, kh);
}
#endif

template<int Parts, int Workers = Parts>
__global__ void ov_saw_selected_merge(const float* rec, float* out, int heads, int stride,
                                      int first_tok, int splits,
                                      const float* qg_gate = nullptr, void* ph128_out = nullptr,
                                      int ph128_total_rows = 0) {
    const int row = blockIdx.y;
    const int row_idx = first_tok + row;
    ov_saw_skinny_merge_row<Parts, Workers>(
        rec + size_t(row) * heads * stride,
        out + size_t(row_idx) * heads * 256,
        stride, splits, blockIdx.x,
        qg_gate ? (qg_gate + size_t(row_idx) * size_t(heads) * 512u) : nullptr,
        ph128_out, heads, ph128_total_rows, row_idx);
}

#if defined(__MUSA_BUILD__)
template<bool ColdDp4a = false, bool Cold16Fast = false>
__global__ void __launch_bounds__(128, 8) ov_saw_selected_seqs(
    Saw4SelectedSeqs seqs, int heads, int kv_heads, int width, int splits, float scale) {
    (void)Cold16Fast;
    const int q_idx = int(blockIdx.z);
    const int slot = q_idx / width;
    const int token = q_idx % width;
    if (slot >= seqs.n) return;
    const auto& row = seqs.row[slot];
    if (token >= row.tokens || row.capacity <= 0) return;
    const int32_t cnt = row.counts[token];
    const int visible = cnt < 0 ? 0 : (cnt > row.capacity ? row.capacity : cnt);
    const int32_t* tok_ids = row.ids + size_t(token) * size_t(row.capacity);
    ov_saw_regq_scan<true, ColdDp4a>(
        row.q + size_t(token) * size_t(heads) * 256u,
        reinterpret_cast<const uint8_t*>(row.k_codes), row.k_scales,
        row.v_blocks, row.v_scales,
        row.score + size_t(token) * size_t(heads) * size_t(row.score_stride),
        kv_heads, 0, visible, visible, scale, splits, row.score_stride,
        blockIdx.x, blockIdx.y, nullptr, INT_MAX, tok_ids);
}

template<int Parts, int Workers = Parts>
__global__ void __launch_bounds__(128, 4) ov_saw_selected_merge_seqs(
    Saw4SelectedSeqs seqs, int heads, int width, int splits,
    void* ph128_out = nullptr, int ph128_total_rows = 0) {
    const int q_idx = int(blockIdx.y);
    const int slot = q_idx / width;
    const int token = q_idx % width;
    if (slot >= seqs.n) return;
    const auto& row = seqs.row[slot];
    if (token >= row.tokens || row.capacity <= 0) return;
    const int row_idx = row.row_base + token;
    ov_saw_skinny_merge_row<Parts, Workers>(
        row.score + size_t(token) * size_t(heads) * size_t(row.score_stride),
        row.out + size_t(token) * size_t(heads) * 256u,
        row.score_stride, splits, blockIdx.x,
        row.qg_gate ? (row.qg_gate + size_t(token) * size_t(heads) * 512u) : nullptr,
        ph128_out, heads, ph128_total_rows, row_idx);
}
#endif

__host__ __device__ int saw_splits(int room, int capacity) {
    const int requested = (room - 1) / 64 + 1;
    const int capped = requested < kSkinnySplits ? requested : kSkinnySplits;
    return capped < capacity ? capped : capacity;
}

__device__ const Turbo3SeqsRow& saw_row(const Turbo3Seqs& seqs, int slot) { return seqs.row[slot]; }
__device__ const Turbo3SeqsRow& saw_row(const Turbo3SeqsRow* rows, int slot) { return rows[slot]; }

// Pack each query once, rather than once per key split. The vector layout
// is [packed word][scoring lane], matching the four-lane dot product.
template<class Rows>
__global__ __launch_bounds__(128) void ov_saw_pack_seqs(Rows seqs, int heads, float scale) {
    const auto& row = saw_row(seqs, blockIdx.z);
    const int r = blockIdx.y, kh = blockIdx.x;
    if (r >= row.tokens || row.keys <= 0) return;
    const float* query = row.q + size_t(r * heads + kh * 8) * 256;
    // Merge is the next user of this output slice. Use it for the packed query
    // between submission and merge, without claiming another scratch arena.
    float* scratch = row.out + size_t(r * heads + kh * 8) * 256;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    float first_step, next_step;
    const uint4 first = ov_saw_pack_query(reinterpret_cast<const float4*>(query) + wave * 64 + lane * 2,
                                        lane, scale, first_step);
    const uint4 next = ov_saw_pack_query(reinterpret_cast<const float4*>(query) + (wave + 4) * 64 + lane * 2,
                                       lane, scale, next_step);
    __syncthreads(); // All inputs read even when the caller uses an in-place output.
    const int j = (lane & 3) + ((lane >> 2) & 1) * 4;
    const int d = (lane >> 3) + wave * 4;
    auto* packed = saw_packed_query(scratch);
    packed[j * 32 + d] = first;
    packed[j * 32 + d + 16] = next;
    if (!lane) {
        auto* steps = reinterpret_cast<float*>(packed + 256);
        steps[wave] = first_step;
        steps[wave + 4] = next_step;
    }
}

// One grid over stripes (x), head groups (y) and causal queries (z). Each
// query retains its own split bounds and merge tree, without cross-row barriers.
template<class Rows, bool Packed = false, bool ColdDp4a = false>
__global__ __launch_bounds__(128, 8) void ov_saw_skinny_seqs(Rows seqs, int kv_heads, float scale, int width) {
    const int q = blockIdx.z, r = q % width;
    const auto& row = saw_row(seqs, q / width);
    if (r >= row.tokens || row.keys <= 0) return;
    const int capacity = row.score_stride / (row.tokens * kRecord);
    const int room = row.room(r);
    const int splits = saw_splits(room, capacity);
    const int split = blockIdx.x, kh = blockIdx.y;
    if (split >= splits) return;
    const int stride = saw_splits(row.max_room(), capacity) * kRecord;
    const int heads = kv_heads * 8, main = heads - row.tail_heads;
    float* records = row.score + size_t(r * main) * stride;
    float* tail = row.score_tail ? row.score_tail + size_t(r * row.tail_heads) * stride : nullptr;
#if defined(__MUSA_BUILD__)
    ov_saw_regq_scan<false, ColdDp4a>(row.q + size_t(r * heads) * 256,
        reinterpret_cast<const uint8_t*>(row.k_codes), row.k_scales,
        row.v_blocks, row.v_scales, records, kv_heads, *row.at, room, r + 1, scale,
        splits, stride, kh, split, tail, main, nullptr, row.window, row.ring);
#else
    ov_saw_skinny_scan<false, true, Packed>((Packed ? row.out : row.q) + size_t(r * heads) * 256,
        reinterpret_cast<const uint8_t*>(row.k_codes), row.k_scales,
        row.v_blocks, row.v_scales, records, kv_heads, *row.at, room, r + 1, scale,
        splits, stride, kh, split, tail, main, nullptr, 8, row.window, row.ring);
#endif
}

#if defined(__MUSA_BUILD__)
template<class Rows>
__global__ __launch_bounds__(256, 4) void ov_saw_skinny_seqs_256t_dual(Rows seqs, int kv_heads, float scale, int width) {
    const int q = blockIdx.z, r = q % width;
    const auto& row = saw_row(seqs, q / width);
    if (r >= row.tokens || row.keys <= 0) return;
    const int capacity = row.score_stride / (row.tokens * kRecord);
    const int room = row.room(r);
    const int splits = saw_splits(room, capacity);
    const int split = blockIdx.x, kh = blockIdx.y;
    if (split >= splits) return;
    const int stride = saw_splits(row.max_room(), capacity) * kRecord;
    const int heads = kv_heads * 8, main = heads - row.tail_heads;
    float* records = row.score + size_t(r * main) * stride;
    float* tail = row.score_tail ? row.score_tail + size_t(r * row.tail_heads) * stride : nullptr;
    ov_saw_regq_scan_256t_dual<false>(row.q + size_t(r * heads) * 256,
        reinterpret_cast<const uint8_t*>(row.k_codes), row.k_scales,
        row.v_blocks, row.v_scales, records, kv_heads, *row.at, room, r + 1, scale,
        splits, stride, kh, split, tail, main, nullptr, row.window, row.ring);
}
#endif



template<class Rows, int Workers = 4>
__global__ void ov_saw_skinny_merge_seqs(Rows seqs, int heads) {
    const auto& row = saw_row(seqs, blockIdx.z);
    const int r = blockIdx.y;
    if (r >= row.tokens || row.keys <= 0) return;
    const int capacity = row.score_stride / (row.tokens * kRecord);
    const int split_count = saw_splits(row.room(r), capacity);
    const int stride = saw_splits(row.max_room(), capacity) * kRecord;
    const int h = blockIdx.x, main_heads = heads - row.tail_heads;
    const float* records = h < main_heads
        ? row.score + size_t(r * main_heads + h) * stride
        : row.score_tail + size_t(r * row.tail_heads + h - main_heads) * stride;
    float* out = row.out + size_t(r * heads + h) * 256;
#if defined(__MUSA_BUILD__)
    // Wave M8-B1: Instantiate ONLY ov_saw_skinny_merge_row<4, Workers> (handles any split_count >= 1
    // bit-identically with 0-ULP!) so mcc does not sum function-scope __shared__ SMEM of two
    // distinct template instantiations (<4,2> + <1> = 3,084 B -> 3,612 B > 3 KiB cliff -> now ~2,592 B!).
    ov_saw_skinny_merge_row<4, Workers>(records, out, stride, split_count, 0);
#else
    if (split_count >= 32) ov_saw_skinny_merge_row<4, Workers>(records, out, stride, split_count, 0);
    else ov_saw_skinny_merge_row<1>(records, out, stride, split_count, 0);
#endif
}

template<class Rows>
void ov_launch_saw_seqs(const Rows& rows, int slots, int width, int splits, int kv_heads, float scale, hipStream_t stream) {
    const int heads = 8 * kv_heads;
    const dim3 scan(splits, kv_heads, width * slots), merge(heads, width, slots);
#if defined(__HIP_PLATFORM_AMD__)
    // A single draft does not amortize a third launch. Keep the two-node
    // path for narrow launch bounds (which are fixed for a captured graph).
    if (width <= 2) {
        ov_saw_skinny_seqs<<<scan, 128, 0, stream>>>(rows, kv_heads, scale, width);
        ov_saw_skinny_merge_seqs<<<merge, 256, 0, stream>>>(rows, heads);
    } else {
        ov_saw_pack_seqs<<<dim3(kv_heads, width, slots), 128, 0, stream>>>(rows, heads, scale);
        ov_saw_skinny_seqs<Rows, true><<<scan, 128, 0, stream>>>(rows, kv_heads, scale, width);
        ov_saw_skinny_merge_seqs<Rows, 2><<<merge, 128, 0, stream>>>(rows, heads);
    }
#elif defined(__MUSA_BUILD__)
    if (ov_musa_qsa_cold_dp4a_enabled())
        ov_saw_skinny_seqs<Rows, false, true><<<scan, 128, 0, stream>>>(rows, kv_heads, scale, width);
    else if (ov_musa_qsa_256t_dual_enabled())
        ov_saw_skinny_seqs_256t_dual<Rows><<<scan, 256, 0, stream>>>(rows, kv_heads, scale, width);
    else
        ov_saw_skinny_seqs<Rows, false, false><<<scan, 128, 0, stream>>>(rows, kv_heads, scale, width);
    ov_saw_skinny_merge_seqs<Rows, 2><<<merge, 128, 0, stream>>>(rows, heads);
#else
    ov_saw_skinny_seqs<<<scan, 128, 0, stream>>>(rows, kv_heads, scale, width);
    ov_saw_skinny_merge_seqs<<<merge, 256, 0, stream>>>(rows, heads);
#endif
}

// A split's records for one sequence, at the blocks the merge below reads: the
// grid carries the split and the kv head, blockIdx.z the token of the call.
// Two blocks a CU (128 VGPR a thread) so the score stage's per-head queries and the
// value stage's per-key weights both stay in registers; the same cap the fast path needs.
__global__ void __launch_bounds__(256, 2)
    ov_split(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                         const unsigned char* v_blocks, float* workspace,
                         int heads, int kv_heads, int64_t pos, bool whole,
                         const long long* at, int room, int stride,
                         int first, int total, int split_width, float scale,
                         bool q8_values, const uint16_t* v_scales, int codec_id) {
    const int row = blockIdx.z;
    const int64_t p = at ? *at : pos;
    const int64_t delta = whole ? int64_t(total) : int64_t(first) + int64_t(row) + 1;
    ov_split_core(query, k_codes, k_scales, v_blocks, workspace, heads, kv_heads, p, delta,
                  room, stride, first, total, split_width, scale, q8_values, blockIdx.x,
                  blockIdx.y, row, v_scales, codec_id);
}

__global__ void __launch_bounds__(256, 2) ov_split_selected(
    const float* query, const int8_t* k_codes, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales, int codec,
    const int32_t* ids, const int32_t* counts, int capacity, float* score,
    int heads, int kv_heads, int stride, int first, int split_width, float scale) {
    const int row = blockIdx.z, token = first + row;
    ov_split_core<true>(query, k_codes, k_scales, v_blocks, score, heads, kv_heads,
        0, counts[token], capacity, stride, first, 0, split_width, scale, false,
        blockIdx.x, blockIdx.y, row, v_scales, codec, ids + size_t(token) * capacity);
}

__global__ void ov_merge(const float* workspace, float* output, int heads, int stride,
                         int first, int splits, bool skip_wht) {
    const int head = blockIdx.x, row = blockIdx.y;
    ov_merge_core(workspace + (int64_t(row) * heads + head) * stride,
                  output + (int64_t(first + row) * heads + head) * 256, splits, skip_wht);
}

// Every sequence of a batched step in one launch pair: blockIdx.z is the sequence,
// so two sequences cost the launches one does. The token rides in blockIdx.y beside
// the kv head, and a sequence narrower than the widest one just returns early.
__global__ void __launch_bounds__(256, 2)
    ov_split_seqs(Turbo3Seqs seqs, int heads, int kv_heads, float scale) {
    const int r = blockIdx.z;
    const Turbo3SeqsRow row = seqs.row[r];
    const int kh = blockIdx.y % kv_heads, tok = blockIdx.y / kv_heads;
    // An empty sequence is not launched for, but a caller may hand one over; without
    // this guard it would write a -INFINITY maximum and a zero denominator, and the
    // merge would then compute exp(-inf - (-inf)) = NaN.
    if (tok >= row.tokens || row.keys <= 0) return;
    const int splits = ov_splits_for(row.keys);
    if (int(blockIdx.x) >= splits) return;
    const int split_width = int((int64_t(row.keys) + splits - 1) / splits);
    // delta below carries tok + 1, so p is the sequence's first position and nothing
    // else: adding tok here would count the token twice.
    const int64_t p = row.at ? *row.at : int64_t(row.keys) - int64_t(row.tokens);
    const int cid = int(ov_effective_codec(row.codec, row.k_turbo4));
    ov_split_core(row.q, row.k_codes, row.k_scales, row.v_blocks, row.score, heads, kv_heads,
                  p, int64_t(tok) + 1, row.keys, ov_row_stride(row.keys), 0, row.tokens,
                  split_width, scale, false, blockIdx.x, kh, tok, row.v_scales, cid);
}

__global__ void ov_merge_seqs(Turbo3Seqs seqs, int heads) {
    const int r = blockIdx.z;
    const Turbo3SeqsRow row = seqs.row[r];
    const int head = blockIdx.x, tok = blockIdx.y;
    if (tok >= row.tokens || row.keys <= 0) return;
    const int stride = ov_row_stride(row.keys);
    // All non-diagnostic codecs (Turbo3V, Turbo4K3V, SAW4K4V v2) keep V in the same
    // 128-pt Rademacher WHT rotated domain, so every sequence runs the inverse WHT.
    ov_merge_core(row.score + (int64_t(tok) * heads + head) * stride,
                  row.out + (int64_t(tok) * heads + head) * 256, ov_splits_for(row.keys),
                  /*skip_wht=*/false);
}

// The gate and the record budget of the merged path, shared by the single and the
// batched entry point so both pick the same splits for the same shape.
struct OvPlan {
    int room;
    int splits;
    int split_width;
};

OvPlan ov_plan(const long long* at, int64_t pos, int tokens, int max_keys, int score_stride,
               int chunk) {
    OvPlan plan{};
    plan.room = at ? max_keys : (max_keys > 0 ? max_keys : int(pos + tokens));
    const int capacity = std::max(1, score_stride / kRecord);
    const int want = chunk > 0 && chunk < capacity ? chunk : capacity;
    const int by_keys = int((int64_t(plan.room) + kSplitTarget - 1) / kSplitTarget);
    plan.splits = std::max(1, std::min(std::min(want, by_keys), kMaxSplits));
    plan.split_width = int((int64_t(plan.room) + plan.splits - 1) / plan.splits);
    return plan;
}

void ov_launch_split(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                     const unsigned char* v_blocks, float* output, int heads, int kv_heads,
                     int64_t pos, int tokens, bool whole, float scale, void* stream,
                     bool q8_values, float* score, int score_stride,
                     const long long* at, int max_keys, int chunk, int first,
                     const uint16_t* v_scales, KvCodec eff, bool exact_saw = false,
