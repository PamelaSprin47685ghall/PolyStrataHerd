__device__ __forceinline__ float ov_saw_expf(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::expf_fast(x);
#else
    return expf(x);
#endif
}

__device__ __constant__ unsigned ov_sign1[4] = {
    0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u
};
__device__ __constant__ unsigned ov_sign2[4] = {
    0x16ACEE90u, 0x3F628FDCu, 0xB7A5357Au, 0xBEA56562u
};
// Turbo4 K: 16-level Lloyd-Max for a unit-variance Gaussian, scaled by 1/sqrt(128)
// to match the post-WHT component variance (4001-point grid, 60 iterations, SQNR
// 20.18 dB).  Copied verbatim from the repository's 4-bit experiment so both
// compare value for value; the table is not antisymmetric at the small end and
// must not be recomputed.  Each 66-byte block is {FP16 least-squares scale, 64
// bytes of two four-bit indices, low nibble first}, so the scale is inside the
// block and no per-32 scale read survives on this path.
__device__ __constant__ float ov_centroids4[16] = {
    -0.236085253f, -0.176638749f, -0.136559678f, -0.104832337f,
    -0.077886394f, -0.053665824f, -0.031243261f, -0.010162168f,
     0.010470113f,  0.031551077f,  0.053827894f,  0.078026885f,
     0.105005797f,  0.136559678f,  0.176638749f,  0.236085253f
};
// q is the lane's first value offset inside the row (kv head's 256-value half
// included).  128 values a block, so a caller that keeps its eight or sixty-four
// values inside one 128-value group reads a single block.
__device__ __forceinline__ float ov_unpack4(const unsigned char* row, int j) {
    const unsigned char* b = row + (j >> 7) * 66;
    const int i = j & 127;
    const unsigned q = (b[2 + (i >> 1)] >> (4 * (i & 1))) & 15u;
    return __half2float(*reinterpret_cast<const __half*>(b)) * ov_centroids4[q];
}

__host__ __device__ __forceinline__ KvCodec ov_effective_codec(KvCodec codec, bool k_turbo4) {
    return (codec == KvCodec::kTurbo3V && k_turbo4) ? KvCodec::kTurbo4K3V : codec;
}

__device__ __forceinline__ int ov_s4_unpack_nib(unsigned nib) {
    return static_cast<int>(nib << 28) >> 28;
}

__device__ __forceinline__ float ov_unpack_saw4_at(const unsigned char* codes,
                                                   const uint16_t* scales,
                                                   int64_t row, int kv_heads, int kh, int d) {
    const unsigned char byte = codes[(row * kv_heads + kh) * 128 + (d >> 1)];
    const unsigned nib = (byte >> ((d & 1) << 2)) & 15u;
    const float s = __half2float(*reinterpret_cast<const __half*>(
        scales + (row * kv_heads + kh) * 2 + (d >> 7)));
    return float(ov_s4_unpack_nib(nib)) * s;
}
constexpr int kRecord = 258;       // maximum, exponential sum, 256 rotated value sums
// Keys a split covers when the scratch allows it.  Shortening it to 8 was measured
// and is a loss: 512 keys then run 64 splits a kv head, and ov_merge walks those
// records serially on 16 blocks, so its 8.0 us at 16 splits against ov_split's
// 34.5 us turned into roughly 32 us against 12 -- dual stream 0.9237 to 0.8478.
// The split count is not the lever; ov_merge's one-block-a-head serial log-sum-exp
// is, and it has to be fixed before the splits can move.
constexpr int kSplitTarget = 32;
constexpr int kHeadsPerKvMax = 8;  // the group width the merged value kernel serves
// A ceiling on splits: 64 splits of a kv head already run 128 blocks over a 60-CU
// card, and 64 * kRecord floats a head is 16,512, so a full-context decode of two
// sequences needs 2 MiB of a 64 MiB scratch. Without the ceiling the record demand
// grew as 8 * keys and a 262144-key decode asked for more scratch than exists.
constexpr int kMaxSplits = 64;
constexpr int kSkinnySplits = 256;
// Keys a fused block scores into shared memory before its value pass.  A window costs
// 8 KiB of scores beside the 8 KiB of queries, so two blocks still fit a workgroup's
// 64 KiB, and every exponential of the window spreads over a warp a head instead of
// eight lanes doing all of them.
constexpr int kFuseKeys = 256;
constexpr float kUnit = 0.08838834764831845f;  // 1 / sqrt(128)

// A launch check is a driver round trip, and one per layer was measured as host
// stalls between graph replays; production keeps it to the argument checks.
#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
inline void ov_check(const char* what) {
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess) {
        std::fprintf(stderr, "herd::turbo3::%s: HIP launch failed: %s\n", what, hipGetErrorString(error));
        std::abort();
    }
}
#else
inline void ov_check(const char*) {}
#endif

// A row's split records: one kRecord block a split, as many splits as its key
// count wants at kSplitTarget keys each, and never fewer bytes than the keys.
// Host and device: the launches decide a split count with them, and the batched
// kernels pick the same numbers for the same shape.
__host__ __device__ inline int ov_splits_for(int keys) {
    const int by_keys = (keys + kSplitTarget - 1) / kSplitTarget;
    const int capped = by_keys < kMaxSplits ? by_keys : kMaxSplits;
    return capped < 1 ? 1 : capped;
}

__host__ __device__ inline int ov_row_stride(int keys) {
    // A row's record block is exactly its splits' records.  The old max(keys, ...)
    // form asked for one float a key, i.e. 16 Mi floats a token at 262144 keys, which
    // is the whole scratch for a single token.
    return ov_splits_for(keys) * kRecord;
}

__device__ __forceinline__ float ov_signed(float x, const unsigned* signs, int i) {
    return ((signs[i >> 5] >> (i & 31)) & 1u) ? -x : x;
}

// Bit-exact ALU lookup for antisymmetric ov_centroids[8] (zero memory/LDS/shfl).
__device__ __forceinline__ float ov_c3_alu(unsigned idx) {
    const unsigned a = (idx ^ ((idx & 4u) ? 0u : 3u)) & 3u;
    const float m01 = (a & 1u) ? 0.066822f : 0.021663f;
    const float m23 = (a & 1u) ? 0.190207f : 0.118786f;
    const float mag = (a & 2u) ? m23 : m01;
    return (idx & 4u) ? mag : -mag;
}

// Wave32 register-LUT lookup for exact 16-entry ov_centroids4 (1 load outside loop, 0 gathers inside).
__device__ __forceinline__ float ov_c4_lut_init(int lane) {
    return (lane & 31) < 16 ? ov_centroids4[lane & 15] : 0.0f;
}
__device__ __forceinline__ float ov_c4_lookup(float c4_lut, unsigned idx) {
    return __shfl(c4_lut, int(idx & 15u), 32);
}

// One 50-byte block: centroid[index] * norm, which is the value in the rotated
// basis. Nothing here rotates; the caller does that once per output row.
__device__ __forceinline__ float ov_unpack(const unsigned char* block, int i) {
    const float norm = __half2float(*reinterpret_cast<const __half*>(block));
    const unsigned index = ((block[2 + i / 4] >> (2 * (i % 4))) & 3u) |
                           (((block[34 + i / 8] >> (i % 8)) & 1u) << 2);
    return norm * ov_c3_alu(index);
}

__device__ __forceinline__ int64_t ov_visible(int64_t pos, int64_t delta, int capacity) {
    return pos >= int64_t(capacity) - delta ? capacity :
           pos <= -delta ? 0 : pos + delta;
}

__device__ __forceinline__ void ov_visible_window(
    int64_t pos, int64_t delta, int capacity, int window, int ring,
    int64_t* out_lo, int* out_n) {
    if (window <= 0 && ring <= 0) {
        *out_lo = 0;
        *out_n = int(ov_visible(pos, delta, capacity));
        return;
    }
    int64_t hi = pos + delta;
    if (hi < 0) hi = 0;
    if (ring <= 0 && capacity > 0 && hi > int64_t(capacity)) hi = int64_t(capacity);
    int eff_win = window > 0 ? window : ring;
    if (ring > 0 && eff_win > ring) eff_win = ring;
    const int64_t lo = (eff_win > 0 && hi > int64_t(eff_win)) ? (hi - int64_t(eff_win)) : 0;
    *out_lo = lo;
    *out_n = int(hi - lo);
}

__device__ __forceinline__ size_t ov_ring_phys(int64_t logical_pos, int ring) {
    if (ring <= 0) return size_t(logical_pos);
    return ((ring & (ring - 1)) == 0)
        ? size_t(logical_pos & int64_t(ring - 1))
        : size_t(logical_pos % int64_t(ring));
}

// A token's first visible key and how many it sees, with the window and the
// whole-block rule of attend(). last < 0 means "as far as the token goes".
__device__ __forceinline__ void ov_rows(int64_t pos, int64_t tok, int window, int64_t last,
                                        int64_t* lo, int64_t* end) {
    const int64_t p = pos + tok;
    *lo = (window > 0 && p >= int64_t(window)) ? p - int64_t(window) + 1 : 0;
    *end = last >= 0 ? last : p;
}

// ---- prefill -----------------------------------------------------------------

// q and out are [tokens][heads][dim]; the grouped copy is [group][token * per + h][dim],
// which is the layout gemm_q8's columns and the softmax's rows use.
__device__ __forceinline__ int ov_group_index(int idx, int n_head, int kv_heads, int tokens) {
    const int per = n_head / kv_heads;
    const int t = idx / n_head, head = idx - t * n_head;
    const int g = head / per, h = head - g * per;
    return (g * tokens + t) * per + h;
}

__global__ void ov_group_f32(const float* src, float* dst, int dim, int n_head, int kv_heads, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    dst[size_t(ov_group_index(blockIdx.y, n_head, kv_heads, tokens)) * dim + i] =
        src[size_t(blockIdx.y) * dim + i];
}

// Small, by-value launch descriptor: only row indices are materialized, not KV.
constexpr int kMapRows = 32768;
struct SparseRows {
    KeySpan runs[128];  // physical start and exclusive packed end
    int count;
};

__global__ void ov_map_rows(int* rows, int n, SparseRows map) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    int lo = 0, hi = map.count - 1;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (j < map.runs[mid].m) hi = mid;
        else lo = mid + 1;
    }
    rows[j] = map.runs[lo].k0 + (j - (lo ? map.runs[lo - 1].m : 0));
}

__device__ int ov_key_bound(const int* rows, int n, int64_t bound) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (rows[mid] < bound) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Score the packed device plan (or direct contiguous span when rows == nullptr) for Q8 K.
__global__ void ov_score_mapped_q8(const int8_t* codes, const uint16_t* scales,
                                    const float* q, float* scores, const int* rows,
                                    const int* count, int packed_base, int m, int ld,
                                    int cols, int kv_heads, float scale, int64_t row0 = 0) {
    const int g = blockIdx.z, c = blockIdx.y, lane = threadIdx.x & 31;
    const int j = blockIdx.x * 8 + threadIdx.x / 32;
    if (j >= m || (count && j >= *count - packed_base)) return;
    const int64_t row_idx = rows ? int64_t(rows[j]) : (row0 + j);
    const size_t head = size_t(row_idx) * kv_heads + g;
    const float* query = q + (size_t(g) * cols + c) * 256;
    float dot = 0.f;
    for (int d = lane; d < 256; d += 32) {
        const float k = float(codes[head * 256 + d]) * __half2float(__ushort_as_half(scales[head * 8 + d / 32]));
        dot = fmaf(k, query[d], dot);
    }
    for (int d = 16; d; d >>= 1) dot += __shfl_xor(dot, d, 32);
    if (lane == 0) scores[(size_t(g) * cols + c) * ld + j] = dot * scale;
}

// Each score row becomes unnormalized weights in the online softmax recurrence.
__global__ void ov_softmax_block_f32(float* weight, int n_keys, int ld,
                                     int64_t row0, int64_t pos, int first, int window, int tokens,
                                     int per, int64_t last, float* top, float* sum, float* shrink,
                                     bool fresh, const int* rows, const int* count = nullptr,
                                     int packed_base = 0, bool pad = false, __half* half_weight = nullptr,
                                     const int* group_blocks = nullptr) {
    const int capacity = n_keys;
    if (count) {
        n_keys = max(0, min(n_keys, *count - packed_base));
        if (pad) {
            float* dst = weight + size_t(blockIdx.x) * ld;
            for (int i = n_keys + threadIdx.x; i < capacity; i += blockDim.x) dst[i] = 0.f;
        }
        if (n_keys <= 0) {
            if (threadIdx.x == 0) shrink[blockIdx.x] = 1.f;
            return;
        }
    }
    __shared__ float part[8];
    const int tid = threadIdx.x;
    const int tok = first + (blockIdx.x % (tokens * per)) / per;
    int64_t lo, end;
    ov_rows(pos, tok, window, last, &lo, &end);
    const int j0 = rows ? ov_key_bound(rows, n_keys, lo) : (lo > row0 ? int(lo - row0) : 0);
    int j1 = rows ? ov_key_bound(rows, n_keys, end + 1) : int(end - row0 + 1 < n_keys ? end - row0 + 1 : n_keys);
    if (group_blocks) {
        // A shared sorted support has a single causal cutoff. Earlier key
        // chunks can skip the search entirely if their last row is visible.
        constexpr int B = bfla::kBlockSize;
        const int last = packed_base + n_keys - 1;
        if (group_blocks[last / B] * B + last % B <= end) j1 = n_keys;
        else {
            int l = packed_base / B, r = last / B + 1;
            const int key_block = int(end / B);
            while (l < r) {
                const int mid = l + (r - l) / 2;
                if (group_blocks[mid] < key_block) l = mid + 1;
                else r = mid;
            }
            const int tail = l <= last / B && group_blocks[l] == key_block ? int(end % B) + 1 : 0;
            j1 = max(0, l * B + tail - packed_base);
        }
    }
    float* w = weight + size_t(blockIdx.x) * ld;
    float mx = -INFINITY;
    for (int j = j0 + tid; j < j1; j += blockDim.x) mx = fmaxf(mx, w[j]);
    for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if ((tid & 31) == 0) part[tid / 32] = mx;
    __syncthreads();
    // blockDim.x / 32 warps write part, not eight: reading part[4..7] of a 128-thread
    // block summed uninitialised shared memory and zeroed every weight.
    const int warps = int(blockDim.x) / 32;
    mx = part[0];
    for (int k = 1; k < warps; ++k) mx = fmaxf(mx, part[k]);
    // All waves finish reading both the maximum scratch and the score row
    // before either is reused for the weight/sum stage.
    __syncthreads();
    const float before = fresh ? -INFINITY : top[blockIdx.x];
    const float now = fmaxf(before, mx);
    float s = 0.0f;
    for (int j = tid; j < n_keys; j += blockDim.x) {
        const float e = (j >= j0 && j < j1) ? (w[j] == -INFINITY ? 0.0f : expf(w[j] - now)) : 0.0f;
        if (half_weight) half_weight[size_t(blockIdx.x) * ld + j] = __float2half_rn(e);
        else w[j] = e;
        s += e;
    }
    for (int off = 16; off; off >>= 1) s += __shfl_xor(s, off, 32);
    if ((tid & 31) == 0) part[tid / 32] = s;
    __syncthreads();
    s = 0.0f;
    for (int k = 0; k < warps; ++k) s += part[k];
    if (tid != 0) return;
    const float f = mx == -INFINITY ? 1.0f : expf(before - now);
    top[blockIdx.x] = now;
    sum[blockIdx.x] = (fresh ? 0.0f : sum[blockIdx.x] * f) + s;
    shrink[blockIdx.x] = f;
}

__global__ void ov_scale(float* out, const float* factor, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float f = factor[blockIdx.y];
    if (f == 1.0f) return;
    out[size_t(blockIdx.y) * dim + i] *= f;
}

__global__ void ov_to_half(const float* src, __half* dst, int elements) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) dst[i] = __float2half_rn(src[i]);
}

// Four registers per lane cover the last two stages of each 128-point WHT.
__device__ __forceinline__ void ov_wht128_wave(float (&x)[4], int lane) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float b = __shfl_xor(x[j], off, 32);
            x[j] = (lane & off) ? b - x[j] : x[j] + b;
        }
    }
    const float a = x[0] + x[1], b = x[0] - x[1];
    const float c = x[2] + x[3], d = x[2] - x[3];
    x[0] = a + c; x[1] = b + d; x[2] = a - c; x[3] = b - d;
}

template<bool Output, bool RotateQ = true>
__global__ void ov_saw_half_columns(const float* input, __half* grouped, float* output,
                                    const float* sums, int heads, int per, int cols, int first) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = tid >> 6, lane = tid & 31, group = (tid >> 5) & 1;
    const int g = col / cols;
    if (g * per >= heads) return;
    const int h = col % cols;
    const size_t token_offset = (size_t(first + h / per) * heads + g * per + h % per) * 256;
    const size_t col_offset = size_t(col) * 256;
    const int base = group * 128 + lane;
    const size_t src = (Output ? col_offset : token_offset) + base;
    if constexpr (!Output && !RotateQ) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            grouped[col_offset + base + j * 32] = __float2half_rn(input[src + j * 32]);
        return;
    }
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        x[j] = ov_signed(input[src + j * 32], Output ? ov_sign2 : ov_sign1, lane + j * 32);
    ov_wht128_wave(x, lane);
    if constexpr (Output) {
        const float total = sums[col];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            output[token_offset + base + j * 32] = total > 0.f ?
                ov_signed(x[j] * kUnit, ov_sign1, lane + j * 32) / total : 0.f;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            grouped[col_offset + base + j * 32] = __float2half_rn(
                ov_signed(x[j] * kUnit, ov_sign2, lane + j * 32));
    }
}

// One block per (grouped column): that column's head has dim values, and the
// block's threads cover them two 128-value groups at a time. The unnormalized
// weighted sum inverse-rotates here, once per output row instead of once per
// key, divides by the accumulated softmax sum, and lands in the caller's
// [token][head][dim] layout.
__global__ void ov_finish(const float* og, const float* sum, float* out, int dim, int heads,
                          int per, int cols, int first) {
    __shared__ float lane_buf[2][128];
    const int tid = threadIdx.x;
    const int grp = tid >> 7, lane = tid & 127;
    if (grp * 128 + lane >= dim) return;
    const int idx = blockIdx.x;
    const int g = idx / cols, rem = idx - g * cols;
    const int t = rem / per, h = rem - t * per;
    const int head = g * per + h;
    const float denom = sum[idx];
    const size_t src = size_t(idx) * dim + size_t(grp) * 128 + lane;
    lane_buf[grp][lane] = denom > 0.0f ? ov_signed(og[src], ov_sign2, lane) : 0.0f;
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float a = lane_buf[grp][lane], b = lane_buf[grp][lane ^ step];
        __syncthreads();
        lane_buf[grp][lane] = (lane & step) ? b - a : a + b;
        __syncthreads();
    }
    const float v = denom > 0.0f ? ov_signed(lane_buf[grp][lane] * kUnit, ov_sign1, lane) / denom : 0.0f;
    out[(size_t(first + t) * heads + head) * dim + size_t(grp) * 128 + lane] = v;
}


// ---- short-context decode: the three launches of the fp16 path -----------------

// Scores.  A warp scores one key for every query head of its kv head, the queries
// in registers, so the key's K row is read once for the group and nothing is staged.
// grid.x walks the keys eight at a time (a grid stride, so the launch never depends
// on a position the host cannot read), grid.y the kv heads, grid.z the tokens.
// The eight heads of the group sit on the lanes instead of on a register array: lane
// 4*h + t holds head h's 64 query values t*64..t*64+63, so all eight dots of a key
// reduce at once with two shuffle steps and the thread needs 64 registers, not 64 per
// head.  Without __launch_bounds__ the compiler capped this at 48 VGPRs and spilled
// 272 B a thread, which measured 23.35 us a layer against the fp16 path's 11.13;
// (256, 2) grants 128 a thread and the spill goes away.
__global__ void __launch_bounds__(256, 2)
    ov_score_fast(const float* __restrict__ query, const int8_t* __restrict__ k_codes,
                  const uint16_t* __restrict__ k_scales, float* __restrict__ score,
                  int heads, int kv_heads, int64_t pos, const long long* __restrict__ at,
                  int room, int tokens, int first, bool whole, float scale, int ld,
                  int codec_id) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int kh = blockIdx.y, tok = blockIdx.z;
    const int hpb = heads / kv_heads, head0 = kh * hpb;
    const int width = kv_heads * 256;
    const int64_t p = at ? *at : pos;
    const int64_t delta = whole ? int64_t(tokens) : int64_t(first) + int64_t(tok) + 1;
    const int64_t span = ov_visible(p, delta, room);
    const int64_t lo = p + delta > int64_t(room) ? p + delta - int64_t(room) : 0;
    // This lane's head and the 64 dimensions it owns.  The fast path is gated on
    // heads == kv_heads * 8, so hpb is 8 and four lanes serve each head.
    const int h = lane >> 2, t = lane & 3;
    const int d0 = t * 64;
    // The query slice in registers: sixteen float4 loads, once for the whole key loop.
    float4 q[16];
    {
        const float4* q4 = reinterpret_cast<const float4*>(
            query + (int64_t(first + tok) * heads + head0 + h) * 256 + d0);
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = q4[i];
    }
    const float c4_lut = ov_c4_lut_init(lane);
    for (int64_t k0 = int64_t(blockIdx.x) * 8; k0 < span; k0 += int64_t(gridDim.x) * 8) {
        const int64_t key = k0 + warp;
        if (key >= span) break;
        const int64_t row = lo + key;
        // This lane's 64 codes are sixteen contiguous bytes; with SAW v2's G128 half-head
        // scales, dims [0,128) use scale 0 of the physical head and dims [128,256) use scale 1,
        // so the two lanes of a half-head pair share one scale index (t >> 1).
        float dot = 0.0f;
        if (codec_id == int(KvCodec::kSaw4K4V)) {
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const unsigned char*>(k_codes) +
                (row * kv_heads + kh) * 128 + t * 32);
            const float ks = __half2float(*reinterpret_cast<const __half*>(
                k_scales + (row * kv_heads + kh) * 2 + (t >> 1)));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t w = wp[j];
                const float4 qa = q[j * 2];
                const float4 qb = q[j * 2 + 1];
                dot += qa.x * float(ov_s4_unpack_nib(w & 15u))
                     + qa.y * float(ov_s4_unpack_nib((w >> 4) & 15u))
                     + qa.z * float(ov_s4_unpack_nib((w >> 8) & 15u))
                     + qa.w * float(ov_s4_unpack_nib((w >> 12) & 15u))
                     + qb.x * float(ov_s4_unpack_nib((w >> 16) & 15u))
                     + qb.y * float(ov_s4_unpack_nib((w >> 20) & 15u))
                     + qb.z * float(ov_s4_unpack_nib((w >> 24) & 15u))
                     + qb.w * float(ov_s4_unpack_nib((w >> 28) & 15u));
            }
            dot *= ks;
        } else if (codec_id == int(KvCodec::kTurbo4K3V)) {
            // d0 is 0/64/128/192 and kh * 256 is a multiple of 256, so the lane's
            // sixty-four values sit whole inside one 128-value block at nibble
            // offset 0 or 64: one 32-byte read, one block scale, sixteen float4s.
            const unsigned char* krow = reinterpret_cast<const unsigned char*>(k_codes) +
                                        row * (long long) ((width / 128) * 66);
            const int gd = int64_t(kh) * 256 + d0;
            const unsigned char* blk = krow + (gd >> 7) * 66;
            const float alpha = __half2float(*reinterpret_cast<const __half*>(blk));
            const unsigned char* q4 = blk + 2 + ((gd & 127) >> 1);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 qq = q[i];
                const unsigned b0 = q4[i * 2], b1 = q4[i * 2 + 1];
                dot += qq.x * ov_c4_lookup(c4_lut, b0 & 15u) + qq.y * ov_c4_lookup(c4_lut, b0 >> 4) +
                       qq.z * ov_c4_lookup(c4_lut, b1 & 15u) + qq.w * ov_c4_lookup(c4_lut, b1 >> 4);
            }
            // The block scale multiplies the finished sixty-four-value sum, where Q8
            // applies its per-32 scale inside the sum.  Inherent to the format: a
            // Turbo4 score is not bit-comparable with Q8 and needs KL/top-1.
            dot *= alpha;
        } else {
        const int8_t* codes = k_codes + row * (long long) width + int64_t(kh) * 256 + d0;
        const uint16_t* scales = k_scales + row * (long long) (width / 32) + int64_t(kh) * 8 + t * 2;
        // Sixty-four codes are four int4 loads, one 32-bit word per float4 of query.
        int4 cw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) cw[i] = *reinterpret_cast<const int4*>(codes + i * 16);
        const int32_t packed[16] = {cw[0].x, cw[0].y, cw[0].z, cw[0].w, cw[1].x, cw[1].y,
                                    cw[1].z, cw[1].w, cw[2].x, cw[2].y, cw[2].z, cw[2].w,
                                    cw[3].x, cw[3].y, cw[3].z, cw[3].w};
        const float s0 = __half2float(*reinterpret_cast<const __half*>(scales));
        const float s1 = __half2float(*reinterpret_cast<const __half*>(scales + 1));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float s = i < 8 ? s0 : s1;
            const int32_t c = packed[i];
            const float4 qq = q[i];
            dot += (qq.x * float(int8_t(c & 0xff)) + qq.y * float(int8_t((c >> 8) & 0xff)) +
                    qq.z * float(int8_t((c >> 16) & 0xff)) + qq.w * float(int8_t((c >> 24) & 0xff))) * s;
        }
        }
        // The four lanes of a head are adjacent, so two shuffles finish the dot.
        dot += __shfl_xor(dot, 1, 32);
        dot += __shfl_xor(dot, 2, 32);
        if (t == 0)
            score[int64_t(tok) * heads * ld + int64_t(head0 + h) * ld + key] = dot * scale;
    }
}

// Softmax in place, and the weights transposed to [group][token][key][8] so the value
// kernel reads one key's eight of them as two float4 loads.
__global__ void ov_softmax_fast(float* __restrict__ score, float* __restrict__ wt, int heads,
                                int kv_heads, int64_t pos, const long long* __restrict__ at,
                                int room, int tokens, int first, bool whole, int ld) {
    __shared__ float part[8];
    const int tid = threadIdx.x;
    const int head = blockIdx.x, tok = blockIdx.y;
    const int hpb = heads / kv_heads, kh = head / hpb, h = head - kh * hpb;
    const int64_t p = at ? *at : pos;
    const int64_t delta = whole ? int64_t(tokens) : int64_t(first) + int64_t(tok) + 1;
    const int64_t span = ov_visible(p, delta, room);
    float* row = score + int64_t(tok) * heads * ld + int64_t(head) * ld;
    float mx = -INFINITY;
    for (int j = tid; j < span; j += blockDim.x) mx = fmaxf(mx, row[j]);
    for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if ((tid & 31) == 0) part[tid / 32] = mx;
    __syncthreads();
    const int warps = int(blockDim.x) / 32;
    mx = part[0];
    for (int k = 1; k < warps; ++k) mx = fmaxf(mx, part[k]);
    __syncthreads();
    float s = 0.0f;
    for (int j = tid; j < span; j += blockDim.x) {
        const float e = mx == -INFINITY ? 0.0f : expf(row[j] - mx);
        row[j] = e;
        s += e;
    }
    for (int off = 16; off; off >>= 1) s += __shfl_xor(s, off, 32);
    if ((tid & 31) == 0) part[tid / 32] = s;
    __syncthreads();
    s = 0.0f;
    for (int k = 0; k < warps; ++k) s += part[k];
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    float* o = wt + (int64_t(kh) * tokens + int64_t(tok)) * ld * 8 + int64_t(h);
    for (int j = tid; j < span; j += blockDim.x) o[int64_t(j) * 8] = row[j] * inv;
}

// Values.  One block owns one complete 128-value Turbo3 block of a kv head for a token,
// so the fifty bytes are read exactly once; the previous shape (a block per thirty-two
// dims) read the same block from four blocks, 4x the sectors.  The result is the rotated
// basis; ov_value_merge sums the splits and inverse-rotates once.
__global__ void __launch_bounds__(512, 2)
    ov_value_split(const float* __restrict__ wt, const unsigned char* __restrict__ v_blocks,
                             float* __restrict__ rec, int heads, int kv_heads, int64_t pos,
                             const long long* __restrict__ at, int room, int tokens, int first,
                             bool whole, int ld, int splits, int stride,
                             const uint16_t* __restrict__ v_scales, bool v_saw4) {
    // Four shares of 128 lanes, a lane owns one dimension of this 128-value block, so
    // the fifty bytes are read once instead of once per thirty-two-dimension tile.
    __shared__ float share[8][4][128];
    const int lane = threadIdx.x & 127, s = threadIdx.x >> 7;
    const int kh = blockIdx.x >> 1, g = blockIdx.x & 1;   // dim group of 128 values
    const int tok = blockIdx.y, split = blockIdx.z;
    const int d = g * 128 + lane;
    const int qs_idx = 2 + (lane >> 2), qs_sh = 2 * (lane & 3);
    const int qh_idx = 34 + (lane >> 3), qh_bit = lane & 7;
    const int64_t p = at ? *at : pos;
    const int64_t delta = whole ? int64_t(tokens) : int64_t(first) + int64_t(tok) + 1;
    const int64_t span = ov_visible(p, delta, room);
    const int64_t lo = p + delta > int64_t(room) ? p + delta - int64_t(room) : 0;
    // The split's key range, as a fixed share of the visible span so every split owns
    // keys it can accumulate without a cross-block reduction of its softmax state.
    const int64_t per_split = (span + splits - 1) / splits;
    const int64_t k_begin = int64_t(split) * per_split;
    const int64_t k_end = k_begin + per_split < span ? k_begin + per_split : span;
    const float* w = wt + (int64_t(kh) * tokens + int64_t(tok)) * ld * 8;
    float acc[8];
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    for (int64_t k = k_begin + s; k < k_end; k += 4) {
        float x;
        if (v_saw4) {
            x = ov_unpack_saw4_at(v_blocks, v_scales, lo + k, kv_heads, kh, d);
        } else {
            const unsigned char* blk = v_blocks + ((lo + k) * kv_heads + kh) * 2 * 50 + g * 50;
            const float norm = __half2float(*reinterpret_cast<const __half*>(blk));
            const int index = ((blk[qs_idx] >> qs_sh) & 3) | (((blk[qh_idx] >> qh_bit) & 1) << 2);
            x = norm * ov_c3_alu(index);
        }
        const float4 a = *reinterpret_cast<const float4*>(w + k * 8);
        const float4 b = *reinterpret_cast<const float4*>(w + k * 8 + 4);
        acc[0] += a.x * x; acc[1] += a.y * x; acc[2] += a.z * x; acc[3] += a.w * x;
        acc[4] += b.x * x; acc[5] += b.y * x; acc[6] += b.z * x; acc[7] += b.w * x;
    }
    for (int i = 0; i < 8; ++i) share[i][s][lane] = acc[i];
    __syncthreads();
    if (s == 0) {
        for (int i = 0; i < 8; ++i) {
            const float sum = (share[i][0][lane] + share[i][1][lane]) +
                              (share[i][2][lane] + share[i][3][lane]);
            rec[(int64_t(tok) * heads + int64_t(kh) * 8 + i) * stride + int64_t(split) * kRecord +
                2 + d] = sum;
        }
        if (d == 0) {
            float* hdr = rec + (int64_t(tok) * heads + int64_t(kh) * 8) * stride + int64_t(split) * kRecord;
            for (int i = 0; i < 8; ++i) {
                float* r = hdr + int64_t(i) * stride;
                r[0] = 0.0f;                        // no max: the weights are normalized
                r[1] = k_end > k_begin ? 1.0f : 0.0f; // this split contributed values
            }
        }
    }
}

// Sums a token's split records — plain addition, because ov_softmax_fast already
// normalized the weights and a split's record needs no maximum or exponential — then
// inverse-rotates each 128-value group once and writes the [token][head][dim] layout.
__global__ void ov_value_merge(const float* __restrict__ rec, float* __restrict__ out, int heads,
                               int stride, int first, int splits) {
    __shared__ float buf[2][128];
    const int tid = threadIdx.x;
    const int head = blockIdx.x, row = blockIdx.y;
    const int grp = tid >> 7, lane = tid & 127;
    const int d = grp * 128 + lane;
    const float* base = rec + (int64_t(row) * heads + head) * stride;
    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) acc += base[int64_t(s) * kRecord + 2 + d];
    buf[grp][lane] = ov_signed(acc, ov_sign2, lane);
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float a = buf[grp][lane], b = buf[grp][lane ^ step];
        __syncthreads();
        buf[grp][lane] = (lane & step) ? b - a : a + b;
        __syncthreads();
    }
    out[(int64_t(first + row) * heads + head) * 256 + d] = ov_signed(buf[grp][lane] * kUnit, ov_sign1, lane);
}

// The fused decode: one block scores a window of keys, exponentiates it once in
// parallel, accumulates the value sums of the same window, and emits the same
// 258-float log-sum-exp record ov_merge_core already consumes.
template <bool IS_TURBO4 = false>
__global__ void __launch_bounds__(256, 2)
    ov_fused_turbo3(const float* __restrict__ query, const int8_t* __restrict__ k_codes,
                    const uint16_t* __restrict__ k_scales, const unsigned char* __restrict__ v_blocks,
                    float* __restrict__ rec, int heads, int kv_heads, int64_t pos,
                    const long long* __restrict__ at, int room, int tokens, int first,
                    bool whole, float scale, int splits, int stride,
                    const uint16_t* __restrict__ v_scales, bool is_saw4) {
    // [window][head] scores: eight floats a key, so the value pass reads a key's eight
    // weights as two aligned float4 loads and a lane's write is a bank-clean row.
    __shared__ float sc[kFuseKeys][kHeadsPerKvMax];
    __shared__ float q_sh[kHeadsPerKvMax][256];
    __shared__ float wmax[kHeadsPerKvMax], wsum[kHeadsPerKvMax];
    __shared__ float omax[kHeadsPerKvMax], osum[kHeadsPerKvMax], factor[kHeadsPerKvMax];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hpb = heads / kv_heads;
    const int kh = blockIdx.x, tok = blockIdx.y, split = blockIdx.z;
    const int head0 = kh * hpb;
    const int width = kv_heads * 256;
    const int per_head = width / 128;
    const int64_t p = at ? *at : pos;
    const int64_t delta = whole ? int64_t(tokens) : int64_t(first) + int64_t(tok) + 1;
    const int64_t n = ov_visible(p, delta, room);
    const int64_t lo = p + delta > int64_t(room) ? p + delta - int64_t(room) : 0;
    const int64_t per = (n + splits - 1) / splits;
    const int64_t begin = int64_t(split) * per;
    const int64_t end = begin + per < n ? begin + per : n;

    for (int i = tid; i < hpb * 256; i += 256)
        q_sh[i >> 8][i & 255] =
            query[(int64_t(first + tok) * heads + head0 + (i >> 8)) * 256 + (i & 255)];
    if (tid < hpb) {
        wmax[tid] = -INFINITY;
        wsum[tid] = 0.0f;
    }
    float acc[kHeadsPerKvMax];
    for (int h = 0; h < hpb; ++h) acc[h] = 0.0f;
    __syncthreads();
    const float c4_lut = IS_TURBO4 ? ov_c4_lut_init(lane) : 0.0f;

    for (int64_t win = begin; win < end; win += kFuseKeys) {
        const int wn = int(end - win < kFuseKeys ? end - win : kFuseKeys);
        // Score: warp w owns keys win + w, win + w + 8, ...; lane 4*h + t owns head h's
        // sixty-four values t*64..t*64+63, so one key's eight dots land on thirty-two
        // lanes and reduce with two shuffles.
        for (int i = warp; i < wn; i += 8) {
            const int64_t key = win + i;
            const int h = lane >> 2, t = lane & 3;
            float dot = 0.0f;
            if constexpr (IS_TURBO4) {
                const int64_t row_idx = lo + key;
                const unsigned char* krow = reinterpret_cast<const unsigned char*>(k_codes) +
                                            row_idx * (long long) ((width / 128) * 66);
                const int gd = kh * 256 + t * 64;
                const unsigned char* blk = krow + (gd >> 7) * 66;
                const float alpha = __half2float(*reinterpret_cast<const __half*>(blk));
                const unsigned char* q4 = blk + 2 + ((gd & 127) >> 1);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float4 qq = *reinterpret_cast<const float4*>(&q_sh[h][t * 64 + j * 4]);
                    const unsigned b0 = q4[j * 2], b1 = q4[j * 2 + 1];
                    dot += qq.x * ov_c4_lookup(c4_lut, b0 & 15u) + qq.y * ov_c4_lookup(c4_lut, b0 >> 4) +
                           qq.z * ov_c4_lookup(c4_lut, b1 & 15u) + qq.w * ov_c4_lookup(c4_lut, b1 >> 4);
                }
                dot *= alpha;
            } else if (is_saw4) {
                const int64_t row_idx = lo + key;
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const unsigned char*>(k_codes) +
                    (row_idx * kv_heads + kh) * 128 + t * 32);
                const float ks = __half2float(*reinterpret_cast<const __half*>(
                    k_scales + (row_idx * kv_heads + kh) * 2 + (t >> 1)));
                for (int j = 0; j < 8; ++j) {
                    const uint32_t w = wp[j];
                    const float4 qa = *reinterpret_cast<const float4*>(&q_sh[h][t * 64 + j * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&q_sh[h][t * 64 + j * 8 + 4]);
                    dot += qa.x * float(ov_s4_unpack_nib(w & 15u))
                         + qa.y * float(ov_s4_unpack_nib((w >> 4) & 15u))
                         + qa.z * float(ov_s4_unpack_nib((w >> 8) & 15u))
                         + qa.w * float(ov_s4_unpack_nib((w >> 12) & 15u))
                         + qb.x * float(ov_s4_unpack_nib((w >> 16) & 15u))
                         + qb.y * float(ov_s4_unpack_nib((w >> 20) & 15u))
                         + qb.z * float(ov_s4_unpack_nib((w >> 24) & 15u))
                         + qb.w * float(ov_s4_unpack_nib((w >> 28) & 15u));
                }
                dot *= ks;
            } else {
                const int64_t row_idx = lo + key;
                const int8_t* codes = k_codes + row_idx * (long long)width + int64_t(kh) * 256 + t * 64;
                const uint16_t* scales = k_scales + row_idx * (long long)(width / 32) + int64_t(kh) * 8 + t * 2;
                int4 cw[4];
                for (int j = 0; j < 4; ++j) cw[j] = *reinterpret_cast<const int4*>(codes + j * 16);
                const int32_t pk[16] = {cw[0].x, cw[0].y, cw[0].z, cw[0].w, cw[1].x, cw[1].y,
                                        cw[1].z, cw[1].w, cw[2].x, cw[2].y, cw[2].z, cw[2].w,
                                        cw[3].x, cw[3].y, cw[3].z, cw[3].w};
                const float s0 = __half2float(*reinterpret_cast<const __half*>(scales));
                const float s1 = __half2float(*reinterpret_cast<const __half*>(scales + 1));
                for (int j = 0; j < 16; ++j) {
                    const int32_t c = pk[j];
                    const float4 qq = *reinterpret_cast<const float4*>(&q_sh[h][t * 64 + j * 4]);
                    const float s = j < 8 ? s0 : s1;
                    dot += (qq.x * float(int8_t(c & 0xff)) + qq.y * float(int8_t((c >> 8) & 0xff)) +
                            qq.z * float(int8_t((c >> 16) & 0xff)) + qq.w * float(int8_t((c >> 24) & 0xff))) * s;
                }
            }
            dot += __shfl_xor(dot, 1, 32);
            dot += __shfl_xor(dot, 2, 32);
            if (t == 0) sc[i][h] = dot * scale;
        }
        __syncthreads();
        // The window's maximum: a warp owns a head and its thirty-two lanes scan the
        // window, so this is eight shared reads a lane, not two hundred and fifty-six.
        if (warp < hpb) {
            float mx = -INFINITY;
            for (int i = lane; i < wn; i += 32) mx = fmaxf(mx, sc[i][warp]);
            for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            if (lane == 0) omax[warp] = mx;
        }
        __syncthreads();
        if (warp < hpb) {
            float s = 0.0f;
            for (int i = lane; i < wn; i += 32) {
                const float e = expf(sc[i][warp] - omax[warp]);
                sc[i][warp] = e;
                s += e;
            }
            for (int off = 16; off; off >>= 1) s += __shfl_xor(s, off, 32);
            if (lane == 0) osum[warp] = s;
        }
        __syncthreads();
        // Rescale the running state onto the merged maximum before this window's
        // values enter it, and only when the maximum actually moved.
        if (tid < hpb) {
            const float mo = omax[tid], mn = fmaxf(wmax[tid], mo);
            const float f = wmax[tid] == -INFINITY ? 0.0f : expf(wmax[tid] - mn);
            factor[tid] = f;
            wmax[tid] = mn;
            wsum[tid] = wsum[tid] * f + (osum[tid] > 0.0f ? osum[tid] * expf(mo - mn) : 0.0f);
        }
        __syncthreads();
        for (int h = 0; h < hpb; ++h) acc[h] *= factor[h];
        // Values: a thread owns one dimension of the group, so the value block is read
        // once and its value multiplies the window's eight weights.
        for (int i = 0; i < wn; ++i) {
            const float x = is_saw4
                ? ov_unpack_saw4_at(v_blocks, v_scales, lo + win + i, kv_heads, kh, tid)
                : ov_unpack(v_blocks + ((lo + win + i) * kv_heads + kh) *
                                           (per_head / kv_heads) * 50 +
                            int64_t(tid / 128) * 50, tid & 127);
            const float4 a = *reinterpret_cast<const float4*>(&sc[i][0]);
            const float4 b = *reinterpret_cast<const float4*>(&sc[i][4]);
            acc[0] += a.x * x; acc[1] += a.y * x; acc[2] += a.z * x; acc[3] += a.w * x;
            acc[4] += b.x * x; acc[5] += b.y * x; acc[6] += b.z * x; acc[7] += b.w * x;
        }
        __syncthreads();
    }
    if (tid < hpb) {
        float* record = rec + (int64_t(tok) * heads + head0 + tid) * stride + int64_t(split) * kRecord;
        record[0] = wmax[tid];
        record[1] = wsum[tid];
    }
    for (int h = 0; h < hpb; ++h) {
        float* record = rec + (int64_t(tok) * heads + head0 + h) * stride + int64_t(split) * kRecord;
        record[2 + tid] = acc[h];
    }
}

#include "attention_overhaul_non_musa.cuh"

__device__ __forceinline__ int ov_saw_dot8(unsigned a, unsigned b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    int result;
    asm("v_dot8_i32_i4 %0, %1, %2, %3" : "=v"(result) : "v"(a), "v"(b), "v"(c));
    return result;
#else
#pragma unroll
    for (int d = 0; d < 8; ++d)
        c += ov_s4_unpack_nib(a >> (4 * d)) * ov_s4_unpack_nib(b >> (4 * d));
    return c;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint4 ov_saw_pack_query(const float4* src, int /*lane*/, float scale, float& step) {
    const float4 q0 = src[0], q1 = src[1];
    float amax = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                       fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
#pragma unroll
    for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    // Four balanced radix-16 digits span [-34952, 30583]. Leave
    // headroom on the positive side so recentering cannot wrap the MSB.
    const float unit = amax * (1.f / 30464.f);
    const float inv = unit > 0.f ? 1.f / unit : 0.f;
    step = unit * scale;
    const float x[8]{q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    uint4 packed{};
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        int z = isfinite(x[d]) ? int(rintf(x[d] * inv)) : 0;
        packed.x |= (unsigned(z) & 15u) << (4 * d);
        z = (z + 8) >> 4;
        packed.y |= (unsigned(z) & 15u) << (4 * d);
        z = (z + 8) >> 4;
        packed.z |= (unsigned(z) & 15u) << (4 * d);
        z = (z + 8) >> 4;
        packed.w |= (unsigned(z) & 15u) << (4 * d);
    }
    return packed;
}

template<class Float>
__device__ __forceinline__ auto* saw_packed_query(Float* output) {
    using Vector = std::conditional_t<std::is_const_v<Float>, const uint4, uint4>;
    // The aligned tile and eight FP32 scales fit inside the 2048-float
    // output group even if its first float is not vector-aligned.
    return reinterpret_cast<Vector*>((reinterpret_cast<uintptr_t>(output) + 15) & ~uintptr_t(15));
}

// Four waves own one GQA group and a disjoint key range. For long splits,
// four lanes per head hold the signed radix-16 query planes in registers.
// Dot8 consumes the original signed K nibbles directly; the score loop uses
// independent even/odd dot chains, then each wave normalizes two heads.
template<bool Exact, bool Resident = true, bool Packed = false, bool Selected = false>
__device__ __forceinline__ void ov_saw_skinny_scan(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs, float* __restrict__ rec, int kv_heads,
    int64_t pos, int room, int delta, float scale, int splits, int stride, int kh, int split,
    float* tail = nullptr, int main_heads = INT_MAX, const int32_t* __restrict__ sel_ids = nullptr,
    int heads_per_kv = 8, int window = 0, int ring = 0) {
    constexpr int Tile = 32;
    __shared__ float weights[Tile][9], shrink[8];
    __shared__ float4 prob[Exact ? 1 : Tile][2];
    using Operand = std::conditional_t<Exact, float4, uint4>;
    __shared__ Operand q[8][Exact ? 8 : 4][8];
    __shared__ float q_step[8];
    alignas(16) __shared__ uint4 values[Tile][8];
    __shared__ float value_scale[Tile][2];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    int64_t lo = 0;
    int n = 0;
    if constexpr (Selected) {
        n = room > 0 ? room : 0;
    } else {
        ov_visible_window(pos, delta, room, window, ring, &lo, &n);
    }
    const int tiles = n > 0 ? (n - 1) / Tile + 1 : 0;
    int first, last;
    if constexpr (Packed) {
        // Split the quotient and remainder to avoid a 64-bit divide, even
        // when this is not a power-of-two room or the per-row capacity caps it.
        const unsigned whole = unsigned(tiles) / unsigned(splits);
        const unsigned rem = unsigned(tiles) % unsigned(splits);
        first = whole * split + rem * split / unsigned(splits);
        last = whole * (split + 1) + rem * (split + 1) / unsigned(splits);
    } else {
        first = int(int64_t(tiles) * split / splits);
        last = int(int64_t(tiles) * (split + 1) / splits);
    }
    const int begin = first * Tile;
    const int end = min(n, last * Tile);
    if constexpr (Exact) {
        for (int i = tid; i < 8 * 64; i += 128)
            q[i >> 6][i & 7][(i >> 3) & 7] = reinterpret_cast<const float4*>(query)[kh * 512 + i];
    } else if constexpr (!Packed) for (int h = wave; h < 8; h += 4) {
        if (h >= heads_per_kv) {
            if (!lane) q_step[h] = 0.f;
            q[h][lane & 3][lane >> 2] = uint4{};
            continue;
        }
        const auto* src = reinterpret_cast<const float4*>(query) + (kh * heads_per_kv + h) * 64 + lane * 2;
        const float4 q0 = src[0], q1 = src[1];
        float amax = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                           fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
#pragma unroll
        for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        // Four balanced radix-16 digits span [-34952, 30583]. Leave
        // headroom on the positive side so recentering cannot wrap the MSB.
        const float step = amax * (1.f / 30464.f);
        const float inv = step > 0.f ? 1.f / step : 0.f;
        if (!lane) q_step[h] = step * scale;
        const float x[8]{q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        uint4 packed{};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
#if defined(__MUSA_BUILD__)
            int z = isfinite(x[d]) ? __float2int_rn(x[d] * inv) : 0;
#else
            int z = isfinite(x[d]) ? int(rintf(x[d] * inv)) : 0;
#endif
            packed.x |= (unsigned(z) & 15u) << (4 * d);
            z = (z + 8) >> 4;
            packed.y |= (unsigned(z) & 15u) << (4 * d);
            z = (z + 8) >> 4;
            packed.z |= (unsigned(z) & 15u) << (4 * d);
            z = (z + 8) >> 4;
            packed.w |= (unsigned(z) & 15u) << (4 * d);
        }
        q[h][lane & 3][lane >> 2] = packed;
    }
    if constexpr (!Packed) __syncthreads();
    uint4 resident[Exact ? 1 : 8];
    float q_factor;
    if constexpr (Packed) {
        const auto* group = saw_packed_query(query + kh * 2048);
        q_factor = reinterpret_cast<const float*>(group + 256)[lane >> 2];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            resident[j] = group[j * 32 + lane];
    } else if constexpr (!Exact && Resident) {
        const int h = lane >> 2, d = lane & 3;
        q_factor = q_step[h];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            resident[j] = q[h][j & 3][2 * d + (j >> 2)];
    }
    float acc[8][2]{};
    float top[2]{-INFINITY, -INFINITY}, sum[2]{};
    for (int base = begin; base < end; base += Tile) {
        const int count = min(Tile, end - base);
        const int sub = tid & 7;
        const int i0 = tid >> 3;
        if constexpr (!Exact) {
            const auto* key = reinterpret_cast<const uint4*>(kc);
            const auto* value = reinterpret_cast<const uint4*>(vc);
            if (i0 < count) {
                const int64_t p0 = Selected ? int64_t(sel_ids[base + i0]) : int64_t(ov_ring_phys(lo + base + i0, ring));
                const bool pair = i0 + 16 < count;
                const int64_t p1 = pair ? (Selected ? int64_t(sel_ids[base + i0 + 16]) : int64_t(ov_ring_phys(lo + base + i0 + 16, ring))) : 0;
                const bool v0_ok = !Selected || p0 >= 0;
                const bool v1_ok = pair && (!Selected || p1 >= 0);
                const size_t row0 = v0_ok ? size_t(p0) * kv_heads + kh : 0;
                const size_t row1 = v1_ok ? size_t(p1) * kv_heads + kh : 0;
                const uint4 v0 = v0_ok ? value[row0 * 8 + sub] : uint4{};
                const uint4 v1 = v1_ok ? value[row1 * 8 + sub] : uint4{};
                values[i0][sub] = v0;
                if (pair) values[i0 + 16][sub] = v1;
            }
            const int d = lane & 3, h = lane >> 2;
            for (int i = wave; i < count; i += 4) {
                const int64_t kp = Selected ? int64_t(sel_ids[base + i]) : int64_t(ov_ring_phys(lo + base + i, ring));
                if (Selected && kp < 0) {
                    if (d == 0) weights[i][h] = -INFINITY;
                    continue;
                }
                const size_t row = size_t(kp) * kv_heads + kh;
                const uint4 k0 = key[row * 8 + 2 * d], k1 = key[row * 8 + 2 * d + 1];
                const float norm = __half2float(__ushort_as_half(ks[row * 2 + (d >> 1)]));
                const unsigned k[8]{k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
                int a[4]{}, b[4]{};
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    const uint4 x = Resident ? resident[j] : q[h][j & 3][2 * d + (j >> 2)];
                    const uint4 y = Resident ? resident[j + 1] : q[h][(j + 1) & 3][2 * d + (j >> 2)];
                    const unsigned q0[4]{x.x, x.y, x.z, x.w}, q1[4]{y.x, y.y, y.z, y.w};
#pragma unroll
                    for (int dig = 0; dig < 4; ++dig) {
                        a[dig] = ov_saw_dot8(k[j], q0[dig], a[dig]);
                        if constexpr (Resident) b[dig] = ov_saw_dot8(k[j + 1], q1[dig], b[dig]);
                        else a[dig] = ov_saw_dot8(k[j + 1], q1[dig], a[dig]);
                    }
                }
                const int z = a[0] + b[0] + 16 * (a[1] + b[1]) +
                    256 * (a[2] + b[2]) + 4096 * (a[3] + b[3]);
                float dot = float(z) * norm;
                dot += __shfl_xor(dot, 2, 4);
                dot += __shfl_xor(dot, 1, 4);
                if (d == 0) weights[i][h] = dot * (Resident ? q_factor : q_step[h]);
            }
        } else for (int i = i0; i < count; i += 16) {
            const size_t row = ov_ring_phys(lo + base + i, ring) * kv_heads + kh;
            const uint4 x = reinterpret_cast<const uint4*>(kc)[row * 8 + sub];
            const float norm = __half2float(__ushort_as_half(ks[row * 2 + (sub >> 2)]));
#pragma unroll 1
            for (int h = 0; h < 8; ++h) {
                float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    unsigned word = j < 2 ? (j == 0 ? x.x : x.y) : (j == 2 ? x.z : x.w);
#pragma unroll
                    for (int p = 0; p < 2; ++p, word >>= 16) {
                        const float4 v = q[h][2 * j + p][sub];
                        a = fmaf(float(ov_s4_unpack_nib(word)), v.x, a);
                        b = fmaf(float(ov_s4_unpack_nib(word >> 4)), v.y, b);
                        c = fmaf(float(ov_s4_unpack_nib(word >> 8)), v.z, c);
                        d = fmaf(float(ov_s4_unpack_nib(word >> 12)), v.w, d);
                    }
                }
                float dot = ((a + b) + (c + d)) * norm;
#pragma unroll
                for (int off = 4; off; off >>= 1) dot += __shfl_xor(dot, off, 8);
                if (sub == h) weights[i][h] = dot * scale;
            }
        }
        if constexpr (Exact) for (int i = i0; i < count; i += 16) {
            const size_t row = ov_ring_phys(lo + base + i, ring) * kv_heads + kh;
            values[i][sub] = reinterpret_cast<const uint4*>(vc)[row * 8 + sub];
        }
        if (tid < count) {
            const int64_t vp = Selected ? int64_t(sel_ids[base + tid]) : int64_t(ov_ring_phys(lo + base + tid, ring));
            if (!Selected || vp >= 0) {
                const auto* v = vs + (size_t(vp) * kv_heads + kh) * 2;
                value_scale[tid][0] = __half2float(__ushort_as_half(v[0]));
                value_scale[tid][1] = __half2float(__ushort_as_half(v[1]));
            } else {
                value_scale[tid][0] = 0.f;
                value_scale[tid][1] = 0.f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = 2 * wave + j;
            const float dot = lane < count ? weights[lane][h] : -INFINITY;
            float peak = fmaxf(top[j], dot);
#pragma unroll
            for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
            const float factor = peak == -INFINITY ? 1.f : expf(top[j] - peak);
            float z = peak == -INFINITY ? 0.f : expf(dot - peak);
            if constexpr (Exact) weights[lane][h] = z;
            else reinterpret_cast<float*>(&prob[lane][0])[h] = z;
#pragma unroll
            for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
            sum[j] = fmaf(sum[j], factor, z);
            top[j] = peak;
            if (lane == 0) shrink[h] = factor;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            acc[h][0] *= shrink[h];
            acc[h][1] *= shrink[h];
        }
        for (int j = 0; j < count; ++j) {
            const unsigned word = reinterpret_cast<const uint32_t*>(values[j])[tid >> 2];
            const unsigned byte = word >> ((tid & 3) * 8);
            const float norm = value_scale[j][tid >> 6];
            const float lo = float(ov_s4_unpack_nib(byte)) * norm;
            const float hi = float(ov_s4_unpack_nib(byte >> 4)) * norm;
            if constexpr (Exact) {
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float w = weights[j][h];
                    acc[h][0] = fmaf(w, lo, acc[h][0]);
                    acc[h][1] = fmaf(w, hi, acc[h][1]);
                }
            } else {
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const float4 v = prob[j][g];
                    const float w[4]{v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        acc[4 * g + h][0] = fmaf(w[h], lo, acc[4 * g + h][0]);
                        acc[4 * g + h][1] = fmaf(w[h], hi, acc[4 * g + h][1]);
                    }
                }
            }
        }
        __syncthreads();
    }
    const auto record = [&](int h) {
        const int head = kh * heads_per_kv + h;
        return (head < main_heads ? rec + size_t(head) * stride :
                tail + size_t(head - main_heads) * stride) + split * kRecord;
    };
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = wave * 2 + j;
            if (h < heads_per_kv) {
                float* hdr = record(h);
                hdr[0] = top[j];
                hdr[1] = sum[j];
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h)
        if (h < heads_per_kv)
            reinterpret_cast<float2*>(record(h) + 2)[tid] = make_float2(acc[h][0], acc[h][1]);
}

#include "attention_overhaul_musa_part1.cuh"

#include "attention_overhaul_musa_part2.cuh"

#if defined(__MUSA_BUILD__)
// Wave J3 + Wave N2: Single-launch multi-row SAW4 skinny scan & merge for speculative windows (rows in 2..8).
// Cuts 4x ov_saw_skinny + 4x ov_saw_skinny_merge (40 launches/card) -> 10 launches/card with 4x MP saturation.
template<bool ColdDp4a = false>
__global__ void __launch_bounds__(128, 8) ov_saw_skinny_window(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, float* rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, int splits, int stride,
    int window = 0, int ring = 0) {
    const int t = int(blockIdx.z);
    if (t >= tokens) return;
    const size_t q_off = size_t(first + t) * size_t(heads) * 256u;
    const size_t r_off = size_t(t) * size_t(heads) * size_t(stride);
    const int delta = whole ? (first + tokens) : (first + t + 1);
    ov_saw_regq_scan<false, ColdDp4a>(query + q_off, kc, ks, vc, vs, rec + r_off, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, blockIdx.x, blockIdx.y,
        nullptr, INT_MAX, nullptr, window, ring);
}
#endif

