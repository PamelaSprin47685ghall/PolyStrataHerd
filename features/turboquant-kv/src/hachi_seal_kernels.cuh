// ============================================================================
// Seal kernels: centered streaming Gram (G_K, G_V), EB scoring, projection
// ============================================================================

// Decode each slab just once per plane. A constant reference row shifts the
// moments before accumulation to avoid subtracting two large raw moments.
constexpr unsigned kSealBatch = 10;
constexpr unsigned kSealJobs = 2 * kSealBatch;
struct SealSource { const int8_t* k; const uint16_t* ks; const unsigned char* v; const uint16_t* vs; };
struct GramBatch {
    SealSource source[kSealBatch];
    float* mean[kSealJobs];
    float* energy[kSealJobs];
    size_t stride;
};

__global__ void hachi_stage_gram(float* out, const float* anchor, int kv_heads, int first_head,
                                 int sink, int n_rot, int codec, bool value, GramBatch batch) {
    const int job = blockIdx.y, head = first_head + blockIdx.z;
    const auto [k_codes, k_scales, v_codes, v_scales] = batch.source[job];
    const int at = blockIdx.z * gridDim.y + job;
    const size_t offset = at * batch.stride;
    out += offset;
    if (anchor) anchor += offset;
    float* const eb_energy = batch.energy[at];
    const int i = blockIdx.x, d = threadIdx.x;
    float x = value ? hc_unpack_v(v_codes, v_scales, sink + int64_t(i), kv_heads, head, d, codec) :
                      hc_unpack_k(k_codes, k_scales, sink + int64_t(i), kv_heads, head, d, codec);
    if (eb_energy) {
        const float k = hc_unpack_k(k_codes, k_scales, sink + int64_t(i), kv_heads, head, d, codec);
        __shared__ float sums[9];
        const float energy = hc_block_sum256(k * k + 0.25f * x * x, d, sums);
        if (d == 0) eb_energy[i] = energy;
    }
    if (!value && n_rot && hc_wht_k(codec)) {
        __shared__ float stage[kHeadDim];
        x = hc_wht_butterflies(x * hc_kSign2[d % 128], stage, d) * (kTurboUnit * hc_kSign1[d % 128]);
    }
    const int c = (d + kHeadDim - n_rot) % kHeadDim;
    out[size_t(i) * kHeadDim + c] = anchor ? x - anchor[c] : x;
}

// Tiled A^T A and first moments share the decoded slab and the same fixed
// partition order. One auxiliary tile sums all columns, even K's omitted
// prefix, so nonfinite inputs cannot slip past the Gram validation.
__global__ void hachi_gram_moments(const float* __restrict__ slab,
                                   float* __restrict__ gram, float* __restrict__ sums,
                                   int rows, int dim, bool add, int parts, size_t stride = 0) {
    const int part = blockIdx.z % parts;
    const size_t offset = (blockIdx.z / parts) * stride;
    slab += offset; gram += offset; sums += offset;
    const int first = rows * part / parts, end = rows * (part + 1) / parts;
    const int tx = blockIdx.x, ty = blockIdx.y, t = threadIdx.x;
    if (tx == (dim + kGramTile - 1) / kGramTile) {
        if (ty != 0) return;
        float x = 0.0f;
        for (int i = first; i < end; ++i) x += slab[i * kHeadDim + t];
        const int offset = part * kHeadDim + t;
        sums[offset] = x + (add ? sums[offset] : 0.0f);
        return;
    }
    if (ty > tx) return;
    constexpr int cols = kGramTile, depth = 16, lanes = 16, outputs = cols / lanes;
    const int lr = t / lanes, lc = t % lanes;
    const int row0 = ty * cols + lr, col0 = tx * cols + lc;
    gram += size_t(part) * dim * dim;
    __shared__ float ar[depth][cols + 1], ac[depth][cols + 1];
    float acc[outputs][outputs]{};
    for (int base = first; base < end; base += depth) {
        const int n = min(end - base, depth);
        for (int i = t; i < depth * cols; i += 256) {
            const int r = i / cols, c = i % cols;
            const float* row = slab + size_t(base + r) * kHeadDim;
            ar[r][c] = r < n && ty * cols + c < dim ? row[ty * cols + c] : 0.0f;
            ac[r][c] = tx == ty ? ar[r][c] : r < n && tx * cols + c < dim ? row[tx * cols + c] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < depth; ++r) {
            #pragma unroll
            for (int i = 0; i < outputs; ++i) {
                const float a = ar[r][lr + lanes*i];
                #pragma unroll
                for (int j = 0; j < outputs; ++j)
                    acc[i][j] = fmaf(a, ac[r][lc + lanes*j], acc[i][j]);
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < outputs; ++i) for (int j = 0; j < outputs; ++j) {
        const int r = row0 + lanes*i, c = col0 + lanes*j;
        if (r < dim && c < dim) {
            const float a = acc[i][j] + (add ? gram[r * dim + c] : 0.0f);
            gram[r * dim + c] = a;
            if (tx != ty) gram[c * dim + r] = a;
        }
    }
}

__global__ void hachi_center_gram(float* gram, const float* sums, const float* anchor,
                                   int dim, int parts, int rows, GramBatch batch) {
    const size_t offset = blockIdx.z * batch.stride;
    gram += offset; sums += offset; anchor += offset;
    float* const mean = batch.mean[blockIdx.z];
    const int d = threadIdx.x;
    __shared__ float avg[kHeadDim];
    float x = 0.0f;
    for (int p = 0; p < parts; ++p) x += sums[p * kHeadDim + d];
    avg[d] = x / float(rows);
    if (blockIdx.x == 0) mean[d] = avg[d] + anchor[d];
    __syncthreads();
    if (d < dim) for (int c = blockIdx.x; c < dim; c += gridDim.x) {
        const int i = c * dim + d, cells = dim * dim;
        float v = gram[i];
        for (int p = 1; p < parts; ++p) v += gram[p * cells + i];
        gram[i] = fmaf(-x, avg[c], v);
    }
}

// Computes per-row energy score ||k_i||_2^2 + 0.25 * ||v_i||_2^2 for EB head
// over [sink, sink + mid_len). Fallback path when no observation queries are given.
__global__ void hachi_eb_energy_kernel(const int8_t* __restrict__ k_codes,
                                       const uint16_t* __restrict__ k_scales,
                                       const unsigned char* __restrict__ v_blocks,
                                       const uint16_t* __restrict__ v_scales,
                                       float* __restrict__ scores,
                                       int kv_heads, int eb_head, int sink, int mid_len,
                                       int codec_id) {
    const int i = blockIdx.x;
    if (i >= mid_len) return;
    const int d = threadIdx.x;
    const int64_t phys = int64_t(sink) + i;

    const float kv = hc_unpack_k(k_codes, k_scales, phys, kv_heads, eb_head, d, codec_id);
    const float vv = hc_unpack_v(v_blocks, v_scales, phys, kv_heads, eb_head, d, codec_id);
    __shared__ float warp_buf[9];
    const float e = hc_block_sum256(kv * kv + 0.25f * vv * vv, d, warp_buf);
    if (d == 0) scores[i] = e;
}

struct EbBatch {
    SealSource source[kSealBatch];
    const float* query[kSealBatch];
    float* score[kSealJobs];
    int start[kSealBatch];
    size_t stride;
    int layers;
    int sink, mid;
    float* logits;
};

constexpr int kEbTiles = 64;
constexpr int kEbRowsPerBlock = 8;

struct EbStats {
    float max;
    float sum;
};

__device__ EbStats eb_merge(EbStats a, EbStats b) {
    if (a.sum == 0.0f) return b;
    if (b.sum == 0.0f) return a;
    const float max = fmaxf(a.max, b.max);
    return {max, a.sum * expf(a.max - max) + b.sum * expf(b.max - max)};
}

__device__ int eb_causal_limit(int start, int w, int end) {
    const int64_t visible = int64_t(start) + w + 1;
    return int(visible < end ? visible : end);
}

__device__ __forceinline__ float hc_sum32(float v) {
#if defined(__MUSA_BUILD__)
    __shared__ volatile float s[256];
    const int tid = threadIdx.x;
    const int base = tid & ~31;
    s[tid] = v;
    __syncwarp();
    float sum = s[base];
    #pragma unroll
    for (int i = 1; i < 32; ++i) sum += s[base + i];
    __syncwarp();
    return sum;
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
#endif
}

// Pass 1: one wave owns a key and reuses the decoded K across its GQA
// group. Tiles and waves merge in a fixed order on every reseal.
// SAW's eight wave-strided components draw from just two FP16 scales.
// Fetch both once without changing the decoded FP32 values or dot order.
template <bool Saw>
__device__ __forceinline__ void load_eb_key(const int8_t* codes, const uint16_t* scales,
                                            int row, int heads, int head, int lane, int codec,
                                            float (&k)[8]) {
    if constexpr (Saw) {
        const auto location = int64_t(row) * heads + head;
        const auto* src = reinterpret_cast<const uint8_t*>(codes) + location * 128 + (lane >> 1);
        const auto* s = reinterpret_cast<const __half*>(scales) + location * 2;
        const float lo = __half2float(s[0]), hi = __half2float(s[1]);
        const int shift = (lane & 1) * 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            k[j] = float(hc_s4_unpack_nib((src[j * 16] >> shift) & 15u)) * (j < 4 ? lo : hi);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            k[j] = hc_unpack_k(codes, scales, row, heads, head, j * 32 + lane, codec);
    }
}

template <int HeadsPerTile, bool Saw = false>
__global__ __launch_bounds__(256, 2) void hachi_eb_tile_stats(const float* obs_q, int obs_start,
                                    const int8_t* k_codes, const uint16_t* k_scales,
                                    EbStats* partials, int heads, int kv_heads, int eb_head,
                                    int seal_end, float scale, int codec_id, EbBatch batch, int head_tiles) {
    const int at = blockIdx.z / head_tiles, job = at % batch.layers;
    eb_head += at / batch.layers;
    obs_q = batch.query[job]; obs_start = batch.start[job];
    k_codes = batch.source[job].k; k_scales = batch.source[job].ks;
    partials += at * batch.stride;
    const int w = blockIdx.x, tile = blockIdx.y;
    const int d = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int hpb = heads / kv_heads;
    const int h0 = (blockIdx.z % head_tiles) * HeadsPerTile;
    const int r_limit = eb_causal_limit(obs_start, w, seal_end);
    const int first = int(int64_t(r_limit) * tile / kEbTiles);
    const int end = int(int64_t(r_limit) * (tile + 1) / kEbTiles);
    const float* query = obs_q + (int64_t(w) * heads + eb_head * hpb + h0) * kHeadDim;
    float q[HeadsPerTile][8];
    EbStats stats[HeadsPerTile];
    #pragma unroll
    for (int h = 0; h < HeadsPerTile; ++h) {
        stats[h] = {-INFINITY, 0.0f};
        #pragma unroll
        for (int j = 0; j < 8; ++j) q[h][j] = query[h * kHeadDim + j * 32 + d];
    }
    for (int r = first + wave; r < end; r += kEbRowsPerBlock) {
        float dot[HeadsPerTile]{}, k[8];
        load_eb_key<Saw>(k_codes, k_scales, r, kv_heads, eb_head, d, codec_id, k);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int h = 0; h < HeadsPerTile; ++h) dot[h] = fmaf(q[h][j], k[j], dot[h]);
        }
        #pragma unroll
        for (int h = 0; h < HeadsPerTile; ++h) {
            const float score = hc_sum32(dot[h]) * scale;
            if (d == 0) {
                stats[h] = isfinite(score) && isfinite(stats[h].sum)
                    ? eb_merge(stats[h], {score, 1.0f}) : EbStats{NAN, NAN};
                const int i = r - batch.sink;
                if (batch.logits && unsigned(i) < unsigned(batch.mid))
                    batch.logits[((size_t(at) * gridDim.x + w) * hpb + h0 + h) * batch.mid + i] = score;
            }
        }
    }
    __shared__ EbStats waves[kEbRowsPerBlock][HeadsPerTile];
    if (d == 0) for (int h = 0; h < HeadsPerTile; ++h) waves[wave][h] = stats[h];
    __syncthreads();
    if (threadIdx.x < HeadsPerTile) {
        const int h = threadIdx.x;
        EbStats total{-INFINITY, 0.0f};
        for (int i = 0; i < kEbRowsPerBlock; ++i) total = eb_merge(total, waves[i][h]);
        partials[(size_t(w) * kEbTiles + tile) * hpb + h0 + h] = total;
    }
}

// Pass 1b: merge tile-local denominators in a common softmax frame.
__global__ void hachi_eb_merge_stats(const EbStats* partials, EbStats* stats, int hpb, size_t stride) {
    const size_t offset = (blockIdx.z * gridDim.y + blockIdx.y) * stride;
    partials += offset; stats += offset;
    const int w = blockIdx.x;
    for (int h = threadIdx.x; h < hpb; h += blockDim.x) {
        EbStats total{-INFINITY, 0.0f};
        for (int tile = 0; tile < kEbTiles; ++tile)
            total = eb_merge(total, partials[(size_t(w) * kEbTiles + tile) * hpb + h]);
        // A non-finite tile must remain invalid even if fmax ignores NaN.
        if (!isfinite(total.sum)) total = {NAN, NAN};
        stats[size_t(w) * hpb + h] = total;
    }
}

// One wave owns a middle row. Decode its key once, then accumulate
// observations in their original order (after maximizing over GQA heads).
template <bool Saw>
#if defined(__MUSA_BUILD__)
__global__ __launch_bounds__(256, 4)
#else
__global__ __launch_bounds__(256, 2)
#endif
void hachi_eb_scores(const float* obs_q, int obs_start,
                                         const int8_t* k_codes, const uint16_t* k_scales,
                                         const EbStats* stats, float* scores,
                                         int heads, int kv_heads, int eb_head, int obs_n,
                                         int sink, int mid_len, int seal_end,
                                         float scale, int codec_id, EbBatch batch) {
    const int job = blockIdx.y, at = blockIdx.z * gridDim.y + job;
    eb_head += blockIdx.z;
    obs_q = batch.query[job]; obs_start = batch.start[job];
    k_codes = batch.source[job].k; k_scales = batch.source[job].ks;
    stats += at * batch.stride; scores = batch.score[at];
    const int d = threadIdx.x & 31;
    const int i = blockIdx.x * kEbRowsPerBlock + (threadIdx.x >> 5);
    if (i >= mid_len) return;
    const int hpb = heads / kv_heads;
    float k[8], sum = 0.0f;
    if (sink + i < eb_causal_limit(obs_start, obs_n - 1, seal_end))
        load_eb_key<Saw>(k_codes, k_scales, sink + i, kv_heads, eb_head, d, codec_id, k);
    for (int w = 0; w < obs_n; ++w) {
        if (sink + i >= eb_causal_limit(obs_start, w, seal_end)) continue;
        const float* query = obs_q + (int64_t(w) * heads + eb_head * hpb) * kHeadDim;
        float best = 0.0f;
#if defined(__MUSA_BUILD__)
        #pragma unroll 1
#else
        #pragma unroll 2
#endif
        for (int h = 0; h < hpb; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                dot = fmaf(query[h * kHeadDim + j * 32 + d], k[j], dot);
            const float score = hc_sum32(dot) * scale;
            if (d == 0) {
                const EbStats total = stats[size_t(w) * hpb + h];
                if (!isfinite(total.sum) || !isfinite(score)) best = NAN;
                else if (total.sum > 0.0f && isfinite(best))
                    best = fmaxf(best, expf(score - total.max) / total.sum);
            }
        }
        if (d == 0) sum += best;
    }
    if (d == 0) scores[i] = sum;
}

// Read scores already evaluated by the tile walk. Each lane scores one
// row and consumes observations and GQA maxima in the original order.
#if defined(__MUSA_BUILD__)
__global__ __launch_bounds__(256, 4)
#else
__global__ __launch_bounds__(256, 2)
#endif
void hachi_eb_reuse_scores(const EbStats* stats, int heads_per_kv, int obs_n,
                                       int seal_end, EbBatch batch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch.mid) return;
    const int job = blockIdx.y, at = blockIdx.z * gridDim.y + job;
    stats += at * batch.stride;
    const float* logits = batch.logits + size_t(at) * obs_n * heads_per_kv * batch.mid + i;
    float sum = 0.0f;
    for (int w = 0; w < obs_n && batch.sink + i < seal_end; ++w) {
        if (batch.sink + i >= eb_causal_limit(batch.start[job], w, seal_end)) continue;
        float best = 0.0f;
        for (int h = 0; h < heads_per_kv; ++h) {
            const int j = w * heads_per_kv + h;
            const float score = logits[size_t(j) * batch.mid];
            const EbStats total = stats[j];
            if (!isfinite(total.sum) || !isfinite(score)) best = NAN;
            else if (total.sum > 0.0f && isfinite(best))
                best = fmaxf(best, expf(score - total.max) / total.sum);
        }
        sum += best;
    }
    batch.score[at][i] = sum;
}

// Whitened factors A = (X - mu) * V / col_scale, with B = V * col_scale.
// Each row uses one symmetric INT8 scale; the positional K prefix is separate.
__device__ void hc_store_factors(float x, int d, int rank, int row, int8_t* codes,
                                  uint16_t* scales, float* scratch) {
    const bool bad = hc_block_sum256(isfinite(x) ? 0.0f : 1.0f, d, scratch) > 0.0f;
    const float peak = hc_block_max256(isfinite(x) ? fabsf(x) : 0.0f, d, scratch);
    const __half scale = __float2half_rn(peak == 0.0f ? 1.0f :
        fminf(65504.0f, fmaxf(0x1p-24f, peak / 127.0f)));
    if (d == 0) scales[row] = bad ? kHalfNanBits : __half_as_ushort(scale);
    if (d < rank) codes[factor_code_offset(row, rank, d)] = bad ? 0 :
        int8_t(fminf(127.0f, fmaxf(-127.0f, rintf(x / __half2float(scale)))));
}

__global__ void hachi_project_kernel(const int8_t* __restrict__ k_codes,
                                     const uint16_t* __restrict__ k_scales,
                                     const unsigned char* __restrict__ v_blocks,
                                     const uint16_t* __restrict__ v_scales,
                                     const float* __restrict__ vk, const float* __restrict__ vv,
                                     const float* __restrict__ mu_k, const float* __restrict__ mu_v,
                                     const float* __restrict__ cs_k, const float* __restrict__ cs_v,
                                     int8_t* __restrict__ ak_q, uint16_t* __restrict__ ak_scale,
                                     int8_t* __restrict__ av_q, uint16_t* __restrict__ av_scale,
                                     uint8_t* __restrict__ rope_codes, uint16_t* __restrict__ rope_scales,
                                     int kv_heads, int head, int sink,
                                     int rank_k, int rank_v, int codec, int n_rot) {
    const int i = blockIdx.x, d = threadIdx.x;
    const int64_t phys = int64_t(sink) + i;
    const bool saw = codec == int(herd::turbo3::KvCodec::kSaw4K4V);
    const bool inverse = n_rot && !(n_rot == kHeadDim && saw) && hc_wht_k(codec);
    __shared__ float k[kHeadDim], v[kHeadDim], scratch[9];
    if (rank_k || (n_rot && (!saw || n_rot % 128)))
        k[d] = hc_unpack_k(k_codes, k_scales, phys, kv_heads, head, d, codec);
    v[d] = hc_unpack_v(v_blocks, v_scales, phys, kv_heads, head, d, codec) - mu_v[d];
    __syncthreads();
    if (inverse) hc_wht_double128(k, d, true);

    if (n_rot) {
        const int groups = hc_rope_groups(n_rot), slot_group = d / 128, lane = d % 128;
        const int64_t slot = phys * kv_heads + head;
        const int n = min(max(n_rot - slot_group * 128, 0), 128);
        __shared__ float peaks[8];
        if (!(saw && n == 128) && n > 0) {
            float peak = lane < n ? fabsf(k[d]) : 0.0f;
            for (int x = 16; x; x >>= 1) peak = fmaxf(peak, __shfl_xor(peak, x, 32));
            if ((lane & 31) == 0) peaks[d / 32] = peak;
        }
        __syncthreads();
        if (d < n_rot) {
            uint8_t* dst = rope_codes + size_t(i) * rope_code_bytes(n_rot);
            uint16_t* dst_scale = rope_scales + size_t(i) * groups + slot_group;
            if (saw && n == 128) {
                if (!(d & 1)) dst[d / 2] = uint8_t(k_codes[slot * 128 + d / 2]);
                if (lane == 0) *dst_scale = k_scales[slot * 2 + slot_group];
            } else {
                float peak = 0.0f;
                for (int w = 0; w < 4; ++w) peak = fmaxf(peak, peaks[slot_group * 4 + w]);
                const float limit = n == 128 ? 7.0f : 127.0f;
                const __half sc = __float2half_rn(peak == 0.0f ? 1.0f :
                    fminf(65504.0f, fmaxf(0x1p-24f, peak / limit)));
                if (lane == 0) *dst_scale = __half_as_ushort(sc);
                const float inv = 1.0f / __half2float(sc);
                const auto quant = [&](float x) {
                    return int(fminf(limit, fmaxf(-limit, rintf(x * inv))));
                };
                if (n_rot == 64) rope_codes[factor_code_offset(i, n_rot, d)] = uint8_t(quant(k[d]));
                else if (n != 128) dst[slot_group * 64 + lane] = uint8_t(quant(k[d]));
                else if (!(d & 1))
                    dst[d / 2] = uint8_t((quant(k[d]) & 15) | ((quant(k[d + 1]) & 15) << 4));
            }
        }
    }
    if (rank_k) {
        if (d >= n_rot) k[d] -= mu_k[d - n_rot];
        __syncthreads();
        float dot = 0.0f;
        if (d < rank_k && cs_k[d] > 0.0f) {
            for (int c = n_rot; c < kHeadDim; ++c) dot = fmaf(k[c], vk[(c - n_rot) * rank_k + d], dot);
            dot /= cs_k[d] * cs_k[d];
        }
        hc_store_factors(dot, d, rank_k, i, ak_q, ak_scale, scratch);
    }
    float dot = 0.0f;
    if (d < rank_v && cs_v[d] > 0.0f) {
        for (int c = 0; c < kHeadDim; ++c) dot = fmaf(v[c], vv[c * rank_v + d], dot);
        dot /= cs_v[d] * cs_v[d];
    }
    hc_store_factors(dot, d, rank_v, i, av_q, av_scale, scratch);
}

// Four rows share both basis loads. Keep WHT and projection in the same CTA,
// and reduce the K/V quantizers together before storing the factor panels.
template <int RankK>
__global__ void hachi_project_saw64(const int8_t* kc, const uint16_t* ks,
                                    const unsigned char* vc, const uint16_t* vs,
                                    const float* bk, const float* bv,
                                    const float* mk, const float* mv,
                                    const float* csk, const float* csv,
                                    int8_t* ak, uint16_t* aks, int8_t* av, uint16_t* avs,
                                    uint8_t* rope, uint16_t* rs, int head, int sink, int rows) {
    constexpr int batch = 4, rot = 64, rv = 96;
    struct Peaks { float k, v, r; };
    __shared__ float keys[batch][kHeadDim], vals[batch][kHeadDim];
    __shared__ Peaks peaks[batch][8];
    const int d = threadIdx.x, first = blockIdx.x * batch;
    const int lane = d & 31, wave = d / 32;
    float k[batch];
    #pragma unroll
    for (int j = 0; j < batch; ++j) {
        const int64_t row = sink + int64_t(min(first + j, rows - 1));
        float x = hc_unpack_k(kc, ks, row, 2, head, d, int(herd::turbo3::KvCodec::kSaw4K4V)) * hc_kSign2[d % 128];
        #pragma unroll
        for (int s = 1; s < 32; s *= 2) {
            const float y = __shfl_xor(x, s, 32);
            x = (d & s) ? y - x : x + y;
        }
        keys[j][d] = x;
        vals[j][d] = hc_unpack_v(vc, vs, row, 2, head, d, int(herd::turbo3::KvCodec::kSaw4K4V)) - mv[d];
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < batch; ++j) {
        const int p = d ^ 64;
        const float a = keys[j][d & ~32], b = keys[j][d | 32];
        const float c = keys[j][p & ~32], e = keys[j][p | 32];
        const float x = (d & 32) ? a - b : a + b;
        const float y = (d & 32) ? c - e : c + e;
        k[j] = ((d & 64) ? y - x : x + y) * (kTurboUnit * hc_kSign1[d % 128]);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < batch; ++j) if (d >= rot) keys[j][d] = k[j] - mk[d - rot];
    __syncthreads();
    float pk[batch]{}, pv[batch]{};
    if (d < RankK && csk[d] > 0) {
        for (int i = rot; i < kHeadDim; ++i) {
            const float b = bk[(i - rot) * RankK + d];
            #pragma unroll
            for (int j = 0; j < batch; ++j) pk[j] = fmaf(keys[j][i], b, pk[j]);
        }
        const float ss = csk[d] * csk[d];
        for (float& x : pk) x /= ss;
    }
    if (d < rv && csv[d] > 0) {
        for (int i = 0; i < kHeadDim; ++i) {
            const float b = bv[i * rv + d];
            #pragma unroll
            for (int j = 0; j < batch; ++j) pv[j] = fmaf(vals[j][i], b, pv[j]);
        }
        const float ss = csv[d] * csv[d];
        for (float& x : pv) x /= ss;
    }
    #pragma unroll
    for (int j = 0; j < batch; ++j) {
        Peaks p{isfinite(pk[j]) ? fabsf(pk[j]) : INFINITY,
                isfinite(pv[j]) ? fabsf(pv[j]) : INFINITY, d < rot ? fabsf(k[j]) : 0.0f};
        for (int s = 16; s; s >>= 1) {
            p.k = fmaxf(p.k, __shfl_xor(p.k, s, 32));
            p.v = fmaxf(p.v, __shfl_xor(p.v, s, 32));
            p.r = fmaxf(p.r, __shfl_xor(p.r, s, 32));
        }
        if (!lane) peaks[j][wave] = p;
    }
    __syncthreads();
    const auto quantize = [&](float x, float peak, int row, int rank, auto* codes, uint16_t* scales) {
        const bool bad = !isfinite(peak);
        const __half step = __float2half_rn(peak == 0.f ? 1.f : fminf(65504.f, fmaxf(0x1p-24f, peak / 127.f)));
        if (!d) scales[row] = bad ? kHalfNanBits : __half_as_ushort(step);
        if (d < rank) codes[factor_code_offset(row, rank, d)] = bad ? 0 :
            int8_t(fminf(127.f, fmaxf(-127.f, rintf(x / __half2float(step)))));
    };
    #pragma unroll
    for (int j = 0; j < batch; ++j) if (first + j < rows) {
        Peaks p = peaks[j][0];
        #pragma unroll
        for (int w = 1; w < 3; ++w) {
            p.k = fmaxf(p.k, peaks[j][w].k);
            p.v = fmaxf(p.v, peaks[j][w].v);
        }
        p.r = fmaxf(p.r, peaks[j][1].r);
        quantize(pk[j], p.k, first + j, RankK, ak, aks);
        quantize(pv[j], p.v, first + j, rv, av, avs);
        const __half step = __float2half_rn(p.r == 0.f ? 1.f : fminf(65504.f, fmaxf(0x1p-24f, p.r / 127.f)));
        if (!d) rs[first + j] = __half_as_ushort(step);
        if (d < rot) rope[factor_code_offset(first + j, rot, d)] = uint8_t(int8_t(fminf(127.f,
            fmaxf(-127.f, rintf(k[j] * (1.f / __half2float(step)))))));
    }
}

// Physically gathers ONLY the `eb_kept` selected rows of the single `eb_head` from the
// original KV planes into compact self-contained arrays inside LayerState, allowing the
// caller to VMM hole-punch [sink, seal_end - recent) on the original KV planes.
__global__ void hachi_gather_eb_kernel(const int8_t* __restrict__ k_codes,
                                       const uint16_t* __restrict__ k_scales,
                                       const unsigned char* __restrict__ v_blocks,
                                       const uint16_t* __restrict__ v_scales,
                                       const int32_t* __restrict__ eb_rows,
                                       uint8_t* __restrict__ dst_k_codes,
                                       uint16_t* __restrict__ dst_k_scales,
                                       uint8_t* __restrict__ dst_v_blocks,
                                       uint16_t* __restrict__ dst_v_scales,
                                       int kv_heads, int eb_head, int eb_kept,
                                       int k_code_stride, int k_scale_stride,
                                       int v_block_stride, int v_scale_stride) {
    const int j = blockIdx.x;
    if (j >= eb_kept) return;
    const int tid = threadIdx.x;
    const int row = eb_rows[j];
    const int64_t head_slot = row * int64_t(kv_heads) + int64_t(eb_head);

    const uint8_t* src_kc = reinterpret_cast<const uint8_t*>(k_codes) +
                            head_slot * int64_t(k_code_stride);
    if (tid < k_code_stride) {
        dst_k_codes[int64_t(j) * int64_t(k_code_stride) + tid] = src_kc[tid];
    }
    if (k_scale_stride > 0 && tid < k_scale_stride) {
        dst_k_scales[int64_t(j) * int64_t(k_scale_stride) + tid] =
            k_scales[head_slot * int64_t(k_scale_stride) + tid];
    }
    const uint8_t* src_vb = v_blocks + head_slot * int64_t(v_block_stride);
    if (tid < v_block_stride) {
        dst_v_blocks[int64_t(j) * int64_t(v_block_stride) + tid] = src_vb[tid];
    }
    if (v_scale_stride > 0 && tid < v_scale_stride) {
        dst_v_scales[int64_t(j) * int64_t(v_scale_stride) + tid] =
            v_scales[head_slot * int64_t(v_scale_stride) + tid];
    }
}

// ============================================================================
constexpr int kOversample = 16;
#if defined(__MUSA_BUILD__)
// MUSA mp_21 caps static + dynamic SMEM at 28,672 B per CTA (hachi_cholesky:
// 1,024 B static + n*n*4 dynamic <= 26,624 B at n=80; larger n uses global backing).
constexpr int kRitzLds = 80;
#elif defined(__CUDACC__) && !defined(__HIPCC__)
constexpr int kRitzLds = 110;
#else
constexpr int kRitzLds = 112;
#endif

__global__ void hachi_seed(float* q, int cells, size_t stride) {
    q += blockIdx.z * stride;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= unsigned(cells)) return;
    unsigned x = i + 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    q[i] = float(int(x >> 8) - (1 << 23)) * 0x1p-23f;
}

// Column-major GEMM, one 32x32 output tile per CTA. The shift in a power
// step preserves the eigenspaces and keeps even exactly deficient panels
// well-conditioned enough for Cholesky-QR.
template <bool TransA, bool Shift = false>
__global__ void hachi_panel_gemm(const float* a, const float* b, float* out,
                                 int m, int n, int k, const float* shift, size_t stride = 0) {
    const size_t offset = blockIdx.z * stride;
    a += offset; b += offset; out += offset;
    if constexpr (Shift) shift += offset;
    constexpr int tile = 32, depth = 8;
    __shared__ float as[depth][tile + 1], bs[depth][tile + 1];
    const int t = threadIdx.x, x = t & 15, y = t >> 4;
    const int row = blockIdx.x * tile + x, col = blockIdx.y * tile + y;
    float acc[2][2]{};
    for (int base = 0; base < k; base += depth) {
        const int d = t >> 5, l = t & 31;
        const int ar = blockIdx.x * tile + l, bc = blockIdx.y * tile + l;
        const int inner = base + d;
        as[d][l] = ar < m && inner < k ? a[TransA ? ar * k + inner : inner * m + ar] : 0;
        bs[d][l] = bc < n && inner < k ? b[bc * k + inner] : 0;
        __syncthreads();
        #pragma unroll
        for (int z = 0; z < depth; ++z)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    acc[j][i] = fmaf(as[z][x + i * 16], bs[z][y + j * 16], acc[j][i]);
        __syncthreads();
    }
    for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) {
        const int r = row + i * 16, c = col + j * 16;
        if (r < m && c < n) {
            float v = acc[j][i];
            if constexpr (Shift) v = fmaf(*shift, b[c * k + r], v);
            out[c * m + r] = v;
        }
    }
}

// In-place Cholesky factorization (rank-one trailing updates).
__global__ void hachi_cholesky(float* gram, int n, size_t stride = 0) {
    gram += blockIdx.z * stride;
    const int t = threadIdx.x;
    __shared__ float col[kHeadDim];
    extern __shared__ float local[];
    float* r = n <= kRitzLds ? local : gram;
    if (r != gram) for (int i = t; i < n * n; i += blockDim.x) r[i] = gram[i];
    __syncthreads();
    for (int k = 0; k < n; ++k) {
        const float pivot = rsqrtf(r[k * n + k]);
        if (t > k && t < n) col[t] = r[t * n + k] *= pivot;
        __syncthreads();
        if (t == 0) r[k * n + k] = pivot;
        for (int c = k + 1 + (t >> 4); c < n; c += 16)
            for (int d = k + 1 + (t & 15); d <= c; d += 16)
                r[c * n + d] = fmaf(-col[c], col[d], r[c * n + d]);
        __syncthreads();
    }
    if (r != gram) for (int i = t; i < n * n; i += blockDim.x) gram[i] = r[i];
}

__global__ void hachi_triangular_solve(const float* y, float* q, const float* r, int n, int dim, size_t stride = 0) {
    const size_t offset = blockIdx.z * stride;
    y += offset; q += offset; r += offset;
    constexpr int width = 32;
    const int t = threadIdx.x, row = blockIdx.x * width + t;
    if (row >= dim) return;
#if defined(__MUSA_BUILD__)
    // MUSA mp_21 caps static SMEM at 28672 B; panel[256][32] is 32768 B and has no cross-thread sharing.
    constexpr int strip = 4;
    int c = 0;
    for (; c + strip <= n; c += strip) {
        float acc[strip];
        #pragma unroll
        for (int j = 0; j < strip; ++j) acc[j] = y[(c + j) * dim + row];
        for (int k = 0; k < c; ++k) {
            const float x = q[k * dim + row];
            #pragma unroll
            for (int j = 0; j < strip; ++j) acc[j] = fmaf(-r[(c + j) * n + k], x, acc[j]);
        }
        #pragma unroll
        for (int j = 0; j < strip; ++j) {
            #pragma unroll
            for (int k = 0; k < j; ++k) acc[j] = fmaf(-r[(c + j) * n + c + k], acc[k], acc[j]);
            acc[j] *= r[(c + j) * n + c + j];
            q[(c + j) * dim + row] = acc[j];
        }
    }
    for (; c < n; ++c) {
        float a = y[c * dim + row];
        for (int k = 0; k < c; ++k) a = fmaf(-r[c * n + k], q[k * dim + row], a);
        q[c * dim + row] = a * r[c * n + c];
    }
#else
    __shared__ float panel[kHeadDim][width];
    constexpr int strip = 4;
    int c = 0;
    for (; c + strip <= n; c += strip) {
        float acc[strip];
        #pragma unroll
        for (int j = 0; j < strip; ++j) acc[j] = y[(c + j) * dim + row];
        for (int k = 0; k < c; ++k) {
            const float x = panel[k][t];
            #pragma unroll
            for (int j = 0; j < strip; ++j) acc[j] = fmaf(-r[(c + j) * n + k], x, acc[j]);
        }
        #pragma unroll
        for (int j = 0; j < strip; ++j) {
            #pragma unroll
            for (int k = 0; k < j; ++k) acc[j] = fmaf(-r[(c + j) * n + c + k], acc[k], acc[j]);
            acc[j] *= r[(c + j) * n + c + j];
            q[(c + j) * dim + row] = panel[c + j][t] = acc[j];
        }
    }
    for (; c < n; ++c) {
        float a = y[c * dim + row];
        for (int k = 0; k < c; ++k) a = fmaf(-r[c * n + k], panel[k][t], a);
        q[c * dim + row] = panel[c][t] = a * r[c * n + c];
    }
#endif
}

__device__ __forceinline__ int hc_triangle(int i, int j) {
    const int hi = max(i, j);
    return hi * (hi + 1) / 2 + min(i, j);
}

// One CTA, packed symmetric LDS (112 * 113 / 2 floats for rank 96 + 16).
// Round-robin pairings cover every off-diagonal entry once per sweep. Each
// 2x2 cross block has one writer, applying both disjoint rotations together.
// Legacy ranks above 112 use the same schedule with a global backing array.
__global__ void hachi_rayleigh_ritz(const float* gram, float* backing,
                                   float* vectors, float* eig, float* angles, int* sorted, int n, int rank, size_t stride = 0) {
    const size_t offset = blockIdx.z * stride;
    gram += offset; backing += offset; vectors += offset; eig += offset;
    if (angles) { angles += offset; sorted += offset; }
    const int t = threadIdx.x;
    extern __shared__ float local[];
    float* a = n <= kRitzLds ? local : backing;
    __shared__ float cosine[128], sine[128], diagonal[kHeadDim];
    __shared__ int p[128], q[128], order[kHeadDim];
    constexpr int max_pairs = kRitzLds / 2;
    __shared__ uint16_t blocks[max_pairs * (max_pairs + 1) / 2];
    const int even = (n + 1) & ~1, cycle = even - 1, pairs = even / 2;
    const int cross_blocks = pairs * (pairs + 1) / 2;
    if (angles) for (int j = t; j < cross_blocks; j += blockDim.x) {
        const int row = int((sqrtf(8.f * j + 1.f) - 1.f) * 0.5f);
        blocks[j] = uint16_t(row * 256 + j - row * (row + 1) / 2);
    }
    for (int j = t; j < n; ++j)
        a[hc_triangle(t, j)] = 0.5f * (gram[j*n+t] + gram[t*n+j]);
    if (!angles) for (int i = t; i < n * n; i += blockDim.x) vectors[i] = i / n == i % n ? 1.f : 0.f;
    __syncthreads();
    for (int sweep = 0; sweep < 4; ++sweep) {
        const float cutoff = sweep == 0 ? 1e-6f : 1e-9f;
        for (int round = 0; round < cycle; ++round) {
            if (t < pairs) {
                const int i = t == 0 ? cycle : round + t - (round + t >= cycle ? cycle : 0);
                const int j = round - t + (round < t ? cycle : 0);
                p[t] = i;
                q[t] = j;
                float c = 1.f, s = 0.f;
                if (i < n && j < n) {
                    const float x = a[hc_triangle(i, j)];
                    const float delta = a[hc_triangle(j, j)] - a[hc_triangle(i, i)];
                    if (fabsf(x) > cutoff) {
                        const float u = 2.f * x / (delta + copysignf(sqrtf(delta*delta + 4.f*x*x), delta));
                        c = rsqrtf(1.f + u*u);
                        s = u*c;
                    }
                }
                cosine[t] = c;
                sine[t] = s;
                if (angles) {
                    const int i = 2 * ((sweep * cycle + round) * pairs + t);
                    angles[i] = c;
                    angles[i + 1] = s;
                }
            }
            __syncthreads();
            const auto update = [&](int b, int d) {
                if (sine[b] == 0.f && sine[d] == 0.f) return;
                const int i = p[b], j = q[b], k = p[d], l = q[d];
                const float c = cosine[b], s = sine[b], e = cosine[d], f = sine[d];
                if (k >= n) {
                    // In an odd panel the dummy is always pair zero (d == 0).
                    // Apply b's rotation to its cross entries with the real
                    // partner l, even though pair zero itself does not rotate.
                    if (b != d) {
                        const float x = a[hc_triangle(i,l)], y = a[hc_triangle(j,l)];
                        a[hc_triangle(i,l)] = c*x - s*y;
                        a[hc_triangle(j,l)] = s*x + c*y;
                    }
                    return;
                }
                const int ik = hc_triangle(i,k), il = hc_triangle(i,l);
                const int jk = hc_triangle(j,k), jl = hc_triangle(j,l);
                const float x = a[ik], y = a[il];
                const float z0 = a[jk], w = a[jl];
                if (d == b) {
                    const float shift = (s/c)*y;
                    a[hc_triangle(i,i)] = x - shift;
                    a[hc_triangle(j,j)] = w + shift;
                    a[hc_triangle(i,j)] = 0.f;
                } else {
                    const float u0 = c*x - s*z0, u1 = c*y - s*w;
                    const float v0 = s*x + c*z0, v1 = s*y + c*w;
                    a[ik] = e*u0 - f*u1;
                    a[il] = f*u0 + e*u1;
                    a[jk] = e*v0 - f*v1;
                    a[jl] = f*v0 + e*v1;
                }
            };
            if (angles) {
                for (int z = t; z < cross_blocks; z += blockDim.x) {
                    const unsigned ij = blocks[z];
                    update(ij >> 8, ij & 255);
                }
            } else {
                for (int b = t >> 5; b < pairs; b += blockDim.x / 32)
                    for (int d = t & 31; d <= b; d += 32) update(b, d);
            }
            if (!angles) for (int b = t >> 5; b < pairs; b += blockDim.x / 32)
              for (int d = t & 31; d < n; d += 32) {
                const float s = sine[b];
                if (s == 0.f) continue;
                const float c = cosine[b];
                float& x = vectors[p[b]*n+d];
                float& y = vectors[q[b]*n+d];
                const float old = x;
                x = c*old - s*y;
                y = s*old + c*y;
            }
            __syncthreads();
        }
    }
    if (t < n) {
        const float v = a[hc_triangle(t,t)];
        diagonal[t] = isfinite(v) ? v : -INFINITY;
    }
    __syncthreads();
    if (t < n) {
        int place = 0;
        for (int j = 0; j < n; ++j)
            place += diagonal[j] > diagonal[t] || (diagonal[j] == diagonal[t] && j < t);
        order[place] = t;
    }
    __syncthreads();
    if (angles) {
        if (t < rank) sorted[t] = order[t];
    } else for (int i = t; i < n * rank; i += blockDim.x) backing[i] = vectors[order[i/n]*n+i%n];
    if (t < rank) eig[t] = diagonal[order[t]];
}

// Each CTA owns four coordinate rows of the identity. Applying disjoint
// rotations to those rows in LDS removes matrix-wide global RMW traffic from
// the sequential Ritz solve without changing its sweep or sort order.
__global__ void hachi_ritz_vectors(const float* rotations, const int* order,
                                   float* vectors, int n, int rank, size_t stride) {
    const size_t offset = blockIdx.z * stride;
    rotations += offset; order += offset; vectors += offset;
    constexpr int width = 4;
    __shared__ float row[width][kRitzLds + 1];
    const int d = threadIdx.x, r = blockIdx.x * width;
    for (int i = d; i < width * n; i += blockDim.x)
        row[i / n][i % n] = i % n == r + i / n ? 1.0f : 0.0f;
    __syncthreads();
    const int even = (n + 1) & ~1, cycle = even - 1, pairs = even / 2;
    const int p = d / width, strip = d % width;
    for (int sweep = 0; sweep < 4; ++sweep)
        for (int round = 0; round < cycle; ++round) {
            if (p < pairs) {
                const int angle = 2 * ((sweep * cycle + round) * pairs + p);
                const float s = rotations[angle + 1];
                if (s != 0.0f) {
                    const float c = rotations[angle];
                    const int i = p == 0 ? cycle : round + p - (round + p >= cycle ? cycle : 0);
                    const int j = round - p + (round < p ? cycle : 0);
                    const float x = row[strip][i], y = row[strip][j];
                    row[strip][i] = c*x - s*y;
                    row[strip][j] = s*x + c*y;
                }
            }
            __syncthreads();
        }
    for (int i = d; i < width * rank; i += blockDim.x)
        if (r + i % width < n) vectors[i / width * n + r + i % width] = row[i % width][order[i / width]];
}

constexpr size_t ritz_rotation_cells(int n) {
    const int even = (n + 1) & ~1;
    return n <= kRitzLds ? 4 * size_t(even) * (even - 1) + n : 0;
}

void enqueue_subspace(const float* g, float* eig, float* vectors, float* work,
                      const float* shift, int rank, int dim, hipStream_t stream,
                      unsigned batch = 1, size_t stride = 0) {
    const int n = std::min(rank + kOversample, dim);
    float* q = work;
    float* y = q + dim * n;
    float* small = y + dim * n;
    float* rotations = small + n*n;
    const auto tiles = [batch](int rows, int cols) { return dim3((rows+31)/32, (cols+31)/32, batch); };
    const float* rayleigh = g;
    if (n < dim) {
        const size_t qr_lds = n <= kRitzLds ? size_t(n)*n*sizeof(float) : 0;
        auto qr = [&](const float* in, float* out) {
            hachi_panel_gemm<true><<<tiles(n,n), 256, 0, stream>>>(in,in,small,n,n,dim,nullptr,stride);
            hachi_cholesky<<<dim3(1,1,batch), 256, qr_lds, stream>>>(small,n,stride);
            hachi_triangular_solve<<<dim3((dim+31)/32,1,batch), 32, 0, stream>>>(in,out,small,n,dim,stride);
        };
        hachi_seed<<<dim3((dim*n+255)/256,1,batch), 256, 0, stream>>>(q, dim*n, stride);
        for (int step = 0; step < 3; ++step) {
            hachi_panel_gemm<false, true><<<tiles(dim,n), 256, 0, stream>>>(g,q,y,dim,n,dim,shift,stride);
            qr(y, q);
        }
        qr(q, y); // Reorthogonalize the final FP32 Cholesky QR panel before Ritz.
        hachi_panel_gemm<false><<<tiles(dim,n), 256, 0, stream>>>(g,y,q,dim,n,dim,nullptr,stride);
        hachi_panel_gemm<true><<<tiles(n,n), 256, 0, stream>>>(y,q,small,n,n,dim,nullptr,stride);
        rayleigh = small;
    }
    const size_t ritz_lds = n <= kRitzLds ? size_t(n)*(n+1)/2*sizeof(float) : 0;
    auto* angles = n <= kRitzLds ? rotations + n*n : nullptr;
    auto* sorted = angles ? reinterpret_cast<int*>(rotations + n*n + ritz_rotation_cells(n) - n) : nullptr;
    float* const ritz = n < dim ? rotations : vectors;
    hachi_rayleigh_ritz<<<dim3(1,1,batch), 512, ritz_lds, stream>>>(rayleigh, ritz, q, eig, angles, sorted, n, rank, stride);
    if (angles) hachi_ritz_vectors<<<dim3((n + 3) / 4,1,batch), 256, 0, stream>>>(angles, sorted, ritz, n, rank, stride);
    if (n < dim)
        hachi_panel_gemm<false><<<tiles(dim,rank), 256, 0, stream>>>(y,rotations,vectors,dim,rank,n,nullptr,stride);
}

// Validate every Gram element before handing it to the solver. Invalid
// matrices become zero so no nonfinite input reaches its convergence loop.
__global__ void hachi_prepare_gram(float* gram, float* trace, float* shift,
                                  int rank, int dim, bool key, GramBatch batch) {
    const size_t offset = blockIdx.z * batch.stride;
    gram += offset; trace += offset; shift += offset;
    const float* const mean = batch.mean[blockIdx.z];
    const int d = threadIdx.x;
    bool valid = !key || isfinite(mean[d]);
    if (d < dim) for (int c = 0; c < dim; ++c) valid &= isfinite(gram[c * dim + d]);
    __shared__ float b[9];
    const float energy = hc_block_sum256(d < dim ? gram[d * dim + d] : 0.0f, d, b);
    const bool bad = hc_block_sum256(valid ? 0.0f : 1.0f, d, b) != 0.0f || !isfinite(energy);
    const bool reduced = rank != kHeadDim;
    if (d < dim) {
        if (bad || (reduced && energy <= 0.0f)) {
            for (int c = 0; c < dim; ++c) gram[c * dim + d] = 0.0f;
        } else if (reduced) {
            for (int c = 0; c < dim; ++c) gram[c * dim + d] /= energy;
        }
    }
    const float peak = hc_block_max256(d < dim ? gram[d * dim + d] : 0.0f, d, b);
    if (d == 0) {
        *trace = bad ? NAN : energy;
        *shift = fmaxf(0.001f, peak * 0.2f);
    }
}

// Preserve the exact full-rank Hadamard basis (the full subspace needs no
// eigensolve). Its variances are the WHT of the Gram's xor diagonals.
__global__ void hachi_full_basis_scales(const float* g, float* eig, size_t stride = 0) {
    g += blockIdx.z * stride; eig += blockIdx.z * stride;
    const int d = threadIdx.x;
#if defined(__HIP_PLATFORM_AMD__)
    static_assert(kHeadDim == 256, "hachi_full_basis_scales HIP butterfly assumes kHeadDim == 256");
    float x = 0.0f;
    for (int i = 0; i < kHeadDim; ++i) x += g[i * kHeadDim + (i ^ d)];
    __shared__ float s[kHeadDim];
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float y = __shfl_xor(x, step, 32);
        x = (d & step) ? (y - x) : (x + y);
    }
    s[d] = x;
    __syncthreads();
    const float lo = s[d & ~32], hi = s[d | 32];
    const float a = (d & 32) ? (lo - hi) : (lo + hi);
    const int peer = d ^ 64;
    const float plo = s[peer & ~32], phi = s[peer | 32];
    const float b = (d & 32) ? (plo - phi) : (plo + phi);
    const float out = (d & 64) ? (b - a) : (a + b);
    __syncthreads();
    s[d] = out;
    __syncthreads();
    const float lo128 = s[d & ~128], hi128 = s[d | 128];
    eig[d] = ((d & 128) ? (lo128 - hi128) : (lo128 + hi128)) * (1.0f / float(kHeadDim));
#else
    double x = 0.0;
    for (int i = 0; i < kHeadDim; ++i) x += double(g[i * kHeadDim + (i ^ d)]);
    __shared__ double s[kHeadDim];
    s[d] = x;
    __syncthreads();
    for (int j = 1; j < kHeadDim; j *= 2) {
        const double a = s[d & ~j], b = s[d | j];
        __syncthreads();
        s[d] = (d & j) ? a - b : a + b;
        __syncthreads();
    }
    eig[d] = float(s[d] / kHeadDim);
#endif
}

struct PackedBasisBatch {
    float* basis[kSealJobs];
    float* scales[kSealJobs];
    float* explained[kSealJobs];
    size_t stride;
};

__global__ __launch_bounds__(256, 2) void hachi_pack_basis(const float* vectors, const float* ev, const float* trace,
                                 int rank, int dim, int rows, PackedBasisBatch batch) {
    const size_t offset = blockIdx.z * batch.stride;
    vectors += offset; ev += offset; trace += offset;
    float* const dst = batch.basis[blockIdx.z];
    float* const scales = batch.scales[blockIdx.z];
    float* const explained = batch.explained[blockIdx.z];
    const int d = threadIdx.x;
    const bool full = rank == kHeadDim;
    const float tr = *trace;
    const bool valid = isfinite(tr);
    if (d == 0) {
        float kept = 0.0f;
        if (valid && !full) for (int c = 0; c < rank; ++c) {
            const float x = ev[c];
            kept += isfinite(x) ? fmaxf(x, 0.0f) : NAN;
        }
        *explained = !valid || !isfinite(kept) ? NAN :
            (full || tr <= 0.0f ? 1.0f : fminf(float(kept), 1.0f));
    }
    if (d >= dim) return;
    for (int c = 0; c < rank; ++c) {
        const float variance = fmaxf(ev[c], 0.0f);
        const bool active = variance > (full ? 0.0f : fmaxf(ev[0], 0.0f) * 1e-7f);
        const float cs = sqrtf(fmaxf(full ? variance : variance * tr, 1e-12f) / rows);
        const float v = full ? ((__popc((d & c) ^ (c & 1)) & 1) ? -0.0625f : 0.0625f)
                             : vectors[c * dim + d];
        dst[d * rank + c] = v * cs;
        if (d == 0) scales[c] = active ? cs : -cs;
    }
}

