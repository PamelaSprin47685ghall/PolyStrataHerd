#if !defined(__MUSA_BUILD__)
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint32_t q4_qsa_order_key_rocm(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ROCm >4K QSA prefill tiled scorer (BM_q=32, BN=64, BK=8): 256 threads (16x16),
// LDS sQ[128][9] (4,608 B) + sK[64][9] (2,304 B) = 6,912 B,
// 2 queries x 4 heads x 4 blocks = 32 scalar FP32 accumulators/thread.
__global__ void __launch_bounds__(256, 2)
q4_qsa_score_prefill_rocm_kernel(const float* __restrict__ idx_q,
                                 const float* __restrict__ idx_pool,
                                 float* __restrict__ score, int score_stride,
                                 int max_blocks, int idx_block, long long pos,
                                 int rows) {
    __shared__ float sQ[128][9]; // 4,608 B
    __shared__ float sK[64][9];  // 2,304 B (total 6,912 B LDS)
    const int tid = int(threadIdx.x);
    const int ty = tid >> 4;     // 0..15 -> owns queries ty and ty + 16
    const int tx = tid & 15;     // 0..15 -> owns blocks tx + {0, 16, 32, 48}
    const int q_base = int(blockIdx.y) * 32;
    const int b_base = int(blockIdx.x) * 64;
    const int last_t = (q_base + 31 < rows) ? (q_base + 31) : (rows - 1);
    const long long nv_max = (last_t >= q_base) ? ((pos + last_t + 1) / idx_block) : 0;

    const int t0 = q_base + ty;
    const int t1 = t0 + 16;
    const int b0 = b_base + tx;
    const int b1 = b0 + 16;
    const int b2 = b0 + 32;
    const int b3 = b0 + 48;

    if (b_base >= nv_max) {
        if (t0 < rows) {
            float* sc0 = score + size_t(t0) * size_t(score_stride);
            if (b0 < max_blocks) sc0[b0] = -INFINITY;
            if (b1 < max_blocks) sc0[b1] = -INFINITY;
            if (b2 < max_blocks) sc0[b2] = -INFINITY;
            if (b3 < max_blocks) sc0[b3] = -INFINITY;
        }
        if (t1 < rows) {
            float* sc1 = score + size_t(t1) * size_t(score_stride);
            if (b0 < max_blocks) sc1[b0] = -INFINITY;
            if (b1 < max_blocks) sc1[b1] = -INFINITY;
            if (b2 < max_blocks) sc1[b2] = -INFINITY;
            if (b3 < max_blocks) sc1[b3] = -INFINITY;
        }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

    const int lr = tid >> 3; // 0..31
    const int lk = tid & 7;  // 0..7
    const int qa_base = ty * 4;
    const int qb_base = (ty + 16) * 4;

#pragma unroll 1
    for (int k0 = 0; k0 < 128; k0 += 8) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int qr = p * 32 + lr;
            const int qt = q_base + (qr >> 2);
            const int qh = qr & 3;
            sQ[qr][lk] = (qt < rows)
                ? idx_q[(size_t(qt) * 4u + size_t(qh)) * 128u + size_t(k0 + lk)]
                : 0.0f;
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int kr = p * 32 + lr;
            const int kb = b_base + kr;
            sK[kr][lk] = (kb < max_blocks && kb < nv_max)
                ? idx_pool[size_t(kb) * 128u + size_t(k0 + lk)]
                : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const float k0v = sK[tx +  0][kk];
            const float k1v = sK[tx + 16][kk];
            const float k2v = sK[tx + 32][kk];
            const float k3v = sK[tx + 48][kk];

            const float qa0 = sQ[qa_base + 0][kk];
            const float qa1 = sQ[qa_base + 1][kk];
            const float qa2 = sQ[qa_base + 2][kk];
            const float qa3 = sQ[qa_base + 3][kk];
            a00 = fmaf(qa0, k0v, a00); a01 = fmaf(qa0, k1v, a01); a02 = fmaf(qa0, k2v, a02); a03 = fmaf(qa0, k3v, a03);
            a10 = fmaf(qa1, k0v, a10); a11 = fmaf(qa1, k1v, a11); a12 = fmaf(qa1, k2v, a12); a13 = fmaf(qa1, k3v, a13);
            a20 = fmaf(qa2, k0v, a20); a21 = fmaf(qa2, k1v, a21); a22 = fmaf(qa2, k2v, a22); a23 = fmaf(qa2, k3v, a23);
            a30 = fmaf(qa3, k0v, a30); a31 = fmaf(qa3, k1v, a31); a32 = fmaf(qa3, k2v, a32); a33 = fmaf(qa3, k3v, a33);

            const float qb0 = sQ[qb_base + 0][kk];
            const float qb1 = sQ[qb_base + 1][kk];
            const float qb2 = sQ[qb_base + 2][kk];
            const float qb3 = sQ[qb_base + 3][kk];
            c00 = fmaf(qb0, k0v, c00); c01 = fmaf(qb0, k1v, c01); c02 = fmaf(qb0, k2v, c02); c03 = fmaf(qb0, k3v, c03);
            c10 = fmaf(qb1, k0v, c10); c11 = fmaf(qb1, k1v, c11); c12 = fmaf(qb1, k2v, c12); c13 = fmaf(qb1, k3v, c13);
            c20 = fmaf(qb2, k0v, c20); c21 = fmaf(qb2, k1v, c21); c22 = fmaf(qb2, k2v, c22); c23 = fmaf(qb2, k3v, c23);
            c30 = fmaf(qb3, k0v, c30); c31 = fmaf(qb3, k1v, c31); c32 = fmaf(qb3, k2v, c32); c33 = fmaf(qb3, k3v, c33);
        }
        if (k0 + 8 < 128) __syncthreads();
    }

    constexpr float inv_sqrt_d = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)
    if (t0 < rows) {
        const long long nv0 = (pos + t0 + 1) / idx_block;
        float* sc0 = score + size_t(t0) * size_t(score_stride);
        if (b0 < max_blocks) {
            const float s0 = (a00 > 0.0f ? a00 : 0.0f);
            const float s1 = (a10 > 0.0f ? a10 : 0.0f);
            const float s2 = (a20 > 0.0f ? a20 : 0.0f);
            const float s3 = (a30 > 0.0f ? a30 : 0.0f);
            sc0[b0] = (b0 < nv0) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b1 < max_blocks) {
            const float s0 = (a01 > 0.0f ? a01 : 0.0f);
            const float s1 = (a11 > 0.0f ? a11 : 0.0f);
            const float s2 = (a21 > 0.0f ? a21 : 0.0f);
            const float s3 = (a31 > 0.0f ? a31 : 0.0f);
            sc0[b1] = (b1 < nv0) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b2 < max_blocks) {
            const float s0 = (a02 > 0.0f ? a02 : 0.0f);
            const float s1 = (a12 > 0.0f ? a12 : 0.0f);
            const float s2 = (a22 > 0.0f ? a22 : 0.0f);
            const float s3 = (a32 > 0.0f ? a32 : 0.0f);
            sc0[b2] = (b2 < nv0) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b3 < max_blocks) {
            const float s0 = (a03 > 0.0f ? a03 : 0.0f);
            const float s1 = (a13 > 0.0f ? a13 : 0.0f);
            const float s2 = (a23 > 0.0f ? a23 : 0.0f);
            const float s3 = (a33 > 0.0f ? a33 : 0.0f);
            sc0[b3] = (b3 < nv0) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
    }
    if (t1 < rows) {
        const long long nv1 = (pos + t1 + 1) / idx_block;
        float* sc1 = score + size_t(t1) * size_t(score_stride);
        if (b0 < max_blocks) {
            const float s0 = (c00 > 0.0f ? c00 : 0.0f);
            const float s1 = (c10 > 0.0f ? c10 : 0.0f);
            const float s2 = (c20 > 0.0f ? c20 : 0.0f);
            const float s3 = (c30 > 0.0f ? c30 : 0.0f);
            sc1[b0] = (b0 < nv1) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b1 < max_blocks) {
            const float s0 = (c01 > 0.0f ? c01 : 0.0f);
            const float s1 = (c11 > 0.0f ? c11 : 0.0f);
            const float s2 = (c21 > 0.0f ? c21 : 0.0f);
            const float s3 = (c31 > 0.0f ? c31 : 0.0f);
            sc1[b1] = (b1 < nv1) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b2 < max_blocks) {
            const float s0 = (c02 > 0.0f ? c02 : 0.0f);
            const float s1 = (c12 > 0.0f ? c12 : 0.0f);
            const float s2 = (c22 > 0.0f ? c22 : 0.0f);
            const float s3 = (c32 > 0.0f ? c32 : 0.0f);
            sc1[b2] = (b2 < nv1) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b3 < max_blocks) {
            const float s0 = (c03 > 0.0f ? c03 : 0.0f);
            const float s1 = (c13 > 0.0f ? c13 : 0.0f);
            const float s2 = (c23 > 0.0f ? c23 : 0.0f);
            const float s3 = (c33 > 0.0f ? c33 : 0.0f);
            sc1[b3] = (b3 < nv1) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
    }
}

// ROCm >4K QSA wide top-k: 256 threads/CTA, 1 CTA/row qi, 3-pass 11-bit coalesced radix
// (shift = 21, 10, 0; 2048/2048/1024 bins) with 2-way bank-replicated LDS histograms (16 KB)
// and 4096-wide super-tile coalesced ascending extraction. 0-ULP match to upstream qwen4.cu:600-710.
__global__ void __launch_bounds__(256, 2)
q4_qsa_topk_wide_rocm_kernel(const float* __restrict__ score, int score_stride,
                             int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                             int top_blocks, int idx_block, long long pos,
                             const long long* __restrict__ at) {
    __shared__ uint32_t s_hist[2][2048]; // 16,384 B (2-way bank-replicated LDS histogram)
    __shared__ uint32_t s_scan[256];     //  1,024 B (chunk reduction + super-tile prefix scan)
    __shared__ uint32_t s_ctrl[64];      //    256 B (hit markers, warp sums, broadcast state)

    const int qi = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = int(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);

    if (top_blocks <= 0) {
        const int emit_tail = (n_tail < sel_cap) ? n_tail : sel_cap;
        for (int idx = tid; idx < emit_tail; idx += 256) {
            out[idx] = nv * idx_block + idx;
        }
        if (tid == 0) sel_count[qi] = emit_tail;
        return;
    }
    if (nv <= top_blocks) {
        const int emit_kv = (n_kv < sel_cap) ? n_kv : sel_cap;
        if (tid == 0) sel_count[qi] = emit_kv;
        for (int j = tid; j < emit_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + size_t(qi) * size_t(score_stride);
    const int bank = tid & 1;

    uint32_t prefix = 0u;
    int above = 0;
    bool exact_ge_mode = false;

    for (int pass = 0; pass < 3 && !exact_ge_mode; ++pass) {
        const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int nbins = (pass < 2) ? 2048 : 1024;
        const uint32_t bin_mask = uint32_t(nbins - 1);
        const uint32_t hi_mask = (pass == 0) ? 0u : ((pass == 1) ? (0xFFFFFFFFu << 21) : (0xFFFFFFFFu << 10));

        for (int i = tid; i < nbins; i += 256) {
            s_hist[0][i] = 0u;
            s_hist[1][i] = 0u;
        }
        __syncthreads();

        for (int b = tid; b < nv; b += 256) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[b]);
            if ((k & hi_mask) == prefix) {
                const uint32_t bin = (k >> shift) & bin_mask;
                atomicAdd(&s_hist[bank][bin], 1u);
            }
        }
        __syncthreads();

        for (int i = tid; i < nbins; i += 256) {
            s_hist[0][i] += s_hist[1][i];
        }
        __syncthreads();

        const int chunk = nbins >> 8; // 8 for 2048 bins, 4 for 1024 bins
        const int cbase = tid * chunk;
        uint32_t csum = 0u;
        for (int u = 0; u < chunk; ++u) csum += s_hist[0][cbase + u];
        s_scan[tid] = csum;
        __syncthreads();

        if (tid == 0) {
            int cum = above;
            int c = 255;
            for (; c > 0; --c) {
                const int v = int(s_scan[c]);
                if (cum + v >= top_blocks) break;
                cum += v;
            }
            int d = c * chunk + chunk - 1;
            const int d_lo = c * chunk;
            for (; d > d_lo; --d) {
                const int v = int(s_hist[0][d]);
                if (cum + v >= top_blocks) break;
                cum += v;
            }
            const int cnt_d = int(s_hist[0][d]);
            const uint32_t next_prefix = prefix | (uint32_t(d) << shift);
            if (cum + cnt_d == top_blocks) {
                s_ctrl[48] = 1u;
                s_ctrl[49] = uint32_t(top_blocks);
                s_ctrl[50] = next_prefix;
            } else {
                s_ctrl[48] = 0u;
                s_ctrl[49] = uint32_t(cum);
                s_ctrl[50] = next_prefix;
            }
        }
        __syncthreads();
        exact_ge_mode = (s_ctrl[48] != 0u);
        above = int(s_ctrl[49]);
        prefix = s_ctrl[50];
        __syncthreads();
    }

    // Coalesced 4096-wide super-tile ascending extraction.
    const uint32_t thr = prefix;
    int total_taken = 0;
    int rem_eq = exact_ge_mode ? 0 : (top_blocks - above);

#pragma unroll 1
    for (int super_base = 0; super_base < nv && total_taken < top_blocks; super_base += 4096) {
        if (tid < 16) s_ctrl[tid] = 0u;
        __syncthreads();

        uint32_t gt_mask = 0u;
        uint32_t eq_mask = 0u;
#pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            const int b = super_base + (j << 8) + tid;
            if (b < nv) {
                const uint32_t k = q4_qsa_order_key_rocm(sc[b]);
                const bool is_gt = exact_ge_mode ? (k >= thr) : (k > thr);
                const bool is_eq = (!exact_ge_mode) && (k == thr);
                if (is_gt) {
                    gt_mask |= (1u << j);
                    s_ctrl[j] = 1u;
                } else if (is_eq && rem_eq > 0) {
                    eq_mask |= (1u << j);
                    s_ctrl[j] = 1u;
                }
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int j = 0; j < 16 && total_taken < top_blocks; ++j) {
            if (s_ctrl[j] == 0u) continue;
            const uint32_t g = (gt_mask >> j) & 1u;
            const uint32_t e = (eq_mask >> j) & 1u;
            s_scan[tid] = (g << 16) | e;
            __syncthreads();

            if (lane == 0) {
                uint32_t acc = 0u;
                const int base_i = wave << 5;
#pragma unroll 1
                for (int i = 0; i < 32; ++i) {
                    const uint32_t v = s_scan[base_i + i];
                    s_scan[base_i + i] = acc;
                    acc += v;
                }
                s_ctrl[32 + wave] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t v = s_ctrl[32 + w];
                    s_ctrl[32 + w] = acc;
                    acc += v;
                }
                s_ctrl[40] = acc;
            }
            __syncthreads();

            const uint32_t pref = s_scan[tid] + s_ctrl[32 + wave];
            const int gt_off = int(pref >> 16);
            const int eq_off = int(pref & 0xFFFFu);
            const bool take = (g != 0u) || (e != 0u && eq_off < rem_eq);
            if (take) {
                const int take_off = gt_off + ((eq_off < rem_eq) ? eq_off : rem_eq);
                const int blk_slot = total_taken + take_off;
                const int b = super_base + (j << 8) + tid;
                const int cell_base = b * idx_block;
                const int out_base = blk_slot * idx_block;
                for (int c = 0; c < idx_block; ++c) {
                    if (out_base + c < sel_cap) out[out_base + c] = cell_base + c;
                }
            }
            const uint32_t tile_tot = s_ctrl[40];
            const int tile_gt = int(tile_tot >> 16);
            const int tile_eq = int(tile_tot & 0xFFFFu);
            const int eq_used = (tile_eq < rem_eq) ? tile_eq : rem_eq;
            total_taken += tile_gt + eq_used;
            rem_eq -= eq_used;
            __syncthreads();
        }
        __syncthreads();
    }

    const int base_sel = top_blocks * idx_block;
    for (int c = tid; c < n_tail; c += 256) {
        if (base_sel + c < sel_cap) {
            out[base_sel + c] = nv * idx_block + c;
        }
    }
    if (tid == 0) {
        const int tot = base_sel + n_tail;
        sel_count[qi] = (tot < sel_cap) ? tot : sel_cap;
    }
}

bool q4_qsa_score_prefill_rocm(const float* idx_q, const float* idx_pool,
                               float* score, int score_stride, int max_blocks,
                               int idx_heads, int idx_dim, int idx_block,
                               int64_t pos, int rows, const long long* at, void* stream) {
    if (at || rows < 4 || idx_dim != 128 || idx_heads != 4 || max_blocks <= 0) return false;
    if (!idx_q || !idx_pool || !score || score_stride < max_blocks || idx_block <= 0) return false;
    const unsigned gx = unsigned((max_blocks + 63) / 64);
    const unsigned gy = unsigned((rows + 31) / 32);
    hipLaunchKernelGGL(q4_qsa_score_prefill_rocm_kernel,
                       dim3(gx, gy), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       idx_q, idx_pool, score, score_stride, max_blocks,
                       idx_block, static_cast<long long>(pos), rows);
    check_launch();
    return true;
}

namespace topk_par_detail {

constexpr int kParts = 64;
constexpr int kMaxWsRows = 64;
constexpr int kMaxSlots = 64;

struct TopkState {
    uint32_t prefix;
    uint32_t above;
    uint32_t exact_ge;
    uint32_t done;
    uint32_t nv;
    uint32_t n_tail;
};

struct TopkWsSlot {
    int dev;
    hipStream_t stream;
    bool used;
    bool wave32_ok;
    uint32_t* g_hist;
    TopkState* st;
    uint32_t* part_gt;
    uint32_t* part_eq;
    uint32_t* part_out_base;
    uint32_t* part_rem_eq;
};

static unsigned char g_ws_lock = 0;
static TopkWsSlot g_ws_slots[kMaxSlots] = {};

static TopkWsSlot* get_ws(hipStream_t stream) {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) return nullptr;

    while (__atomic_test_and_set(&g_ws_lock, __ATOMIC_ACQUIRE)) {}
    struct Guard {
        ~Guard() { __atomic_clear(&g_ws_lock, __ATOMIC_RELEASE); }
    } guard;

    int free_idx = -1;
    for (int i = 0; i < kMaxSlots; ++i) {
        if (g_ws_slots[i].used && g_ws_slots[i].dev == dev && g_ws_slots[i].stream == stream) {
            return g_ws_slots[i].wave32_ok ? &g_ws_slots[i] : nullptr;
        }
        if (!g_ws_slots[i].used && free_idx < 0) free_idx = i;
    }
    if (free_idx < 0) return nullptr;

    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) {
        return nullptr;
    }

    hipDeviceProp_t prop{};
    const bool is_w32 = (hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.warpSize == 32);
    if (!is_w32) {
        g_ws_slots[free_idx] = {};
        g_ws_slots[free_idx].dev = dev;
        g_ws_slots[free_idx].stream = stream;
        g_ws_slots[free_idx].used = true;
        g_ws_slots[free_idx].wave32_ok = false;
        return nullptr;
    }

    TopkWsSlot s{};
    s.dev = dev;
    s.stream = stream;
    s.wave32_ok = true;
    const size_t hist_bytes = size_t(kMaxWsRows) * 2048u * sizeof(uint32_t);
    const size_t st_bytes = size_t(kMaxWsRows) * sizeof(TopkState);
    const size_t part_bytes = size_t(kMaxWsRows) * size_t(kParts) * sizeof(uint32_t);
    const bool ok =
        (hipMalloc(&s.g_hist, hist_bytes) == hipSuccess) &&
        (hipMemset(s.g_hist, 0, hist_bytes) == hipSuccess) &&
        (hipMalloc(&s.st, st_bytes) == hipSuccess) &&
        (hipMalloc(&s.part_gt, part_bytes) == hipSuccess) &&
        (hipMalloc(&s.part_eq, part_bytes) == hipSuccess) &&
        (hipMalloc(&s.part_out_base, part_bytes) == hipSuccess) &&
        (hipMalloc(&s.part_rem_eq, part_bytes) == hipSuccess);
    if (!ok) {
        if (s.g_hist) (void)hipFree(s.g_hist);
        if (s.st) (void)hipFree(s.st);
        if (s.part_gt) (void)hipFree(s.part_gt);
        if (s.part_eq) (void)hipFree(s.part_eq);
        if (s.part_out_base) (void)hipFree(s.part_out_base);
        if (s.part_rem_eq) (void)hipFree(s.part_rem_eq);
        return nullptr;
    }
    s.used = true;
    g_ws_slots[free_idx] = s;
    return &g_ws_slots[free_idx];
}

// 64-CTA 3-pass 11-bit parallel radix top-k (8 KiB/row single global histogram,
// ~580 KiB per (device, stream) slot). Exact bit-for-bit parity with
// q4_qsa_topk_wide_rocm_kernel, including NaN/-0/+0/Inf ordering, ties,
// exact_ge_mode, top_blocks<=0, nv<=top_blocks, and sel_cap clamping.
template<int Pass>
__global__ void __launch_bounds__(256, 4)
tk_hist_1h(const float* __restrict__ score, int score_stride,
           uint32_t* __restrict__ g_hist, TopkState* __restrict__ st,
           int top_blocks, int idx_block, long long pos, const long long* __restrict__ at,
           int qi_base) {
    constexpr int shift = (Pass == 0) ? 21 : ((Pass == 1) ? 10 : 0);
    constexpr int nbins = (Pass < 2) ? 2048 : 1024;
    constexpr uint32_t bin_mask = uint32_t(nbins - 1);
    constexpr uint32_t hi_mask = (Pass == 0) ? 0u : ((Pass == 1) ? (0xFFFFFFFFu << 21) : (0xFFFFFFFFu << 10));

    const int qi_loc = int(blockIdx.y);
    const int part = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    int nv;
    uint32_t prefix = 0u;
    if constexpr (Pass == 0) {
        const long long p = (at ? at[0] : pos) + (qi_base + qi_loc);
        const int n_kv = int(p + 1);
        nv = n_kv / idx_block;
        if (top_blocks <= 0 || nv <= top_blocks) return;
    } else {
        const TopkState s = st[qi_loc];
        if (s.done || s.exact_ge) return;
        nv = int(s.nv);
        prefix = s.prefix;
    }

    const int lo = int((int64_t(nv) * part) / kParts);
    const int hi = int((int64_t(nv) * (part + 1)) / kParts);
    if (lo >= hi) return;

    __shared__ uint32_t s_hist[nbins];
    for (int i = tid; i < nbins; i += 256) s_hist[i] = 0u;
    __syncthreads();

    const float* sc = score + size_t(qi_base + qi_loc) * size_t(score_stride);
    const uintptr_t sc_addr = reinterpret_cast<uintptr_t>(sc);
    if (hi - lo >= 8 && (sc_addr & 3u) == 0u) {
        const int mis = int((sc_addr >> 2) & 3u);
        const int align_off = mis ? (4 - mis) : 0;
        int alo = lo;
        const int r = (alo - align_off) & 3;
        if (r) alo += (4 - r);
        int ahi = hi - ((hi - align_off) & 3);
        if (lo + tid < alo) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[lo + tid]);
            if (Pass == 0 || (k & hi_mask) == prefix) atomicAdd(&s_hist[(k >> shift) & bin_mask], 1u);
        }
        const int n4 = (ahi - alo) >> 2;
        const float4* sc4 = reinterpret_cast<const float4*>(sc + alo);
        for (int i = tid; i < n4; i += 256) {
            const float4 v = sc4[i];
            const uint32_t k0 = q4_qsa_order_key_rocm(v.x);
            const uint32_t k1 = q4_qsa_order_key_rocm(v.y);
            const uint32_t k2 = q4_qsa_order_key_rocm(v.z);
            const uint32_t k3 = q4_qsa_order_key_rocm(v.w);
            if (Pass == 0 || (k0 & hi_mask) == prefix) atomicAdd(&s_hist[(k0 >> shift) & bin_mask], 1u);
            if (Pass == 0 || (k1 & hi_mask) == prefix) atomicAdd(&s_hist[(k1 >> shift) & bin_mask], 1u);
            if (Pass == 0 || (k2 & hi_mask) == prefix) atomicAdd(&s_hist[(k2 >> shift) & bin_mask], 1u);
            if (Pass == 0 || (k3 & hi_mask) == prefix) atomicAdd(&s_hist[(k3 >> shift) & bin_mask], 1u);
        }
        if (ahi + tid < hi) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[ahi + tid]);
            if (Pass == 0 || (k & hi_mask) == prefix) atomicAdd(&s_hist[(k >> shift) & bin_mask], 1u);
        }
    } else {
        for (int b = lo + tid; b < hi; b += 256) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[b]);
            if (Pass == 0 || (k & hi_mask) == prefix) atomicAdd(&s_hist[(k >> shift) & bin_mask], 1u);
        }
    }
    __syncthreads();
    uint32_t* dst = g_hist + size_t(qi_loc) * 2048u;
    for (int i = tid; i < nbins; i += 256) {
        const uint32_t c = s_hist[i];
        if (c) atomicAdd(&dst[i], c);
    }
}

template<int Pass>
__global__ void __launch_bounds__(256, 2)
tk_pick_1h(uint32_t* __restrict__ g_hist, TopkState* __restrict__ st,
           int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
           int top_blocks, int idx_block, long long pos, const long long* __restrict__ at,
           int qi_base) {
    constexpr int shift = (Pass == 0) ? 21 : ((Pass == 1) ? 10 : 0);
    constexpr int nbins = (Pass < 2) ? 2048 : 1024;
    constexpr int chunk = nbins >> 8;

    const int qi_loc = int(blockIdx.x);
    const int qi = qi_base + qi_loc;
    const int tid = int(threadIdx.x);

    TopkState s;
    if constexpr (Pass == 0) {
        const long long p = (at ? at[0] : pos) + qi;
        const int n_kv = int(p + 1);
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        if (top_blocks <= 0) {
            int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);
            const int emit_tail = (n_tail < sel_cap) ? n_tail : sel_cap;
            for (int idx = tid; idx < emit_tail; idx += 256) out[idx] = nv * idx_block + idx;
            if (tid == 0) {
                sel_count[qi] = emit_tail;
                st[qi_loc] = TopkState{0u, 0u, 0u, 1u, uint32_t(nv), uint32_t(n_tail)};
            }
            return;
        }
        if (nv <= top_blocks) {
            int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);
            const int emit_kv = (n_kv < sel_cap) ? n_kv : sel_cap;
            for (int j = tid; j < emit_kv; j += 256) out[j] = j;
            if (tid == 0) {
                sel_count[qi] = emit_kv;
                st[qi_loc] = TopkState{0u, 0u, 0u, 1u, uint32_t(nv), uint32_t(n_tail)};
            }
            return;
        }
        s = TopkState{0u, 0u, 0u, 0u, uint32_t(nv), uint32_t(n_tail)};
    } else {
        s = st[qi_loc];
        if (s.done || s.exact_ge) return;
    }

    __shared__ uint32_t s_scan[256];
    __shared__ uint32_t s_bins[nbins];
    uint32_t* src = g_hist + size_t(qi_loc) * 2048u;
    const int cbase = tid * chunk;
    uint32_t csum = 0u;
    for (int u = 0; u < chunk; ++u) {
        const uint32_t v = src[cbase + u];
        src[cbase + u] = 0u;
        s_bins[cbase + u] = v;
        csum += v;
    }
    s_scan[tid] = csum;
    __syncthreads();

    if (tid == 0) {
        int cum = int(s.above);
        int c = 255;
        for (; c > 0; --c) {
            const int v = int(s_scan[c]);
            if (cum + v >= top_blocks) break;
            cum += v;
        }
        int d = c * chunk + chunk - 1;
        const int d_lo = c * chunk;
        for (; d > d_lo; --d) {
            const int v = int(s_bins[d]);
            if (cum + v >= top_blocks) break;
            cum += v;
        }
        const int cnt_d = int(s_bins[d]);
        const uint32_t next_prefix = s.prefix | (uint32_t(d) << shift);
        if (cum + cnt_d == top_blocks) {
            s.exact_ge = 1u;
            s.above = uint32_t(top_blocks);
            s.prefix = next_prefix;
        } else {
            s.exact_ge = 0u;
            s.above = uint32_t(cum);
            s.prefix = next_prefix;
        }
        st[qi_loc] = s;
    }
}

__global__ void __launch_bounds__(256, 4)
tk_count_1h(const float* __restrict__ score, int score_stride,
            const TopkState* __restrict__ st,
            uint32_t* __restrict__ part_gt, uint32_t* __restrict__ part_eq,
            int qi_base) {
    const int qi_loc = int(blockIdx.y);
    const int part = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const TopkState s = st[qi_loc];
    if (s.done) return;
    const int nv = int(s.nv);
    const uint32_t thr = s.prefix;
    const bool exact_ge = (s.exact_ge != 0u);
    const int lo = int((int64_t(nv) * part) / kParts);
    const int hi = int((int64_t(nv) * (part + 1)) / kParts);
    const float* sc = score + size_t(qi_base + qi_loc) * size_t(score_stride);

    uint32_t gt = 0u, eq = 0u;
    const uintptr_t sc_addr = reinterpret_cast<uintptr_t>(sc);
    if (hi - lo >= 8 && (sc_addr & 3u) == 0u) {
        const int mis = int((sc_addr >> 2) & 3u);
        const int align_off = mis ? (4 - mis) : 0;
        int alo = lo;
        const int r = (alo - align_off) & 3;
        if (r) alo += (4 - r);
        int ahi = hi - ((hi - align_off) & 3);
        if (lo + tid < alo) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[lo + tid]);
            if (exact_ge) gt += (k >= thr);
            else { gt += (k > thr); eq += (k == thr); }
        }
        const int n4 = (ahi - alo) >> 2;
        const float4* sc4 = reinterpret_cast<const float4*>(sc + alo);
        for (int i = tid; i < n4; i += 256) {
            const float4 v = sc4[i];
            const uint32_t k0 = q4_qsa_order_key_rocm(v.x);
            const uint32_t k1 = q4_qsa_order_key_rocm(v.y);
            const uint32_t k2 = q4_qsa_order_key_rocm(v.z);
            const uint32_t k3 = q4_qsa_order_key_rocm(v.w);
            if (exact_ge) {
                gt += (k0 >= thr) + (k1 >= thr) + (k2 >= thr) + (k3 >= thr);
            } else {
                gt += (k0 > thr) + (k1 > thr) + (k2 > thr) + (k3 > thr);
                eq += (k0 == thr) + (k1 == thr) + (k2 == thr) + (k3 == thr);
            }
        }
        if (ahi + tid < hi) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[ahi + tid]);
            if (exact_ge) gt += (k >= thr);
            else { gt += (k > thr); eq += (k == thr); }
        }
    } else {
        for (int b = lo + tid; b < hi; b += 256) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[b]);
            if (exact_ge) gt += (k >= thr);
            else { gt += (k > thr); eq += (k == thr); }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        gt += __shfl_down(gt, off, 32);
        eq += __shfl_down(eq, off, 32);
    }
    __shared__ uint32_t s_gt[8], s_eq[8];
    const int lane = tid & 31, wave = tid >> 5;
    if (lane == 0) { s_gt[wave] = gt; s_eq[wave] = eq; }
    __syncthreads();
    if (tid == 0) {
        uint32_t tgt = 0u, teq = 0u;
        for (int w = 0; w < 8; ++w) { tgt += s_gt[w]; teq += s_eq[w]; }
        part_gt[size_t(qi_loc) * size_t(kParts) + part] = tgt;
        part_eq[size_t(qi_loc) * size_t(kParts) + part] = teq;
    }
}

__global__ void __launch_bounds__(256, 2)
tk_scan_1h(const TopkState* __restrict__ st,
           const uint32_t* __restrict__ part_gt, const uint32_t* __restrict__ part_eq,
           uint32_t* __restrict__ part_out_base, uint32_t* __restrict__ part_rem_eq,
           int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
           int top_blocks, int idx_block, int qi_base) {
    const int qi_loc = int(blockIdx.x);
    const int qi = qi_base + qi_loc;
    const int tid = int(threadIdx.x);
    const TopkState s = st[qi_loc];
    if (s.done) return;
    if (tid == 0) {
        const uint32_t rem_eq = s.exact_ge ? 0u : uint32_t(top_blocks - int(s.above));
        uint32_t gt_off = 0u, eq_off = 0u;
        const size_t base = size_t(qi_loc) * size_t(kParts);
        for (int p = 0; p < kParts; ++p) {
            const uint32_t eq_taken_before = (eq_off < rem_eq) ? eq_off : rem_eq;
            part_out_base[base + p] = gt_off + eq_taken_before;
            part_rem_eq[base + p] = (rem_eq > eq_off) ? (rem_eq - eq_off) : 0u;
            gt_off += part_gt[base + p];
            eq_off += part_eq[base + p];
        }
    }
    const int nv = int(s.nv);
    const int n_tail = int(s.n_tail);
    const int base_sel = top_blocks * idx_block;
    int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);
    for (int c = tid; c < n_tail; c += 256) {
        if (base_sel + c < sel_cap) out[base_sel + c] = nv * idx_block + c;
    }
    if (tid == 0) {
        const int tot = base_sel + n_tail;
        sel_count[qi] = (tot < sel_cap) ? tot : sel_cap;
    }
}

__global__ void __launch_bounds__(256, 4)
tk_write_1h(const float* __restrict__ score, int score_stride,
            const TopkState* __restrict__ st,
            const uint32_t* __restrict__ part_gt, const uint32_t* __restrict__ part_eq,
            const uint32_t* __restrict__ part_out_base, const uint32_t* __restrict__ part_rem_eq,
            int32_t* __restrict__ sel_ids, int sel_cap,
            int top_blocks, int idx_block, int qi_base) {
    const int qi_loc = int(blockIdx.y);
    const int part = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const TopkState s = st[qi_loc];
    if (s.done) return;

    const size_t pbase = size_t(qi_loc) * size_t(kParts) + part;
    const uint32_t pgt = part_gt[pbase];
    const uint32_t peq = part_eq[pbase];
    uint32_t rem_eq = part_rem_eq[pbase];
    if (pgt == 0u && (peq == 0u || rem_eq == 0u)) return;

    const int nv = int(s.nv);
    const uint32_t thr = s.prefix;
    const bool exact_ge = (s.exact_ge != 0u);
    const int lo = int((int64_t(nv) * part) / kParts);
    const int hi = int((int64_t(nv) * (part + 1)) / kParts);
    int total_taken = int(part_out_base[pbase]);
    const float* sc = score + size_t(qi_base + qi_loc) * size_t(score_stride);
    int32_t* out = sel_ids + size_t(qi_base + qi_loc) * size_t(sel_cap);

    const int lane = tid & 31;
    const int wave = tid >> 5;
    __shared__ uint32_t s_wgt[8], s_weq[8];
    uint32_t left_gt = pgt;

    for (int base = lo; base < hi && total_taken < top_blocks && (left_gt > 0u || rem_eq > 0u); base += 256) {
        const int b = base + tid;
        bool is_gt = false, is_eq = false;
        if (b < hi) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[b]);
            is_gt = exact_ge ? (k >= thr) : (k > thr);
            is_eq = (!exact_ge) && (k == thr);
        }
        const uint32_t mg = uint32_t(__ballot(is_gt));
        const uint32_t me = uint32_t(__ballot(is_eq));
        if (lane == 0) {
            s_wgt[wave] = uint32_t(__popc(mg));
            s_weq[wave] = uint32_t(__popc(me));
        }
        __syncthreads();
        uint32_t wg_off = 0u, we_off = 0u, tot_gt = 0u, tot_eq = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t g = s_wgt[w];
            const uint32_t e = s_weq[w];
            if (w < wave) { wg_off += g; we_off += e; }
            tot_gt += g; tot_eq += e;
        }
        if (tot_gt || (tot_eq && rem_eq > 0u)) {
            const uint32_t lane_mask = (1u << lane) - 1u;
            const uint32_t gt_off = wg_off + uint32_t(__popc(mg & lane_mask));
            const uint32_t eq_off = we_off + uint32_t(__popc(me & lane_mask));
            const bool take = is_gt || (is_eq && eq_off < rem_eq);
            if (take) {
                const int take_off = int(gt_off + ((eq_off < rem_eq) ? eq_off : rem_eq));
                const int blk_slot = total_taken + take_off;
                const int cell_base = b * idx_block;
                const int out_base = blk_slot * idx_block;
                for (int c = 0; c < idx_block; ++c) {
                    if (out_base + c < sel_cap) out[out_base + c] = cell_base + c;
                }
            }
            const uint32_t eq_used = (tot_eq < rem_eq) ? tot_eq : rem_eq;
            total_taken += int(tot_gt + eq_used);
            rem_eq -= eq_used;
            left_gt -= tot_gt;
        }
        __syncthreads();
    }
}

}  // namespace topk_par_detail

bool q4_qsa_topk_wide_rocm(const float* score, int score_stride,
                           int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                           int top_blocks, int idx_block,
                           int64_t pos, int rows, const long long* at, void* stream) {
    if (score_stride <= 1024 || top_blocks < 0 || idx_block <= 0 || rows <= 0) return false;
    if (!score || !sel_ids || !sel_count || sel_cap <= 0) return false;
    hipStream_t hs = reinterpret_cast<hipStream_t>(stream);
    const int64_t nv_est = at ? int64_t(score_stride) : ((pos + int64_t(rows)) / int64_t(idx_block));
    const bool want_par = (rows <= 16 && nv_est >= 8192) || (rows > 16 && nv_est >= 32768);
    if (want_par) {
        if (topk_par_detail::TopkWsSlot* ws = topk_par_detail::get_ws(hs)) {
            const long long p0 = static_cast<long long>(pos);
            for (int off = 0; off < rows; off += topk_par_detail::kMaxWsRows) {
                const int chunk = ((rows - off) < topk_par_detail::kMaxWsRows)
                                      ? (rows - off)
                                      : topk_par_detail::kMaxWsRows;
                const dim3 gp(topk_par_detail::kParts, unsigned(chunk));
                const dim3 gr{unsigned(chunk), 1u, 1u};
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_hist_1h<0>), gp, dim3(256), 0, hs,
                                   score, score_stride, ws->g_hist, ws->st, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_pick_1h<0>), gr, dim3(256), 0, hs,
                                   ws->g_hist, ws->st, sel_ids, sel_cap, sel_count, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_hist_1h<1>), gp, dim3(256), 0, hs,
                                   score, score_stride, ws->g_hist, ws->st, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_pick_1h<1>), gr, dim3(256), 0, hs,
                                   ws->g_hist, ws->st, sel_ids, sel_cap, sel_count, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_hist_1h<2>), gp, dim3(256), 0, hs,
                                   score, score_stride, ws->g_hist, ws->st, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_pick_1h<2>), gr, dim3(256), 0, hs,
                                   ws->g_hist, ws->st, sel_ids, sel_cap, sel_count, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(topk_par_detail::tk_count_1h, gp, dim3(256), 0, hs,
                                   score, score_stride, ws->st, ws->part_gt, ws->part_eq, off);
                hipLaunchKernelGGL(topk_par_detail::tk_scan_1h, gr, dim3(256), 0, hs,
                                   ws->st, ws->part_gt, ws->part_eq, ws->part_out_base, ws->part_rem_eq,
                                   sel_ids, sel_cap, sel_count, top_blocks, idx_block, off);
                hipLaunchKernelGGL(topk_par_detail::tk_write_1h, gp, dim3(256), 0, hs,
                                   score, score_stride, ws->st, ws->part_gt, ws->part_eq,
                                   ws->part_out_base, ws->part_rem_eq, sel_ids, sel_cap,
                                   top_blocks, idx_block, off);
            }
            check_launch();
            return true;
        }
    }
    hipLaunchKernelGGL(q4_qsa_topk_wide_rocm_kernel,
                       dim3(unsigned(rows)), dim3(256), 0,
                       hs,
                       score, score_stride, sel_ids, sel_cap, sel_count,
                       top_blocks, idx_block, static_cast<long long>(pos), at);
    check_launch();
    return true;
}
#endif
#endif
