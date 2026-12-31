__device__ __forceinline__ void leap_finish_slice(
    PackedHead* ph, const float* k, float dc, int m, int rank, int old_rank, const float* boundary_delta,
    const PackedHead* live = nullptr, const ChainJournal* journal = nullptr) {
    const PackedHead* src = Virtual ? live : ph;
    const int tid = threadIdx.x, lane = tid % kRowLanes, i0 = lane * kTileKeys;
    const int slice = blockIdx.x % kDecodeSlices;
    constexpr int rows = kDecodeThreads / kRowLanes;
    constexpr int subwarps = kDecodeThreads / 32;
    const int row = tid / kRowLanes, j = slice * rows + row;
    __shared__ float gain[kMaxRank];
    // Process kGroupDim=4 key columns per lane at a time (1,152 B vs 4,096 B) to halve
    // static SMEM on 28 KiB MP architectures while keeping deterministic subwarp sum order.
    __shared__ float smooth_part[kGroupDim][kRowLanes][subwarps + 1];
    __shared__ float inv[kHeadDim];
    float c[kTileKeys];
    load_boundary(src, c, old_rank, 0, j);
    // The latest updates are retained as factors, so do not reconstruct
    // those outer products only to subtract them again.
    const int recent = min(rank, m + 1);
    const int replay = min(m, m + 1 - recent);
    for (int r = 0; r < replay; ++r) {
        const float delta = Virtual ? journal->delta(src, r, j) : dev_half_bits(src->journal[r].d[j]);
        const float a = Virtual ? journal->decay(src, r) : src->decay[r];
        if constexpr (Verify) {
            alignas(16) std::uint32_t pair[kTileKeys / 2];
            __builtin_memcpy(pair, src->journal[r].k + i0, sizeof(pair));
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                const float key = dev_half_bits(std::uint16_t(pair[i / 2] >> (16 * (i % 2))));
                c[i] = fmaf(key, delta, a * c[i]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                const float key = Virtual ? journal->key(src, r, i0 + i) : dev_half_bits(src->journal[r].k[i0 + i]);
                c[i] = fmaf(key, delta, a * c[i]);
            }
        }
    }
    float tail = dc;
    for (int r = replay; r < m; ++r) tail *= Virtual ? journal->decay(src, r) : src->decay[r];
    const float d = boundary_delta[row];
    if (recent == 0) update_tile(c, k + i0, dc, d);
    else
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) c[i] *= tail;
    if (tid < recent) {
        const int at = m - recent + 1 + tid;
        float w = at == m ? 1.0f : dc;
        for (int i = at + 1; i < m; ++i) w *= Virtual ? journal->decay(src, i) : src->decay[i];
        gain[tid] = w;
    }
    __syncthreads();
    for (int r = 0; r < recent; ++r) {
        const int at = m - recent + 1 + r;
        const float u = gain[r] * (at == m ? d : Virtual ? journal->delta(src, at, j) :
                                                            dev_half_bits(src->journal[at].d[j]));
        if (lane == 0) ph->comp_u[r][j] = u;
    }
    if (lane == 0) for (int r = recent; r < kMaxRank; ++r) ph->comp_u[r][j] = 0.0f;
    static_assert(kTileKeys % kGroupDim == 0 && kGroupDim * kRowLanes == 32);
    for (int g_batch = 0; g_batch < kTileKeys / kGroupDim; ++g_batch) {
#pragma unroll
        for (int gi = 0; gi < kGroupDim; ++gi) {
            const int i = g_batch * kGroupDim + gi;
            float a = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
            a += leap_shfl_xor32(a, 8);
            a += leap_shfl_xor32(a, 16);
            if (tid % 32 < kRowLanes)
                smooth_part[gi][lane][tid / 32] = a;
        }
        __syncthreads();
        if (tid < kGroupDim * kRowLanes) {
            const int gi = tid / kRowLanes;
            const int ln = tid % kRowLanes;
            const int col = ln * kTileKeys + g_batch * kGroupDim + gi;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < subwarps; ++w) sum += smooth_part[gi][ln][w];
            const auto bits = dev_bits_half(sqrtf(sum / rows + 1e-12f));
            ph->smooth[slice][col] = bits;
            inv[col] = 1.0f / dev_half_bits(bits);
        }
        __syncthreads();
    }
    leap_quantize_slice<false>(ph, c, inv, nullptr, j, i0);
}

// Fuse Q/K normalization and gates; only exceptional heads need repair.
// Keeping repair here avoids pulling the dense codec into the skinny kernel.
template <int Threads>
__global__ void __launch_bounds__(Threads) leap_gdn_prepare_heads(
    float* state, float* qkv, float* alpha, float* beta, const float* dt, const float* a,
    int heads, int keys, int window, int rank, float eps) {
    const int h = blockIdx.x, tid = threadIdx.x;
    if (h < keys) {
        __shared__ float qsum[4], ksum[4];
        float q = 0.0f, k = 0.0f;
        if (tid < kHeadDim) {
            q = qkv[h * kHeadDim + tid];
            k = qkv[(h + keys) * kHeadDim + tid];
            const float qs = tile_sum<32>(q * q), ks = tile_sum<32>(k * k);
            if (tid % 32 == 0) { qsum[tid / 32] = qs; ksum[tid / 32] = ks; }
        }
        __syncthreads();
        if (tid < kHeadDim) {
            const float qs = (qsum[0] + qsum[2]) + (qsum[1] + qsum[3]);
            const float ks = (ksum[0] + ksum[2]) + (ksum[1] + ksum[3]);
            qkv[h * kHeadDim + tid] = q / sqrtf(qs + eps) * (1.0f / sqrtf(float(kHeadDim)));
            qkv[(h + keys) * kHeadDim + tid] = k / sqrtf(ks + eps);
        }
    }
    if (h >= heads) return;
    if (tid == 0) leap_gdn_gate(alpha, beta, dt, a, h, h);
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    if (header.magic == kPackMagic) {
        if constexpr (Threads == kHeadDim) return;
        // No repair is needed for either a ready head or an invalid header.
        // Invalid headers are poisoned by the readout without touching their slots.
        if (header.j_count < static_cast<unsigned>(window) || header.j_count >= kMaxWindow ||
            header.rank > kMaxRank) return;
    }
    if (header.magic != kPackMagic) {
        if (!zero_slot(reinterpret_cast<const float*>(ph))) return;
        if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
        if (tid < kHeadDim) for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
        for (int i = tid; i < kHeadDim * kGroupsPerRow; i += Threads)
            ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
    } else if constexpr (Threads == kStateThreads) {
        __shared__ CommitTile tile;
        float c[kTileKeys];
        load_boundary(ph, c, header.rank, header.j_count, tid / kRowLanes);
        commit_window<false>(ph, c, rank, tile);
        if (tid == 0) ph->hdr.j_count = 0;
    }
}

__device__ __forceinline__ void leap_gdn_skinny_body(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8) {
    const int h = blockIdx.x / kDecodeSlices, tid = threadIdx.x;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    const bool ready = header.magic == kPackMagic && header.j_count < static_cast<unsigned>(window) &&
                       header.rank <= kMaxRank;
    if (!ready) {
        const int slice = blockIdx.x % kDecodeSlices;
        constexpr int slice_elems = kHeadDim / kDecodeSlices;
        if (tid < slice_elems) {
            const int col = slice * slice_elems + tid;
            out[h * kHeadDim + col] = __int_as_float(0x7fc00000);
            if (out_q8) {
                poison_q8_elem(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), col);
            }
        }
        return;
    }
    const bool boundary = header.j_count + 1 == static_cast<unsigned>(window);
    __shared__ float boundary_delta[kDecodeRows];
    leap_skinny_slice(qkv, decay, share, ph, header, out, h, k_heads, window, boundary_delta);
    if (boundary) {
        __syncthreads();
        const float* k = qkv + (k_heads + h % k_heads) * kHeadDim;
        leap_finish_slice(ph, k, decay[h], header.j_count, rank, header.rank, boundary_delta);
    }

    __shared__ bool last;
    __syncthreads();
    if (tid == 0)
#if defined(__CUDACC__)
        last = leap_arrive(&ph->arrivals) ==
#else
        last = __hip_atomic_fetch_add(&ph->arrivals, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
#endif
               kDecodeSlices - 1;
    __syncthreads();
    if (!last) return;
    // The next stream operation, including SAVE/RESTORE, sees a zero counter.
    if (tid == 0) ph->arrivals = 0;

    if (boundary) {
        const float* k = qkv + (k_heads + h % k_heads) * kHeadDim;
        const int m = header.j_count;
        const int recent = min(rank, m + 1);
        if (tid < kHeadDim) {
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                ph->comp_v[r][tid] = at == m ? k[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
            for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        }
        if (tid == 0) {
            ph->hdr.j_count = 0;
            ph->hdr.rank = recent;
        }
    } else if (tid == 0) {
        ph->decay[header.j_count] = decay[h];
        ph->hdr.j_count = header.j_count + 1;
    }
    __shared__ float parts[4];
    const int at = h * kHeadDim + tid;
    float o = 0.0f;
    if (tid < kHeadDim) {
        o = out[at];
        const float square = tile_sum<32>(o * o);
        if (tid % 32 == 0) parts[tid / 32] = square;
    }
    __syncthreads();
    if (tid < kHeadDim) {
        const float sum = (parts[0] + parts[1]) + (parts[2] + parts[3]);
        const float gate = z[at];
        const float val = o / sqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(gate, output_sigmoid);
        out[at] = val;
        if (out_q8) leap_q8_put(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), tid, val);
    }
}

__global__ void __launch_bounds__(kDecodeThreads) leap_gdn_skinny_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr) {
    leap_gdn_skinny_body(qkv, decay, share, state, out, k_heads, window, rank,
                         z, o_norm, eps, output_sigmoid, out_q8);
}

__global__ void __launch_bounds__(kHeadDim) leap_gdn_prepare_seqs_heads(
    const SeqBatch seqs, float* __restrict__ qkv, int k_heads, std::size_t row_n, float norm_eps,
    float* __restrict__ alpha, float* __restrict__ beta, const float* __restrict__ dt,
    const float* __restrict__ a, int heads, int rank) {
    const int h = blockIdx.x, seq = blockIdx.y, tid = threadIdx.x;
    if (seq >= seqs.n) return;
    const std::size_t row = static_cast<std::size_t>(seqs.first[seq]);
    if (h < k_heads) {
        __shared__ float part[4];
        float* x = qkv + row * row_n;
        float* qp = x + std::size_t(h) * kHeadDim + tid;
        float* kp = x + std::size_t(kHeadDim) * k_heads + std::size_t(h) * kHeadDim + tid;
        const float q = *qp;
        const float k = *kp;
        const float qs = block_sum_128(q * q, part);
        const float ks = block_sum_128(k * k, part);
        *qp = q / sqrtf(qs + norm_eps) * (1.0f / sqrtf(float(kHeadDim)));
        *kp = k / sqrtf(ks + norm_eps);
    }
    if (h >= heads) return;
    if (tid == 0) leap_gdn_gate(alpha, beta, dt, a, h, row * heads + h);
    auto* ph = reinterpret_cast<PackedHead*>(seqs.state[seq] + std::size_t(h) * kPackedHeadFloats);
    if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
        if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
        for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
        for (int i = tid; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
            ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
    }
}

__global__ void __launch_bounds__(kDecodeThreads) leap_gdn_skinny_seqs_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    const SeqBatch seqs, float* __restrict__ out, int n_head, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr, std::size_t z_stride = 0) {
    const int seq = blockIdx.y;
    if (seq >= seqs.n) return;
    const std::size_t row0 = static_cast<std::size_t>(seqs.first[seq]);
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(n_head) * std::size_t(kHeadDim);
    const std::size_t zs = z_stride ? z_stride : d_inner;
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
    leap_gdn_skinny_body(
        qkv + row0 * row_n, decay + row0 * n_head, share + row0 * n_head,
        seqs.state[seq], out + row0 * d_inner, k_heads, window, rank,
        z + row0 * zs, o_norm, eps, output_sigmoid, q8);
}

#if defined(__MUSA_BUILD__)
// MUSA mp_21 two-phase skinny decode eliminates per-CTA double __threadfence() + atomic
// arrival contention by relying on the implicit stream-ordered kernel boundary between
// disjoint slice updates (Phase 1) and header/RMSNorm/Q8_1 completion (Phase 2).
__device__ __forceinline__ void leap_gdn_skinny_slice_only_body(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    void* __restrict__ out_q8) {
    const int h = blockIdx.x / kDecodeSlices, tid = threadIdx.x;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    const bool ready = header.magic == kPackMagic && header.j_count < static_cast<unsigned>(window) &&
                       header.rank <= kMaxRank;
    if (!ready) {
        const int slice = blockIdx.x % kDecodeSlices;
        constexpr int slice_elems = kHeadDim / kDecodeSlices;
        if (tid < slice_elems) {
            const int col = slice * slice_elems + tid;
            out[h * kHeadDim + col] = __int_as_float(0x7fc00000);
            if (out_q8) {
                poison_q8_elem(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), col);
            }
        }
        return;
    }
    const bool boundary = header.j_count + 1 == static_cast<unsigned>(window);
    __shared__ float boundary_delta[kDecodeRows];
    leap_skinny_slice(qkv, decay, share, ph, header, out, h, k_heads, window, boundary_delta);
    if (boundary) {
        __syncthreads();
        const float* k = qkv + (k_heads + h % k_heads) * kHeadDim;
        leap_finish_slice(ph, k, decay[h], header.j_count, rank, header.rank, boundary_delta);
    }
}

__device__ __forceinline__ void leap_gdn_skinny_finish_only_body(
    const float* __restrict__ qkv, const float* __restrict__ decay,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8) {
    const int h = blockIdx.x, tid = threadIdx.x;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    const bool ready = header.magic == kPackMagic && header.j_count < static_cast<unsigned>(window) &&
                       header.rank <= kMaxRank;
    if (!ready) return;  // Phase 1 already poisoned out & out_q8 without touching corrupt slot.
    const bool boundary = header.j_count + 1 == static_cast<unsigned>(window);
    if (boundary) {
        const float* k = qkv + (k_heads + h % k_heads) * kHeadDim;
        const int m = header.j_count;
        const int recent = min(rank, m + 1);
        for (int r = 0; r < recent; ++r) {
            const int at = m - recent + 1 + r;
            ph->comp_v[r][tid] = at == m ? k[tid] : dev_half_bits(ph->journal[at].k[tid]);
        }
        for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        if (tid == 0) {
            ph->hdr.j_count = 0;
            ph->hdr.rank = recent;
        }
    } else if (tid == 0) {
        ph->decay[header.j_count] = decay[h];
        ph->hdr.j_count = header.j_count + 1;
    }
    __shared__ float parts[4];
    const int at = h * kHeadDim + tid;
    const float o = out[at];
#if defined(__MUSA_BUILD__)
    const float sum = block_sum_128(o * o, parts);
    const float gate = z[at];
    const float val = o / sqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(gate, output_sigmoid);
    out[at] = val;
    if (out_q8) leap_q8_put_128_musa(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), tid, val);
#else
    const float square = tile_sum<32>(o * o);
    if (tid % 32 == 0) parts[tid / 32] = square;
    __syncthreads();
    const float sum = (parts[0] + parts[1]) + (parts[2] + parts[3]);
    const float gate = z[at];
    const float val = o / sqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(gate, output_sigmoid);
    out[at] = val;
    if (out_q8) leap_q8_put(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), tid, val);
#endif
}

__global__ void __launch_bounds__(kDecodeThreads) leap_gdn_skinny_slice_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    void* __restrict__ out_q8 = nullptr) {
    leap_gdn_skinny_slice_only_body(qkv, decay, share, state, out, k_heads, window, rank, out_q8);
}

__global__ void __launch_bounds__(kHeadDim) leap_gdn_skinny_finish_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr) {
    leap_gdn_skinny_finish_only_body(qkv, decay, state, out, k_heads, window, rank,
                                     z, o_norm, eps, output_sigmoid, out_q8);
}

__global__ void __launch_bounds__(kDecodeThreads) leap_gdn_skinny_seqs_slice_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    const SeqBatch seqs, float* __restrict__ out, int n_head, int k_heads, int window, int rank,
    void* __restrict__ out_q8 = nullptr) {
    const int seq = blockIdx.y;
    if (seq >= seqs.n) return;
    const std::size_t row0 = static_cast<std::size_t>(seqs.first[seq]);
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(n_head) * std::size_t(kHeadDim);
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
    leap_gdn_skinny_slice_only_body(
        qkv + row0 * row_n, decay + row0 * n_head, share + row0 * n_head,
        seqs.state[seq], out + row0 * d_inner, k_heads, window, rank, q8);
}

__global__ void __launch_bounds__(kHeadDim) leap_gdn_skinny_seqs_finish_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay,
    const SeqBatch seqs, float* __restrict__ out, int n_head, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr, std::size_t z_stride = 0) {
    const int seq = blockIdx.y;
    if (seq >= seqs.n) return;
    const std::size_t row0 = static_cast<std::size_t>(seqs.first[seq]);
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(n_head) * std::size_t(kHeadDim);
    const std::size_t zs = z_stride ? z_stride : d_inner;
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
    leap_gdn_skinny_finish_only_body(
        qkv + row0 * row_n, decay + row0 * n_head, seqs.state[seq], out + row0 * d_inner,
        k_heads, window, rank, z + row0 * zs, o_norm, eps, output_sigmoid, q8);
}
#endif

struct SeqConvBatch {
    float* past[SeqBatch::kMax] = {};
    float* snap[SeqBatch::kMax] = {};
};

#include "gdn_leap_musa_wy_core.cuh"

#include "gdn_leap_musa_stage1.cuh"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave L5 (64-CTA): 1-barrier warp-shuffle conv+L2+gates for rows==1 on MUSA/HIP (replaces 3-barrier block_sum_128).
// Launched with exact conv_heads CTAs (64 = 2.0 full waves on 32-MP MTT S80); gates fold into b == 2 * k_heads
// (first V-head CTA, which skips L2-norm/__syncthreads()) after qkv_out store so conv live ranges are dead.
template <bool InitHead>
__global__ void __launch_bounds__(kHeadDim, 8) leap_q4_conv_l2_gates_shfl_musa_kernel(
    const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w, float* __restrict__ past,
    float* __restrict__ qkv_out, float* __restrict__ alpha_out, float* __restrict__ beta_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    int k_heads, int v_heads, float eps,
    float* __restrict__ snap_past, std::size_t stride, unsigned snaps,
    float* __restrict__ state = nullptr, int rank = 0) {
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = int(blockIdx.x);
    const int d = int(threadIdx.x);
    if (b >= conv_heads) return;

    const int c = b * kHeadDim + d;
    const bool is_q = b < k_heads;
    const bool is_qk = b < 2 * k_heads;
    const float* wc = conv_w + std::size_t(c) * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + std::size_t(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    const float v = qkv_gate[c];
    const float sum = fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))));
    s0 = s1;
    s1 = s2;
    s2 = v;
    if (float* sp = leap_snap_of(snap_past, stride, snaps, 0)) {
        float* dst = sp + std::size_t(c) * 3;
        dst[0] = s0;
        dst[1] = s1;
        dst[2] = s2;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
    float y = sum * dev_sigmoid(sum);
    if (is_qk) {
        __shared__ float sw[4];
        float sq = y * y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += leap_shfl_xor32(sq, off);
        if ((d & 31) == 0) sw[d >> 5] = sq;
        __syncthreads();
        const float ss = (sw[0] + sw[1]) + (sw[2] + sw[3]);
#if !defined(__MUSA_BUILD__)
        y = y * rsqrtf(ss + eps);
#else
        y = y * herd::musa_math::rsqrtf_fast(ss + eps);
#endif
        if (is_q) y *= (1.0f / sqrtf(float(kHeadDim)));
    }
    qkv_out[c] = y;

    if (b == 2 * k_heads) {
        for (int i = d; i < v_heads; i += int(blockDim.x)) {
            const float raw_b = beta_alpha[i];
            const float raw_a = beta_alpha[v_heads + i];
            const float g = raw_a + dt[i];
#if !defined(__MUSA_BUILD__)
            alpha_out[i] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[i]);
#else
            alpha_out[i] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a[i]);
#endif
            beta_out[i] = dev_sigmoid(raw_b);
        }
    }

    if constexpr (InitHead) {
        if (b < v_heads) {
            auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(b) * kPackedHeadFloats);
            if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
                if (d == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
                for (auto& sm : ph->smooth) sm[d] = dev_bits_half(1.0f);
                for (int i = d; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
                    ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
            }
        }
    }
}

#endif


#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave L5 (64-CTA): 1-barrier warp-shuffle multi-row conv+L2+gates+InitHead for speculative windows on MUSA/HIP (rows in 2..8).
// Launched with exact conv_heads CTAs; gates fold into b == 2 * k_heads (first V-head CTA) after past store.
template <bool InitHead = true>
__global__ void __launch_bounds__(kHeadDim, 8) leap_q4_conv_l2_gates_shfl_window_musa_kernel(
    const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w, float* __restrict__ past,
    float* __restrict__ qkv_out, float* __restrict__ alpha_out, float* __restrict__ beta_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    int k_heads, int v_heads, int rows, float eps,
    float* __restrict__ snap_past, std::size_t stride, unsigned snaps,
    float* __restrict__ state, int rank) {
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = int(blockIdx.x);
    const int d = int(threadIdx.x);
    if (b >= conv_heads) return;

    const int conv_dim = conv_heads * kHeadDim;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);
    const int c = b * kHeadDim + d;
    const bool is_q = b < k_heads;
    const bool is_qk = b < 2 * k_heads;
    const float q_scale = 1.0f / sqrtf(float(kHeadDim));

    const float* wc = conv_w + std::size_t(c) * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + std::size_t(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    __shared__ float sw[4];
    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[std::size_t(t) * qg_stride + c];
        const float sum = fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))));
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (float* sp = leap_snap_of(snap_past, stride, snaps, t)) {
            float* dst = sp + std::size_t(c) * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * dev_sigmoid(sum);
        if (is_qk) {
            float sq = y * y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += leap_shfl_xor32(sq, off);
            if ((d & 31) == 0) sw[d >> 5] = sq;
            __syncthreads();
            const float ss = (sw[0] + sw[1]) + (sw[2] + sw[3]);
#if !defined(__MUSA_BUILD__)
            y = y * rsqrtf(ss + eps);
#else
            y = y * herd::musa_math::rsqrtf_fast(ss + eps);
#endif
            if (is_q) y *= q_scale;
            if (t + 1 < rows) __syncthreads();
        }
        qkv_out[std::size_t(t) * conv_dim + c] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;

    if (b == 2 * k_heads) {
        const int total = rows * v_heads;
        for (int at = d; at < total; at += int(blockDim.x)) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + std::size_t(t) * std::size_t(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
#if !defined(__MUSA_BUILD__)
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
#else
            alpha_out[at] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a[h]);
#endif
            beta_out[at] = dev_sigmoid(raw_b);
        }
    }

    if constexpr (InitHead) {
        if (b < v_heads) {
            auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(b) * kPackedHeadFloats);
            if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
                if (d == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
                for (auto& sm : ph->smooth) sm[d] = dev_bits_half(1.0f);
                for (int i = d; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
                    ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
            }
        }
    }
}

#endif

#include "gdn_leap_step_kernels.cuh"

#include "gdn_leap_musa_fast1.cuh"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave M8-B2 + Wave M10-S4B + Wave X8-B2: 4-slot scalar multi-seq kernel (0 dynamic array indexing ->
// 0 B LMEM, 0-ULP!). INLINE_L2_QK=true enables O-07 seqs4 state-only path; WRITE_PH128=true fuses
// per-head 128-element compact U8 quantization for b4/b8 (eliminating 30x/beat fast_quant_compact_u8).
template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false, bool WRITE_PH128 = false,
          int FIXED_ROWS = 0, bool PARK_ARGS = false, bool INT8_STATE = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch4 seqs4,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    int total_rows = 0) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2 || FIXED_ROWS == 3 || FIXED_ROWS == 4,
                  "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel requires FIXED_ROWS in {0, 2, 3, 4}");
    const int s = int(blockIdx.y);
    if (s >= seqs4.n) return;
    const int h = int(blockIdx.x);
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    const int first = seq4_first(seqs4, s);
    const int rows = seq4_rows(seqs4, s);
    float* state_base = seq4_state(seqs4, s);
    float* snap_base = seq4_snap(seqs4, s);
    float* state_h = state_base + std::size_t(h) * kRawFp16HeadFloats;
    const unsigned snaps = snap_base ? 1u : 0u;
    const float* qkv_p = qkv + std::size_t(first) * row_n;
    const float* dec_p = decay + std::size_t(first) * std::size_t(v_heads);
    const float* shr_p = share + std::size_t(first) * std::size_t(v_heads);
    float* out_p = WRITE_PH128 ? nullptr : (out + std::size_t(first) * d_inner);
    const float* z_p = z_base + std::size_t(first) * z_row_stride;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    } else if constexpr (WRITE_PH128) {
        q8_p = out_q8;
    }

    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, INLINE_L2_QK, FIXED_ROWS, WRITE_PH128, false, PARK_ARGS, INT8_STATE>(
        qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
        h, k_heads, v_heads, rows, eps, output_sigmoid, snap_base, 0u, snaps,
        first, total_rows);
}

#endif

#include "gdn_leap_musa_fast2.cuh"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave M10-A2 + Wave R12-C + Wave R18-B1: Unified 8-slot scalar multi-seq kernel for B=8
// (1..8 seqs/card, 0 dynamic array indexing -> eliminates 32-slot 248 VGPR cliff, 0 B LMEM,
// streaming FP16 0-ULP; INLINE_L2_QK pairs with O-07 seqs8; WRITE_PH128 enables PerHead128 fused
// out on both MUSA and HIP; ZERO_SHFL drops warp shuffles).
template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false, bool ZERO_SHFL = false,
          bool INT8_STATE = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch8 seqs8,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    int total_rows = 0) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    const int s = int(blockIdx.y);
    if (s >= seqs8.n) return;
    const int h = int(blockIdx.x);
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    const int first = seq8_first(seqs8, s);
    const int rows = seq8_rows(seqs8, s);
    float* state_base = seq8_state(seqs8, s);
    float* snap_base = seq8_snap(seqs8, s);
    float* state_h = state_base + std::size_t(h) * kRawFp16HeadFloats;
    const unsigned snaps = snap_base ? 1u : 0u;
    const float* qkv_p = qkv + std::size_t(first) * row_n;
    const float* dec_p = decay + std::size_t(first) * std::size_t(v_heads);
    const float* shr_p = share + std::size_t(first) * std::size_t(v_heads);
    float* out_p = WRITE_PH128 ? nullptr : (out ? (out + std::size_t(first) * d_inner) : nullptr);
    const float* z_p = z_base + std::size_t(first) * z_row_stride;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    } else if constexpr (WRITE_PH128) {
        q8_p = out_q8;
    }

    if constexpr (!INLINE_L2_QK && !ZERO_SHFL) {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128, false, false, INT8_STATE>(
            qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
            h, k_heads, v_heads, rows, eps, output_sigmoid, snap_base, 0u, snaps,
            first, total_rows);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128, ZERO_SHFL, false, INT8_STATE>(
            qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
            h, k_heads, v_heads, rows, eps, output_sigmoid, snap_base, 0u, snaps,
            first, total_rows);
    }
}

// Wave X20-B: 8-slot GDN FP16 state with 2-bank d_parity ping-pong (0-ULP, rows==1 in-place).
template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false, bool ZERO_SHFL = false,
          bool INT8_STATE = false, bool R34_SNAPS = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    int total_rows = 0,
    std::size_t snap_stride = 0u) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    const int s = int(blockIdx.y);
    if (s >= seqs8.n) return;
    const int h = int(blockIdx.x);
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    const int first = seq8_first(seqs8, s);
    const int rows = seq8_rows(seqs8, s);
    float* bank0 = seq8_state(seqs8, s);
    float* bank1 = seq8_snap(seqs8, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    const unsigned snaps = R34_SNAPS
        ? leap_dparity_r34_snaps(rows, alt_base != nullptr, snap_stride)
        : ((rows == 2 && alt_base != nullptr) ? 1u : 0u);
    float* state_h = cur_base + std::size_t(h) * kRawFp16HeadFloats;
    const float* qkv_p = qkv + std::size_t(first) * row_n;
    const float* dec_p = decay + std::size_t(first) * std::size_t(v_heads);
    const float* shr_p = share + std::size_t(first) * std::size_t(v_heads);
    float* out_p = WRITE_PH128 ? nullptr : (out ? (out + std::size_t(first) * d_inner) : nullptr);
    const float* z_p = z_base + std::size_t(first) * z_row_stride;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    } else if constexpr (WRITE_PH128) {
        q8_p = out_q8;
    }

    if constexpr (!INLINE_L2_QK && !ZERO_SHFL) {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128, false, false, INT8_STATE>(
            qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
            h, k_heads, v_heads, rows, eps, output_sigmoid, alt_base, R34_SNAPS ? snap_stride : 0u, snaps,
            first, total_rows);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128, ZERO_SHFL, false, INT8_STATE>(
            qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
            h, k_heads, v_heads, rows, eps, output_sigmoid, alt_base, R34_SNAPS ? snap_stride : 0u, snaps,
            first, total_rows);
    }
}

#endif

#include "gdn_leap_musa_fast3.cuh"

template <bool InitSkinny, bool SKIP_L2_NORM = false>
__device__ __forceinline__ void leap_q4_conv_norm_gates_seq_body(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    float* __restrict__ past_seq,
    float* __restrict__ snap_seq,
    float* __restrict__ state_seq,
    int first,
    int cnt,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps,
    int rank) {
    const int g = blockIdx.x, tid = threadIdx.x;
    const int conv_heads = 2 * k_heads + n_head;
    if (g >= conv_heads) return;
    const uint32_t conv_dim = static_cast<uint32_t>(conv_heads) * static_cast<uint32_t>(kHeadDim);
    const uint32_t d_inner = static_cast<uint32_t>(n_head) * static_cast<uint32_t>(kHeadDim);
    const uint32_t qg_stride = conv_dim + d_inner;
    const int c = g * kHeadDim + tid;
    float* p = past_seq + std::size_t(3) * c;
    const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
    float s0 = p[0], s1 = p[1], s2 = p[2];
    __shared__ float part[4];
#pragma unroll 1
    for (int r = 0; r < cnt; ++r) {
        const std::size_t row = static_cast<std::size_t>(first + r);
        const float x = qkv_gate[row * qg_stride + c];
        const float y = s0 * w4.x + s1 * w4.y + s2 * w4.z + x * w4.w;
        const float act = y * dev_sigmoid(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (r == 0 && snap_seq) {
            float* ps = snap_seq + std::size_t(3) * c;
            ps[0] = s0;
            ps[1] = s1;
            ps[2] = s2;
        }
        if (g < 2 * k_heads) {
            if constexpr (SKIP_L2_NORM) {
                qkv_tmp[row * conv_dim + c] = act;
            } else {
                const float sq = block_sum_128(act * act, part);
                constexpr float kInvSqrtHeadDim = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)
#if defined(__MUSA_BUILD__)
                float out_v = act * herd::musa_math::rsqrtf_fast(sq + norm_eps);
#elif defined(__HIP_DEVICE_COMPILE__)
                float out_v = act * rsqrtf(sq + norm_eps);
#else
                float out_v = act / sqrtf(sq + norm_eps);
#endif
                if (g < k_heads) out_v *= kInvSqrtHeadDim;
                qkv_tmp[row * conv_dim + c] = out_v;
            }
        } else {
            qkv_tmp[row * conv_dim + c] = act;
            if (tid == 0) {
                const int h = g - 2 * k_heads;
                leap_gdn_gate_from(alpha_tmp, beta_tmp, beta_alpha + n_head, beta_alpha, dt, a, h,
                                   row * n_head + h, row * (2 * std::size_t(n_head)) + h);
            }
        }
    }
    p[0] = s0;
    p[1] = s1;
    p[2] = s2;
    if constexpr (InitSkinny) {
        if (g >= 2 * k_heads) {
            const int h = g - 2 * k_heads;
            auto* ph = reinterpret_cast<PackedHead*>(state_seq + std::size_t(h) * kPackedHeadFloats);
            if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
                if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
                for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
                for (int i = tid; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
                    ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
            }
        }
    }
}

template <bool InitSkinny>
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch conv_batch,
    const SeqBatch seqs,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps,
    int rank) {
    const int seq = blockIdx.y;
    if (seq >= seqs.n) return;
    leap_q4_conv_norm_gates_seq_body<InitSkinny>(
        qkv_gate, beta_alpha, conv_w, conv_batch.past[seq], conv_batch.snap[seq], seqs.state[seq],
        seqs.first[seq], seqs.rows[seq], qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, rank);
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave M8-B2: 4-slot scalar conv+norm+gates kernel (0 dynamic array indexing -> drops VGPR 254 -> ~25, 0 B LMEM, 0-ULP!).
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs4_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch4 conv4,
    const SeqBatch4 seqs4,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs4.n) return;
    leap_q4_conv_norm_gates_seq_body<false>(
        qkv_gate, beta_alpha, conv_w, conv4_past(conv4, seq), conv4_snap(conv4, seq), nullptr,
        seq4_first(seqs4, seq), seq4_rows(seqs4, seq), qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

// Wave M10-A2: 8-slot scalar conv+norm+gates kernel for B=8 No-Draft (5..8 seqs/card, 0 dynamic array indexing ->
// eliminates 32-slot 254 VGPR cliff, 0 B LMEM, 0-ULP!).
__global__ void __launch_bounds__(kHeadDim, 8) leap_q4_conv_norm_gates_seqs8_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch8 conv8,
    const SeqBatch8 seqs8,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    leap_q4_conv_norm_gates_seq_body<false>(
        qkv_gate, beta_alpha, conv_w, conv8_past(conv8, seq), conv8_snap(conv8, seq), nullptr,
        seq8_first(seqs8, seq), seq8_rows(seqs8, seq), qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

// Wave X20-B: 4/8-slot conv+norm+gates with 2-bank d_parity ping-pong.
// Rows==1 passes snap_past=nullptr so an in-place single-row step never writes alt bank0.
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs4_dparity_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch4 conv4,
    const SeqBatch4 seqs4,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs4.n) return;
    const bool flip = (d_parity != nullptr) && (d_parity[seq] != 0u);
    float* bank0 = conv4_past(conv4, seq);
    float* bank1 = conv4_snap(conv4, seq);
    float* cur_past = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_past = (flip && bank1 != nullptr) ? bank0 : bank1;
    const int rows = seq4_rows(seqs4, seq);
    float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;
    leap_q4_conv_norm_gates_seq_body<false>(
        qkv_gate, beta_alpha, conv_w, cur_past, snap_past, nullptr,
        seq4_first(seqs4, seq), rows, qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

__global__ void __launch_bounds__(kHeadDim, 8) leap_q4_conv_norm_gates_seqs8_dparity_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch8 conv8,
    const SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    const bool flip = (d_parity != nullptr) && (d_parity[seq] != 0u);
    float* bank0 = conv8_past(conv8, seq);
    float* bank1 = conv8_snap(conv8, seq);
    float* cur_past = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_past = (flip && bank1 != nullptr) ? bank0 : bank1;
    const int rows = seq8_rows(seqs8, seq);
    float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;
    leap_q4_conv_norm_gates_seq_body<false>(
        qkv_gate, beta_alpha, conv_w, cur_past, snap_past, nullptr,
        seq8_first(seqs8, seq), rows, qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

#endif

__global__ void __launch_bounds__(kStateThreads) leap_gdn_state_seqs_kernel(const float* __restrict__ qkv,
                                           const float* __restrict__ decay,
                                           const float* __restrict__ share,
                                           const SeqBatch seqs,
                                           float* __restrict__ out,
                                           int n_head, int k_heads,
                                           int window, int target_rank, const float* z,
                                           const float* norm, float eps, bool output_sigmoid,
                                           void* __restrict__ out_q8 = nullptr,
                                           std::size_t z_stride = 0) {
    const int h = blockIdx.x;
    const int k = blockIdx.y;
    if (h >= n_head || k >= seqs.n) return;
    const std::size_t row0 = static_cast<std::size_t>(seqs.first[k]);
    const std::size_t keys = std::size_t(kHeadDim) * static_cast<std::size_t>(k_heads);
    const std::size_t d_inner = std::size_t(kHeadDim) * static_cast<std::size_t>(n_head);
    const std::size_t zs = z_stride ? z_stride : d_inner;
    const std::size_t row_n = 2 * keys + d_inner;
    const float* q = qkv + row0 * row_n;
    const float* dc = decay + row0 * n_head;
    const float* sh = share + row0 * n_head;
    float* o = out + row0 * d_inner;
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
    const unsigned sn = seqs.snap[k] ? 1u : 0u;
    __shared__ CommitTile tile;
    leap_gdn_state_head_body<true>(q, dc, sh, seqs.state[k], o, h, n_head, k_heads, seqs.rows[k],
        seqs.snap[k], 0u, sn, window, target_rank, tile, z + row0 * zs, norm, eps, nullptr,
        output_sigmoid, q8, zs);
}

__device__ __forceinline__ int verify_offer_index(unsigned offers, int slot) {
    return __popc(offers & ((1u << slot) - 1));
}

__host__ __device__ std::size_t verify_stride(int heads, int channels) {
    return std::size_t(heads) * sizeof(VerifyHead) / sizeof(float) + channels;
}

__device__ __forceinline__ void leap_verify_conv_channel(const float* proj, const float* conv,
    float* past, float* draft, int c, int proj_stride, float& anchor, float& proposed) {
    const float* w = conv + 4 * c;
    past += 3 * c;
    const float s0 = past[0], s1 = past[1], s2 = past[2], x0 = proj[c];
    const float y0 = s0 * w[0] + s1 * w[1] + s2 * w[2] + x0 * w[3];
    anchor = y0 * dev_sigmoid(y0);
    past[0] = s1;
    past[1] = s2;
    past[2] = x0;
    if (draft) {
        const float x1 = proj[c + proj_stride];
        const float y1 = s1 * w[0] + s2 * w[1] + x0 * w[2] + x1 * w[3];
        proposed = y1 * dev_sigmoid(y1);
        draft[c] = x1;
    }
}

struct ChainPosition {
    int count;
    int record;
    int virtual_slot;
};

__device__ __forceinline__ ChainPosition chain_position(unsigned offers, int slot) {
    const unsigned prefix = offers & ((1u << (2 * slot)) - 1);
    // Sum two-bit fields: high bits weigh twice; at least two drafts
    // (high bit set) is the only case that can need a virtual head.
    const int multi = __popc(prefix & 0xaaaau);
    return {int((offers >> (2 * slot)) & 3u), int(__popc(prefix & 0x5555u)) + 2 * multi, multi};
}

__device__ const VerifyBatch& verify_batch(const VerifyBatch& batch) { return batch; }
__device__ const VerifyBatch& verify_batch(const VerifyBatch* batch) { return *batch; }

// Reduce both projection vectors together. The final butterfly combines
// wave partials in the same order as block_sum_128, without a second
// wave-only reduction and broadcast for each vector.
__device__ __forceinline__ float2 verify_qk_squares(float q, float k) {
    __shared__ float2 partials[kHeadDim / 32];
    const int lane = threadIdx.x % LEAP_WARP_SIZE, wave = threadIdx.x / LEAP_WARP_SIZE;
    q *= q; k *= k;
    if (LEAP_WARP_SIZE == 32) {
        q += leap_shfl_xor32(q, 16); k += leap_shfl_xor32(k, 16);
        q += leap_shfl_xor32(q, 8);  k += leap_shfl_xor32(k, 8);
        q += leap_shfl_xor32(q, 4);  k += leap_shfl_xor32(k, 4);
        q += leap_shfl_xor32(q, 2);  k += leap_shfl_xor32(k, 2);
        q += leap_shfl_xor32(q, 1);  k += leap_shfl_xor32(k, 1);
    } else {
        for (int off = LEAP_WARP_SIZE / 2; off; off /= 2) {
            q += __shfl_xor(q, off, LEAP_WARP_SIZE);
            k += __shfl_xor(k, off, LEAP_WARP_SIZE);
        }
    }
    if (lane == 0) partials[wave] = {q, k};
    __syncthreads();
    const float2 a = partials[0], b = partials[1];
    float2 sum;
    if (LEAP_WARP_SIZE == 32) {
        const float2 c = partials[2], d = partials[3];
        sum = {(a.x + c.x) + (b.x + d.x), (a.y + c.y) + (b.y + d.y)};
    } else {
        sum = {a.x + b.x, a.y + b.y};
    }
    __syncthreads();
    return sum;
}

template<class Batch>
__global__ void __launch_bounds__(kHeadDim) leap_verify_prepare_kernel(Batch source, float* workspace,
    const float* __restrict__ proj, const float* __restrict__ conv, float* __restrict__ qkv,
    float* alpha, float* beta, const float* dt, const float* a,
    int heads, int keys, int channels, int rank, float eps, bool sliced,
    int proj_stride = 0, const float* alpha_in = nullptr, const float* beta_in = nullptr, int gate_stride = 0) {
    const auto& batch = verify_batch(source);
    const int slot = blockIdx.y, group = blockIdx.x, tid = threadIdx.x;
    if (sliced && group < heads) {
        auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + std::size_t(group) * kPackedHeadFloats);
        if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
            if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
            if (tid < kHeadDim) for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
            for (int i = tid; i < kHeadDim * kGroupsPerRow; i += blockDim.x)
                ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
        }
    }
    const bool offer = (batch.offers >> slot) & 1u;
    const int p = verify_offer_index(batch.offers, slot), row = slot + p;
    const int p_stride = proj_stride ? proj_stride : channels;
    proj += std::size_t(row) * p_stride;
    qkv += std::size_t(row) * channels;
    float* past = batch.past[slot];
    float* draft = offer ? workspace + (p + 1) * verify_stride(heads, channels) - channels : nullptr;
    if (group < heads) {
        const int c = (2 * keys + group) * kHeadDim + tid;
        float value, proposed;
        leap_verify_conv_channel(proj, conv, past, draft, c, p_stride, value, proposed);
        qkv[c] = value;
        if (offer) qkv[c + channels] = proposed;
        if (tid == 0) {
            if (gate_stride > 0) {
                leap_gdn_gate_from(alpha, beta, alpha_in, beta_in, dt, a, group,
                                   std::size_t(row) * heads + group, std::size_t(row) * gate_stride + group);
                if (offer)
                    leap_gdn_gate_from(alpha, beta, alpha_in, beta_in, dt, a, group,
                                       std::size_t(row + 1) * heads + group, std::size_t(row + 1) * gate_stride + group);
            } else {
                leap_gdn_gate(alpha, beta, dt, a, group, std::size_t(row) * heads + group);
                if (offer) leap_gdn_gate(alpha, beta, dt, a, group, std::size_t(row + 1) * heads + group);
            }
        }
    }
    if (group < keys) {
        const int qc = group * kHeadDim + tid, kc = qc + keys * kHeadDim;
        float q[2], k[2];
        leap_verify_conv_channel(proj, conv, past, draft, qc, p_stride, q[0], q[1]);
        leap_verify_conv_channel(proj, conv, past, draft, kc, p_stride, k[0], k[1]);
        for (int r = 0; r <= offer; ++r) {
            const auto sums = verify_qk_squares(q[r], k[r]);
            qkv[r * channels + qc] = q[r] / sqrtf(sums.x + eps) * (1.0f / sqrtf(float(kHeadDim)));
            qkv[r * channels + kc] = k[r] / sqrtf(sums.y + eps);
        }
    }
}

template<class Batch>
__global__ void __launch_bounds__(kStateThreads) leap_verify_state_kernel(Batch source, float* workspace,
    const float* qkv, const float* alpha, const float* beta, const float* z, const float* norm,
    float* out, int heads, int keys, int channels, int window, int rank, float eps,
    bool output_sigmoid, void* __restrict__ out_q8 = nullptr, int z_stride = 0) {
    const auto& batch = verify_batch(source);
    const int h = blockIdx.x, slot = blockIdx.y;
    const int p = verify_offer_index(batch.offers, slot), row = slot + p;
    const bool offer = (batch.offers >> slot) & 1u;
    const std::size_t inner = std::size_t(heads) * kHeadDim;
    const std::size_t zs = z_stride ? std::size_t(z_stride) : inner;
    const std::size_t at = std::size_t(row) * inner;
    auto* draft = offer ? reinterpret_cast<VerifyHead*>(workspace + p * verify_stride(heads, channels)) + h : nullptr;
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + at / 32 : nullptr;
    __shared__ CommitTile tile;
    leap_gdn_state_head_body<true, true>(qkv + row * channels, alpha + row * heads, beta + row * heads,
        batch.state[slot], out + at, h, heads, keys, 1 + offer, nullptr, 0, 0, window, rank, tile,
        z + std::size_t(row) * zs, norm, eps, draft, output_sigmoid, q8, zs);
}

__device__ __forceinline__ float verify_wave_square_sum(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1030__)
    x += leap_shfl_xor32(x, 16);
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x128, 15, 15, false)); // row_ror:8
    return skinny_row_sum<true>(x);
#else
    return tile_sum<32>(x);
#endif
}

// Each 128-thread group normalizes one row. On pairs, all eight waves
// participate in a single reduction round with the same four-part sum.
__device__ __forceinline__ void leap_verify_normalize(float* out, LeapQ8Block* row_q8, const float* z,
    const float* norm, int inner, int count, float eps, bool output_sigmoid, int z_stride = 0) {
    constexpr int groups = kDecodeThreads / kHeadDim;
    static_assert(groups == 2);
    const int zs = z_stride ? z_stride : inner;
    __shared__ float parts[groups][4];
    const int tid = threadIdx.x, i = tid % kHeadDim, group = tid / kHeadDim;
    for (int first = 0; first < count; first += groups) {
        const int row = first + group;
        const bool active = row < count;
        const int at = row * inner + i;
        float value;
        if (active) {
            value = out[at];
            const float square = verify_wave_square_sum(value * value);
            if (i % 32 == 0) parts[group][i / 32] = square;
        }
        __syncthreads();
        if (active) {
            const float* p = parts[group];
            const float sum = (p[0] + p[2]) + (p[1] + p[3]);
            const float gate = z[std::size_t(row) * zs + i];
            const float val = value / sqrtf(sum / float(kHeadDim) + eps) * norm[i] * dev_output_gate(gate, output_sigmoid);
            out[at] = val;
            if (row_q8) leap_q8_put(row_q8 + std::size_t(row) * (inner / 32), i, val);
        }
        if (first + groups < count) __syncthreads();
    }
}

// The W=16 fast path splits one head into four independent value tiles.
// A last-arrival CTA publishes shared header/key metadata and normalizes
// outputs, after all slices have stopped reading the old metadata.
template<class Batch>
__global__ void __launch_bounds__(kDecodeThreads) leap_verify_sliced_kernel(Batch source, float* workspace,
    const float* qkv, const float* alpha, const float* beta, const float* z, const float* norm,
    float* out, int heads, int keys, int channels, int rank, float eps, bool output_sigmoid,
