    void* __restrict__ out_q8 = nullptr, int z_stride = 0) {
    const auto& batch = verify_batch(source);
    const int h = blockIdx.x / kDecodeSlices, slice = blockIdx.x % kDecodeSlices;
    const int slot = blockIdx.y, tid = threadIdx.x;
    const int p = verify_offer_index(batch.offers, slot), row0 = slot + p;
    const bool offer = (batch.offers >> slot) & 1u;
    const int hk = h % keys;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + std::size_t(h) * kPackedHeadFloats);
    const PackedHeadHeader header = ph->hdr;
    const int inner = heads * kHeadDim;
    const int zs = z_stride ? z_stride : inner;
    out += row0 * inner;
    z += std::size_t(row0) * zs + h * kHeadDim;
    if (header.magic != kPackMagic || header.j_count >= kMaxWindow || header.rank > kMaxRank) {
        if (offer && slice == 0 && tid == 0)
            (reinterpret_cast<VerifyHead*>(workspace + p * verify_stride(heads, channels)) + h)->anchor_count = kMaxWindow;
        if (tid < kDecodeRows) for (int r = 0; r <= offer; ++r) {
            const int col = slice * kDecodeRows + tid;
            out[r * inner + h * kHeadDim + col] = __int_as_float(0x7fc00000);
            if (out_q8) {
                auto* blocks = static_cast<LeapQ8Block*>(out_q8) +
                               (std::size_t(row0 + r) * inner + std::size_t(h) * kHeadDim) / 32;
                poison_q8_elem(blocks, col);
            }
        }
        return;
    }
    auto* draft = offer ? reinterpret_cast<VerifyHead*>(workspace + p * verify_stride(heads, channels)) + h : nullptr;
    const float* k0 = qkv + row0 * channels + (hk + keys) * kHeadDim;
    const int m = header.j_count;
    const bool boundary = m + 1 == kMaxWindow;
    const float dc0 = alpha[row0 * heads + h];
    const int recent = min(rank, m + 1);
    __shared__ float delta[kDecodeRows];
    const int gate0 = row0 * heads;
    const int row = slice * kDecodeRows + tid / kRowLanes, col = (tid % kRowLanes) * kTileKeys;
    auto residual = slice_residual(ph, row, col);
    leap_skinny_slice<true>(qkv + row0 * channels, alpha + gate0, beta + gate0,
        ph, header, out, h, keys, kMaxWindow, delta, nullptr, 0.0f, nullptr, nullptr,
        static_cast<ChainJournal*>(nullptr), &residual);
    if (boundary) {
        __syncthreads();
        leap_finish_slice<false, true>(ph, k0, dc0, m, rank, header.rank, delta);
    }
    if (offer) {
        __shared__ float committed_v[kMaxRank][kHeadDim];
        alignas(16) __shared__ std::uint16_t anchor_key[kHeadDim];
        auto hrow = header;
        if (boundary) {
            hrow.j_count = 0;
            hrow.rank = recent;
            if (tid < kHeadDim) for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                committed_v[r][tid] = at == m ? k0[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
        } else {
            hrow.j_count = m + 1;
            if (tid < kHeadDim) anchor_key[tid] = dev_bits_half(k0[tid]);
        }
        __syncthreads();
        const int gate = gate0 + heads;
        if (boundary) residual = slice_residual(ph, row, col);
        leap_skinny_slice<true>(qkv + (row0 + 1) * channels, alpha + gate, beta + gate,
            ph, hrow, out + inner, h, keys, kMaxWindow, delta, boundary ? nullptr : anchor_key, dc0,
            draft->d, boundary ? committed_v : nullptr, static_cast<ChainJournal*>(nullptr), &residual);
        if (slice == 0) {
            if (tid < kHeadDim) draft->k[tid] = k0[channels + tid];
            if (tid == 0) {
                draft->decay = alpha[gate + h];
                draft->anchor_count = hrow.j_count;
            }
        }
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
    if (tid == 0) {
        ph->arrivals = 0;
        if (boundary) { ph->hdr.j_count = 0; ph->hdr.rank = recent; }
        else { ph->decay[m] = dc0; ph->hdr.j_count = m + 1; }
    }
    if (tid < kHeadDim) {
        if (boundary) {
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                ph->comp_v[r][tid] = at == m ? k0[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
            for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        } else ph->journal[m].k[tid] = dev_bits_half(k0[tid]);
    }
    auto* row_q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (std::size_t(row0) * inner + std::size_t(h) * kHeadDim) / 32 : nullptr;
    leap_verify_normalize(out + h * kHeadDim, row_q8, z, norm, inner, 1 + offer, eps, output_sigmoid, zs);
}

#if defined(__MUSA_BUILD__)
// MUSA mp_21 zero-fence two-phase V1 sliced verify: eliminates 2x __threadfence() + atomic
// arrival barrier per head by splitting into stream-ordered slice + finish kernels.
template<class Batch>
__global__ void __launch_bounds__(kDecodeThreads) leap_verify_sliced_slice_musa_kernel(Batch source, float* workspace,
    const float* qkv, const float* alpha, const float* beta, float* out,
    int heads, int keys, int channels, int rank, void* __restrict__ out_q8 = nullptr) {
    const auto& batch = verify_batch(source);
    const int h = blockIdx.x / kDecodeSlices, slice = blockIdx.x % kDecodeSlices;
    const int slot = blockIdx.y, tid = threadIdx.x;
    const int p = verify_offer_index(batch.offers, slot), row0 = slot + p;
    const bool offer = (batch.offers >> slot) & 1u;
    const int hk = h % keys;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + std::size_t(h) * kPackedHeadFloats);
    const PackedHeadHeader header = ph->hdr;
    const int inner = heads * kHeadDim;
    out += row0 * inner;
    if (header.magic != kPackMagic || header.j_count >= kMaxWindow || header.rank > kMaxRank) {
        if (offer && slice == 0 && tid == 0)
            (reinterpret_cast<VerifyHead*>(workspace + p * verify_stride(heads, channels)) + h)->anchor_count = kMaxWindow;
        if (tid < kDecodeRows) for (int r = 0; r <= offer; ++r) {
            const int col = slice * kDecodeRows + tid;
            out[r * inner + h * kHeadDim + col] = __int_as_float(0x7fc00000);
            if (out_q8) {
                auto* blocks = static_cast<LeapQ8Block*>(out_q8) +
                               (std::size_t(row0 + r) * inner + std::size_t(h) * kHeadDim) / 32;
                poison_q8_elem(blocks, col);
            }
        }
        return;
    }
    auto* draft = offer ? reinterpret_cast<VerifyHead*>(workspace + p * verify_stride(heads, channels)) + h : nullptr;
    const float* k0 = qkv + row0 * channels + (hk + keys) * kHeadDim;
    const int m = header.j_count;
    const bool boundary = m + 1 == kMaxWindow;
    const float dc0 = alpha[row0 * heads + h];
    const int recent = min(rank, m + 1);
    __shared__ float delta[kDecodeRows];
    const int gate0 = row0 * heads;
    const int row = slice * kDecodeRows + tid / kRowLanes, col = (tid % kRowLanes) * kTileKeys;
    auto residual = slice_residual(ph, row, col);
    leap_skinny_slice<true>(qkv + row0 * channels, alpha + gate0, beta + gate0,
        ph, header, out, h, keys, kMaxWindow, delta, nullptr, 0.0f, nullptr, nullptr,
        static_cast<ChainJournal*>(nullptr), &residual);
    if (boundary) {
        __syncthreads();
        leap_finish_slice<false, true>(ph, k0, dc0, m, rank, header.rank, delta);
    }
    if (offer) {
        __shared__ float committed_v[kMaxRank][kHeadDim];
        alignas(16) __shared__ std::uint16_t anchor_key[kHeadDim];
        auto hrow = header;
        if (boundary) {
            hrow.j_count = 0;
            hrow.rank = recent;
            if (tid < kHeadDim) for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                committed_v[r][tid] = at == m ? k0[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
        } else {
            hrow.j_count = m + 1;
            if (tid < kHeadDim) anchor_key[tid] = dev_bits_half(k0[tid]);
        }
        __syncthreads();
        const int gate = gate0 + heads;
        if (boundary) residual = slice_residual(ph, row, col);
        leap_skinny_slice<true>(qkv + (row0 + 1) * channels, alpha + gate, beta + gate,
            ph, hrow, out + inner, h, keys, kMaxWindow, delta, boundary ? nullptr : anchor_key, dc0,
            draft->d, boundary ? committed_v : nullptr, static_cast<ChainJournal*>(nullptr), &residual);
        if (slice == 0) {
            if (tid < kHeadDim) draft->k[tid] = k0[channels + tid];
            if (tid == 0) {
                draft->decay = alpha[gate + h];
                draft->anchor_count = hrow.j_count;
            }
        }
    }
}

template<class Batch>
__global__ void __launch_bounds__(kDecodeThreads) leap_verify_sliced_finish_musa_kernel(Batch source,
    const float* qkv, const float* alpha, const float* z, const float* norm,
    float* out, int heads, int keys, int channels, int rank, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr, int z_stride = 0) {
    const auto& batch = verify_batch(source);
    const int h = blockIdx.x, slot = blockIdx.y, tid = threadIdx.x;
    const int p = verify_offer_index(batch.offers, slot), row0 = slot + p;
    const bool offer = (batch.offers >> slot) & 1u;
    const int hk = h % keys;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + std::size_t(h) * kPackedHeadFloats);
    const PackedHeadHeader header = ph->hdr;
    if (header.magic != kPackMagic || header.j_count >= kMaxWindow || header.rank > kMaxRank) return;
    const int inner = heads * kHeadDim;
    const int zs = z_stride ? z_stride : inner;
    const float* k0 = qkv + row0 * channels + (hk + keys) * kHeadDim;
    const int m = header.j_count;
    const bool boundary = m + 1 == kMaxWindow;
    const float dc0 = alpha[row0 * heads + h];
    const int recent = min(rank, m + 1);
    if (tid == 0) {
        if (boundary) { ph->hdr.j_count = 0; ph->hdr.rank = recent; }
        else { ph->decay[m] = dc0; ph->hdr.j_count = m + 1; }
    }
    if (tid < kHeadDim) {
        if (boundary) {
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                ph->comp_v[r][tid] = at == m ? k0[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
            for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        } else ph->journal[m].k[tid] = dev_bits_half(k0[tid]);
    }
    auto* row_q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (std::size_t(row0) * inner + std::size_t(h) * kHeadDim) / 32 : nullptr;
    leap_verify_normalize(out + row0 * inner + h * kHeadDim, row_q8,
                          z + std::size_t(row0) * zs + h * kHeadDim, norm, inner, 1 + offer, eps, output_sigmoid, zs);
}
#endif

// The convolution walk commits only row zero; the rest of the projected
// inputs are retained as a deferred carry, one channel per record.
struct VerifyConv {
    float x0, x1, x2;
    const float* w;
    __device__ float push(float x) {
        const float y = x0 * w[0] + x1 * w[1] + x2 * w[2] + x * w[3];
        x0 = x1; x1 = x2; x2 = x;
        return y * dev_sigmoid(y);
    }
    __device__ void publish(float* past) const {
        past[0] = x0; past[1] = x1; past[2] = x2;
    }
};

__device__ __forceinline__ void leap_chain_init(PackedHead* ph, int rank) {
    const int tid = threadIdx.x;
    if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
        if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
        for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
        for (int i = tid; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
            ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
    }
}

template<class Batch>
__global__ void __launch_bounds__(kHeadDim) leap_chain_prepare_kernel(Batch source, float* workspace,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, int heads, int keys, int channels, int rank, float eps,
    int proj_stride = 0, const float* alpha_in = nullptr, const float* beta_in = nullptr, int gate_stride = 0) {
    const auto& batch = verify_batch(source);
    const int slot = blockIdx.y, group = blockIdx.x, tid = threadIdx.x;
    const auto pos = chain_position(batch.offers, slot);
    const int row0 = slot + pos.record;
    const auto stride = verify_stride(heads, channels);
    const int p_stride = proj_stride ? proj_stride : channels;
    const float* x = proj + std::size_t(row0) * p_stride;
    float* q = qkv + std::size_t(row0) * channels;
    float* past = batch.past[slot];
    if (group < heads) {
        leap_chain_init(reinterpret_cast<PackedHead*>(batch.state[slot]) + group, rank);
        const int c = (2 * keys + group) * kHeadDim + tid;
        float* p = past + c * 3;
        VerifyConv carry{p[0], p[1], p[2], conv + 4 * c};
        for (int r = 0; r <= pos.count; ++r) {
            const float v = x[std::size_t(r) * p_stride + c];
            q[r * channels + c] = carry.push(v);
            if (r == 0) carry.publish(p);
            else {
                float* record = workspace + (pos.record + r - 1) * stride;
                record[stride - channels + c] = v;
            }
            if (tid == 0) {
                if (gate_stride > 0)
                    leap_gdn_gate_from(alpha, beta, alpha_in, beta_in, dt, a, group,
                                       std::size_t(row0 + r) * heads + group,
                                       std::size_t(row0 + r) * gate_stride + group);
                else
                    leap_gdn_gate(alpha, beta, dt, a, group, std::size_t(row0 + r) * heads + group);
            }
        }
    }
    if (group < keys) {
        const int qc = group * kHeadDim + tid, kc = qc + keys * kHeadDim;
        float* qp = past + qc * 3;
        float* kp = past + kc * 3;
        VerifyConv qcarry{qp[0], qp[1], qp[2], conv + 4 * qc};
        VerifyConv kcarry{kp[0], kp[1], kp[2], conv + 4 * kc};
        for (int r = 0; r <= pos.count; ++r) {
            const int row = r * channels;
            const std::size_t xrow = std::size_t(r) * p_stride;
            const float xq = x[xrow + qc], xk = x[xrow + kc];
            const float vq = qcarry.push(xq), vk = kcarry.push(xk);
            if (r == 0) { qcarry.publish(qp); kcarry.publish(kp); }
            else {
                float* staged = workspace + (pos.record + r) * stride - channels;
                staged[qc] = xq;
                staged[kc] = xk;
            }
            const auto sums = verify_qk_squares(vq, vk);
            q[row + qc] = vq / sqrtf(sums.x + eps) * (1.0f / sqrtf(float(kHeadDim)));
            q[row + kc] = vk / sqrtf(sums.y + eps);
        }
    }
}

__device__ __forceinline__ bool chain_last(unsigned* arrivals) {
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0) {
#if defined(__CUDACC__)
        last = leap_arrive(arrivals) == kDecodeSlices - 1;
#else
        last = __hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_AGENT) == kDecodeSlices - 1;
#endif
    }
    __syncthreads();
    return last;
}

// A tile stages its packed journal once; draft updates stay slice-local
// until accepted or discarded by settlement.
struct ReadoutJournal {
    alignas(16) std::uint16_t keys[kMaxWindow - 1][kHeadDim];
    alignas(16) std::uint16_t deltas[kMaxWindow - 1][kDecodeRows];
    float gates[kMaxWindow - 1];
    std::uint16_t smooth[kHeadDim];

    __device__ const std::uint16_t* packed_key(const PackedHead*, int j) const { return keys[j]; }
    __device__ float key(const PackedHead*, int j, int i) const { return dev_half_bits(keys[j][i]); }
    __device__ float delta(const PackedHead*, int j, int i) const { return dev_half_bits(deltas[j][i % kDecodeRows]); }
    __device__ float decay(const PackedHead*, int j) const { return gates[j]; }
};

// Quantize half a lane's columns at a time to keep the boundary codec
// and the surrounding draft loop below the register occupancy limit.
__device__ __forceinline__ void leap_chain_finish(PackedHead* dst, const PackedHead* src,
    const float* k, float dc, int recent, int old_rank, const float* boundary_delta,
    const ReadoutJournal& journal) {
    constexpr int width = kTileKeys / 2, columns = kHeadDim / 2, m = kMaxWindow - 1;
    const int tid = threadIdx.x, lane = tid % kRowLanes, row = tid / kRowLanes;
    const int slice = blockIdx.x % kDecodeSlices, j = slice * kDecodeRows + row;
    const int replay = min(m, m + 1 - recent);
    const float d = boundary_delta[row];
    float tail = dc;
    for (int r = replay; r < m; ++r) tail *= journal.gates[r];
    alignas(16) __shared__ float partial[kDecodeThreads / 128][columns][4];
    __shared__ float inv[kHeadDim];
#pragma unroll 1
    for (int first = 0; first < kTileKeys; first += width) {
        const int col0 = lane * kTileKeys + first;
        uint2 words;
        __builtin_memcpy(&words, src->residual[j] + col0, sizeof(words));
        const unsigned sign = src->residual_sign[j][lane] >> first;
        const auto* scales = src->group_scale[j] + col0 / kGroupDim;
        const auto* smooth = src->smooth[slice] + col0;
        float c[width];
#pragma unroll
        for (int i = 0; i < width; ++i) {
            const float s = dev_half_bits(scales[i / kGroupDim]);
            c[i] = (s * unpack_code(i < kGroupDim ? words.x : words.y, i % kGroupDim, sign, i)) * dev_half_bits(smooth[i]);
        }
        for (int r = 0; r < old_rank; ++r) {
            const float u = src->comp_u[r][j];
            const float* v = src->comp_v[r] + col0;
#pragma unroll
            for (int i = 0; i < width; ++i) c[i] = fmaf(u, v[i], c[i]);
        }
        for (int r = 0; r < replay; ++r) {
            const float a = journal.gates[r], delta = journal.delta(src, r, j);
            const auto* key = journal.keys[r] + col0;
#pragma unroll
            for (int i = 0; i < width; ++i) c[i] = fmaf(dev_half_bits(key[i]), delta, a * c[i]);
        }
#pragma unroll
        for (int i = 0; i < width; ++i)
            c[i] = recent == 0 ? fmaf(k[col0 + i], d, dc * c[i]) : c[i] * tail;
#pragma unroll
        for (int i = 0; i < width; ++i) {
            float a = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
            a += leap_shfl_xor32(a, 8);
            a += leap_shfl_xor32(a, 16);
            if (tid % 32 < kRowLanes) partial[tid / 128][(lane * width + i) ^ lane][tid / 32 % 4] = a;
        }
        __syncthreads();
        if (tid < columns) {
            const int col = tid / width * kTileKeys + first + tid % width;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kDecodeThreads / 128; ++w) {
                float4 p;
                __builtin_memcpy(&p, partial[w][tid ^ (tid / width)], sizeof(p));
                sum += p.x;
                sum += p.y;
                sum += p.z;
                sum += p.w;
            }
            const auto bits = dev_bits_half(sqrtf(sum / kDecodeRows + 1e-12f));
            dst->smooth[slice][col] = bits;
            inv[col] = 1.0f / dev_half_bits(bits);
        }
        __syncthreads();
        const auto signs = leap_quantize_slice<false>(dst, c, inv, nullptr, j, col0);
        auto& mask = dst->residual_sign[j][lane];
        if (first == 0) mask = signs | (src == dst ? mask & 0xff00u : 0u);
        else mask = (mask & 0xffu) | (signs << width);
        __syncthreads();
    }
    if (lane == 0) {
        for (int r = 0; r < recent; ++r) {
            const int at = m - recent + 1 + r;
            float w = at == m ? 1.0f : dc;
            for (int i = at + 1; i < m; ++i) w *= journal.gates[i];
            dst->comp_u[r][j] = w * (at == m ? d : journal.delta(src, at, j));
        }
        for (int r = recent; r < kMaxRank; ++r) dst->comp_u[r][j] = 0.0f;
    }
}

struct ChainReadout {
    const float* qkv;
    const float* decay;
    const float* share;
    PackedHead* state;
    float* out;
    const float (*right)[kHeadDim];
    PackedHeadHeader header;
    float* draft;
    int head, keys;
};

__device__ __forceinline__ void leap_chain_readout(const ChainReadout* row, float* delta,
    ReadoutJournal* journal) {
    leap_skinny_slice<true, true>(row->qkv, row->decay, row->share, row->state, row->header,
        row->out, row->head, row->keys, kMaxWindow, delta, nullptr, 0.0f,
        row->draft, row->right, journal);
}

// Each CTA owns the same slice throughout the chain, including at a virtual
// boundary. Only the final head-wide normalization and live metadata need a
// last-arrival election; no CTA waits for a peer to get scheduled.
template<class Batch>
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(kDecodeThreads) __attribute__((amdgpu_waves_per_eu(6))) leap_verify_chain_kernel(Batch source,
#else
__global__ void __launch_bounds__(kDecodeThreads) __attribute__((amdgpu_waves_per_eu(10))) leap_verify_chain_kernel(Batch source,
#endif
    float* workspace, PackedHead* virtual_heads, const float* qkv, const float* alpha,
    const float* beta, const float* z, const float* norm, float* out,
    int heads, int keys, int channels, int rank, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr, int z_stride = 0) {
    const auto& batch = verify_batch(source);
    const int slot = blockIdx.y, h = blockIdx.x / kDecodeSlices;
    const int slice = blockIdx.x % kDecodeSlices, tid = threadIdx.x;
    const auto pos = chain_position(batch.offers, slot);
    const int row0 = slot + pos.record, inner = heads * kHeadDim;
    const int zs = z_stride ? z_stride : inner;
    auto* live = reinterpret_cast<PackedHead*>(batch.state[slot]) + h;
    const auto initial = live->hdr;
    const auto stride = verify_stride(heads, channels);
    auto record = [&](int row) {
        return reinterpret_cast<VerifyHead*>(workspace + (pos.record + row - 1) * stride) + h;
    };
    out += row0 * inner;
    z += std::size_t(row0) * zs + h * kHeadDim;
    if (initial.magic != kPackMagic || initial.j_count >= kMaxWindow || initial.rank > kMaxRank) {
        if (slice == 0 && tid == 0 && pos.count) record(1)->anchor_count = kMaxWindow;
        if (tid < kDecodeRows) for (int r = 0; r <= pos.count; ++r) {
            const int col = slice * kDecodeRows + tid;
            out[r * inner + h * kHeadDim + col] = __int_as_float(0x7fc00000);
            if (out_q8) {
                auto* blocks = static_cast<LeapQ8Block*>(out_q8) +
                               (std::size_t(row0 + r) * inner + std::size_t(h) * kHeadDim) / 32;
                poison_q8_elem(blocks, col);
            }
        }
        return;
    }
    qkv += row0 * channels;
    alpha += row0 * heads;
    beta += row0 * heads;
    const float* k0 = qkv + (h % keys + keys) * kHeadDim;
    const int m = initial.j_count;
    const bool anchor_boundary = m == kMaxWindow - 1;
    const int recent = min(rank, kMaxWindow);
    __shared__ float right[kMaxRank][kHeadDim];
    __shared__ ReadoutJournal journal;
    __shared__ float delta[kDecodeRows];
    __shared__ ChainReadout readout;
    const auto save_right = [&](const float* k, int count, const ReadoutJournal& journal) {
        if (tid < kHeadDim) for (int i = 0; i < recent; ++i) {
            const int at = count - recent + 1 + i;
            right[i][tid] = at == count ? k[tid] : journal.key(live, at, tid);
        }
        __syncthreads();
    };
    constexpr int entries_per_wave = 2, copies_per_key = kHeadDim / 8;
    const int column = tid % copies_per_key * 8;
    const int first = tid / copies_per_key;
    // One 16-lane segment loads a complete key; its first four lanes
    // also load this slice's aligned delta tile.
    static_assert(entries_per_wave * copies_per_key == 32);
    if (first < m) {
        uint4 key;
        __builtin_memcpy(&key, live->journal[first].k + column, sizeof(key));
        __builtin_memcpy(journal.keys[first] + column, &key, sizeof(key));
        if (column < kDecodeRows) {
            uint4 delta;
            __builtin_memcpy(&delta, live->journal[first].d + slice * kDecodeRows + column, sizeof(delta));
            __builtin_memcpy(journal.deltas[first] + column, &delta, sizeof(delta));
        }
    }
    if (tid < m) journal.gates[tid] = live->decay[tid];
    if (tid < kHeadDim) journal.smooth[tid] = live->smooth[slice][tid];
    auto* state = live;
    const float (*committed_v)[kHeadDim] = nullptr;
    auto header = initial;
    for (int r = 0; r <= pos.count; ++r) {
        auto* draft = r ? record(r) : nullptr;
        const float* k = k0 + r * channels;
        const float* decay = alpha + r * heads;
        const bool boundary = header.j_count == kMaxWindow - 1;
        if (tid == 0) readout = {qkv + r * channels, decay, beta + r * heads, state,
            out + r * inner, committed_v, header, draft ? draft->d : nullptr, h, keys};
        __syncthreads();
        leap_chain_readout(&readout, delta, &journal);
        if (!boundary && r < pos.count) {
            if (tid < kHeadDim) journal.keys[header.j_count][tid] = dev_bits_half(k[tid]);
            if (tid == 0) journal.gates[header.j_count] = decay[h];
        }
        if (draft && slice == 0) {
            if (tid < kHeadDim) draft->k[tid] = k[tid];
            if (tid == 0) { draft->decay = decay[h]; draft->anchor_count = header.j_count; }
        }
        if (boundary && (!r || r < pos.count)) {
            auto* next = r ? virtual_heads + pos.virtual_slot * heads + h : live;
            __syncthreads();
            leap_chain_finish(next, state, k, decay[h], recent, header.rank, delta, journal);
            if (r < pos.count) {
                save_right(k, header.j_count, journal);
                committed_v = right;
                state = next;
                if (tid < kHeadDim) journal.smooth[tid] = next->smooth[slice][tid];
                header = {kPackMagic, 0, static_cast<unsigned>(recent)};
            }
        } else {
            ++header.j_count;
        }
        __syncthreads();
    }

    if (!chain_last(&live->arrivals)) return;
    if (tid == 0) {
        live->arrivals = 0;
        if (anchor_boundary) { live->hdr.j_count = 0; live->hdr.rank = recent; }
        else { live->decay[m] = alpha[h]; live->hdr.j_count = m + 1; }
    }
    if (tid < kHeadDim) {
        if (anchor_boundary) {
            for (int i = 0; i < recent; ++i) {
                const int at = m - recent + 1 + i;
                live->comp_v[i][tid] = at == m ? k0[tid] : dev_half_bits(live->journal[at].k[tid]);
            }
            for (int i = recent; i < kMaxRank; ++i) live->comp_v[i][tid] = 0.0f;
        } else live->journal[m].k[tid] = dev_bits_half(k0[tid]);
    }
    auto* row_q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (std::size_t(row0) * inner + std::size_t(h) * kHeadDim) / 32 : nullptr;
    leap_verify_normalize(out + h * kHeadDim, row_q8, z, norm, inner, pos.count + 1, eps, output_sigmoid, zs);
}

#include "gdn_leap_musa_tail.cuh"

__global__ void __launch_bounds__(kDecodeThreads) leap_verify_keep_sliced_kernel(VerifyBatch batch,
    const float* workspace, unsigned kept, int heads, int channels, int rank,
    std::size_t layer_floats, std::size_t workspace_floats) {
    const int slot = blockIdx.y, tid = threadIdx.x, slice = blockIdx.x % kDecodeSlices;
    const std::size_t layer = blockIdx.z;
    workspace += layer * workspace_floats;
    if (!((kept >> slot) & 1u)) return;
    const int h = blockIdx.x / kDecodeSlices, p = verify_offer_index(batch.offers, slot);
    const float* record = workspace + p * verify_stride(heads, channels);
    const auto* draft = reinterpret_cast<const VerifyHead*>(record) + h;
    const unsigned m = draft->anchor_count;
    if (m >= kMaxWindow) return;
    const bool boundary = m + 1 == kMaxWindow;
    if (!boundary && slice != 0) return;
    if (slice == 0) {
        const float* conv = record + verify_stride(heads, channels) - channels;
        for (int c = h * kDecodeThreads + tid; c < channels; c += heads * kDecodeThreads) {
            float* past = batch.past[slot] + layer * layer_floats + 3 * c;
            past[0] = past[1];
            past[1] = past[2];
            past[2] = conv[c];
        }
    }
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + layer * layer_floats + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    if (header.magic != kPackMagic || header.j_count >= kMaxWindow || header.rank > kMaxRank) return;
    const float dc = draft->decay;
    if (!boundary) {
        if (tid < kHeadDim) {
            ph->journal[m].k[tid] = dev_bits_half(draft->k[tid]);
            ph->journal[m].d[tid] = dev_bits_half(draft->d[tid]);
        }
        if (tid == 0) { ph->decay[m] = dc; ph->hdr.j_count = m + 1; }
        return;
    }
    leap_finish_slice(ph, draft->k, dc, m, rank, header.rank, draft->d + slice * kDecodeRows);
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
    if (tid == 0) ph->arrivals = 0;
    const int recent = min(rank, int(m) + 1);
    if (tid < kHeadDim) {
        for (int r = 0; r < recent; ++r) {
            const int at = int(m) - recent + 1 + r;
            ph->comp_v[r][tid] = at == int(m) ? draft->k[tid] : dev_half_bits(ph->journal[at].k[tid]);
        }
        for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
    }
    if (tid == 0) { ph->hdr.j_count = 0; ph->hdr.rank = recent; }
}

// Only a boundary needs all four slices. Across <=3 kept rows there
// can be at most one; use the deferred prefix to encode it, then have the
// last slice publish the journal entries in original order (including the
// retired prefix bytes, which are part of the serialized PackedHead).
__global__ void __launch_bounds__(kDecodeThreads) leap_chain_keep_kernel(VerifyBatch batch,
    const float* workspace, unsigned kept, int heads, int channels, int rank,
    std::size_t layer_floats, std::size_t workspace_floats) {
    const int slot = blockIdx.y, h = blockIdx.x / kDecodeSlices;
    const int slice = blockIdx.x % kDecodeSlices, tid = threadIdx.x;
    const int count = (kept >> (2 * slot)) & 3u;
    if (!count) return;
    const auto stride = verify_stride(heads, channels);
    const float* record = workspace + blockIdx.z * workspace_floats + chain_position(batch.offers, slot).record * stride;
    const auto* first = reinterpret_cast<const VerifyHead*>(record) + h;
    if (slice == 0) {
        const float* conv = record + stride - channels;
        for (int c = h * kDecodeThreads + tid; c < channels; c += heads * kDecodeThreads) {
            float* past = batch.past[slot] + blockIdx.z * layer_floats + 3 * c;
            VerifyConv carry{past[0], past[1], past[2], nullptr};
            for (int r = 0; r < count; ++r) {
                carry.x0 = carry.x1;
                carry.x1 = carry.x2;
                carry.x2 = conv[r * stride + c];
            }
            carry.publish(past);
        }
    }
    const int base = first->anchor_count;
    if (base >= kMaxWindow) return;
    const bool crosses = base + count >= kMaxWindow;
    if (!crosses && slice != 0) return;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + blockIdx.z * layer_floats) + h;
    const ChainJournal journal{first, stride, base};
    const int recent = min(rank, kMaxWindow);
    if (crosses) {
        constexpr int m = kMaxWindow - 1;
        const auto& draft = journal.at(m);
        leap_finish_slice<true>(ph, draft.k, draft.decay, m, rank, ph->hdr.rank,
            draft.d + slice * kDecodeRows, ph, &journal);
        if (!chain_last(&ph->arrivals)) return;
        if (tid < kHeadDim) {
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                ph->comp_v[r][tid] = at == m ? draft.k[tid] : journal.key(ph, at, tid);
            }
            for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        }
        if (tid == 0) { ph->arrivals = 0; ph->hdr.rank = recent; }
    }
    for (int i = base; i < base + count; ++i) {
        if (i == kMaxWindow - 1) continue;
        const auto& draft = journal.at(i);
        const int m = i % kMaxWindow;
        if (tid < kHeadDim) {
            ph->journal[m].k[tid] = dev_bits_half(draft.k[tid]);
            ph->journal[m].d[tid] = dev_bits_half(draft.d[tid]);
        }
        if (tid == 0) ph->decay[m] = draft.decay;
    }
    if (tid == 0) ph->hdr.j_count = (base + count) % kMaxWindow;
}

__global__ void __launch_bounds__(kStateThreads) leap_verify_keep_kernel(VerifyBatch batch, const float* workspace,
    unsigned kept, int heads, int channels, int window, int rank) {
    const int h = blockIdx.x, slot = blockIdx.y, tid = threadIdx.x;
    if (!((kept >> slot) & 1u)) return;
    const int p = verify_offer_index(batch.offers, slot);
    const float* src = workspace + p * verify_stride(heads, channels);
    const auto* draft = reinterpret_cast<const VerifyHead*>(src) + h;
    // Piggyback conv carry on the same grid, including ordinary journal steps.
    for (int c = h * kStateThreads + tid; c < channels; c += heads * kStateThreads) {
        float* past = batch.past[slot] + 3 * c;
        past[0] = past[1];
        past[1] = past[2];
        past[2] = src[std::size_t(heads) * sizeof(VerifyHead) / sizeof(float) + c];
    }
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + std::size_t(h) * kPackedHeadFloats);
    __shared__ CommitTile tile;
    if (tid == 0) tile.header = ph->hdr;
    __syncthreads();
    const PackedHeadHeader header = tile.header;
    if (header.magic != kPackMagic || header.j_count >= static_cast<unsigned>(window) || header.rank > kMaxRank)
        return;
    const int m = header.j_count;
    const float dc = draft->decay;
    if (m + 1 < window) {
        if (tid < kHeadDim) {
            ph->journal[m].k[tid] = dev_bits_half(draft->k[tid]);
            ph->journal[m].d[tid] = dev_bits_half(draft->d[tid]);
        }
        if (tid == 0) { ph->decay[m] = dc; ph->hdr.j_count = m + 1; }
    } else {
        const int j = tid / kRowLanes, i0 = tid % kRowLanes * kTileKeys;
        float c[kTileKeys];
        load_boundary<true>(ph, c, header.rank, m, j);
        const float d = draft->d[j];
        update_tile(c, draft->k + i0, dc, d);
        leap_commit_recent(ph, c, draft->k, d, dc, m, rank, tile, false);
        if (tid == 0) ph->hdr.j_count = 0;
    }
}

__global__ void __launch_bounds__(kStateThreads) leap_upgrade_from_fp32_kernel(
    const float* __restrict__ src_fp32, float* __restrict__ dst_compact, int target_rank) {
    __shared__ CommitTile tile;
    const int tid = threadIdx.x;
    const float* src = src_fp32 + std::size_t(blockIdx.x) * kFp32HeadFloats + tid * kTileKeys;
    auto* ph = reinterpret_cast<PackedHead*>(dst_compact + std::size_t(blockIdx.x) * kPackedHeadFloats);
    float c[kTileKeys];
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) c[i] = src[i];
    commit_window<false>(ph, c, target_rank, tile);
    if (tid == 0) {
        ph->hdr.magic = kPackMagic;
        ph->hdr.j_count = 0;
    }
    auto* words = reinterpret_cast<std::uint32_t*>(ph);
    for (int i = offsetof(PackedHead, journal) / sizeof(*words) + tid;
         i < int(offsetof(PackedHead, residual_sign) / sizeof(*words)); i += kStateThreads) words[i] = 0;
    if (tid == 0) ph->arrivals = 0;
}

__global__ void __launch_bounds__(kStateThreads) leap_materialize_kernel(
    const float* __restrict__ src_compact, float* __restrict__ dst_fp32) {
    const int tid = threadIdx.x;
    const float* src = src_compact + std::size_t(blockIdx.x) * kPackedHeadFloats;
    float* dst = dst_fp32 + std::size_t(blockIdx.x) * kFp32HeadFloats + tid * kTileKeys;
    const auto* ph = reinterpret_cast<const PackedHead*>(src);
    const PackedHeadHeader header = ph->hdr;
    float c[kTileKeys]{};
    if (header.magic == kPackMagic && header.j_count < kMaxWindow && header.rank <= kMaxRank) {
        load_boundary(ph, c, header.rank, header.j_count, tid / kRowLanes);
    } else if (header.magic == kPackMagic || !zero_slot(src)) {
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) c[i] = __int_as_float(0x7fc00000);
    }
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) dst[i] = c[i];
}

// D(t,s) is the product of alpha[s+1..t]; D(t,-1) includes alpha[0].
// Solve (I + L)d = beta * (V - D(t,-1) K S_in), where
// L[t,s] = beta[t] D(t,s) dot(K[t], K[s]) for s < t. Apply the same
// solved increments to the readout and the carried state. Multiplying
// intervals directly (not dividing prefixes) preserves exact resets.
constexpr int kWyRows = 64;
constexpr int kWyHalf = 32;
constexpr int kWyChunks = 4;
#if defined(__MUSA_BUILD__)
constexpr int kWyValues = 16;
constexpr int kWyThreads = 512;
#else
constexpr int kWyValues = 32;
constexpr int kWyThreads = 256;
#endif
constexpr int kWyRowGroups = kWyValues / 8;
constexpr int kWyGramThreads = 128;
constexpr int kWyPanel = 16;
constexpr int kWyGramPanel = 32;

struct WyChunk {
    // Three 32x32 tiles, indexed by (target half, source half):
    // (0,0), (1,0), (1,1). Target time is contiguous in the solve.
    float2 dots[3][kWyHalf][kWyHalf];
    float prefix[kWyRows];
    float carry[kWyRows];
};

__global__ void __launch_bounds__(kWyGramThreads) leap_wy_coefficients(
    const float* __restrict__ qkv, const float* __restrict__ alpha, const float* __restrict__ beta,
    WyChunk* __restrict__ coeff, int rows, int heads, int keys) {
    constexpr int D = kHeadDim, H = kWyHalf;
    __shared__ union {
        struct { float q[kWyGramPanel][H + 1], k[kWyGramPanel][H + 1], rhs[kWyGramPanel][H + 1]; } gram;
        float decay[kWyRows][H];
    } tile_data;
    __shared__ float alpha_tile[kWyRows];
    const int hk = blockIdx.x, first = blockIdx.y * kWyRows;
    const int tid = threadIdx.x, tile = blockIdx.z;
    const int tbase = tile == 0 ? 0 : H, sbase = tile == 2 ? H : 0;
    const int count = min(rows - first, kWyRows);
    if (tbase >= count || hk >= heads) return;
    const int width = (2 * keys + heads) * D;
    // Each wave accumulates an 8-source x 32-target register tile.
    const int t0 = tid % 8, s0 = (tid % 32) / 8 + (tid / 32) * 8;
    float kk[2][4]{}, qk[2][4]{};
    for (int start = 0; start < D; start += kWyGramPanel) {
        for (int i = tid; i < H * kWyGramPanel; i += kWyGramThreads) {
            const int r = i / kWyGramPanel, x = i % kWyGramPanel;
            const int t = tbase + r, s = sbase + r;
            float qi = 0.0f, ki = 0.0f, ri = 0.0f;
            if (t < count) {
                const auto* src = qkv + std::size_t(first + t) * width + hk * D + start + x;
                qi = src[0];
                ki = src[keys * D];
            }
            if (sbase == tbase) ri = ki;
            else if (s < count)
                ri = qkv[std::size_t(first + s) * width + (keys + hk) * D + start + x];
            tile_data.gram.q[x][r] = qi;
            tile_data.gram.k[x][r] = ki;
            tile_data.gram.rhs[x][r] = ri;
        }
        __syncthreads();
#pragma unroll 4
        for (int x = 0; x < kWyGramPanel; ++x) {
            const float a = tile_data.gram.rhs[x][s0], b = tile_data.gram.rhs[x][s0 + 4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int r = t0 + 8 * t;
                const float v = tile_data.gram.k[x][r], u = tile_data.gram.q[x][r];
                kk[0][t] = fmaf(a, v, kk[0][t]);
                kk[1][t] = fmaf(b, v, kk[1][t]);
                qk[0][t] = fmaf(a, u, qk[0][t]);
                qk[1][t] = fmaf(b, u, qk[1][t]);
            }
        }
        __syncthreads();
    }
    // GQA repeats Q and K across several value heads. Apply each head's
    // gates to the shared dot products instead of recomputing its Gram tile.
    for (int h = hk; h < heads; h += keys) {
        auto& w = coeff[blockIdx.y * heads + h];
        if (tid < count) alpha_tile[tid] = alpha[(first + tid) * heads + h];
        __syncthreads();
        if (tid < H && tbase + tid < count) {
            const int tr = tbase + tid;
            float d = 1.0f;
            for (int sr = tr; sr >= 0; --sr) {
                if (sr >= sbase) tile_data.decay[sr][tid] = d;
                if (tile != 1 && tr == count - 1) w.carry[sr] = d;
                d *= alpha_tile[sr];
            }
            if (tile != 1) w.prefix[tr] = d;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int tr = tbase + t0 + 8 * t;
            if (tr >= count) break;
            const float b = beta[(first + tr) * heads + h];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int sr = sbase + s0 + 4 * j;
                if (sr > tr) continue;
                const float d = tile_data.decay[sr][tr - tbase];
                w.dots[tile][sr - sbase][tr - tbase] = {
                    sr == tr ? 0.0f : kk[j][t] * (b * d), qk[j][t] * d};
            }
        }
        __syncthreads();
    }
}

union WyTile {
    struct {
        float q[kWyPanel][kWyRows], k[kWyPanel][kWyRows];
    } project;
    float2 solve[kWyHalf][kWyHalf];
    float carry[kWyHalf][kWyRows];
#if defined(__MUSA_BUILD__)
    uint8_t imma_b[kWyRows][kHeadDim];   // 64 x 128 = 8192 B (exact overlap with WyTile!)
    uint8_t imma_kt[kHeadDim][kWyRows];  // 128 x 64 = 8192 B (exact overlap with WyTile!)
#endif
};

#if defined(__MUSA_BUILD__)
static_assert(sizeof(WyTile) == 8192, "WyTile must remain <= 8 KiB on MUSA");

struct MusaWyImmaSmem {
    uint8_t a_u8[kWyValues][kHeadDim]; // 16 x 128 = 2048 B
    float a_sc[kWyValues];             // 64 B
    uint32_t a_sum[kWyValues];         // 64 B
    float b_sc[kHeadDim];              // 512 B
    uint32_t b_sum[kHeadDim];          // 512 B
};
static_assert(sizeof(WyTile) + kWyValues * kHeadDim * sizeof(float) +
              kWyValues * kWyRows * sizeof(float) + sizeof(MusaWyImmaSmem) + 128 <= 24576,
              "Wave D MUSA leap_wy_state SMEM must stay <= 24 KiB!");
#endif

// The same wave owns its four value rows in both half-chunks, so the
// inter-half dependency is also a wave shuffle, not an LDS round-trip.
template <bool Full, bool LoadHalf = false, bool StoreHalf = false>
__global__ void __launch_bounds__(kWyThreads) leap_wy_state(
    const float* __restrict__ qkv, const float* __restrict__ beta, const WyChunk* __restrict__ coeff,
    float* __restrict__ fp32, float* __restrict__ out, int rows, int heads, int keys,
    float* __restrict__ raw_fp16 = nullptr) {
    constexpr int C = kWyRows, H = kWyHalf, D = kHeadDim, V = kWyValues, P = kWyPanel;
    constexpr int Waves = kWyThreads / H;
    constexpr int VperW = V / Waves;
    static_assert(V % Waves == 0, "kWyValues must be divisible by kWyThreads / kWyHalf");
    __shared__ WyTile tile;
    __shared__ float state[V][D], delta[V][C];
#if defined(__MUSA_BUILD__)
    __shared__ float s_bcast[2][Waves][VperW];
    __shared__ MusaWyImmaSmem imma_sm;
    static_assert(V == 16 && C == 64 && D == 128 && kWyThreads == 512 && VperW == 1,
                  "Wave D MUSA IMMA leap_wy_state expects V=16, C=64, D=128, threads=512");
#endif
    const int tid = threadIdx.x, lane = tid % H, wave = tid / H;
    const int h = blockIdx.x, first_j = blockIdx.y * V, hk = h % keys;
    const int width = (2 * keys + heads) * D, inner = heads * D;
    float* dst = fp32 + (std::size_t(h) * D + first_j) * D;
    if constexpr (LoadHalf) {
        const __half* hsrc = reinterpret_cast<const __half*>(raw_fp16) + (std::size_t(h) * D + first_j) * D;
        for (int i = tid; i < V * D; i += kWyThreads) state[i / D][(i % D) ^ (i / D)] = __half2float(hsrc[i]);
    } else {
        for (int i = tid; i < V * D; i += kWyThreads) state[i / D][(i % D) ^ (i / D)] = dst[i];
    }
    __syncthreads();
    for (int first = 0; first < rows; first += C) {
        const int count = Full ? C : min(rows - first, C);
        const bool second = count > H;
        const auto& w = coeff[(first / C) * heads + h];
        float d[2][VperW]{}, o[2][VperW]{};
#if defined(__MUSA_BUILD__)
        // Wave D: <=24 KiB SMEM UINT8 IMMA projection (state[16x128] @ K^T and @ Q^T)
        {
            const int hw_wave = tid >> 7; // 0..3 (4 hardware 128-lane waves)
            const int hw_lane = tid & 127;
            const int a_r16 = (hw_lane >> 2) & 15;
            const int a_k4 = hw_lane & 3;
            const int b_c8 = (hw_lane >> 2) & 7;
            const int b_k4 = hw_lane & 3;
            const int out_j = hw_lane >> 3;
            const int out_c8 = hw_lane & 7;

            // 1. Quantize state[16][128] once -> imma_sm.a_u8[16][128] (512 threads = 16 rows x 32 thr/row)
            {
                const int r = tid >> 5;
                const int l32 = tid & 31;
                float rv[4];
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = state[r][(l32 * 4 + i) ^ r];
                    rv[i] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
                tile.carry[r][l32] = amax;
                __syncthreads();

                float ramax = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) ramax = fmaxf(ramax, tile.carry[r][i]);
                const float sc = (ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (sc > 0.0f) ? (127.0f / ramax) : 0.0f;
                uint32_t lsum = 0u;
                if (sc > 0.0f) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int q = __float2int_rn(rv[i] * inv);
                        q = max(-127, min(127, q));
                        const uint8_t u = uint8_t(q + 128);
                        imma_sm.a_u8[r][l32 * 4 + i] = u;
                        lsum += uint32_t(u);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) imma_sm.a_u8[r][l32 * 4 + i] = 128u;
                    lsum = 4u * 128u;
                }
                tile.carry[16 + r][l32] = float(lsum);
                __syncthreads();
                if (l32 == 0) {
                    uint32_t tot = 0u;
#pragma unroll
                    for (int i = 0; i < 32; ++i) tot += uint32_t(tile.carry[16 + r][i]);
                    imma_sm.a_sc[r] = sc;
                    imma_sm.a_sum[r] = tot;
                }
                __syncthreads();
            }

            // 2. pass 0: state @ K^T -> d; pass 1: state @ Q^T -> o
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int t = tid >> 3; // 0..63
                const int l8 = tid & 7; // 0..7 (16 elems/thr)
                float rv[16];
                float amax = 0.0f;
                if (t < count) {
                    const float* src = qkv + std::size_t(first + t) * width +
                                       ((pass == 0 ? keys : 0) + hk) * D + l8 * 16;
#pragma unroll
                    for (int v4 = 0; v4 < 4; ++v4) {
                        const float4 f4 = *reinterpret_cast<const float4*>(src + v4 * 4);
                        rv[v4 * 4 + 0] = f4.x; rv[v4 * 4 + 1] = f4.y;
                        rv[v4 * 4 + 2] = f4.z; rv[v4 * 4 + 3] = f4.w;
                        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f4.z), fabsf(f4.w))));
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) rv[i] = 0.0f;
                }
                delta[t >> 2][(t & 3) * 8 + l8] = amax;
                __syncthreads();

                float ramax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) ramax = fmaxf(ramax, delta[t >> 2][(t & 3) * 8 + i]);
                const float sc = (ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (sc > 0.0f) ? (127.0f / ramax) : 0.0f;
                uint32_t lsum = 0u;
                if (sc > 0.0f) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        int q = __float2int_rn(rv[i] * inv);
                        q = max(-127, min(127, q));
                        const uint8_t u = uint8_t(q + 128);
                        tile.imma_b[t][l8 * 16 + i] = u;
                        lsum += uint32_t(u);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) tile.imma_b[t][l8 * 16 + i] = 128u;
                    lsum = 16u * 128u;
                }
                delta[t >> 2][32 + (t & 3) * 8 + l8] = float(lsum);
                __syncthreads();
                if (l8 == 0) {
                    uint32_t tot = 0u;
#pragma unroll
                    for (int i = 0; i < 8; ++i) tot += uint32_t(delta[t >> 2][32 + (t & 3) * 8 + i]);
                    imma_sm.b_sc[t] = sc;
                    imma_sm.b_sum[t] = tot;
                }
                __syncthreads();

                int32_t acc0 = 0, acc1 = 0;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    int32_t av = *reinterpret_cast<const int32_t*>(&imma_sm.a_u8[a_r16][ks * 16 + a_k4 * 4]);
                    int32_t bv0 = *reinterpret_cast<const int32_t*>(&tile.imma_b[hw_wave * 16 + 0 + b_c8][ks * 16 + b_k4 * 4]);
                    int32_t bv1 = *reinterpret_cast<const int32_t*>(&tile.imma_b[hw_wave * 16 + 8 + b_c8][ks * 16 + b_k4 * 4]);
                    __musa_imma_m16n8k16_mma(&acc0, &av, &bv0, &acc0, 0, 0, 0, false, 0, 1);
                    __musa_imma_m16n8k16_mma(&acc1, &av, &bv1, &acc1, 0, 0, 0, false, 0, 1);
                }
                const int t0 = hw_wave * 16 + out_c8;
                const int t1 = t0 + 8;
                constexpr uint32_t kBiasD = uint32_t(D) * 16384u;
                const int32_t sd0 = int32_t(uint32_t(acc0) - ((imma_sm.a_sum[out_j] + imma_sm.b_sum[t0]) << 7) + kBiasD);
                const int32_t sd1 = int32_t(uint32_t(acc1) - ((imma_sm.a_sum[out_j] + imma_sm.b_sum[t1]) << 7) + kBiasD);
                delta[out_j][t0] = float(sd0) * (imma_sm.a_sc[out_j] * imma_sm.b_sc[t0]);
                delta[out_j][t1] = float(sd1) * (imma_sm.a_sc[out_j] * imma_sm.b_sc[t1]);
                __syncthreads();

                if (pass == 0) {
                    d[0][0] = delta[wave][lane];
                    d[1][0] = second ? delta[wave][H + lane] : 0.0f;
                } else {
                    o[0][0] = delta[wave][lane];
                    o[1][0] = second ? delta[wave][H + lane] : 0.0f;
                }
                __syncthreads();
            }
        }
#else
        for (int start = 0; start < D; start += P) {
            for (int i = tid; i < (second ? C : H) * P; i += kWyThreads) {
                const int t = i / P, x = i % P;
                float q = 0.0f, k = 0.0f;
                if (t < count) {
                    const auto* src = qkv + std::size_t(first + t) * width + hk * D + start + x;
                    q = src[0];
                    k = src[keys * D];
                }
                tile.project.q[x][t ^ (x * 2)] = q;
                tile.project.k[x][t ^ (x * 2)] = k;
            }
            __syncthreads();
#pragma unroll 4
            for (int x = 0; x < P; ++x) {
                const int t = lane ^ (x * 2);
                const float k0 = tile.project.k[x][t], q0 = tile.project.q[x][t];
                const float k1 = second ? tile.project.k[x][H + t] : 0.0f;
                const float q1 = second ? tile.project.q[x][H + t] : 0.0f;
#pragma unroll
                for (int v = 0; v < VperW; ++v) {
                    const int j = wave * VperW + v;
                    const float f = state[j][(start + x) ^ j];
                    d[0][v] = fmaf(f, k0, d[0][v]);
                    o[0][v] = fmaf(f, q0, o[0][v]);
                    if (second) {
                        d[1][v] = fmaf(f, k1, d[1][v]);
                        o[1][v] = fmaf(f, q1, o[1][v]);
                    }
                }
            }
            __syncthreads();
        }
#endif
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = half * H + lane;
            if (r >= count) continue;
            const float* v = qkv + std::size_t(first + r) * width + 2 * keys * D + h * D + first_j + wave * VperW;
            const float p = w.prefix[r], b = beta[(first + r) * heads + h];
#pragma unroll
            for (int j = 0; j < VperW; ++j) {
                d[half][j] = (v[j] - p * d[half][j]) * b;
                o[half][j] *= p;
            }
        }
        auto solve = [&](auto tile_id) {
            constexpr int stripe = decltype(tile_id)::value, target = stripe != 0, source = stripe == 2;
            for (int i = tid; i < H * H; i += kWyThreads) {
                const int s = i / H, t = i % H;
                tile.solve[s][t] = s + source * H <= t + target * H && t + target * H < count
                    ? w.dots[stripe][s][t] : float2{0.0f, 0.0f};
            }
#if defined(__MUSA_BUILD__)
            // For stripe==1 (target=1, source=0), d[0] is completely fixed: stage once in unused delta[][]
            // to eliminate all slow MUSA __shfl calls and per-step barriers in the inner loop.
            // #pragma unroll 1 prevents mp_21 register explosion/local spill at kWyThreads=512 (68 regs, 0B spill).
            if constexpr (stripe == 1) {
#pragma unroll
                for (int v = 0; v < VperW; ++v) delta[wave * VperW + v][lane] = d[0][v];
            }
            __syncthreads();
            const int end = min(count - source * H, H);
            if constexpr (stripe == 1) {
#pragma unroll 1
                for (int s = 0; s < end; ++s) {
                    const auto a = tile.solve[s][lane];
#pragma unroll
                    for (int v = 0; v < VperW; ++v) {
                        const float ds = delta[wave * VperW + v][s];
                        d[target][v] = fmaf(-a.x, ds, d[target][v]);
                        o[target][v] = fmaf(a.y, ds, o[target][v]);
                    }
                }
            } else {
                // Triangular stripes (0 and 2): double-buffered s_bcast[s & 1] avoids MUSA software __shfl
                // with only one __syncthreads() per step and zero read/write hazards across consecutive steps.
#pragma unroll 1
                for (int s = 0; s < end; ++s) {
                    const auto a = tile.solve[s][lane];
                    const int slot = s & 1;
                    if (lane == s) {
#pragma unroll
                        for (int v = 0; v < VperW; ++v) s_bcast[slot][wave][v] = d[source][v];
                    }
                    __syncthreads();
#pragma unroll
                    for (int v = 0; v < VperW; ++v) {
                        const float ds = s_bcast[slot][wave][v];
                        d[target][v] = fmaf(-a.x, ds, d[target][v]);
                        o[target][v] = fmaf(a.y, ds, o[target][v]);
                    }
                }
            }
            __syncthreads();
#else
            __syncthreads();
            const int end = min(count - source * H, H);
            for (int s = 0; s < end; ++s) {
                const auto a = tile.solve[s][lane];
#pragma unroll
                for (int v = 0; v < VperW; ++v) {
                    const float ds = __shfl(d[source][v], s, H);
                    d[target][v] = fmaf(-a.x, ds, d[target][v]);
                    o[target][v] = fmaf(a.y, ds, o[target][v]);
                }
            }
            __syncthreads();
#endif
        };
        solve(std::integral_constant<int, 0>{});
        if (second) {
            solve(std::integral_constant<int, 1>{});
            solve(std::integral_constant<int, 2>{});
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = half * H + lane;
            if (r >= count) continue;
            const float g = w.carry[r];
#pragma unroll
            for (int v = 0; v < VperW; ++v) {
                const int j = wave * VperW + v;
                delta[j][r ^ j] = g * d[half][v];
                out[std::size_t(first + r) * inner + h * D + first_j + j] = o[half][v];
            }
        }
        __syncthreads();
        // S_out = prefix(last) * S_in + K^T (D(last,t) * d).
        const float past = w.prefix[count - 1];
#if defined(__MUSA_BUILD__)
        // Wave D: <=24 KiB SMEM UINT8 IMMA state update: state[16x128] = past * state + delta[16x64] @ K[64x128]
        {
            // 1. Quantize delta[16][64] -> imma_sm.a_u8[16][64] (512 threads = 16 rows x 32 thr/row, 2 elems/thr)
            {
                const int r = tid >> 5;
                const int l32 = tid & 31;
                const int c0 = l32 * 2;
                const int c1 = c0 + 1;
                const float v0 = (c0 < count) ? delta[r][c0 ^ r] : 0.0f;
                const float v1 = (c1 < count) ? delta[r][c1 ^ r] : 0.0f;
                tile.carry[r][l32] = fmaxf(fabsf(v0), fabsf(v1));
                __syncthreads();

                float ramax = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) ramax = fmaxf(ramax, tile.carry[r][i]);
                const float sc = (ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (sc > 0.0f) ? (127.0f / ramax) : 0.0f;
                uint8_t u0 = 128u, u1 = 128u;
                if (sc > 0.0f) {
                    int q0 = __float2int_rn(v0 * inv);
                    int q1 = __float2int_rn(v1 * inv);
                    q0 = max(-127, min(127, q0));
                    q1 = max(-127, min(127, q1));
                    u0 = uint8_t(q0 + 128);
                    u1 = uint8_t(q1 + 128);
                }
                imma_sm.a_u8[r][c0] = u0;
                imma_sm.a_u8[r][c1] = u1;
                tile.carry[16 + r][l32] = float(uint32_t(u0) + uint32_t(u1));
                __syncthreads();
                if (l32 == 0) {
                    uint32_t tot = 0u;
#pragma unroll
                    for (int i = 0; i < 32; ++i) tot += uint32_t(tile.carry[16 + r][i]);
                    imma_sm.a_sc[r] = sc;
                    imma_sm.a_sum[r] = tot;
                }
                __syncthreads();
            }

            // 2. Coalesced load & transpose-quantize K[64][128] -> tile.imma_kt[128][64]
            //    (512 threads = 4 time-groups x 128 contiguous D-cols; reuses freed delta[16][64] as 4 KiB scratch!)
            {
                const int t_grp = tid >> 7;  // 0..3
                const int d_col = tid & 127; // 0..127 (128-wide coalesced global loads!)
                float rv[16];
                float amax = 0.0f;
                const std::size_t k_col_off = std::size_t(keys + hk) * D + d_col;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int t = t_grp * 16 + i;
                    const float v = (t < count) ? qkv[std::size_t(first + t) * width + k_col_off] : 0.0f;
                    rv[i] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
                float* d_flat = &delta[0][0];
                d_flat[t_grp * 128 + d_col] = amax;
                __syncthreads();

                float camax = fmaxf(fmaxf(d_flat[0 * 128 + d_col], d_flat[1 * 128 + d_col]),
                                    fmaxf(d_flat[2 * 128 + d_col], d_flat[3 * 128 + d_col]));
                const float sc = (camax > 0.0f) ? (camax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (sc > 0.0f) ? (127.0f / camax) : 0.0f;
                uint32_t lsum = 0u;
                if (sc > 0.0f) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        int q = __float2int_rn(rv[i] * inv);
                        q = max(-127, min(127, q));
                        const uint8_t u = uint8_t(q + 128);
                        tile.imma_kt[d_col][t_grp * 16 + i] = u;
                        lsum += uint32_t(u);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) tile.imma_kt[d_col][t_grp * 16 + i] = 128u;
                    lsum = 16u * 128u;
                }
                d_flat[512 + t_grp * 128 + d_col] = float(lsum);
                __syncthreads();
                if (t_grp == 0) {
                    const uint32_t tot = uint32_t(d_flat[512 + 0 * 128 + d_col]) +
                                         uint32_t(d_flat[512 + 1 * 128 + d_col]) +
                                         uint32_t(d_flat[512 + 2 * 128 + d_col]) +
                                         uint32_t(d_flat[512 + 3 * 128 + d_col]);
                    imma_sm.b_sc[d_col] = sc;
                    imma_sm.b_sum[d_col] = tot;
                }
                __syncthreads();
            }

            // 3. 4-wave IMMA update: 16x64 @ 128x64^T -> 16x128 (4 int32 accs/wave, 16 IMMA ops/wave!)
            const int hw_wave = tid >> 7;
            const int hw_lane = tid & 127;
            const int a_r16 = (hw_lane >> 2) & 15;
            const int a_k4 = hw_lane & 3;
            const int b_c8 = (hw_lane >> 2) & 7;
            const int b_k4 = hw_lane & 3;
            const int out_j = hw_lane >> 3;
            const int out_c8 = hw_lane & 7;

            int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int32_t av = *reinterpret_cast<const int32_t*>(&imma_sm.a_u8[a_r16][ks * 16 + a_k4 * 4]);
#pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int32_t bv = *reinterpret_cast<const int32_t*>(
                        &tile.imma_kt[hw_wave * 32 + nb * 8 + b_c8][ks * 16 + b_k4 * 4]);
                    __musa_imma_m16n8k16_mma(&acc[nb], &av, &bv, &acc[nb], 0, 0, 0, false, 0, 1);
                }
            }
            constexpr uint32_t kBiasC = uint32_t(C) * 16384u;
            const float a_sc_j = imma_sm.a_sc[out_j];
            const uint32_t a_sum_j = imma_sm.a_sum[out_j];
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                const int d_col = hw_wave * 32 + nb * 8 + out_c8;
                const int32_t sd = int32_t(uint32_t(acc[nb]) - ((a_sum_j + imma_sm.b_sum[d_col]) << 7) + kBiasC);
                const float upd = float(sd) * (a_sc_j * imma_sm.b_sc[d_col]);
                state[out_j][d_col ^ out_j] = fmaf(past, state[out_j][d_col ^ out_j], upd);
            }
            __syncthreads();
        }
#else
        const int x0 = tid % 8 + (wave / kWyRowGroups) * 32;
        const int j0 = (lane / 8) + (wave % kWyRowGroups) * 8;
        for (int start = 0; start < D; start += C) {
            float f[2][4];
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                f[0][x] = past * state[j0][(start + x0 + x * 8) ^ j0];
                f[1][x] = past * state[j0 + 4][(start + x0 + x * 8) ^ (j0 + 4)];
            }
            for (int half = 0; half * H < count; ++half) {
                const int limit = min(count - half * H, H);
                for (int i = tid; i < limit * C; i += kWyThreads) {
                    const int t = i / C, x = i % C;
                    tile.carry[t][x] = qkv[std::size_t(first + half * H + t) * width + (keys + hk) * D + start + x];
                }
                __syncthreads();
#pragma unroll 4
                for (int t = 0; t < limit; ++t) {
                    const int r = half * H + t;
                    const float a = delta[j0][r ^ j0], b = delta[j0 + 4][r ^ (j0 + 4)];
#pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        const float k = tile.carry[t][x0 + x * 8];
                        f[0][x] = fmaf(a, k, f[0][x]);
                        f[1][x] = fmaf(b, k, f[1][x]);
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                state[j0][(start + x0 + x * 8) ^ j0] = f[0][x];
                state[j0 + 4][(start + x0 + x * 8) ^ (j0 + 4)] = f[1][x];
            }
            __syncthreads();
        }
#endif
    }
    if constexpr (StoreHalf) {
        __half* hdst = reinterpret_cast<__half*>(raw_fp16) + (std::size_t(h) * D + first_j) * D;
        for (int i = tid; i < V * D; i += kWyThreads) hdst[i] = __float2half_rn(state[i / D][(i % D) ^ (i / D)]);
    } else {
        for (int i = tid; i < V * D; i += kWyThreads) dst[i] = state[i / D][(i % D) ^ (i / D)];
    }
}

// Persistent one-layer FP32 state and fixed-size WY coefficient scratch, guarded by a
// trivially-initialized atomic spinlock (Chesterton fence #4: zero std::mutex).
std::atomic<bool> g_fp32_scratch_lock{false};
std::atomic<std::uintptr_t> g_fp32_scratch_owner{0};
