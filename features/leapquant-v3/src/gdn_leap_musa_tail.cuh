#if defined(__MUSA_BUILD__)
// MUSA mp_21 zero-fence two-phase V2 chain verify: eliminates 2x __threadfence() + atomic
// arrival barrier in chain_last() per head.
template<class Batch>
__global__ void __launch_bounds__(kDecodeThreads) leap_verify_chain_slice_musa_kernel(Batch source,
    float* workspace, PackedHead* virtual_heads, const float* qkv, const float* alpha,
    const float* beta, float* out, int heads, int keys, int channels, int rank,
    void* __restrict__ out_q8 = nullptr) {
    const auto& batch = verify_batch(source);
    const int slot = blockIdx.y, h = blockIdx.x / kDecodeSlices;
    const int slice = blockIdx.x % kDecodeSlices, tid = threadIdx.x;
    const auto pos = chain_position(batch.offers, slot);
    const int row0 = slot + pos.record, inner = heads * kHeadDim;
    auto* live = reinterpret_cast<PackedHead*>(batch.state[slot]) + h;
    const auto initial = live->hdr;
    const auto stride = verify_stride(heads, channels);
    auto record = [&](int row) {
        return reinterpret_cast<VerifyHead*>(workspace + (pos.record + row - 1) * stride) + h;
    };
    out += row0 * inner;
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
    const int recent = min(rank, kMaxWindow);
    __shared__ float right[kMaxRank][kHeadDim];
    __shared__ ReadoutJournal journal;
    __shared__ float delta[kDecodeRows];
    __shared__ ChainReadout readout;
    const auto save_right = [&](const float* k, int count, const ReadoutJournal& jnl) {
        if (tid < kHeadDim) for (int i = 0; i < recent; ++i) {
            const int at = count - recent + 1 + i;
            right[i][tid] = at == count ? k[tid] : jnl.key(live, at, tid);
        }
        __syncthreads();
    };
    constexpr int copies_per_key = kHeadDim / 8;
    const int column = tid % copies_per_key * 8;
    const int first = tid / copies_per_key;
    if (first < m) {
        uint4 key;
        __builtin_memcpy(&key, live->journal[first].k + column, sizeof(key));
        __builtin_memcpy(journal.keys[first] + column, &key, sizeof(key));
        if (column < kDecodeRows) {
            uint4 d4;
            __builtin_memcpy(&d4, live->journal[first].d + slice * kDecodeRows + column, sizeof(d4));
            __builtin_memcpy(journal.deltas[first] + column, &d4, sizeof(d4));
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
}

template<class Batch>
__global__ void __launch_bounds__(kDecodeThreads) leap_verify_chain_finish_musa_kernel(Batch source,
    const float* qkv, const float* alpha, const float* z, const float* norm,
    float* out, int heads, int keys, int channels, int rank, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr, int z_stride = 0) {
    const auto& batch = verify_batch(source);
    const int slot = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    const auto pos = chain_position(batch.offers, slot);
    const int row0 = slot + pos.record, inner = heads * kHeadDim;
    const int zs = z_stride ? z_stride : inner;
    auto* live = reinterpret_cast<PackedHead*>(batch.state[slot]) + h;
    const auto initial = live->hdr;
    if (initial.magic != kPackMagic || initial.j_count >= kMaxWindow || initial.rank > kMaxRank) return;
    const float* k0 = qkv + row0 * channels + (h % keys + keys) * kHeadDim;
    const int m = initial.j_count;
    const bool anchor_boundary = m == kMaxWindow - 1;
    const int recent = min(rank, kMaxWindow);
    if (tid == 0) {
        if (anchor_boundary) { live->hdr.j_count = 0; live->hdr.rank = recent; }
        else { live->decay[m] = alpha[row0 * heads + h]; live->hdr.j_count = m + 1; }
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
    leap_verify_normalize(out + row0 * inner + h * kHeadDim, row_q8,
                          z + std::size_t(row0) * zs + h * kHeadDim, norm, inner, pos.count + 1, eps, output_sigmoid, zs);
}

__global__ void __launch_bounds__(kDecodeThreads) leap_verify_keep_sliced_slice_musa_kernel(VerifyBatch batch,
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
}

__global__ void __launch_bounds__(kHeadDim) leap_verify_keep_sliced_finish_musa_kernel(VerifyBatch batch,
    const float* workspace, unsigned kept, int heads, int channels, int rank,
    std::size_t layer_floats, std::size_t workspace_floats) {
    const int slot = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    const std::size_t layer = blockIdx.z;
    workspace += layer * workspace_floats;
    if (!((kept >> slot) & 1u)) return;
    const int p = verify_offer_index(batch.offers, slot);
    const float* record = workspace + p * verify_stride(heads, channels);
    const auto* draft = reinterpret_cast<const VerifyHead*>(record) + h;
    const unsigned m = draft->anchor_count;
    if (m + 1 != kMaxWindow) return;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + layer * layer_floats + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    if (header.magic != kPackMagic || header.j_count >= kMaxWindow || header.rank > kMaxRank) return;
    const int recent = min(rank, int(m) + 1);
    for (int r = 0; r < recent; ++r) {
        const int at = int(m) - recent + 1 + r;
        ph->comp_v[r][tid] = at == int(m) ? draft->k[tid] : dev_half_bits(ph->journal[at].k[tid]);
    }
    for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
    if (tid == 0) { ph->hdr.j_count = 0; ph->hdr.rank = recent; }
}

__global__ void __launch_bounds__(kDecodeThreads) leap_chain_keep_slice_musa_kernel(VerifyBatch batch,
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
    if (crosses) {
        constexpr int m = kMaxWindow - 1;
        const auto& draft = journal.at(m);
        leap_finish_slice<true>(ph, draft.k, draft.decay, m, rank, ph->hdr.rank,
            draft.d + slice * kDecodeRows, ph, &journal);
        return;
    }
    for (int i = base; i < base + count; ++i) {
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

__global__ void __launch_bounds__(kHeadDim) leap_chain_keep_finish_musa_kernel(VerifyBatch batch,
    const float* workspace, unsigned kept, int heads, int channels, int rank,
    std::size_t layer_floats, std::size_t workspace_floats) {
    const int slot = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    const int count = (kept >> (2 * slot)) & 3u;
    if (!count) return;
    const auto stride = verify_stride(heads, channels);
    const float* record = workspace + blockIdx.z * workspace_floats + chain_position(batch.offers, slot).record * stride;
    const auto* first = reinterpret_cast<const VerifyHead*>(record) + h;
    const int base = first->anchor_count;
    if (base >= kMaxWindow || base + count < kMaxWindow) return;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + blockIdx.z * layer_floats) + h;
    const ChainJournal journal{first, stride, base};
    const int recent = min(rank, kMaxWindow);
    constexpr int m = kMaxWindow - 1;
    const auto& bd = journal.at(m);
    for (int r = 0; r < recent; ++r) {
        const int at = m - recent + 1 + r;
        ph->comp_v[r][tid] = at == m ? bd.k[tid] : journal.key(ph, at, tid);
    }
    for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
    __syncthreads();
    for (int i = base; i < base + count; ++i) {
        if (i == kMaxWindow - 1) continue;
        const auto& draft = journal.at(i);
        const int j = i % kMaxWindow;
        ph->journal[j].k[tid] = dev_bits_half(draft.k[tid]);
        ph->journal[j].d[tid] = dev_bits_half(draft.d[tid]);
        if (tid == 0) ph->decay[j] = draft.decay;
    }
    if (tid == 0) {
        ph->hdr.rank = recent;
        ph->hdr.j_count = (base + count) % kMaxWindow;
    }
}
#endif
