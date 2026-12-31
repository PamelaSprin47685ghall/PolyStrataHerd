#if defined(__MUSA_BUILD__)

// Wave J4: Zero-LMEM 32x512T skinny multi-row GDN window kernel on MUSA (rows in 2..8):
//   - Replaces 132 B/thread LMEM + 22 KiB SMEM leap_gdn_state_kernel AND leap_q4_out_sigmoid_quant_kernel!
//   - Uses exact same skinny PackedHead recurrence as rows==1 decode, fuses RMSNorm + o_norm + sigmoid + out_q8,
//     and performs 512T vectorized uint4 PackedHead snapshot copies on snap_bits.
__global__ void __launch_bounds__(512) leap_q4_gdn_window_head32_512_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state,
    float* __restrict__ out,
    int k_heads,
    int v_heads,
    int rows,
    int window,
    int rank,
    const float* __restrict__ qkv_gate,
    int conv_dim,
    const float* __restrict__ o_norm,
    float eps,
    bool output_sigmoid,
    void* __restrict__ out_q8,
    float* __restrict__ snap_state,
    std::size_t stride,
    unsigned snaps) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim) + d_inner;

    float* slot = state + std::size_t(h) * kPackedHeadFloats;
    auto* ph = reinterpret_cast<PackedHead*>(slot);
    const PackedHeadHeader init_hdr = ph->hdr;
    const bool ready = (init_hdr.magic == kPackMagic &&
                        init_hdr.j_count < static_cast<unsigned>(window) &&
                        init_hdr.rank <= kMaxRank);
    if (!ready) {
        if (tid < kHeadDim) {
            for (int t = 0; t < rows; ++t) {
                const std::size_t at = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
                out[at + tid] = __int_as_float(0x7fc00000);
                if (out_q8) {
                    poison_q8_elem(static_cast<LeapQ8Block*>(out_q8) + at / 32, tid);
                }
            }
        }
        return;
    }

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_decay_suffix[kMaxWindow];
    __shared__ float s_factor_k[kMaxRank + kMaxWindow - 1];
    __shared__ float s_factor_q[kMaxRank + kMaxWindow - 1];
    __shared__ float s_kq_sum;
    alignas(16) __shared__ float s_q_key[2][kHeadDim];
    alignas(16) __shared__ float s_k_key[2][kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_bdelta[2][kDecodeRows];
    __shared__ float s_gain[kMaxRank];
    __shared__ float s_inv[2][kHeadDim];
    __shared__ float s_smooth_part[2][kGroupDim][kRowLanes][9];
    __shared__ float s_warp[16];

    const int sub = tid >> 8;
    const int ltid = tid & 255;
    const int g = ltid & 7;
    const int row = ltid >> 3;
    const int i0 = g * kTileKeys;
    const int subwarp = ltid >> 5;
    const int lane32 = ltid & 31;

    int m = int(init_hdr.j_count);
    int old_rank = int(init_hdr.rank);

    for (int t = 0; t < rows; ++t) {
        const float* qkv_t = qkv + std::size_t(t) * row_n;
        if (tid < kHeadDim) {
            s_q[tid] = qkv_t[hk * kHeadDim + tid];
        } else if (tid < 2 * kHeadDim) {
            s_k[tid - kHeadDim] = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
        }

        const bool boundary = (m + 1 == window);
        const float dc = decay[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = share[std::size_t(t) * std::size_t(v_heads) + h];
        const int recent = min(rank, m + 1);

        if (tid == 0) {
            float acc_d = 1.0f;
            s_decay_suffix[m] = 1.0f;
            for (int i = m - 1; i >= 0; --i) {
                acc_d *= ph->decay[i];
                s_decay_suffix[i] = acc_d;
            }
        }
        if (boundary && tid < recent) {
            const int at = m - recent + 1 + tid;
            float w = (at == m) ? 1.0f : dc;
            for (int i = at + 1; i < m; ++i) w *= ph->decay[i];
            s_gain[tid] = w;
        }
        __syncthreads();

        float fk = 0.0f, fq = 0.0f;
        if (sub == 0 && row < old_rank + m) {
            if (row < old_rank) {
                const float* rhs = ph->comp_v[row] + i0;
#pragma unroll
                for (int i = 0; i < kTileKeys; ++i) {
                    fk = fmaf(rhs[i], s_k[i0 + i], fk);
                    fq = fmaf(rhs[i], s_q[i0 + i], fq);
                }
            } else {
                const auto* rhs = ph->journal[row - old_rank].k;
                uint4 v[2];
                __builtin_memcpy(v, rhs + i0, sizeof(v));
                const std::uint32_t pair[] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
                for (int i = 0; i < kTileKeys; ++i) {
                    const float val = dev_half_bits(std::uint16_t(pair[i / 2] >> (16 * (i % 2))));
                    fk = fmaf(val, s_k[i0 + i], fk);
                    fq = fmaf(val, s_q[i0 + i], fq);
                }
            }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            fk += __shfl_xor_sync(0xffffffffu, fk, off);
            fq += __shfl_xor_sync(0xffffffffu, fq, off);
        }
        if (sub == 0 && row < old_rank + m && g == 0) {
            s_factor_k[row] = fk;
            s_factor_q[row] = fq;
        }

        float kq_dot = 0.0f;
        if (sub == 1 && row == 0) {
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                const float kv = boundary ? s_k[i0 + i] : dev_half_bits(dev_bits_half(s_k[i0 + i]));
                kq_dot = fmaf(kv, s_q[i0 + i], kq_dot);
            }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) kq_dot += __shfl_xor_sync(0xffffffffu, kq_dot, off);
        if (sub == 1 && row == 0 && g == 0) s_kq_sum = kq_dot;
        if (!boundary && tid < kHeadDim) {
            ph->journal[m].k[tid] = dev_bits_half(s_k[tid]);
        }

        const float* v_head = qkv_t + (2 * k_heads + h) * kHeadDim;
        for (int pass = 0; pass < 2; ++pass) {
            const int slice = pass * 2 + sub;
            const int j = slice * kDecodeRows + row;
            if (ltid < kHeadDim) {
                const float ci = dev_half_bits(ph->smooth[slice][ltid]);
                const int col = partial_column(ltid);
                s_q_key[sub][col] = ci * s_q[ltid];
                s_k_key[sub][col] = ci * s_k[ltid];
            }
            const uint4 codes = load_codes(ph->residual[j] + i0);
            const unsigned signs = ph->residual_sign[j][g];
            std::uint64_t gscales = 0ull;
            __builtin_memcpy(&gscales, ph->group_scale[j] + i0 / kGroupDim, sizeof(gscales));
            __syncthreads();

            float sk = 0.0f, o = 0.0f;
            const std::uint32_t words[] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
            for (int group = 0; group < kTileKeys / kGroupDim; ++group) {
                float skg = 0.0f, og = 0.0f;
#pragma unroll
                for (int b = 0; b < kGroupDim; ++b) {
                    const int i = group * kGroupDim + b;
                    const float c = unpack_code(words[group], b, signs, i);
                    const int col = partial_column(i0 + i);
                    skg = fmaf(c, s_k_key[sub][col], skg);
                    og = fmaf(c, s_q_key[sub][col], og);
                }
                const float scale = dev_half_bits(std::uint16_t(gscales >> (16 * group)));
                sk = fmaf(scale, skg, sk);
                o = fmaf(scale, og, o);
            }
            const float d0 = s_decay_suffix[0];
            sk *= d0;
            o *= d0;
            if (g < old_rank) {
                const float u = ph->comp_u[g][j] * d0;
                sk = fmaf(u, s_factor_k[g], sk);
                o = fmaf(u, s_factor_q[g], o);
            }
            for (int i = g; i < m; i += kRowLanes) {
                const float dj = s_decay_suffix[i + 1] * dev_half_bits(ph->journal[i].d[j]);
                sk = fmaf(dj, s_factor_k[old_rank + i], sk);
                o = fmaf(dj, s_factor_q[old_rank + i], o);
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sk += __shfl_xor_sync(0xffffffffu, sk, off);
                o += __shfl_xor_sync(0xffffffffu, o, off);
            }
            if (g == 0) {
                const float raw_delta = (v_head[j] - dc * sk) * sh;
                const auto half_delta = boundary ? 0u : dev_bits_half(raw_delta);
                const float d_val = boundary ? raw_delta : dev_half_bits(half_delta);
                s_out[j] = fmaf(d_val, s_kq_sum, dc * o);
                if (boundary) {
                    s_bdelta[sub][row] = d_val;
                } else {
                    ph->journal[m].d[j] = half_delta;
                }
            }

            if (boundary) {
                __syncthreads();
                float c[kTileKeys];
                load_boundary(ph, c, old_rank, 0, j);
                const int replay = min(m, m + 1 - recent);
                for (int r = 0; r < replay; ++r) {
                    const float delta = dev_half_bits(ph->journal[r].d[j]);
                    const float a_dec = ph->decay[r];
#pragma unroll
                    for (int i = 0; i < kTileKeys; ++i) {
                        const float key = dev_half_bits(ph->journal[r].k[i0 + i]);
                        c[i] = fmaf(key, delta, a_dec * c[i]);
                    }
                }
                float tail = dc;
                for (int r = replay; r < m; ++r) tail *= ph->decay[r];
                const float d_b = s_bdelta[sub][row];
                if (recent == 0) {
                    update_tile(c, s_k + i0, dc, d_b);
                } else {
#pragma unroll
                    for (int i = 0; i < kTileKeys; ++i) c[i] *= tail;
                }
                for (int r = 0; r < recent; ++r) {
                    const int at = m - recent + 1 + r;
                    const float u = s_gain[r] * (at == m ? d_b : dev_half_bits(ph->journal[at].d[j]));
                    if (g == 0) ph->comp_u[r][j] = u;
                }
                if (g == 0) {
                    for (int r = recent; r < kMaxRank; ++r) ph->comp_u[r][j] = 0.0f;
                }
                for (int g_batch = 0; g_batch < kTileKeys / kGroupDim; ++g_batch) {
#pragma unroll
                    for (int gi = 0; gi < kGroupDim; ++gi) {
                        const int i = g_batch * kGroupDim + gi;
                        float aval = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
                        aval += __shfl_xor_sync(0xffffffffu, aval, 8);
                        aval += __shfl_xor_sync(0xffffffffu, aval, 16);
                        if (lane32 < kRowLanes) s_smooth_part[sub][gi][g][subwarp] = aval;
                    }
                    __syncthreads();
                    if (ltid < kGroupDim * kRowLanes) {
                        const int gi = ltid / kRowLanes;
                        const int ln = ltid % kRowLanes;
                        const int col = ln * kTileKeys + g_batch * kGroupDim + gi;
                        float sum = 0.0f;
#pragma unroll
                        for (int w = 0; w < 8; ++w) sum += s_smooth_part[sub][gi][ln][w];
                        const auto bits = dev_bits_half(sqrtf(sum / float(kDecodeRows) + 1e-12f));
                        ph->smooth[slice][col] = bits;
                        s_inv[sub][col] = 1.0f / dev_half_bits(bits);
                    }
                    __syncthreads();
                }
                std::uint16_t sign = 0u;
#pragma unroll 2
                for (int group = 0; group < kTileKeys / kGroupDim; ++group) {
                    float amax = 0.0f;
                    bool finite = true;
#pragma unroll
                    for (int b = 0; b < kGroupDim; ++b) {
                        const int i = group * kGroupDim + b;
                        c[i] *= s_inv[sub][i0 + i];
                        finite &= isfinite(c[i]);
                        amax = fmaxf(amax, fabsf(c[i]));
                    }
                    auto bits = finite ? dev_bits_half(amax > 0.0f ? amax / 255.0f : 1.0f) : kHalfNanBits;
                    if (bits == 0u) bits = 1u;
                    const float scale = dev_half_bits(bits);
                    const float inv_scale = __fdividef(1.0f, scale);
                    std::uint32_t qcodes = 0u;
#pragma unroll
                    for (int b = 0; b < kGroupDim; ++b) {
                        const int i = group * kGroupDim + b;
                        const int code = finite ? __float2int_rn(fminf(255.0f, fmaxf(-255.0f, c[i] * inv_scale))) : 0;
                        qcodes |= (static_cast<std::uint32_t>(code) & 0xffu) << (b * 8);
                        sign |= std::uint16_t(code < 0) << i;
                    }
                    __builtin_memcpy(ph->residual[j] + i0 + group * kGroupDim, &qcodes, sizeof(qcodes));
                    ph->group_scale[j][i0 / kGroupDim + group] = bits;
                }
                ph->residual_sign[j][g] = sign;
            }
            if (pass == 0) __syncthreads();
        }

        __syncthreads();
        if (boundary) {
            if (tid < kHeadDim) {
                for (int r = 0; r < recent; ++r) {
                    const int at = m - recent + 1 + r;
                    ph->comp_v[r][tid] = (at == m) ? s_k[tid] : dev_half_bits(ph->journal[at].k[tid]);
                }
                for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
            }
            if (tid == 0) {
                ph->hdr.j_count = 0u;
                ph->hdr.rank = static_cast<unsigned>(recent);
            }
            m = 0;
            old_rank = recent;
        } else {
            if (tid == 0) {
                ph->decay[m] = dc;
                ph->hdr.j_count = static_cast<unsigned>(m + 1);
            }
            ++m;
        }

        // Fused RMSNorm + o_norm + output gate + direct out & out_q8 (0 out DRAM round-trip, 0-barrier Q8_1!)
        const float o_val = (tid < kHeadDim) ? s_out[tid] : 0.0f;
        float o_sq = o_val * o_val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
        if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
        __syncthreads();

        float val = 0.0f;
        const std::size_t out_base = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
        if (tid < kHeadDim) {
            const float sum = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
            const float z_val = qkv_gate[std::size_t(t) * qg_stride + std::size_t(conv_dim) + std::size_t(h) * kHeadDim + tid];
            val = o_val * rsqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(z_val, output_sigmoid);
            out[out_base + tid] = val;
        }
        if (out_q8) {
            float amax = fabsf(val);
            float qsum = val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
            }
            if (tid < kHeadDim) {
                auto* blocks = static_cast<LeapQ8Block*>(out_q8) + out_base / 32;
                const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                const float fs = strata::kernels::q8_1_finite(qsum);
                const int b = tid >> 5;
                blocks[b].qs[tid & 31] = q_i;
                if ((tid & 31) == 0) {
                    blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                    blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                }
            }
        }

        if (float* mirror = leap_snap_of(snap_state, stride, snaps, t)) {
            __syncthreads();
            float* dst_f = mirror + std::size_t(h) * kPackedHeadFloats;
            if (((reinterpret_cast<std::uintptr_t>(dst_f) | reinterpret_cast<std::uintptr_t>(slot)) & 15u) == 0u &&
                (kPackedHeadFloats & 3u) == 0u) {
                auto* dst4 = reinterpret_cast<uint4*>(dst_f);
                const auto* src4 = reinterpret_cast<const uint4*>(slot);
                constexpr int n_u4 = int(kPackedHeadFloats / 4u);
                for (int at = tid; at < n_u4; at += 512) dst4[at] = src4[at];
            } else {
                auto* dst = reinterpret_cast<std::uint32_t*>(dst_f);
                const auto* src = reinterpret_cast<const std::uint32_t*>(slot);
                for (int at = tid; at < int(kPackedHeadFloats); at += 512) dst[at] = src[at];
            }
        }
        if (t + 1 < rows) __syncthreads();
    }
}

// Wave G5b: 1-barrier warp-shuffle skinny_finish fallback (replaces 6-barrier SMEM finish_musa_kernel).
__global__ void __launch_bounds__(kHeadDim, 8) leap_gdn_skinny_finish_shfl_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr) {
    const int h = int(blockIdx.x), tid = int(threadIdx.x);
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    const bool ready = (header.magic == kPackMagic &&
                        header.j_count < static_cast<unsigned>(window) &&
                        header.rank <= kMaxRank);
    if (!ready) return;
    const bool boundary = (header.j_count + 1 == static_cast<unsigned>(window));
    if (boundary) {
        const float* k = qkv + (k_heads + h % k_heads) * kHeadDim;
        const int m = int(header.j_count);
        const int recent = min(rank, m + 1);
        for (int r = 0; r < recent; ++r) {
            const int at = m - recent + 1 + r;
            ph->comp_v[r][tid] = (at == m) ? k[tid] : dev_half_bits(ph->journal[at].k[tid]);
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
    const int at = h * kHeadDim + tid;
    const float o = out[at];
    __shared__ float sw[4];
    float sq = o * o;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) sw[tid >> 5] = sq;
    __syncthreads();
    const float sum = (sw[0] + sw[1]) + (sw[2] + sw[3]);
    const float val = o * rsqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(z[at], output_sigmoid);
    out[at] = val;
    if (out_q8) {
        float amax = fabsf(val), qsum = val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        }
        auto* blocks = static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32);
        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
        const float fs = strata::kernels::q8_1_finite(qsum);
        const int b = tid >> 5;
        blocks[b].qs[tid & 31] = q_i;
        if ((tid & 31) == 0) {
            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
        }
    }
}

#endif
