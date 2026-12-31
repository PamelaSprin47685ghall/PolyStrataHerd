#if defined(__MUSA_BUILD__)
// Wave G5: 1-launch 0-cross-CTA-barrier GDN-Mega for 2:1 v_heads:k_heads (Qwen4: 32:16).
// Each 512T CTA owns hk = blockIdx.x and its exact paired heads (h0=hk, h1=hk+k_heads),
// fusing conv1d + SiLU + L2-norm + alpha/beta + zero-slot init + 4-slice recurrence +
// boundary commit + RMSNorm + output gate + Q8_1 quantization with ZERO qkv/alpha/beta/out DRAM round-trips!
__device__ __forceinline__ void leap_q4_gdn_mega_musa_body(
    const float* __restrict__ qkv_gate_row,
    const float* __restrict__ beta_alpha_row,
    const float* __restrict__ conv_w,
    float* __restrict__ past_row,
    float* __restrict__ snap_past_row,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    float* __restrict__ state_row,
    const float* __restrict__ o_norm,
    float* __restrict__ out_row,
    void* __restrict__ out_q8_row,
    int k_heads,
    int window,
    int rank,
    float eps,
    bool output_sigmoid) {
    const int tid = int(threadIdx.x);
    const int hk = int(blockIdx.x);
    const int v_heads = 2 * k_heads;
    const int conv_dim = 4 * k_heads * kHeadDim;
    const float* z_row = qkv_gate_row + conv_dim;

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[2][kHeadDim];
    __shared__ float s_decay[2];
    __shared__ float s_share[2];
    __shared__ float s_warp[16];
    __shared__ PackedHeadHeader s_hdr[2];
    __shared__ int s_ready[2];
    __shared__ float s_decay_suffix[2][kMaxWindow];
    __shared__ float s_factor_k[2][kMaxRank + kMaxWindow - 1];
    __shared__ float s_factor_q[2][kMaxRank + kMaxWindow - 1];
    __shared__ float s_kq_sum[2];
    alignas(16) __shared__ float s_q_key[2][kHeadDim];
    alignas(16) __shared__ float s_k_key[2][kHeadDim];
    __shared__ float s_out[2][kHeadDim];
    __shared__ float s_bdelta[2][kDecodeRows];
    __shared__ float s_gain[2][kMaxRank];
    __shared__ float s_inv[2][kHeadDim];
    __shared__ float s_smooth_part[2][kGroupDim][kRowLanes][9];

    // Phase 1: 4 x 128T quarters compute conv1d + SiLU + L2-norm for Q[hk], K[hk], V[h0], V[h1].
    const int qtr = tid >> 7;
    const int d = tid & 127;
    const int b_conv = (qtr == 0) ? hk :
                       (qtr == 1) ? (k_heads + hk) :
                       (qtr == 2) ? (2 * k_heads + hk) :
                                    (3 * k_heads + hk);
    const int c_ch = b_conv * kHeadDim + d;

    const float* wc = conv_w + std::size_t(c_ch) * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* pst = past_row + std::size_t(c_ch) * 3;
    float s0 = pst[0], s1 = pst[1], s2 = pst[2];
    const float x_in = qkv_gate_row[c_ch];
    const float csum = s0 * w0 + s1 * w1 + s2 * w2 + x_in * w3;
    s0 = s1;
    s1 = s2;
    s2 = x_in;
    pst[0] = s0;
    pst[1] = s1;
    pst[2] = s2;
    if (snap_past_row) {
        float* dst = snap_past_row + std::size_t(c_ch) * 3;
        dst[0] = s0;
        dst[1] = s1;
        dst[2] = s2;
    }
    const float act = csum * dev_sigmoid(csum);

    float sq = act * act;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) s_warp[tid >> 5] = sq;

    if (tid < 2) {
        const int h = hk + tid * k_heads;
        const float raw_b = beta_alpha_row[h];
        const float raw_a = beta_alpha_row[v_heads + h];
        const float g_val = raw_a + dt[h];
        s_decay[tid] = expf((g_val > 20.0f ? g_val : logf(1.0f + expf(g_val))) * a[h]);
        s_share[tid] = dev_sigmoid(raw_b);
        auto* ph_t = reinterpret_cast<const PackedHead*>(state_row + std::size_t(h) * kPackedHeadFloats);
        s_hdr[tid] = ph_t->hdr;
    }
    __syncthreads();

    // Cold-start zero-slot initialization (uniform check across all 512T; skipped in steady state).
    if (s_hdr[0].magic != kPackMagic || s_hdr[1].magic != kPackMagic) {
        for (int s = 0; s < 2; ++s) {
            if (s_hdr[s].magic != kPackMagic) {
                auto* ph_s = reinterpret_cast<PackedHead*>(
                    state_row + std::size_t(hk + s * k_heads) * kPackedHeadFloats);
                const auto* words = reinterpret_cast<const std::uint32_t*>(ph_s);
                bool nz = false;
                for (int i = tid; i < int(kPackedHeadFloats); i += 512) nz |= (words[i] != 0u);
                const bool is_zero = !__syncthreads_or(nz);
                if (is_zero) {
                    if (tid == 0) {
                        ph_s->hdr = {kPackMagic, 0u, static_cast<unsigned>(rank)};
                        s_hdr[s] = ph_s->hdr;
                    }
                    if (tid < kHeadDim) {
                        for (auto& sm : ph_s->smooth) sm[tid] = dev_bits_half(1.0f);
                    }
                    for (int i = tid; i < kHeadDim * kGroupsPerRow; i += 512) {
                        ph_s->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
                    }
                }
                __syncthreads();
            }
        }
    }

    if (qtr == 0) {
        const float qs = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
        s_q[d] = act / sqrtf(qs + eps) * (1.0f / sqrtf(float(kHeadDim)));
    } else if (qtr == 1) {
        const float ks = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
        s_k[d] = act / sqrtf(ks + eps);
    } else {
        s_v[qtr - 2][d] = act;
    }

    if (tid < 2) {
        const auto hh = s_hdr[tid];
        s_ready[tid] = (hh.magic == kPackMagic &&
                        hh.j_count < static_cast<unsigned>(window) &&
                        hh.rank <= kMaxRank) ? 1 : 0;
    }
    __syncthreads();

    // Phase 2: Two 256T halves (sub=0 -> h0=hk, sub=1 -> h1=hk+k_heads).
    const int sub = tid >> 8;
    const int ltid = tid & 255;
    const int g = ltid & 7;
    const int row = ltid >> 3;
    const int i0 = g * kTileKeys;
    const int h = hk + sub * k_heads;
    auto* ph = reinterpret_cast<PackedHead*>(state_row + std::size_t(h) * kPackedHeadFloats);
    const PackedHeadHeader header = s_hdr[sub];
    const bool ready = (s_ready[sub] != 0);

    if (!ready && ltid < kHeadDim) {
        out_row[h * kHeadDim + ltid] = __int_as_float(0x7fc00000);
        if (out_q8_row) {
            poison_q8_elem(static_cast<LeapQ8Block*>(out_q8_row) + std::size_t(h) * (kHeadDim / 32), ltid);
        }
    }
    if (!s_ready[0] && !s_ready[1]) return;

    const int m = ready ? int(header.j_count) : 0;
    const int old_rank = ready ? int(header.rank) : 0;
    const bool boundary = ready && (m + 1 == window);
    const bool any_boundary = (s_ready[0] && int(s_hdr[0].j_count) + 1 == window) ||
                              (s_ready[1] && int(s_hdr[1].j_count) + 1 == window);
    const float dc = s_decay[sub];

    // 2A. Head-wide metadata computed ONCE per head (eliminates 4x redundant slice work).
    if (ready && ltid == 0) {
        float acc_d = 1.0f;
        s_decay_suffix[sub][m] = 1.0f;
        for (int i = m - 1; i >= 0; --i) {
            acc_d *= ph->decay[i];
            s_decay_suffix[sub][i] = acc_d;
        }
    }

    float fk = 0.0f, fq = 0.0f;
    if (ready && row < old_rank + m) {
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
    if (ready && row < old_rank + m && g == 0) {
        s_factor_k[sub][row] = fk;
        s_factor_q[sub][row] = fq;
    }

    float kq_dot = 0.0f;
    if (ready && row == 0) {
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) {
            const float kv = boundary ? s_k[i0 + i] : dev_half_bits(dev_bits_half(s_k[i0 + i]));
            kq_dot = fmaf(kv, s_q[i0 + i], kq_dot);
        }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) kq_dot += __shfl_xor_sync(0xffffffffu, kq_dot, off);
    if (ready && row == 0 && g == 0) s_kq_sum[sub] = kq_dot;

    const int recent = min(rank, m + 1);
    if (boundary && ltid < recent) {
        const int at = m - recent + 1 + ltid;
        float w = (at == m) ? 1.0f : dc;
        for (int i = at + 1; i < m; ++i) w *= ph->decay[i];
        s_gain[sub][ltid] = w;
    }
    if (ready && !boundary && ltid < kHeadDim) {
        ph->journal[m].k[ltid] = dev_bits_half(s_k[ltid]);
    }

    // 2B. Process all 4 value slices (32 rows/slice x 8 lanes/row = 256T per head).
    const int subwarp = ltid >> 5;
    const int lane32 = ltid & 31;
    for (int slice = 0; slice < kDecodeSlices; ++slice) {
        const int j = slice * kDecodeRows + row;
        if (ready && ltid < kHeadDim) {
            const float ci = dev_half_bits(ph->smooth[slice][ltid]);
            const int col = partial_column(ltid);
            s_q_key[sub][col] = ci * s_q[ltid];
            s_k_key[sub][col] = ci * s_k[ltid];
        }
        uint4 codes = make_uint4(0u, 0u, 0u, 0u);
        unsigned signs = 0u;
        std::uint64_t gscales = 0ull;
        if (ready) {
            codes = load_codes(ph->residual[j] + i0);
            signs = ph->residual_sign[j][g];
            __builtin_memcpy(&gscales, ph->group_scale[j] + i0 / kGroupDim, sizeof(gscales));
        }
        __syncthreads();

        float sk = 0.0f, o = 0.0f;
        if (ready) {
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
            const float d0 = s_decay_suffix[sub][0];
            sk *= d0;
            o *= d0;
            if (g < old_rank) {
                const float u = ph->comp_u[g][j] * d0;
                sk = fmaf(u, s_factor_k[sub][g], sk);
                o = fmaf(u, s_factor_q[sub][g], o);
            }
            for (int i = g; i < m; i += kRowLanes) {
                const float dj = s_decay_suffix[sub][i + 1] * dev_half_bits(ph->journal[i].d[j]);
                sk = fmaf(dj, s_factor_k[sub][old_rank + i], sk);
                o = fmaf(dj, s_factor_q[sub][old_rank + i], o);
            }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sk += __shfl_xor_sync(0xffffffffu, sk, off);
            o += __shfl_xor_sync(0xffffffffu, o, off);
        }
        if (ready && g == 0) {
            const float v_val = s_v[sub][j];
            const float raw_delta = (v_val - dc * sk) * s_share[sub];
            const auto half_delta = boundary ? 0u : dev_bits_half(raw_delta);
            const float d_val = boundary ? raw_delta : dev_half_bits(half_delta);
            s_out[sub][j] = fmaf(d_val, s_kq_sum[sub], dc * o);
            if (boundary) {
                s_bdelta[sub][row] = d_val;
            } else {
                ph->journal[m].d[j] = half_delta;
            }
        }

        if (any_boundary) {
            __syncthreads();
            float c[kTileKeys];
            if (boundary) {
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
                    const float u = s_gain[sub][r] * (at == m ? d_b : dev_half_bits(ph->journal[at].d[j]));
                    if (g == 0) ph->comp_u[r][j] = u;
                }
                if (g == 0) {
                    for (int r = recent; r < kMaxRank; ++r) ph->comp_u[r][j] = 0.0f;
                }
            }
            for (int g_batch = 0; g_batch < kTileKeys / kGroupDim; ++g_batch) {
#pragma unroll
                for (int gi = 0; gi < kGroupDim; ++gi) {
                    const int i = g_batch * kGroupDim + gi;
                    float aval = (boundary && isfinite(c[i])) ? fabsf(c[i]) : 0.0f;
                    aval += __shfl_xor_sync(0xffffffffu, aval, 8);
                    aval += __shfl_xor_sync(0xffffffffu, aval, 16);
                    if (lane32 < kRowLanes) s_smooth_part[sub][gi][g][subwarp] = aval;
                }
                __syncthreads();
                if (boundary && ltid < kGroupDim * kRowLanes) {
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
            if (boundary) {
                // Fast __float2int_rn quantizer (identical rounding to rintf, 3x faster on mp_21).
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
        }
        if (slice + 1 < kDecodeSlices) __syncthreads();
    }

    // 2C. Wait for all 4 slices before retiring/advancing PackedHead header & reading s_out.
    __syncthreads();
    if (ready) {
        if (boundary) {
            if (ltid < kHeadDim) {
                for (int r = 0; r < recent; ++r) {
                    const int at = m - recent + 1 + r;
                    ph->comp_v[r][ltid] = (at == m) ? s_k[ltid] : dev_half_bits(ph->journal[at].k[ltid]);
                }
                for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][ltid] = 0.0f;
            }
            if (ltid == 0) {
                ph->hdr.j_count = 0u;
                ph->hdr.rank = static_cast<unsigned>(recent);
            }
        } else if (ltid == 0) {
            ph->decay[m] = dc;
            ph->hdr.j_count = static_cast<unsigned>(m + 1);
        }
    }

    // Phase 3: Fused RMSNorm + o_norm + output gate + direct out & out_q8 write (0 out DRAM round-trip!).
    const int o_sub = tid >> 7;
    const int o_d = tid & 127;
    const bool o_active = (o_sub < 2) && (s_ready[o_sub] != 0);
    const float o_val = o_active ? s_out[o_sub][o_d] : 0.0f;

    float o_sq = o_val * o_val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
    if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
    __syncthreads();

    float val = 0.0f;
    if (o_active) {
        const int wbase = o_sub << 2;
        const float sum = (s_warp[wbase] + s_warp[wbase + 1]) + (s_warp[wbase + 2] + s_warp[wbase + 3]);
        const int oh = hk + o_sub * k_heads;
        const int at = oh * kHeadDim + o_d;
        const float gate = z_row[at];
        val = o_val / sqrtf(sum / float(kHeadDim) + eps) * o_norm[o_d] * dev_output_gate(gate, output_sigmoid);
        out_row[at] = val;
    }
    if (out_q8_row) {
        float amax = fabsf(val);
        float qsum = val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        }
        if (o_active) {
            const int oh = hk + o_sub * k_heads;
            auto* blocks = static_cast<LeapQ8Block*>(out_q8_row) + std::size_t(oh) * (kHeadDim / 32);
            const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
            const float fs = strata::kernels::q8_1_finite(qsum);
            const int b = o_d >> 5;
            blocks[b].qs[o_d & 31] = q_i;
            if ((o_d & 31) == 0) {
                blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
            }
        }
    }
}


__global__ void __launch_bounds__(512) leap_q4_gdn_mega_seqs_musa_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch conv_batch,
    const SeqBatch seqs,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    const float* __restrict__ o_norm,
    float* __restrict__ out,
    void* __restrict__ out_q8,
    int k_heads,
    int window,
    int rank,
    float eps,
    bool output_sigmoid) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs.n) return;
    const std::size_t row0 = static_cast<std::size_t>(seqs.first[seq]);
    const int v_heads = 2 * k_heads;
    const std::size_t conv_dim = std::size_t(2 * k_heads + v_heads) * kHeadDim;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t qg_stride = conv_dim + d_inner;
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
    leap_q4_gdn_mega_musa_body(
        qkv_gate + row0 * qg_stride,
        beta_alpha + row0 * (2 * std::size_t(v_heads)),
        conv_w,
        conv_batch.past[seq],
        conv_batch.snap[seq],
        dt, a,
        seqs.state[seq],
        o_norm,
        out + row0 * d_inner,
        q8,
        k_heads, window, rank, eps, output_sigmoid);
}

#endif
