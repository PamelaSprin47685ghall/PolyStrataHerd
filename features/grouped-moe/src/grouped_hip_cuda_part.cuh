#if defined(__CUDACC__) && !defined(__HIPCC__)
bool cuda_direct(int type, const strata::kernels::MmvqSlots& args, int count, int k, int n, void* stream) {
#if defined(__MUSA_BUILD__)
    if (!stream || count < 1 || count > strata::kernels::kMmvqSlotsMax || n <= 0 || (n & 3) != 0) return false;
#else
    if (!stream || count < 1 || count > 8 || n <= 0 || (n & 3) != 0) return false;
#endif
    for (int i = 0; i < count; ++i) {
        if (!args.w[i] || !args.x[i] || !args.y[i]) return false;
    }
    const bool ink_down = (type == 20 || type == 42) && k == 1152 && n == 2304;
    const bool ink_gate = (type == 16 || type == 17 || type == 19 || type == 22 || type == 29) && k == 2304 && n == 2304;
#if defined(__MUSA_BUILD__)
    // MUSA mp_21: upstream mmvq_slots_* kernels suffer 10x+ slowdown from warp-shuffle/staging;
    // route all Qwen4/Sage routed expert shapes up to kMmvqSlotsMax (32) slots via direct_experts<T>.
    const bool qwen_sage =
        (type == 10 || type == 17 || type == 18 || type == 21 || type == 22) &&
        ((k == 2048 && (n == 512 || n == 1024)) || ((k == 512 || k == 1024) && n == 2048));
#else
    // Qwen4 / Sage partial-residency direct slots: strictly keep microbench WIN (>=1.03x) shapes only;
    // prune LOSE (e.g. IQ3_S 512x2048 at 0.92x) and NEUTRAL shapes so stock handles them.
    const bool qwen_sage =
        (type == 10 && ((k == 2048 && (n == 512 || n == 1024)) || (k == 512 && n == 2048))) ||
        (type == 17 && k == 512 && n == 2048) ||
        (type == 18 && k == 2048 && (n == 512 || n == 1024)) ||
        (type == 21 && k == 2048 && n == 1024) ||
        (type == 22 && ((k == 512 && n == 2048) || (k == 2048 && (n == 512 || n == 1024))));
#endif
    if (!ink_down && !ink_gate && !qwen_sage) return false;
    const auto s = static_cast<hipStream_t>(stream);
    const dim3 grid(n / 4, count);
#define DIRECT(T) case T: direct_experts<T><<<grid, 128, 0, s>>>(args, k / Weight<T>::k); break
    switch (type) {
    DIRECT(10); DIRECT(16); DIRECT(17); DIRECT(18); DIRECT(19); DIRECT(20); DIRECT(21); DIRECT(22); DIRECT(29); DIRECT(42);
    default: return false;
    }
#undef DIRECT
    check_launch("resident expert MMVQ");
    return true;
}
#endif

void dense(const void* w, const void* x, float* y, int k, int n, int rows, void* stream,
           const void* w2, float* y2, int n2) {
    const Matrix a{static_cast<const block_q8_0*>(w), y, n}, b{static_cast<const block_q8_0*>(w2), y2, n2};
    const auto* xq = static_cast<const block_q8_1*>(x);
    auto s = static_cast<hipStream_t>(stream);
    switch (rows) {
#define HERD_DENSE(R) case R: launch_dense<R>(a, b, xq, k / 32, s); break
    HERD_DENSE(1);  HERD_DENSE(2);  HERD_DENSE(3);  HERD_DENSE(4);
    HERD_DENSE(5);  HERD_DENSE(6);  HERD_DENSE(7);  HERD_DENSE(8);
    HERD_DENSE(9);  HERD_DENSE(10); HERD_DENSE(11); HERD_DENSE(12);
    HERD_DENSE(13); HERD_DENSE(14); HERD_DENSE(15); HERD_DENSE(16);
#undef HERD_DENSE
    default: std::abort();
    }
    check_launch("batched Q8_0");
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__MUSA_BUILD__)
bool routed_gate_up_supported(int type, int k, int width, int count) {
    if (k != fp32_k || width != 512 || count < 8 || count > max_assignments || count % 8) return false;
    if (type == 10) return count == 8 || count == 56 || (count >= 72 && count <= 88);
    return type == 17 || type == 18 || type == 21 || type == 22;
}

bool mixed_gate_up_supported(int gate, int up, int k, int width, int count) {
    return count > 8 && routed_gate_up_supported(gate, k, width, count) &&
        ((up == 10 && (gate == 22 || (gate == 18 && count > 16))) || (up == 18 && gate == 21));
}

void mixed_gate_up_q8(int gate, int up, const MmvqIds& ids, int count, int width, size_t up_offset, void* q,
                      float limit, const float* gs, const float* us, void* stream) {
    const auto s = static_cast<hipStream_t>(stream);
    const dim3 grid(width / 32, count);
    auto* out = static_cast<block_q8_1*>(q);
    auto launch = [&](auto g, auto u) {
        if (count > 64)
            hoisted_gate_up_q8<decltype(g)::value, decltype(u)::value, 512><<<grid, 512, 0, s>>>(
                ids, width, up_offset, out, limit, gs, us);
        else
            hoisted_gate_up_q8<decltype(g)::value, decltype(u)::value, 256><<<grid, 256, 0, s>>>(
                ids, width, up_offset, out, limit, gs, us);
    };
    if (gate == 18 && up == 10) launch(std::integral_constant<int, 18>{}, std::integral_constant<int, 10>{});
    else if (gate == 22 && up == 10) launch(std::integral_constant<int, 22>{}, std::integral_constant<int, 10>{});
    else if (gate == 21 && up == 18) launch(std::integral_constant<int, 21>{}, std::integral_constant<int, 18>{});
    else std::abort();
    check_launch("grouped mixed gate/up SwiGLU Q8_1");
}

void routed_gate_up_q8(int type, const MmvqIds& ids, int count, int width, void* q, float limit,
                       const float* gs, const float* us, void* stream) {
    auto s = static_cast<hipStream_t>(stream);
    const dim3 grid(width / 32, count);
    auto* out = static_cast<block_q8_1*>(q);
    if (type == 10 && count > 8) {
        const size_t up_offset = size_t(width) * (fp32_k / 256) * sizeof(block_q2_K);
        if (count > 64)
            hoisted_gate_up_q8<10, 10, 512><<<grid, 512, 0, s>>>(ids, width, up_offset, out, limit, gs, us);
        else
            hoisted_gate_up_q8<10, 10, 256><<<grid, 256, 0, s>>>(ids, width, up_offset, out, limit, gs, us);
        check_launch("grouped Q2_K gate/up SwiGLU Q8_1");
        return;
    }
    switch (type) {
#define HERD_FUSED_EXPERT(T) case T: \
    if constexpr (T != 10) { \
        if (count > 64) { \
            tiled_experts_multi_gate_up_swiglu_quant<T, 512><<<grid, 512, 0, s>>>(ids, width, out, limit, gs, us); \
            break; \
        } \
        if (count > 16) { \
            tiled_experts_multi_gate_up_swiglu_quant<T, 256><<<grid, 256, 0, s>>>(ids, width, out, limit, gs, us); \
            break; \
        } \
    } \
    tiled_experts_gate_up_swiglu_quant<T><<<grid, 512, 0, s>>>(ids, width, out, limit, gs, us); break
    HERD_FUSED_EXPERT(10);
    HERD_FUSED_EXPERT(17);
    HERD_FUSED_EXPERT(18);
    HERD_FUSED_EXPERT(21);
    HERD_FUSED_EXPERT(22);
#undef HERD_FUSED_EXPERT
    default: std::abort();
    }
    check_launch("grouped routed gate/up SwiGLU Q8_1");
}
#endif

#if defined(__HIP_PLATFORM_AMD__)
void shared_gate_up_q8(const void* gate, const void* up, const void* xq, void* q, int rows,
                       float limit, void* stream, const void* gate_weights, const float* x,
                       float* sigmoid_gate, bool gate_bf16) {
    const auto* g = static_cast<const block_q8_0*>(gate);
    const auto* u = static_cast<const block_q8_0*>(up);
    const auto* in = static_cast<const block_q8_1*>(xq);
    auto* out = static_cast<block_q8_1*>(q);
    auto s = static_cast<hipStream_t>(stream);
    constexpr int tiles = shared_width / 32 + 1;
    // A wide CTA processes all 32 columns together. Chunking the sequence
    // rows gives enough resident CTAs without widening each dot's state.
    auto dispatch = [&](auto bf16_tag) {
        constexpr bool B = decltype(bf16_tag)::value;
        switch (rows) {
#define HERD_SHARED_FULL(R) case R: shared_gate_up_swiglu_quant<R, 512, true, B><<<tiles, 512, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate, rows); break
#define HERD_SHARED_CHUNK(R, N) case R: shared_gate_up_swiglu_quant<N, 1024, false, B><<<dim3(tiles, (R + N - 1) / N), 1024, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate, rows); break
        HERD_SHARED_FULL(1); HERD_SHARED_FULL(2); HERD_SHARED_FULL(3); HERD_SHARED_FULL(4);
        HERD_SHARED_FULL(7); HERD_SHARED_FULL(8);
        HERD_SHARED_CHUNK(5, 4); HERD_SHARED_CHUNK(6, 4); HERD_SHARED_CHUNK(9, 3);
        HERD_SHARED_CHUNK(10, 4); HERD_SHARED_CHUNK(11, 4); HERD_SHARED_CHUNK(12, 4);
        HERD_SHARED_CHUNK(13, 8); HERD_SHARED_CHUNK(14, 8); HERD_SHARED_CHUNK(15, 3); HERD_SHARED_CHUNK(16, 7);
#undef HERD_SHARED_CHUNK
#undef HERD_SHARED_FULL
        default: std::abort();
        }
    };
    if (gate_bf16) dispatch(std::true_type{});
    else dispatch(std::false_type{});
    check_launch("shared gate/up SwiGLU Q8_1");
}
#endif

void gated_down(const void* w, const void* x, float* y, int n, int rows, const float* gate, void* stream) {
    const Matrix a{static_cast<const block_q8_0*>(w), y, n};
    const auto* xq = static_cast<const block_q8_1*>(x);
    const auto s = static_cast<hipStream_t>(stream);
    const unsigned grid = (n + 3) / 4;
    switch (rows) {
#define HERD_GATED(R) case R: dense_short_q8<R, true><<<grid, 128, 0, s>>>(a, {}, xq, gate); break
    HERD_GATED(1);  HERD_GATED(2);  HERD_GATED(3);  HERD_GATED(4);
    HERD_GATED(5);  HERD_GATED(6);  HERD_GATED(7);  HERD_GATED(8);
    HERD_GATED(9);  HERD_GATED(10); HERD_GATED(11); HERD_GATED(12);
    HERD_GATED(13); HERD_GATED(14); HERD_GATED(15); HERD_GATED(16);
#undef HERD_GATED
    default: std::abort();
    }
    check_launch("gated Q8_0 down");
}

__device__ __forceinline__ float shfl_xor_warp(float x, int mask) {
#if defined(__CUDA_ARCH__)
    return __shfl_xor_sync(0xffffffffu, x, mask, 32);
#else
    return __shfl_xor(x, mask, 32);
#endif
}

// Each 32-lane warp independently computes N output columns with 0 LDS and
// 0 __syncthreads(), sharing each loaded activation XCache across all N columns.
// When Strided4 is true (nb > 4 * blk_per_wave), accumulate the 4 warp-strided
// K-partitions separately and fold ascending (((w0 + w1) + w2) + w3) to stay
// bit-for-bit identical to upstream 4-warp native_mmvq.
template<int Type, int R, int N, bool Gated = false, bool Strided4 = false>
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(128, (R == 1 || (R <= 2 && N == 2)) ? 4 : 2) batched_kquant(
#else
__global__ void __launch_bounds__(128, (R <= 2 && N == 2) ? 4 : 2) batched_kquant(
#endif
    const void* w, float* y, int n, const void* w2, float* y2, int n2,
    const block_q8_1* x, int k, const float* gate) {
    using W = Weight<Type>;
    using Block = typename W::Block;
    constexpr int cols_per_cta = 4 * N;
    const int tiles_a = (n + cols_per_cta - 1) / cols_per_cta;
    int tile = int(blockIdx.x);
    bool is_b = false;
    if (w2 && tile >= tiles_a) {
        tile -= tiles_a;
        is_b = true;
    }
    const auto* wb = static_cast<const Block*>(is_b ? w2 : w);
    float* y_out = is_b ? y2 : y;
    const int y_n = is_b ? n2 : n;
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int output = (tile * 4 + warp) * N;
#if !defined(__MUSA_BUILD__)
    if (output >= y_n) return;
#endif
    const bool valid_warp = output < y_n;
    const int part = lane & (W::lanes_per_block - 1);
    constexpr int blk_per_wave = 32 / W::lanes_per_block;
    constexpr int bpi = 4 * blk_per_wave;
    const int sub = blk_per_wave > 1 ? (lane / W::lanes_per_block) : 0;
    const int nb = k >> 8;
    const int x_blocks = k >> 5;
    const block_q8_1* x_src = x;
    float acc[R][N]{};
    if (valid_warp) {
        if constexpr (!Strided4) {
            for (int k_base = sub; k_base < nb; k_base += blk_per_wave) {
#if defined(__MUSA_BUILD__)
                if constexpr (R == 1) {
                    const auto xc = W::load_x(x_src + size_t(k_base) * 8, part);
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int col = min(output + j, y_n - 1);
                        acc[0][j] += W::load(wb[size_t(col) * nb + k_base], part, nullptr).apply_x(xc);
                    }
                } else {
                    W ws[N];
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int col = min(output + j, y_n - 1);
                        ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const auto xc = W::load_x(x_src + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                        for (int j = 0; j < N; ++j) acc[r][j] += ws[j].apply_x(xc);
                    }
                }
#else
                W ws[N];
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const int col = min(output + j, y_n - 1);
                    ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const auto xc = W::load_x(x_src + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                    for (int j = 0; j < N; ++j) acc[r][j] += ws[j].apply_x(xc);
                }
#endif
            }
        } else {
            for (int w_idx = 0; w_idx < 4; ++w_idx) {
                float part_acc[R][N]{};
                for (int k_base = w_idx * blk_per_wave + sub; k_base < nb; k_base += bpi) {
#if defined(__MUSA_BUILD__)
                    if constexpr (R == 1) {
                        const auto xc = W::load_x(x_src + size_t(k_base) * 8, part);
#pragma unroll
                        for (int j = 0; j < N; ++j) {
                            const int col = min(output + j, y_n - 1);
                            part_acc[0][j] += W::load(wb[size_t(col) * nb + k_base], part, nullptr).apply_x(xc);
                        }
                    } else {
                        W ws[N];
#pragma unroll
                        for (int j = 0; j < N; ++j) {
                            const int col = min(output + j, y_n - 1);
                            ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const auto xc = W::load_x(x_src + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                            for (int j = 0; j < N; ++j) part_acc[r][j] += ws[j].apply_x(xc);
                        }
                    }
#else
                    W ws[N];
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int col = min(output + j, y_n - 1);
                        ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const auto xc = W::load_x(x_src + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                        for (int j = 0; j < N; ++j) part_acc[r][j] += ws[j].apply_x(xc);
                    }
#endif
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        if (w_idx == 0) acc[r][j] = part_acc[r][j];
                        else acc[r][j] += part_acc[r][j];
                    }
                }
            }
        }
    }
#if defined(__MUSA_BUILD__)
    constexpr int K = R * N;
    __shared__ float s_red[K][128];
    const int base = warp << 5;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < N; ++j)
            s_red[r * N + j][tid] = acc[r][j];
    __syncthreads();
    if (lane < 8) {
#pragma unroll
        for (int k0 = 0; k0 < K; ++k0) {
            s_red[k0][base + lane] = (s_red[k0][base + lane] + s_red[k0][base + lane + 8]) +
                                     (s_red[k0][base + lane + 16] + s_red[k0][base + lane + 24]);
        }
    }
    __syncthreads();
    if (lane == 0 && valid_warp) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (output + j < y_n) {
                    float v = device::musa_smem_sum8(s_red[r * N + j] + base);
                    if constexpr (Gated) v *= gate[r];
                    y_out[size_t(r) * y_n + output + j] = v;
                }
            }
        }
    }
#else
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float v = acc[r][j];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += shfl_xor_warp(v, off);
            if (lane == 0 && output + j < y_n) {
                if constexpr (Gated) v *= gate[r];
                y_out[size_t(r) * y_n + output + j] = v;
            }
        }
    }
#endif
}

template<int Type, int R, bool Gated = false>
void launch_kquant(const void* w, const void* x, float* y, int k, int n,
                   const void* w2, float* y2, int n2, const float* gate, hipStream_t s) {
    constexpr int bpi = 4 * (32 / Weight<Type>::lanes_per_block);
    const bool strided4 = (k >> 8) > bpi;
    auto launch = [&](auto strided_tag) {
        constexpr bool S4 = decltype(strided_tag)::value;
#if defined(__MUSA_BUILD__)
        // On MTT S80, R==1 with N=4 shares each loaded XCache across 4 columns while keeping
        // minimal 2 KiB reduction SMEM and full MP occupancy (14 CTAs/MP).
        if constexpr (R == 1) {
            if (n >= 2048 && (!w2 || n2 >= 2048)) {
                constexpr int N = 4;
                const unsigned grid = (n + 4 * N - 1) / (4 * N) + (w2 ? (n2 + 4 * N - 1) / (4 * N) : 0);
                batched_kquant<Type, R, N, Gated, S4><<<grid, 128, 0, s>>>(
                    w, y, n, w2, y2, n2, static_cast<const block_q8_1*>(x), k, gate);
                return;
            }
        }
#endif
        // On RDNA2 (64 VGPRs/wave @ 4 CTAs/CU), R >= 3 with N == 2 spills acc/ws to scratch DRAM
        // (~2x slowdown on Q4_K/Q5_K/Q6_K); switch to N = 1 for R >= 3 to stay zero-spill.
        if (R >= 3 || (n <= 512 && (!w2 || n2 <= 512))) {
            constexpr int N = 1;
            const unsigned grid = (n + 4 * N - 1) / (4 * N) + (w2 ? (n2 + 4 * N - 1) / (4 * N) : 0);
            batched_kquant<Type, R, N, Gated, S4><<<grid, 128, 0, s>>>(
                w, y, n, w2, y2, n2, static_cast<const block_q8_1*>(x), k, gate);
        } else {
            constexpr int N = 2;
            const unsigned grid = (n + 4 * N - 1) / (4 * N) + (w2 ? (n2 + 4 * N - 1) / (4 * N) : 0);
            batched_kquant<Type, R, N, Gated, S4><<<grid, 128, 0, s>>>(
                w, y, n, w2, y2, n2, static_cast<const block_q8_1*>(x), k, gate);
        }
    };
    if (strided4) launch(std::true_type{});
    else launch(std::false_type{});
}

template<int R, bool Sigmoid, bool GateBf16 = false>
__global__ void __launch_bounds__(512) shared_gate_up_swiglu_quant_q5k(
    const block_q5_K* gate, const block_q5_K* up, const block_q8_1* xq, block_q8_1* q,
    float limit, const void* gate_weights, const float* x, float* sigmoid_gate) {
    constexpr int lanes = 32, sh_width = 512, nb = fp32_k / 256, x_blocks = fp32_k / lanes, P = ts::pow2_ceil(R);
    __shared__ float partial[16][P];
    if (blockIdx.x == sh_width / lanes) {
        device::fp32_column<P, Sigmoid, R, 512, GateBf16>(gate_weights, x, sigmoid_gate, 1, R, partial);
        return;
    }
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int part = lane & 15, sub = lane >> 4;
    const int base = int(blockIdx.x) * lanes;
    __shared__ float vals[2][R][lanes];
#if defined(__MUSA_BUILD__)
    __shared__ float s_g[512];
    __shared__ float s_u[512];
    const int rbase = warp << 5;
    // Wave 18: keep load_x shared across all 4 Q5_K columns while holding only ONE Weight<13>
    // live at a time (cuts peak live weight registers by 75% vs 4 live weights), and fold
    // the 32-lane SMEM reduction to 2 barriers (4-way + 8-way).
    float ga[2][R]{}, ua[2][R]{};
    const int col0 = base + warp * 2;
    for (int b_off = 0; b_off < nb; b_off += 2) {
        const int kb = b_off + sub;
        Weight<13>::XCache xc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            xc[r] = Weight<13>::load_x(xq + size_t(r) * x_blocks + kb * 8, part);
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const Weight<13> gw = Weight<13>::load(gate[size_t(col0 + c) * nb + kb], part, nullptr);
#pragma unroll
            for (int r = 0; r < R; ++r) ga[c][r] += gw.apply_x(xc[r]);
            const Weight<13> uw = Weight<13>::load(up[size_t(col0 + c) * nb + kb], part, nullptr);
#pragma unroll
            for (int r = 0; r < R; ++r) ua[c][r] += uw.apply_x(xc[r]);
        }
    }
    for (int c = 0; c < 2; ++c) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            s_g[tid] = ga[c][r];
            s_u[tid] = ua[c][r];
            __syncthreads();
            if (lane < 8) {
                s_g[rbase + lane] = (s_g[rbase + lane] + s_g[rbase + lane + 8]) +
                                    (s_g[rbase + lane + 16] + s_g[rbase + lane + 24]);
                s_u[rbase + lane] = (s_u[rbase + lane] + s_u[rbase + lane + 8]) +
                                    (s_u[rbase + lane + 16] + s_u[rbase + lane + 24]);
            }
            __syncthreads();
            if (lane == 0) {
                vals[0][r][warp * 2 + c] = device::musa_smem_sum8(s_g + rbase);
                vals[1][r][warp * 2 + c] = device::musa_smem_sum8(s_u + rbase);
            }
            __syncthreads();
        }
    }
#else
    for (int c = 0; c < 2; ++c) {
        const int col = base + warp * 2 + c;
        float ga[R]{}, ua[R]{};
        for (int b_off = 0; b_off < nb; b_off += 2) {
            const int kb = b_off + sub;
            const Weight<13> g0 = Weight<13>::load(gate[size_t(col) * nb + kb], part, nullptr);
            const Weight<13> u0 = Weight<13>::load(up[size_t(col) * nb + kb], part, nullptr);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const auto xc = Weight<13>::load_x(xq + size_t(r) * x_blocks + kb * 8, part);
                ga[r] += g0.apply_x(xc);
                ua[r] += u0.apply_x(xc);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float gs = ga[r], us = ua[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gs += shfl_xor_warp(gs, off);
                us += shfl_xor_warp(us, off);
            }
            if (lane == 0) {
                vals[0][r][warp * 2 + c] = gs;
                vals[1][r][warp * 2 + c] = us;
            }
        }
    }
#endif
    __syncthreads();
#if defined(__MUSA_BUILD__)
    for (int r0 = 0; r0 < R; r0 += 16) {
        const int r = r0 + warp;
        const bool active = r < R;
        const float v = active ? device::swiglu(vals[0][r][lane], vals[1][r][lane], limit) : 0.0f;
        block_q8_1* dst = active ? (q + size_t(r) * (sh_width / lanes) + blockIdx.x) : nullptr;
        device::musa_smem_quantize32(s_g, s_u, tid, v, active, dst);
        if (r0 + 16 < R) __syncthreads();
    }
#else
    for (int r = warp; r < R; r += 16) {
        const float v = device::swiglu(vals[0][r][lane], vals[1][r][lane], limit);
        device::quantize(v, lane, q + size_t(r) * (sh_width / lanes) + blockIdx.x);
    }
#endif
}

bool kquant_supported(int type, int k, int n, int rows) {
    return (type == 12 || type == 13 || type == 14) && k > 0 && k % 256 == 0 &&
           n > 0 && rows >= 1 && rows <= max_rows;
}

void dense_typed(int type, const void* w, const void* x, float* y, int k, int n, int rows, void* stream,
                 const void* w2, float* y2, int n2) {
    if (type == 8) {
        dense(w, x, y, k, n, rows, stream, w2, y2, n2);
        return;
    }
    auto s = static_cast<hipStream_t>(stream);
#define HERD_KQ_R(T, R) case R: launch_kquant<T, R, false>(w, x, y, k, n, w2, y2, n2, nullptr, s); break
#define HERD_KQ_ALL(T) \
    HERD_KQ_R(T, 1);  HERD_KQ_R(T, 2);  HERD_KQ_R(T, 3);  HERD_KQ_R(T, 4); \
    HERD_KQ_R(T, 5);  HERD_KQ_R(T, 6);  HERD_KQ_R(T, 7);  HERD_KQ_R(T, 8); \
    HERD_KQ_R(T, 9);  HERD_KQ_R(T, 10); HERD_KQ_R(T, 11); HERD_KQ_R(T, 12); \
    HERD_KQ_R(T, 13); HERD_KQ_R(T, 14); HERD_KQ_R(T, 15); HERD_KQ_R(T, 16)
    switch (type) {
    case 12:
        switch (rows) { HERD_KQ_ALL(12); default: std::abort(); }
        break;
    case 13:
        switch (rows) { HERD_KQ_ALL(13); default: std::abort(); }
        break;
    case 14:
        switch (rows) { HERD_KQ_ALL(14); default: std::abort(); }
        break;
    default: std::abort();
    }
#undef HERD_KQ_ALL
#undef HERD_KQ_R
    check_launch("batched K-quant");
}

void shared_gate_up_typed(int type, const void* gate, const void* up, const void* xq, void* q, int rows,
                          float limit, void* stream, const void* gate_weights, const float* x,
                          float* sigmoid_gate, bool defer_sum, bool gate_bf16) {
#if defined(__HIP_PLATFORM_AMD__)
    if (type == 8 && !defer_sum) {
        shared_gate_up_q8(gate, up, xq, q, rows, limit, stream, gate_weights, x, sigmoid_gate, gate_bf16);
        return;
    }
#endif
    if (type != 13) std::abort();
    const auto* g = static_cast<const block_q5_K*>(gate);
    const auto* u = static_cast<const block_q5_K*>(up);
    const auto* in = static_cast<const block_q8_1*>(xq);
    auto* out = static_cast<block_q8_1*>(q);
    auto s = static_cast<hipStream_t>(stream);
    constexpr int tiles = 512 / 32 + 1;
    auto dispatch = [&](auto bf16_tag) {
        constexpr bool B = decltype(bf16_tag)::value;
        switch (rows) {
#define HERD_Q5K_SH(R) case R: \
    if (defer_sum) shared_gate_up_swiglu_quant_q5k<R, false, B><<<tiles, 512, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate); \
    else shared_gate_up_swiglu_quant_q5k<R, true, B><<<tiles, 512, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate); break
        HERD_Q5K_SH(1);  HERD_Q5K_SH(2);  HERD_Q5K_SH(3);  HERD_Q5K_SH(4);
        HERD_Q5K_SH(5);  HERD_Q5K_SH(6);  HERD_Q5K_SH(7);  HERD_Q5K_SH(8);
        HERD_Q5K_SH(9);  HERD_Q5K_SH(10); HERD_Q5K_SH(11); HERD_Q5K_SH(12);
        HERD_Q5K_SH(13); HERD_Q5K_SH(14); HERD_Q5K_SH(15); HERD_Q5K_SH(16);
#undef HERD_Q5K_SH
        default: std::abort();
        }
    };
    if (gate_bf16) dispatch(std::true_type{});
    else dispatch(std::false_type{});
    check_launch("shared Q5_K gate/up SwiGLU Q8_1");
}

void gated_down_typed(int type, const void* w, const void* x, float* y, int k, int n, int rows,
                      const float* gate, void* stream) {
    if (type == 8 && gate) {
        gated_down(w, x, y, n, rows, gate, stream);
        return;
    }
    auto s = static_cast<hipStream_t>(stream);
    if (type == 8) {
        dense(w, x, y, k, n, rows, stream);
        return;
    }
    if (type != 13) std::abort();
#define HERD_Q5K_DN(R) case R: \
    if (gate) launch_kquant<13, R, true>(w, x, y, k, n, nullptr, nullptr, 0, gate, s); \
    else launch_kquant<13, R, false>(w, x, y, k, n, nullptr, nullptr, 0, nullptr, s); break
    switch (rows) {
    HERD_Q5K_DN(1);  HERD_Q5K_DN(2);  HERD_Q5K_DN(3);  HERD_Q5K_DN(4);
    HERD_Q5K_DN(5);  HERD_Q5K_DN(6);  HERD_Q5K_DN(7);  HERD_Q5K_DN(8);
    HERD_Q5K_DN(9);  HERD_Q5K_DN(10); HERD_Q5K_DN(11); HERD_Q5K_DN(12);
    HERD_Q5K_DN(13); HERD_Q5K_DN(14); HERD_Q5K_DN(15); HERD_Q5K_DN(16);
    default: std::abort();
    }
#undef HERD_Q5K_DN
    check_launch("gated Q5_K down");
}

namespace {

__device__ __forceinline__ float q4_gr_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ int q4_gr_sub32_u6x4(unsigned x) {
    return static_cast<int>(((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

// Single-CTA 32-column fused GR Up GEMV + Sigmoid Gate + Stream Mean + block-local Q8_1 quant.
// Owns 1 complete Q8_1 block (32 columns) so quantization uses only intra-CTA __syncthreads()
// with zero __threadfence(), zero atomicAdd(), and 8x less global lo_xq traffic.
// On MUSA mp_21 (warpSize=128, 32 MPs), 512 threads/CTA (16 logical 32-lane warps = 4 native
// warps/CTA, 2 CTAs/MP) saturates latency hiding across all 32 MPs with only 5.6 KiB SMEM.
#if defined(__MUSA_BUILD__)
constexpr int kGrUpThreads = 512;
#else
constexpr int kGrUpThreads = 128;
#endif

template<int MAX_T, bool QUANT, int Threads = kGrUpThreads>
__global__ void __launch_bounds__(Threads)
q4_gr_up_q6k_nofence_kernel(const block_q6_K* __restrict__ w_up,
                            const block_q8_1* __restrict__ lo_xq,
                            const float* __restrict__ xn,
                            float* __restrict__ mixed,
                            block_q8_1* __restrict__ mixed_xq,
                            int n_embd, int hc, int hc_lr, int rows,
                            const float* __restrict__ lo_f32 = nullptr) {
    constexpr int warps = Threads >> 5;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];
#if defined(__MUSA_BUILD__)
    __shared__ float s_qabs[Threads];
    __shared__ float s_qval[Threads];
#endif

    const int d0 = int(blockIdx.x) << 5;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

#if defined(__MUSA_BUILD__)
    if (!lo_xq && lo_f32) {
        // Wave 12: zero-shfl in-SMEM Q8_1 quantization directly from 1 KiB FP32 lo_f32
        // (eliminates global lo_xq traffic and enables 33-CTA 32-MP saturated q4_gr_down).
        const int total_blks = rows * nb_q8;
        for (int b_off = 0; b_off < total_blks; b_off += warps) {
            const int gb = b_off + warp;
            const bool active = gb < total_blks;
            const int t = active ? (gb / nb_q8) : 0;
            const int b = active ? (gb - t * nb_q8) : 0;
            const float xv = active ? lo_f32[size_t(t) * hc_lr + (b << 5) + lane] : 0.0f;
            const int base = warp << 5;
            s_qabs[tid] = fabsf(xv);
            __syncthreads();
            if (lane < 8) {
                s_qabs[base + lane] = fmaxf(fmaxf(s_qabs[base + lane], s_qabs[base + lane + 8]),
                                            fmaxf(s_qabs[base + lane + 16], s_qabs[base + lane + 24]));
            }
            __syncthreads();
            if (lane == 0) s_qabs[base] = device::musa_smem_max8(s_qabs + base);
            __syncthreads();
            if (active) {
                const float peak = s_qabs[base];
                const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(peak, 127.0f));
                reinterpret_cast<int8_t*>(s_u[t])[(b << 5) + lane] = strata::kernels::q8_1_quant(xv, d, peak);
                if (lane == 0) s_d8[t][b] = __half2float(__float2half(d));
            }
            __syncthreads();
        }
    } else
#endif
    {
        const int u_per = nb_q8 * 8;
        const int total_u = rows * u_per;
        for (int i = tid; i < total_u; i += Threads) {
            const int t = i / u_per;
            const int rem = i - t * u_per;
            const int b = rem >> 3;
            const int q = rem & 7;
            const block_q8_1* xb = lo_xq + size_t(t) * nb_q8 + b;
            s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
            if (q == 0) s_d8[t][b] = __low2float(xb->ds);
        }
        __syncthreads();
    }

    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;
    const float inv_hc = 1.0f / float(hc);

    for (int col = warp; col < 32; col += warps) {
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t wrow = size_t(c) * n_embd + size_t(d);
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int kbx = 0; kbx < nb256; ++kbx) {
                const block_q6_K* wb = w_up + wrow * nb256 + kbx;
                const unsigned vl = word2(wb->ql, lane);
                const unsigned vh = word2(wb->qh, qh_i) >> vh_shift;
                const int sc0 = wb->scales[scale_offset];
                const int sc1 = wb->scales[scale_offset + 4];
                const float dw = __half2float(wb->d);
                const int vi0 = q4_gr_sub32_u6x4((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u));
                const int vi1 = q4_gr_sub32_u6x4(((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u));
                const int b0 = (kbx << 3) + bq8_offset;
                const int b1 = b0 + 2;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const int u0 = s_u[t][(b0 << 3) + q_lane];
                        const int u1 = s_u[t][(b1 << 3) + q_lane];
                        const float p0 = s_d8[t][b0] * float(dot4(vi0, u0) * sc0);
                        const float sumf = fmaf(s_d8[t][b1], float(dot4(vi1, u1) * sc1), p0);
                        acc[t] += dw * sumf;
                    }
                }
            }
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
#if defined(__MUSA_BUILD__)
                    const float gt = device::musa_smem_sum_subwarp<32>(s_qabs, tid, acc[t]);
#else
                    const float gt = device::warp_sum(acc[t]);
#endif
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) {
                const float xv = xn[(size_t(lane) * hc + c) * n_embd + size_t(d)];
                mix_lane = fmaf(xv, q4_gr_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float out_v = mix_lane * inv_hc;
            mixed[size_t(lane) * n_embd + size_t(d)] = out_v;
            if constexpr (QUANT) s_mix[lane][col] = out_v;
        }
    }

    if constexpr (QUANT) {
        __syncthreads();
        const int nb_out = n_embd >> 5;
#if defined(__MUSA_BUILD__)
        for (int t0 = 0; t0 < rows; t0 += warps) {
            const int t = t0 + warp;
            const bool active = t < rows;
            const float qv = active ? s_mix[t][lane] : 0.0f;
            block_q8_1* dst = active ? (mixed_xq + size_t(t) * nb_out + blockIdx.x) : nullptr;
            device::musa_smem_quantize32(s_qabs, s_qval, tid, qv, active, dst);
            if (t0 + warps < rows) __syncthreads();
        }
#else
        for (int t = warp; t < rows; t += warps) {
            device::quantize(s_mix[t][lane], lane, mixed_xq + size_t(t) * nb_out + blockIdx.x);
        }
#endif
    }
}

template<int MAX_T, bool QUANT, int Threads = kGrUpThreads>
__global__ void __launch_bounds__(Threads)
q4_gr_up_q8_nofence_kernel(const block_q8_0* __restrict__ w_up,
                           const block_q8_1* __restrict__ lo_xq,
                           const float* __restrict__ xn,
                           float* __restrict__ mixed,
                           block_q8_1* __restrict__ mixed_xq,
                           int n_embd, int hc, int hc_lr, int rows,
                           const float* __restrict__ lo_f32 = nullptr) {
    constexpr int warps = Threads >> 5;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];
#if defined(__MUSA_BUILD__)
    __shared__ float s_qabs[Threads];
    __shared__ float s_qval[Threads];
#endif

    const int d0 = int(blockIdx.x) << 5;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb_q8 = hc_lr >> 5;
    const int n_pairs = nb_q8 << 2;

#if defined(__MUSA_BUILD__)
    if (!lo_xq && lo_f32) {
        const int total_blks = rows * nb_q8;
        for (int b_off = 0; b_off < total_blks; b_off += warps) {
            const int gb = b_off + warp;
            const bool active = gb < total_blks;
            const int t = active ? (gb / nb_q8) : 0;
            const int b = active ? (gb - t * nb_q8) : 0;
            const float xv = active ? lo_f32[size_t(t) * hc_lr + (b << 5) + lane] : 0.0f;
            const int base = warp << 5;
            s_qabs[tid] = fabsf(xv);
            __syncthreads();
            if (lane < 8) {
                s_qabs[base + lane] = fmaxf(fmaxf(s_qabs[base + lane], s_qabs[base + lane + 8]),
                                            fmaxf(s_qabs[base + lane + 16], s_qabs[base + lane + 24]));
            }
            __syncthreads();
            if (lane == 0) s_qabs[base] = device::musa_smem_max8(s_qabs + base);
            __syncthreads();
            if (active) {
                const float peak = s_qabs[base];
                const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(peak, 127.0f));
                reinterpret_cast<int8_t*>(s_u[t])[(b << 5) + lane] = strata::kernels::q8_1_quant(xv, d, peak);
                if (lane == 0) s_d8[t][b] = __half2float(__float2half(d));
            }
            __syncthreads();
        }
    } else
#endif
    {
        const int u_per = nb_q8 * 8;
        const int total_u = rows * u_per;
        for (int i = tid; i < total_u; i += Threads) {
            const int t = i / u_per;
            const int rem = i - t * u_per;
            const int b = rem >> 3;
            const int q = rem & 7;
            const block_q8_1* xb = lo_xq + size_t(t) * nb_q8 + b;
            s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
            if (q == 0) s_d8[t][b] = __low2float(xb->ds);
        }
        __syncthreads();
    }

    const float inv_hc = 1.0f / float(hc);
    for (int col = warp; col < 32; col += warps) {
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const block_q8_0* wrow = w_up + (size_t(c) * n_embd + size_t(d)) * nb_q8;
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int p = lane; p < n_pairs; p += 32) {
                const int b = p >> 2;
                const int iqs = (p & 3) << 1;
                const block_q8_0* wb = wrow + b;
                const int v0 = static_cast<int>(word2(wb->qs, iqs));
                const int v1 = static_cast<int>(word2(wb->qs, iqs + 1));
                const float dw = __half2float(wb->d);
                const int base = (b << 3) + iqs;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        int sumi = dot4(v0, s_u[t][base]);
                        sumi = dot4(v1, s_u[t][base + 1], sumi);
                        acc[t] += dw * s_d8[t][b] * float(sumi);
                    }
                }
            }
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
#if defined(__MUSA_BUILD__)
                    const float gt = device::musa_smem_sum_subwarp<32>(s_qabs, tid, acc[t]);
#else
                    const float gt = device::warp_sum(acc[t]);
#endif
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) {
                const float xv = xn[(size_t(lane) * hc + c) * n_embd + size_t(d)];
                mix_lane = fmaf(xv, q4_gr_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float out_v = mix_lane * inv_hc;
            mixed[size_t(lane) * n_embd + size_t(d)] = out_v;
            if constexpr (QUANT) s_mix[lane][col] = out_v;
        }
    }

    if constexpr (QUANT) {
        __syncthreads();
        const int nb_out = n_embd >> 5;
#if defined(__MUSA_BUILD__)
        for (int t0 = 0; t0 < rows; t0 += warps) {
            const int t = t0 + warp;
            const bool active = t < rows;
            const float qv = active ? s_mix[t][lane] : 0.0f;
            block_q8_1* dst = active ? (mixed_xq + size_t(t) * nb_out + blockIdx.x) : nullptr;
            device::musa_smem_quantize32(s_qabs, s_qval, tid, qv, active, dst);
            if (t0 + warps < rows) __syncthreads();
        }
#else
        for (int t = warp; t < rows; t += warps) {
            device::quantize(s_mix[t][lane], lane, mixed_xq + size_t(t) * nb_out + blockIdx.x);
        }
#endif
    }
}

template<int MAX_T, bool QUANT>
__global__ void __launch_bounds__(1024)
q4_gr_down_q8_nofence_kernel(const block_q8_0* __restrict__ w_down,
                             const block_q8_1* __restrict__ xn_xq,
                             float* __restrict__ lo,
                             block_q8_1* __restrict__ lo_xq,
                             float* __restrict__ inject,
                             int hc_dim, int hc_lr, int hc, int rows) {
    constexpr bool use_smem = (MAX_T <= 2);
    __shared__ float s_lo[MAX_T][32];
    __shared__ int s_xq[use_smem ? MAX_T : 1][use_smem ? (128 * 8) : 1];
    __shared__ float s_xd[use_smem ? MAX_T : 1][use_smem ? 128 : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = hc_dim >> 5;
    const bool is_inj = int(blockIdx.x) == (hc_lr >> 5);
    const int col_base = is_inj ? hc_lr : int(blockIdx.x) * 32;
    const int col_cnt = is_inj ? hc : 32;
    const float inv_hc = 1.0f / float(hc);

    const block_q8_0* wrow = w_down + size_t(col_base + (warp < col_cnt ? warp : 0)) * nb;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    if constexpr (use_smem) {
        const int lb = tid >> 3;
        const int lq = tid & 7;
        for (int b0 = 0; b0 < nb; b0 += 128) {
            const int blk_cnt = min(128, nb - b0);
            if (lb < blk_cnt) {
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const block_q8_1* xb = xn_xq + size_t(t) * nb + b0 + lb;
                        s_xq[t][tid] = reinterpret_cast<const int*>(xb->qs)[lq];
                        if (lq == 0) s_xd[t][lb] = __low2float(xb->ds);
                    }
                }
            }
            __syncthreads();
            if (warp < col_cnt) {
                const int pair_cnt = blk_cnt << 2;
                for (int p = lane; p < pair_cnt; p += 32) {
                    const int b = p >> 2;
                    const int iqs = (p & 3) << 1;
                    const block_q8_0* wb = wrow + b0 + b;
                    const int v0 = static_cast<int>(word2(wb->qs, iqs));
                    const int v1 = static_cast<int>(word2(wb->qs, iqs + 1));
                    const float dw = __half2float(wb->d);
                    const int base = (b << 3) + iqs;
#pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (t < rows) {
                            int sumi = dot4(v0, s_xq[t][base]);
                            sumi = dot4(v1, s_xq[t][base + 1], sumi);
                            acc[t] += dw * s_xd[t][b] * float(sumi);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if (warp < col_cnt) {
        const int n_pairs = nb << 2;
        for (int p = lane; p < n_pairs; p += 32) {
            const int b = p >> 2;
            const int iqs = (p & 3) << 1;
            const block_q8_0* wb = wrow + b;
            const int v0 = static_cast<int>(word2(wb->qs, iqs));
            const int v1 = static_cast<int>(word2(wb->qs, iqs + 1));
            const float dw = __half2float(wb->d);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const block_q8_1* xb = xn_xq + size_t(t) * nb + b;
                    const int* xqs = reinterpret_cast<const int*>(xb->qs);
                    int sumi = dot4(v0, xqs[iqs]);
                    sumi = dot4(v1, xqs[iqs + 1], sumi);
                    acc[t] += dw * __low2float(xb->ds) * float(sumi);
                }
            }
        }
    }

    if (warp < col_cnt) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float v = device::warp_sum(acc[t]);
                if (lane == 0) {
                    if (is_inj) {
                        if (inject) inject[size_t(t) * hc + warp] = v;
                    } else {
                        const float scaled = v * inv_hc;
                        const float sv = scaled * q4_gr_sigmoid(scaled);
                        lo[size_t(t) * hc_lr + col_base + warp] = sv;
                        if constexpr (QUANT) s_lo[t][warp] = sv;
                    }
                }
            }
        }
    }

    if constexpr (QUANT) {
        if (is_inj) return;
        __syncthreads();
        if (warp < rows) {
            device::quantize(s_lo[warp][lane], lane, lo_xq + size_t(warp) * (hc_lr >> 5) + blockIdx.x);
        }
    }
}

#if defined(__MUSA_BUILD__)
// Wave 12: 33-CTA x 256-thread zero-shfl q4_gr_down saturating all 32 MTT S80 MPs (3.7x higher CTA concurrency
// than the 9-CTA 1024-thread layout). Writes FP32 lo (1 KiB) + inject, leaving Q8_1 quantization in-SMEM to q4_gr_up.
template<int MAX_T>
__global__ void __launch_bounds__(256)
q4_gr_down_q8_musa_32cta_kernel(const block_q8_0* __restrict__ w_down,
                                const block_q8_1* __restrict__ xn_xq,
                                float* __restrict__ lo,
                                float* __restrict__ inject,
                                int hc_dim, int hc_lr, int hc, int rows) {
    constexpr bool use_smem = (MAX_T <= 2);
    __shared__ int s_xq[use_smem ? MAX_T : 1][use_smem ? (64 * 8) : 1];
    __shared__ float s_xd[use_smem ? MAX_T : 1][use_smem ? 64 : 1];
    __shared__ float s_red[MAX_T][256];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = hc_dim >> 5;
    const bool is_inj = int(blockIdx.x) == (hc_lr >> 3);
    const int col_base = is_inj ? hc_lr : int(blockIdx.x) * 8;
    const int col_cnt = is_inj ? hc : 8;
    const float inv_hc = 1.0f / float(hc);

    const block_q8_0* wrow = w_down + size_t(col_base + (warp < col_cnt ? warp : 0)) * nb;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    if constexpr (use_smem) {
        const int lb0 = tid >> 3;
        const int lq = tid & 7;
        for (int b0 = 0; b0 < nb; b0 += 64) {
            const int blk_cnt = min(64, nb - b0);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int lb = lb0 + half * 32;
                if (lb < blk_cnt) {
#pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (t < rows) {
                            const block_q8_1* xb = xn_xq + size_t(t) * nb + b0 + lb;
                            s_xq[t][(lb << 3) + lq] = reinterpret_cast<const int*>(xb->qs)[lq];
                            if (lq == 0) s_xd[t][lb] = __low2float(xb->ds);
                        }
                    }
                }
            }
            __syncthreads();
            if (warp < col_cnt) {
                const int pair_cnt = blk_cnt << 2;
                for (int p = lane; p < pair_cnt; p += 32) {
                    const int b = p >> 2;
                    const int iqs = (p & 3) << 1;
                    const block_q8_0* wb = wrow + b0 + b;
                    const int v0 = static_cast<int>(word2(wb->qs, iqs));
                    const int v1 = static_cast<int>(word2(wb->qs, iqs + 1));
                    const float dw = __half2float(wb->d);
                    const int base = (b << 3) + iqs;
#pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (t < rows) {
                            int sumi = dot4(v0, s_xq[t][base]);
                            sumi = dot4(v1, s_xq[t][base + 1], sumi);
                            acc[t] += dw * s_xd[t][b] * float(sumi);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if (warp < col_cnt) {
        const int n_pairs = nb << 2;
        for (int p = lane; p < n_pairs; p += 32) {
            const int b = p >> 2;
            const int iqs = (p & 3) << 1;
            const block_q8_0* wb = wrow + b;
            const int v0 = static_cast<int>(word2(wb->qs, iqs));
            const int v1 = static_cast<int>(word2(wb->qs, iqs + 1));
            const float dw = __half2float(wb->d);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const block_q8_1* xb = xn_xq + size_t(t) * nb + b;
                    const int* xqs = reinterpret_cast<const int*>(xb->qs);
                    int sumi = dot4(v0, xqs[iqs]);
                    sumi = dot4(v1, xqs[iqs + 1], sumi);
                    acc[t] += dw * __low2float(xb->ds) * float(sumi);
                }
            }
        }
    }

    const int rbase = warp << 5;
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) s_red[t][tid] = acc[t];
    __syncthreads();
    if (lane < 8) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            s_red[t][rbase + lane] = (s_red[t][rbase + lane] + s_red[t][rbase + lane + 8]) +
                                     (s_red[t][rbase + lane + 16] + s_red[t][rbase + lane + 24]);
        }
    }
    __syncthreads();
    if (lane == 0 && warp < col_cnt) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float v = device::musa_smem_sum8(s_red[t] + rbase);
                if (is_inj) {
                    if (inject) inject[size_t(t) * hc + warp] = v;
                } else {
                    const float scaled = v * inv_hc;
                    lo[size_t(t) * hc_lr + col_base + warp] = scaled * q4_gr_sigmoid(scaled);
                }
            }
        }
    }
}
#endif

template<int MAX_T>
void launch_q4_gr_down_q8_nofence(const void* w_down, const void* xn_xq,
                                  float* lo, void* lo_xq, float* inject,
                                  int blocks, int hc_dim, int hc_lr, int hc, int rows, hipStream_t s) {
    if (lo_xq)
        q4_gr_down_q8_nofence_kernel<MAX_T, true><<<blocks, 1024, 0, s>>>(
            static_cast<const block_q8_0*>(w_down), static_cast<const block_q8_1*>(xn_xq),
            lo, static_cast<block_q8_1*>(lo_xq), inject, hc_dim, hc_lr, hc, rows);
#if defined(__MUSA_BUILD__)
    else if ((hc_lr % 8) == 0 && hc <= 8) {
        const bool fused_inj = blocks > (hc_lr >> 5);
        const int blocks32 = (hc_lr >> 3) + (fused_inj ? 1 : 0);
        q4_gr_down_q8_musa_32cta_kernel<MAX_T><<<blocks32, 256, 0, s>>>(
            static_cast<const block_q8_0*>(w_down), static_cast<const block_q8_1*>(xn_xq),
            lo, inject, hc_dim, hc_lr, hc, rows);
    }
#endif
    else
        q4_gr_down_q8_nofence_kernel<MAX_T, false><<<blocks, 1024, 0, s>>>(
            static_cast<const block_q8_0*>(w_down), static_cast<const block_q8_1*>(xn_xq),
            lo, nullptr, inject, hc_dim, hc_lr, hc, rows);
}

template<int MAX_T>
void launch_q4_gr_up_q6k_nofence(const void* w_up, const void* lo_xq, const float* xn,
                                 float* mixed, void* mixed_xq,
                                 int blocks, int n_embd, int hc, int hc_lr, int rows, hipStream_t s,
                                 const float* lo_f32 = nullptr) {
    if (mixed_xq)
        q4_gr_up_q6k_nofence_kernel<MAX_T, true><<<blocks, kGrUpThreads, 0, s>>>(
            static_cast<const block_q6_K*>(w_up), static_cast<const block_q8_1*>(lo_xq),
            xn, mixed, static_cast<block_q8_1*>(mixed_xq), n_embd, hc, hc_lr, rows, lo_f32);
    else
        q4_gr_up_q6k_nofence_kernel<MAX_T, false><<<blocks, kGrUpThreads, 0, s>>>(
            static_cast<const block_q6_K*>(w_up), static_cast<const block_q8_1*>(lo_xq),
            xn, mixed, nullptr, n_embd, hc, hc_lr, rows, lo_f32);
}

template<int MAX_T>
void launch_q4_gr_up_q8_nofence(const void* w_up, const void* lo_xq, const float* xn,
                                float* mixed, void* mixed_xq,
                                int blocks, int n_embd, int hc, int hc_lr, int rows, hipStream_t s,
                                const float* lo_f32 = nullptr) {
    if (mixed_xq)
        q4_gr_up_q8_nofence_kernel<MAX_T, true><<<blocks, kGrUpThreads, 0, s>>>(
            static_cast<const block_q8_0*>(w_up), static_cast<const block_q8_1*>(lo_xq),
            xn, mixed, static_cast<block_q8_1*>(mixed_xq), n_embd, hc, hc_lr, rows, lo_f32);
    else
        q4_gr_up_q8_nofence_kernel<MAX_T, false><<<blocks, kGrUpThreads, 0, s>>>(
            static_cast<const block_q8_0*>(w_up), static_cast<const block_q8_1*>(lo_xq),
            xn, mixed, nullptr, n_embd, hc, hc_lr, rows, lo_f32);
}

#if defined(__MUSA_BUILD__)
struct MixedPlan {
    int count;
    int types[8];
    const void* w[8];
    float* y[8];
    int n_out[8];
    int tile_off[9];
};

template<int Type, int R, int N, bool Strided4>
__device__ __forceinline__ void mixed_kquant_tile(
    const void* w_raw, float* y_out, int y_n, const block_q8_1* x, int k, int tile,
    float (*s_red)[128]) {
    using W = Weight<Type>;
    using Block = typename W::Block;
    const auto* wb = static_cast<const Block*>(w_raw);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int output = (tile * 4 + warp) * N;
    const bool valid_warp = output < y_n;
    const int part = lane & (W::lanes_per_block - 1);
    constexpr int blk_per_wave = 32 / W::lanes_per_block;
    constexpr int bpi = 4 * blk_per_wave;
    const int sub = blk_per_wave > 1 ? (lane / W::lanes_per_block) : 0;
    const int nb = k >> 8;
    const int x_blocks = k >> 5;
    float acc[R][N]{};
    if (valid_warp) {
        if constexpr (!Strided4) {
            for (int k_base = sub; k_base < nb; k_base += blk_per_wave) {
                if constexpr (R == 1) {
                    const auto xc = W::load_x(x + size_t(k_base) * 8, part);
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int col = min(output + j, y_n - 1);
                        acc[0][j] += W::load(wb[size_t(col) * nb + k_base], part, nullptr).apply_x(xc);
                    }
                } else {
                    W ws[N];
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int col = min(output + j, y_n - 1);
                        ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const auto xc = W::load_x(x + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                        for (int j = 0; j < N; ++j) acc[r][j] += ws[j].apply_x(xc);
                    }
                }
            }
        } else {
            for (int w_idx = 0; w_idx < 4; ++w_idx) {
                float part_acc[R][N]{};
                for (int k_base = w_idx * blk_per_wave + sub; k_base < nb; k_base += bpi) {
                    if constexpr (R == 1) {
                        const auto xc = W::load_x(x + size_t(k_base) * 8, part);
#pragma unroll
                        for (int j = 0; j < N; ++j) {
                            const int col = min(output + j, y_n - 1);
                            part_acc[0][j] += W::load(wb[size_t(col) * nb + k_base], part, nullptr).apply_x(xc);
                        }
                    } else {
                        W ws[N];
#pragma unroll
                        for (int j = 0; j < N; ++j) {
                            const int col = min(output + j, y_n - 1);
                            ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const auto xc = W::load_x(x + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                            for (int j = 0; j < N; ++j) part_acc[r][j] += ws[j].apply_x(xc);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        if (w_idx == 0) acc[r][j] = part_acc[r][j];
                        else acc[r][j] += part_acc[r][j];
                    }
                }
            }
        }
    }
    constexpr int K = R * N;
    const int base = warp << 5;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < N; ++j)
            s_red[r * N + j][tid] = acc[r][j];
    __syncthreads();
    if (lane < 8) {
#pragma unroll
        for (int k0 = 0; k0 < K; ++k0) {
            s_red[k0][base + lane] = (s_red[k0][base + lane] + s_red[k0][base + lane + 8]) +
                                     (s_red[k0][base + lane + 16] + s_red[k0][base + lane + 24]);
        }
    }
    __syncthreads();
    if (lane == 0 && valid_warp) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (output + j < y_n) y_out[size_t(r) * y_n + output + j] = device::musa_smem_sum8(s_red[r * N + j] + base);
            }
        }
    }
}

template<int R, int N>
__device__ __forceinline__ void mixed_q8_tile(
    const void* w_raw, float* y_out, int y_n, const block_q8_1* x, int k, int tile,
    float (*s_red)[128]) {
    const auto* wb = static_cast<const block_q8_0*>(w_raw);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int output = (tile * 4 + warp) * N;
    const bool valid_warp = output < y_n;
    const int nb = k >> 5;
    float acc[R][N]{};
    if (valid_warp) {
        const int iqs = (lane & 3) << 1;
        const int b0 = lane >> 2;
        for (int b = b0; b < nb; b += 8) {
            if constexpr (R == 1) {
                const block_q8_1* bx = x + b;
                const int* xqs = reinterpret_cast<const int*>(bx->qs);
                const int x0 = xqs[iqs], x1 = xqs[iqs + 1];
                const float dx = __low2float(bx->ds);
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const int col = min(output + j, y_n - 1);
                    const block_q8_0* bw = wb + size_t(col) * nb + b;
                    const int v0 = static_cast<int>(word2(bw->qs, iqs));
                    const int v1 = static_cast<int>(word2(bw->qs, iqs + 1));
                    const int s = dot4(v1, x1, dot4(v0, x0, 0));
                    acc[0][j] += __half2float(bw->d) * dx * float(s);
                }
            } else {
                int v0[N], v1[N];
                float dw[N];
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const int col = min(output + j, y_n - 1);
                    const block_q8_0* bw = wb + size_t(col) * nb + b;
                    v0[j] = static_cast<int>(word2(bw->qs, iqs));
                    v1[j] = static_cast<int>(word2(bw->qs, iqs + 1));
                    dw[j] = __half2float(bw->d);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const block_q8_1* bx = x + size_t(r) * nb + b;
                    const int* xqs = reinterpret_cast<const int*>(bx->qs);
                    const int x0 = xqs[iqs], x1 = xqs[iqs + 1];
                    const float dx = __low2float(bx->ds);
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int s = dot4(v1[j], x1, dot4(v0[j], x0, 0));
                        acc[r][j] += dw[j] * dx * float(s);
                    }
                }
            }
        }
    }
    constexpr int K = R * N;
    const int base = warp << 5;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < N; ++j)
            s_red[r * N + j][tid] = acc[r][j];
    __syncthreads();
    if (lane < 8) {
#pragma unroll
        for (int k0 = 0; k0 < K; ++k0) {
            s_red[k0][base + lane] = (s_red[k0][base + lane] + s_red[k0][base + lane + 8]) +
                                     (s_red[k0][base + lane + 16] + s_red[k0][base + lane + 24]);
        }
    }
    __syncthreads();
    if (lane == 0 && valid_warp) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (output + j < y_n) y_out[size_t(r) * y_n + output + j] = device::musa_smem_sum8(s_red[r * N + j] + base);
            }
        }
    }
}

// Type-specialized single-launch mixed kernels avoid cross-type register pressure bloat on mp_21.
template<int R, int N>
__global__ void __launch_bounds__(128, (R == 1 || (R <= 2 && N == 2)) ? 4 : 2)
batched_mixed_q8_musa(MixedPlan plan, const block_q8_1* __restrict__ x, int k) {
    __shared__ float s_red[R * N][128];
    int j = 0;
    while (j + 1 < plan.count && int(blockIdx.x) >= plan.tile_off[j + 1]) ++j;
    mixed_q8_tile<R, N>(plan.w[j], plan.y[j], plan.n_out[j], x, k, int(blockIdx.x) - plan.tile_off[j], s_red);
}

template<int R, int N, bool Strided4>
__global__ void __launch_bounds__(128, (R == 1 || (R <= 2 && N == 2)) ? 4 : 2)
batched_mixed_q4k_q8_musa(MixedPlan plan, const block_q8_1* __restrict__ x, int k) {
    __shared__ float s_red[R * N][128];
    int j = 0;
    while (j + 1 < plan.count && int(blockIdx.x) >= plan.tile_off[j + 1]) ++j;
    const int tile = int(blockIdx.x) - plan.tile_off[j];
    if (plan.types[j] == 12) mixed_kquant_tile<12, R, N, Strided4>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
    else mixed_q8_tile<R, N>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
}

template<int R, int N>
__global__ void __launch_bounds__(128, 2)
batched_mixed_musa(MixedPlan plan, const block_q8_1* __restrict__ x, int k) {
    __shared__ float s_red[R * N][128];
    int j = 0;
    while (j + 1 < plan.count && int(blockIdx.x) >= plan.tile_off[j + 1]) ++j;
    const int tile = int(blockIdx.x) - plan.tile_off[j];
    const bool s4_16 = (k >> 8) > 8;
    const bool s4_32 = (k >> 8) > 4;
    switch (plan.types[j]) {
    case 8:  mixed_q8_tile<R, N>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red); break;
    case 12:
        if (s4_16) mixed_kquant_tile<12, R, N, true>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        else mixed_kquant_tile<12, R, N, false>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        break;
    case 13:
        if (s4_16) mixed_kquant_tile<13, R, N, true>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        else mixed_kquant_tile<13, R, N, false>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        break;
    case 14:
        if (s4_32) mixed_kquant_tile<14, R, N, true>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        else mixed_kquant_tile<14, R, N, false>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        break;
    default: break;
    }
}

template<int R>
void launch_mixed_musa(const MixedPlan& plan, const block_q8_1* x, int k, bool all_q8, bool only_q4_q8, hipStream_t s) {
    constexpr int N = (R <= 2) ? 2 : 1;
    const int grid = plan.tile_off[plan.count];
    if (all_q8) {
        batched_mixed_q8_musa<R, N><<<grid, 128, 0, s>>>(plan, x, k);
    } else if (only_q4_q8) {
        if ((k >> 8) > 8) batched_mixed_q4k_q8_musa<R, N, true><<<grid, 128, 0, s>>>(plan, x, k);
        else batched_mixed_q4k_q8_musa<R, N, false><<<grid, 128, 0, s>>>(plan, x, k);
    } else {
        batched_mixed_musa<R, N><<<grid, 128, 0, s>>>(plan, x, k);
    }
}
#endif

} // namespace

bool mixed_typed(const MixedSpec& spec, const void* xq, int k, int rows, void* stream) {
#if defined(__MUSA_BUILD__)
    if (!xq || !stream || spec.count < 2 || spec.count > 8 || rows < 1 || rows > 8 || k <= 0) {
        return false;
    }
    const int cols_per_cta = (rows <= 2) ? 8 : 4;
    MixedPlan plan{};
    plan.count = spec.count;
    int off = 0;
    bool all_q8 = true, only_q4_q8 = true;
    for (int i = 0; i < spec.count; ++i) {
        const int tp = spec.types[i];
        if (!spec.w[i] || !spec.y[i] || spec.n_out[i] <= 0) return false;
        if (tp == 8) {
            if ((k % 32) != 0) return false;
        } else if (tp == 12 || tp == 13 || tp == 14) {
            if ((k % 256) != 0) return false;
            all_q8 = false;
            if (tp != 12) only_q4_q8 = false;
        } else {
            return false;
        }
        plan.types[i] = tp;
        plan.w[i] = spec.w[i];
        plan.y[i] = spec.y[i];
        plan.n_out[i] = spec.n_out[i];
        plan.tile_off[i] = off;
        off += (spec.n_out[i] + cols_per_cta - 1) / cols_per_cta;
    }
    plan.tile_off[spec.count] = off;
    if (off <= 0 || off > 65535) return false;
    auto s = static_cast<hipStream_t>(stream);
    const auto* x = static_cast<const block_q8_1*>(xq);
    switch (rows) {
    case 1: launch_mixed_musa<1>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 2: launch_mixed_musa<2>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 3: launch_mixed_musa<3>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 4: launch_mixed_musa<4>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 5: launch_mixed_musa<5>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 6: launch_mixed_musa<6>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 7: launch_mixed_musa<7>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 8: launch_mixed_musa<8>(plan, x, k, all_q8, only_q4_q8, s); break;
    default: return false;
    }
    check_launch("batched mixed MUSA");
    return true;
#else
    (void) spec; (void) xq; (void) k; (void) rows; (void) stream;
    return false;
#endif
}

bool q4_gr_down_nofence(int w_type, const void* w_down, const void* xn_xq,
                        float* lo, void* lo_xq, float* inject,
                        int hc_dim, int hc_lr, int hc, bool fused_inj, int rows, void* stream) {
    if (w_type != 8 || !w_down || !xn_xq || !lo || (lo_xq && lo_xq == xn_xq) ||
        rows < 1 || rows > 8 || hc < 1 || hc > 32 ||
        hc_dim <= 0 || (hc_dim % 32) != 0 || hc_lr <= 0 || (hc_lr % 32) != 0) {
        return false;
    }
    const int blocks = (hc_lr >> 5) + (fused_inj ? 1 : 0);
    auto s = static_cast<hipStream_t>(stream);
    if (rows == 1) launch_q4_gr_down_q8_nofence<1>(w_down, xn_xq, lo, lo_xq, inject, blocks, hc_dim, hc_lr, hc, rows, s);
    else if (rows <= 2) launch_q4_gr_down_q8_nofence<2>(w_down, xn_xq, lo, lo_xq, inject, blocks, hc_dim, hc_lr, hc, rows, s);
    else if (rows <= 4) launch_q4_gr_down_q8_nofence<4>(w_down, xn_xq, lo, lo_xq, inject, blocks, hc_dim, hc_lr, hc, rows, s);
    else launch_q4_gr_down_q8_nofence<8>(w_down, xn_xq, lo, lo_xq, inject, blocks, hc_dim, hc_lr, hc, rows, s);
    check_launch("q4_gr_down_q8_nofence");
    return true;
}

bool q4_gr_up_nofence(int w_type, const void* w_up, const void* lo_xq,
                      const float* xn, float* mixed, void* mixed_xq,
                      int n_embd, int hc, int hc_lr, int rows, void* stream,
                      const float* lo_f32) {
#if !defined(__MUSA_BUILD__)
    // Inline lo_f32 quantization in q4_gr_up_{q8,q6k}_nofence_kernel is MUSA-only;
    // fail closed on HIP/CUDA if lo_xq is null to prevent a GPU null-pointer fault.
    if (!lo_xq) return false;
#endif
    if (!w_up || (!lo_xq && !lo_f32) || !xn || !mixed ||
        rows < 1 || rows > 8 || hc < 1 || hc > 8 ||
        n_embd <= 0 || (n_embd % 32) != 0 || hc_lr <= 0 || hc_lr > 512) {
        return false;
    }
    const int blocks = n_embd >> 5;
    auto s = static_cast<hipStream_t>(stream);
    if (w_type == 14) {
        if ((hc_lr % 256) != 0) return false;
        if (rows == 1) launch_q4_gr_up_q6k_nofence<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else if (rows <= 2) launch_q4_gr_up_q6k_nofence<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else if (rows <= 4) launch_q4_gr_up_q6k_nofence<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else launch_q4_gr_up_q6k_nofence<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        check_launch("q4_gr_up_q6k_nofence");
        return true;
    }
    if (w_type == 8) {
        if ((hc_lr % 32) != 0) return false;
        if (rows == 1) launch_q4_gr_up_q8_nofence<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else if (rows <= 2) launch_q4_gr_up_q8_nofence<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else if (rows <= 4) launch_q4_gr_up_q8_nofence<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else launch_q4_gr_up_q8_nofence<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        check_launch("q4_gr_up_q8_nofence");
        return true;
    }
    return false;
}

