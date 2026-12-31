#if defined(__HIP_PLATFORM_AMD__) || defined(__MUSA_BUILD__)
template<int Type>
__device__ __forceinline__ void fused_expert_dot(
    const typename Weight<Type>::Block* w, const block_q8_1* x0, const block_q8_1* x1,
    int lane, int part, bool pair, const uint32_t* grid, float& a, float& b) {
    using W = Weight<Type>;
    constexpr int nb = fp32_k / W::k, lanes = 32;
    // Q2_K's four logical waves must stay serial to fit the VGPR cap.
#pragma unroll 1
    for (int wave = 0; wave < W::waves; ++wave) {
        float wa = 0, wb = 0;
        const int start = (wave * lanes + lane) / W::lanes_per_block;
        constexpr int stride = W::waves * lanes / W::lanes_per_block;
        for (int k = start; k < nb; k += stride) {
            const auto weight = W::load(w[k], part, grid);
            wa += weight.apply(x0 + k * (W::k / 32), part);
            if (pair) wb += weight.apply(x1 + k * (W::k / 32), part);
        }
        if (wave == 0) { a = wa; b = wb; }
        else { a += wa; b += wb; }
    }
}

// An expert CTA owns whole 32-column Q8_1 blocks. Keep the tiled dot's
// two-slot weight reuse and reduction tree; only scalar products enter LDS.
template<int Type>
__global__ void __launch_bounds__(512, 2) tiled_experts_gate_up_swiglu_quant(
    MmvqIds ids, int width, block_q8_1* q, float limit, const float* gs, const float* us) {
    using W = Weight<Type>;
    constexpr int nb = 8, lanes = 32;
    constexpr int grid_words = Type == 18 ? 256 : Type == 21 ? 512 : 1;
    const auto* groups = static_cast<const Groups*>(ids.group_buf);
    // For a singleton, each of the eight selected IDs is its own group.
    const int g = int(blockIdx.y);
    if (groups && g >= groups->count) return;
    const int tid = int(threadIdx.x), lane = tid % lanes, part = lane % W::lanes_per_block;
    const int base = int(blockIdx.x) * lanes, col = (tid / lanes) * 2;
    __shared__ uint32_t grid[grid_words];
    __shared__ float values[2][lanes];
#if defined(__MUSA_BUILD__)
    __shared__ float s_ra[512];
    __shared__ float s_rb[512];
#endif
    if constexpr (Type == 18 || Type == 21) {
        if (tid < grid_words) grid[tid] = Type == 18 ? iq3xxs_grid[tid] : iq3s_grid[tid];
        __syncthreads();
    }
    const auto* x = static_cast<const block_q8_1*>(ids.x);
    const int e = groups ? groups->expert[g] : ids.ids[g];
    const int rows = groups ? groups->size[g] : 1;
    const auto* w = reinterpret_cast<const typename W::Block*>(ids.table[e]);
    const auto* slots = groups ? groups->slots + groups->start[g] : nullptr;
    const float gate_scale = gs ? gs[e] : 1.0f, up_scale = us ? us[e] : 1.0f;
    for (int row = 0; row < rows; row += 2) {
        const bool pair = row + 1 < rows;
        const int s0 = slots ? slots[row] : g, s1 = pair ? slots[row + 1] : s0;
        const auto* x0 = x + (s0 / 8) * (fp32_k / lanes);
        const auto* x1 = x + (s1 / 8) * (fp32_k / lanes);
#if defined(__MUSA_BUILD__)
        const int rbase = tid - lane;
#pragma unroll 1
        for (int proj = 0; proj < 2; ++proj) {
            if (!pair) {
                float a0, b0, a1, b1;
                fused_expert_dot<Type>(w + (base + col + 0 + proj * width) * nb, x0, x1, lane, part, false, grid, a0, b0);
                fused_expert_dot<Type>(w + (base + col + 1 + proj * width) * nb, x0, x1, lane, part, false, grid, a1, b1);
                s_ra[tid] = a0;
                s_rb[tid] = a1;
                __syncthreads();
                if (lane < 8) {
                    s_ra[rbase + lane] = (s_ra[rbase + lane] + s_ra[rbase + lane + 8]) +
                                         (s_ra[rbase + lane + 16] + s_ra[rbase + lane + 24]);
                    s_rb[rbase + lane] = (s_rb[rbase + lane] + s_rb[rbase + lane + 8]) +
                                         (s_rb[rbase + lane + 16] + s_rb[rbase + lane + 24]);
                }
                __syncthreads();
                if (lane == 0) {
                    const float r0 = device::musa_smem_sum8(s_ra + rbase);
                    const float r1 = device::musa_smem_sum8(s_rb + rbase);
                    float& z0 = values[0][col + 0];
                    float& z1 = values[0][col + 1];
                    z0 = proj == 0 ? r0 * gate_scale : device::swiglu(z0, r0 * up_scale, limit);
                    z1 = proj == 0 ? r1 * gate_scale : device::swiglu(z1, r1 * up_scale, limit);
                }
                __syncthreads();
            } else {
#pragma unroll 1
                for (int j = 0; j < 2; ++j) {
                    const auto* weights = w + (base + col + j + proj * width) * nb;
                    float a, b;
                    fused_expert_dot<Type>(weights, x0, x1, lane, part, true, grid, a, b);
                    s_ra[tid] = a;
                    s_rb[tid] = b;
                    __syncthreads();
                    if (lane < 8) {
                        s_ra[rbase + lane] = (s_ra[rbase + lane] + s_ra[rbase + lane + 8]) +
                                             (s_ra[rbase + lane + 16] + s_ra[rbase + lane + 24]);
                        s_rb[rbase + lane] = (s_rb[rbase + lane] + s_rb[rbase + lane + 8]) +
                                             (s_rb[rbase + lane + 16] + s_rb[rbase + lane + 24]);
                    }
                    __syncthreads();
                    if (lane == 0) {
                        const float r0 = device::musa_smem_sum8(s_ra + rbase);
                        const float r1 = device::musa_smem_sum8(s_rb + rbase);
                        float& z0 = values[0][col + j];
                        float& z1 = values[1][col + j];
                        z0 = proj == 0 ? r0 * gate_scale : device::swiglu(z0, r0 * up_scale, limit);
                        z1 = proj == 0 ? r1 * gate_scale : device::swiglu(z1, r1 * up_scale, limit);
                    }
                    __syncthreads();
                }
            }
        }
#else
#pragma unroll 1
        for (int proj = 0; proj < 2; ++proj) {
#pragma unroll 1
            for (int j = 0; j < 2; ++j) {
                const auto* weights = w + (base + col + j + proj * width) * nb;
                float a, b;
                fused_expert_dot<Type>(weights, x0, x1, lane, part, pair, grid, a, b);
                float result;
                if (pair) {
                    float ab[] = {a, b};
                    result = ts::tsum<2>(ab, lane);
                } else result = ts::tplain<16>(a);
                if (lane == 0 || (pair && lane == 16)) {
                    float& z = values[lane / 16][col + j];
                    z = proj == 0 ? result * gate_scale : device::swiglu(z, result * up_scale, limit);
                }
            }
        }
#endif
        __syncthreads();
#if defined(__MUSA_BUILD__)
        const bool q0 = tid < lanes;
        const bool q1 = pair && tid >= lanes && tid < 2 * lanes;
        const float qv = q0 ? values[0][lane] : (q1 ? values[1][lane] : 0.0f);
        block_q8_1* qdst = q0 ? (q + s0 * (width / lanes) + blockIdx.x)
                              : (q1 ? (q + s1 * (width / lanes) + blockIdx.x) : nullptr);
        device::musa_smem_quantize32(s_ra, s_rb, tid, qv, q0 || q1, qdst);
#else
        if (tid < lanes) device::quantize(values[0][lane], lane, q + s0 * (width / lanes) + blockIdx.x);
        if (pair && tid >= lanes && tid < 2 * lanes)
            device::quantize(values[1][lane], lane, q + s1 * (width / lanes) + blockIdx.x);
#endif
        if (row + 2 < rows) __syncthreads();
    }
}

// One CTA owns an expert and one 32-column Q8_1 block. Each wave keeps
// its two IQ K fragments in registers across every assignment of the expert.
// Store raw dot results in LDS; doing SwiGLU in the final quantization wave
// preserves the reference's contraction into the first Q8_1 sum step.
template<int Type, int Threads>
__global__ void __launch_bounds__(Threads, 1024 / Threads) tiled_experts_multi_gate_up_swiglu_quant(
    MmvqIds ids, int width, block_q8_1* q, float limit, const float* gs, const float* us) {
    using W = Weight<Type>;
    constexpr int nb = fp32_k / W::k, lanes = 32;
    constexpr int grid_words = Type == 18 ? 256 : Type == 21 ? 512 : 1;
    const auto* groups = static_cast<const Groups*>(ids.group_buf);
    const int g = int(blockIdx.y);
    if (g >= groups->count) return;
    const int tid = int(threadIdx.x), lane = tid % lanes, part = lane % W::lanes_per_block;
    const int base = int(blockIdx.x) * lanes, col = tid / lanes;
    __shared__ uint32_t grid[grid_words];
    __shared__ float values[2][max_rows][lanes];
#if defined(__MUSA_BUILD__)
    __shared__ float s_ra[Threads];
    __shared__ float s_rb[Threads];
#endif
    if constexpr (Type == 18 || Type == 21) {
        for (int i = tid; i < grid_words; i += Threads) grid[i] = Type == 18 ? iq3xxs_grid[i] : iq3s_grid[i];
        __syncthreads();
    }
    const auto* x = static_cast<const block_q8_1*>(ids.x);
    const int e = groups->expert[g], rows = groups->size[g];
    const auto* w = reinterpret_cast<const typename W::Block*>(ids.table[e]);
    const auto* slots = groups->slots + groups->start[g];
    const float gate_scale = gs ? gs[e] : 1.0f, up_scale = us ? us[e] : 1.0f;
    constexpr int k_step = lanes / W::lanes_per_block, delta = k_step * (W::k / lanes);
    const int k0 = lane / W::lanes_per_block;
#pragma unroll 1
    for (int proj = 0; proj < 2; ++proj) {
#pragma unroll 1
        for (int output = col; output < lanes; output += Threads / lanes) {
            const auto* weights = w + (base + output + proj * width) * nb;
            const auto first = W::load(weights[k0], part, grid);
            const auto second = W::load(weights[k0 + k_step], part, grid);
            for (int row = 0; row < rows; row += 2) {
                const bool pair = row + 1 < rows;
                const auto* x0 = x + (slots[row] / 8) * (fp32_k / lanes) + k0 * (W::k / lanes);
                const auto* x1 = x + (slots[pair ? row + 1 : row] / 8) * (fp32_k / lanes) + k0 * (W::k / lanes);
                const float a = second.template apply<true>(x0 + delta, part, first.template apply<true>(x0, part));
                const float b = pair ? second.template apply<true>(x1 + delta, part,
                                                                  first.template apply<true>(x1, part)) : 0.0f;
#if defined(__MUSA_BUILD__)
                const int rbase = tid - lane;
                s_ra[tid] = a;
                if (pair) s_rb[tid] = b;
                __syncthreads();
                if (lane < 16) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 16];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 16];
                }
                __syncthreads();
                if (lane < 8) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 8];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 8];
                }
                __syncthreads();
                if (lane < 4) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 4];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 4];
                }
                __syncthreads();
                if (lane < 2) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 2];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 2];
                }
                __syncthreads();
                if (lane == 0) {
                    values[proj][row][output] = s_ra[rbase] + s_ra[rbase + 1];
                    if (pair) values[proj][row + 1][output] = s_rb[rbase] + s_rb[rbase + 1];
                }
                __syncthreads();
#else
                float result;
                if (pair) {
                    float ab[] = {a, b};
                    result = ts::tsum<2>(ab, lane);
                } else result = ts::tplain<16>(a);
                if (lane == 0 || (pair && lane == 16))
                    values[proj][row + lane / 16][output] = result;
#endif
            }
        }
    }
    __syncthreads();
#if defined(__MUSA_BUILD__)
    constexpr int warps = Threads / lanes;
    for (int r0 = 0; r0 < rows; r0 += warps) {
        const int row = r0 + col;
        const bool active = row < rows;
        const float v = active ? device::swiglu(values[0][row][lane] * gate_scale, values[1][row][lane] * up_scale, limit) : 0.0f;
        block_q8_1* dst = active ? (q + slots[row] * (width / lanes) + blockIdx.x) : nullptr;
        device::musa_smem_quantize32(s_ra, s_rb, tid, v, active, dst);
        if (r0 + warps < rows) __syncthreads();
    }
#else
    for (int row = col; row < rows; row += Threads / lanes) {
        const float v = device::swiglu(values[0][row][lane] * gate_scale, values[1][row][lane] * up_scale, limit);
        device::quantize(v, lane, q + slots[row] * (width / lanes) + blockIdx.x);
    }
#endif
}

// Mixed pairs read each packed projection with its own block type. For Q2_K,
// keep the four original K-partition partials and their left-to-right fold.
template<int Type, int Threads>
__device__ __forceinline__ void hoisted_gate_projection(
    const unsigned char* w, const block_q8_1* x, const unsigned char* slots, int rows, int tile,
    uint32_t* grid, float (*values)[32]
#if defined(__MUSA_BUILD__)
    , float* s_ra, float* s_rb
#endif
    ) {
    using W = Weight<Type>;
    constexpr int lanes = 32, nb = fp32_k / W::k, k_step = lanes / W::lanes_per_block;
    const int tid = int(threadIdx.x), lane = tid % lanes, part = lane % W::lanes_per_block;
    if constexpr (Type == 18 || Type == 21) {
        constexpr int words = Type == 18 ? 256 : 512;
        for (int i = tid; i < words; i += Threads) grid[i] = Type == 18 ? iq3xxs_grid[i] : iq3s_grid[i];
        __syncthreads();
    }
    const int k0 = lane / W::lanes_per_block;
    constexpr int delta = k_step * 8;
    for (int col = tid / lanes; col < lanes; col += Threads / lanes) {
        const auto* weights = reinterpret_cast<const typename W::Block*>(w) + (tile * lanes + col) * nb;
        const auto first = W::load(weights[k0], part, grid);
        const auto second = W::load(weights[k0 + k_step], part, grid);
        if constexpr (Type == 10) {
            const auto third = W::load(weights[k0 + 2 * k_step], part, grid);
            const auto fourth = W::load(weights[k0 + 3 * k_step], part, grid);
            for (int row = 0; row < rows; ++row) {
                const auto* a = x + (slots[row] / 8) * (fp32_k / lanes) + k0 * 8;
                float acc = first.template apply<true>(a, part) + second.template apply<true>(a + delta, part);
                // Give each pair scheduling room without keeping four
                // partitions' masks and FP partials live simultaneously.
                int p = part;
#if defined(__HIP_PLATFORM_AMD__)
                asm volatile("" : "+v"(p), "+v"(acc));
#endif
                acc += third.template apply<true>(a + 2 * delta, p);
                acc += fourth.template apply<true>(a + 3 * delta, p);
#if defined(__MUSA_BUILD__)
                const float v = device::musa_smem_sum_subwarp<32>(s_ra, tid, acc);
                if (lane == 0) values[row][col] = v;
#else
                const float v = ts::tplain<16>(acc);
                if (lane == 0) values[row][col] = v;
#endif
            }
        } else {
            for (int row = 0; row < rows; row += 2) {
                const bool pair = row + 1 < rows;
                const auto* a = x + (slots[row] / 8) * (fp32_k / lanes) + k0 * 8;
                const float va = second.template apply<true>(a + delta, part, first.template apply<true>(a, part));
#if defined(__MUSA_BUILD__)
                const float vb = pair ? second.template apply<true>(
                    x + (slots[row + 1] / 8) * (fp32_k / lanes) + k0 * 8 + delta, part,
                    first.template apply<true>(x + (slots[row + 1] / 8) * (fp32_k / lanes) + k0 * 8, part)) : 0.0f;
                const int rbase = tid - lane;
                s_ra[tid] = va;
                if (pair) s_rb[tid] = vb;
                __syncthreads();
                if (lane < 16) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 16];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 16];
                }
                __syncthreads();
                if (lane < 8) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 8];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 8];
                }
                __syncthreads();
                if (lane < 4) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 4];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 4];
                }
                __syncthreads();
                if (lane < 2) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 2];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 2];
                }
                __syncthreads();
                if (lane == 0) {
                    values[row][col] = s_ra[rbase] + s_ra[rbase + 1];
                    if (pair) values[row + 1][col] = s_rb[rbase] + s_rb[rbase + 1];
                }
                __syncthreads();
#else
                if (pair) {
                    const auto* b = x + (slots[row + 1] / 8) * (fp32_k / lanes) + k0 * 8;
                    float ab[] = {va, second.template apply<true>(b + delta, part, first.template apply<true>(b, part))};
                    const float v = ts::tsum<2>(ab, lane);
                    if (lane == 0 || lane == 16) values[row + lane / 16][col] = v;
                } else {
                    const float v = ts::tplain<16>(va);
                    if (lane == 0) values[row][col] = v;
                }
#endif
            }
        }
    }
}

template<int Gate, int Up, int Threads>
__global__ void __launch_bounds__(Threads, 1024 / Threads) hoisted_gate_up_q8(
    MmvqIds ids, int width, size_t up_offset, block_q8_1* q, float limit, const float* gs, const float* us) {
    constexpr int lanes = 32;
    constexpr int grid_words = Gate == 21 || Up == 21 ? 512 : Gate == 18 || Up == 18 ? 256 : 1;
    __shared__ uint32_t grid[grid_words];
    __shared__ float values[2][max_rows][lanes];
#if defined(__MUSA_BUILD__)
    __shared__ float s_ra[Threads];
    __shared__ float s_rb[Threads];
#endif
    const auto* groups = static_cast<const Groups*>(ids.group_buf);
    const int g = int(blockIdx.y);
    if (g >= groups->count) return;
    const int e = groups->expert[g], rows = groups->size[g];
    const auto* w = static_cast<const unsigned char*>(ids.table[e]);
    const auto* x = static_cast<const block_q8_1*>(ids.x);
    const auto* slots = groups->slots + groups->start[g];
    if constexpr (Gate == 10 && Up == 10) {
        using W = Weight<10>;
        const int tid = int(threadIdx.x), lane = tid % lanes, part = lane % 16, k0 = lane / 16;
        for (int col = tid / lanes; col < lanes; col += Threads / lanes) {
            const int offset = (int(blockIdx.x) * lanes + col) * 8 + k0;
            const auto* gw = reinterpret_cast<const W::Block*>(w) + offset;
            const auto* uw = reinterpret_cast<const W::Block*>(w + up_offset) + offset;
            W gate[4], up[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                gate[i] = W::load(gw[2 * i], part, grid);
                up[i] = W::load(uw[2 * i], part, grid);
            }
            for (int row = 0; row < rows; ++row) {
                const auto* a = x + (slots[row] / 8) * (fp32_k / lanes) + 8 * k0;
                auto v = W::pair(gate[0], up[0], a, part);
                int p = part;
#pragma unroll
                for (int i = 1; i < 4; ++i) {
                    // Limit live masks and partials to one K partition.
#if defined(__HIP_PLATFORM_AMD__)
                    asm volatile("" : "+v"(p), "+v"(v.x), "+v"(v.y));
#endif
                    const auto next = W::pair(gate[i], up[i], a + 16 * i, p);
                    v.x += next.x;
                    v.y += next.y;
                }
#if defined(__MUSA_BUILD__)
                const int rbase = tid - lane;
                s_ra[tid] = v.x;
                s_rb[tid] = v.y;
                __syncthreads();
                if (lane < 16) { s_ra[rbase + lane] += s_ra[rbase + lane + 16]; s_rb[rbase + lane] += s_rb[rbase + lane + 16]; }
                __syncthreads();
                if (lane < 8)  { s_ra[rbase + lane] += s_ra[rbase + lane + 8];  s_rb[rbase + lane] += s_rb[rbase + lane + 8]; }
                __syncthreads();
                if (lane < 4)  { s_ra[rbase + lane] += s_ra[rbase + lane + 4];  s_rb[rbase + lane] += s_rb[rbase + lane + 4]; }
                __syncthreads();
                if (lane < 2)  { s_ra[rbase + lane] += s_ra[rbase + lane + 2];  s_rb[rbase + lane] += s_rb[rbase + lane + 2]; }
                __syncthreads();
                if (lane == 0) {
                    values[0][row][col] = s_ra[rbase] + s_ra[rbase + 1];
                    values[1][row][col] = s_rb[rbase] + s_rb[rbase + 1];
                }
                __syncthreads();
#else
                float pair[] = {v.x, v.y};
                const float sum = ts::tsum<2>(pair, lane);
                if (lane == 0 || lane == 16) values[lane / 16][row][col] = sum;
#endif
            }
        }
    } else {
#if defined(__MUSA_BUILD__)
        hoisted_gate_projection<Gate, Threads>(w, x, slots, rows, int(blockIdx.x), grid, values[0], s_ra, s_rb);
        if constexpr ((Gate == 18 || Gate == 21) && (Up == 18 || Up == 21)) __syncthreads();
        hoisted_gate_projection<Up, Threads>(w + up_offset, x, slots, rows, int(blockIdx.x), grid, values[1], s_ra, s_rb);
#else
        hoisted_gate_projection<Gate, Threads>(w, x, slots, rows, int(blockIdx.x), grid, values[0]);
        if constexpr ((Gate == 18 || Gate == 21) && (Up == 18 || Up == 21)) __syncthreads();
        hoisted_gate_projection<Up, Threads>(w + up_offset, x, slots, rows, int(blockIdx.x), grid, values[1]);
#endif
    }
    __syncthreads();
    const float gate_scale = gs ? gs[e] : 1.0f, up_scale = us ? us[e] : 1.0f;
    const int tid = int(threadIdx.x), lane = tid % lanes;
#if defined(__MUSA_BUILD__)
    constexpr int warps = Threads / lanes;
    const int col = tid / lanes;
    for (int r0 = 0; r0 < rows; r0 += warps) {
        const int row = r0 + col;
        const bool active = row < rows;
        const float v = active ? device::swiglu(values[0][row][lane] * gate_scale, values[1][row][lane] * up_scale, limit) : 0.0f;
        block_q8_1* dst = active ? (q + slots[row] * (width / lanes) + blockIdx.x) : nullptr;
        device::musa_smem_quantize32(s_ra, s_rb, tid, v, active, dst);
        if (r0 + warps < rows) __syncthreads();
    }
#else
    for (int row = tid / lanes; row < rows; row += Threads / lanes) {
        const float v = device::swiglu(values[0][row][lane] * gate_scale, values[1][row][lane] * up_scale, limit);
        device::quantize(v, lane, q + slots[row] * (width / lanes) + blockIdx.x);
    }
#endif
}
#endif
