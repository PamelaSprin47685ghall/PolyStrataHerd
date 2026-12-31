// ============================================================================
// 5. Wave C MoE Prefill Kernels (100% GPU Counting Sort -> ZERO host sync!)
//    Unbroken full-K Per-Row U4, 4.6 KiB SMEM, 4..8 int32 accs/wave -> ZERO SPILL!
// ============================================================================

__global__ void __launch_bounds__(256)
moe_u4_gpu_counting_sort_kernel(const int32_t* __restrict__ d_ids,
                                int32_t* __restrict__ offsets,
                                int32_t* __restrict__ sorted_tok,
                                int32_t* __restrict__ sorted_place,
                                int rr, int n_used, int n_expert) {
    const int tid = threadIdx.x;
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_scan[256];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < rr; i += 256) {
        const int eid = d_ids[i];
        if (eid >= 0 && eid < n_expert) {
            atomicAdd(&s_cnt[eid], 1);
        }
    }
    __syncthreads();

    int32_t val = (tid < n_expert) ? s_cnt[tid] : 0;
    s_scan[tid] = val;
    __syncthreads();

    for (int step = 1; step < 256; step <<= 1) {
        const int32_t add = (tid >= step) ? s_scan[tid - step] : 0;
        __syncthreads();
        s_scan[tid] += add;
        __syncthreads();
    }

    const int32_t excl = s_scan[tid] - val;
    if (tid < n_expert) {
        offsets[tid] = excl;
        s_cnt[tid] = excl;
    }
    if (tid == n_expert - 1) {
        offsets[n_expert] = s_scan[tid];
    }
    __syncthreads();

    for (int i = tid; i < rr; i += 256) {
        const int eid = d_ids[i];
        if (eid >= 0 && eid < n_expert) {
            const int32_t pos = atomicAdd(&s_cnt[eid], 1);
            sorted_tok[pos] = i / n_used;
            sorted_place[pos] = i;
        }
    }
}

#if defined(STRATA_USE_HIP)
__global__ void __launch_bounds__(256)
moe_u4_gpu_counting_sort_fast_kernel(const int32_t* __restrict__ d_ids,
                                     int32_t* __restrict__ offsets,
                                     int32_t* __restrict__ sorted_tok,
                                     int32_t* __restrict__ sorted_place,
                                     int rr, int n_used, int n_expert) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_warp[8];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < rr; i += 256) {
        const int eid = d_ids[i];
        if (eid >= 0 && eid < n_expert) {
            atomicAdd(&s_cnt[eid], 1);
        }
    }
    __syncthreads();

    int32_t val = (tid < n_expert) ? s_cnt[tid] : 0;
    int32_t incl = val;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += up;
    }
    if (lane == 31) s_warp[warp] = incl;
    __syncthreads();

    if (warp == 0) {
        int32_t wv = (lane < 8) ? s_warp[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, wv, d);
            if (lane >= d) wv += up;
        }
        if (lane < 8) s_warp[lane] = wv;
    }
    __syncthreads();

    const int32_t warp_base = (warp > 0) ? s_warp[warp - 1] : 0;
    const int32_t total_incl = incl + warp_base;
    const int32_t excl = total_incl - val;
    if (tid < n_expert) {
        offsets[tid] = excl;
        s_cnt[tid] = excl;
    }
    if (tid == n_expert - 1) {
        offsets[n_expert] = total_incl;
    }
    __syncthreads();

    if (n_used == 8) {
        for (int i = tid; i < rr; i += 256) {
            const int eid = d_ids[i];
            if (eid >= 0 && eid < n_expert) {
                const int32_t pos = atomicAdd(&s_cnt[eid], 1);
                sorted_tok[pos] = i >> 3;
                sorted_place[pos] = i;
            }
        }
    } else {
        for (int i = tid; i < rr; i += 256) {
            const int eid = d_ids[i];
            if (eid >= 0 && eid < n_expert) {
                const int32_t pos = atomicAdd(&s_cnt[eid], 1);
                sorted_tok[pos] = i / n_used;
                sorted_place[pos] = i;
            }
        }
    }
}
#endif

// Grid: (n_ff/64, n_expert, 2), Block: 512 threads (4 waves x 128 lanes)
// Unpacks U4 nibbles once outside the 4-nb inner loop -> 8 int32 accs/wave, 4.6 KiB SMEM, ZERO SPILL!
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(512, 2)
imma_u4_moe_prefill_gate_up_swiglu_kernel(const void* const* __restrict__ d_slots_layer,
                                          const int32_t* __restrict__ offsets,
                                          const int32_t* __restrict__ sorted_tok,
                                          const uint32_t* __restrict__ x_u32_rows,
                                          const float* __restrict__ x_scales,
                                          const uint32_t* __restrict__ x_sums,
                                          float* __restrict__ hx_buf,
                                          size_t gate_off, size_t up_off,
                                          size_t gu_scales_off, size_t gu_wsums_off,
                                          int n_embd, int n_ff, float clamp_limit) {
    const int b64 = blockIdx.x;
    const int eid = blockIdx.y;
    const int z_slice = blockIdx.z;

    const int row_base = offsets[eid];
    const int cnt = offsets[eid + 1] - row_base;
    if (cnt <= z_slice * 32) return;

    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 7; // 0..3 -> sub-tile 0..3
    const int lane = tid & 127;
    const int row_out = b64 * 64 + wave * 16 + (lane >> 3);
    const int col8 = lane & 7;

    const uint8_t* g_ptr = exp_base + gate_off;
    const uint8_t* u_ptr = exp_base + up_off;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + gu_scales_off);
    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + gu_wsums_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + gu_scales_off);
    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + gu_wsums_off);

    const int k128 = n_embd / 128;
    const size_t x_row_u32_stride = size_t(n_embd) >> 2;
    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(wave) * 64u + size_t(lane);
    const uint32_t bias_k = uint32_t(n_embd) << 10;

    const float wgs_f = wg_sc[row_out];
    const uint32_t wgs_u = wg_sum[row_out];
    const float wus_f = wu_sc[row_out];
    const uint32_t wus_u = wu_sum[row_out];

    __shared__ uint32_t sB[32][33]; // 4224 B (stride 33 = 0 bank conflict)
    __shared__ int32_t s_tok[32];
    __shared__ float s_xs[32];
    __shared__ uint32_t s_xsum[32];

    const int r_lo = tid >> 5;
    const int w32 = tid & 31;
    const int b_c8 = (lane & 31) >> 2;
    const int b_k4 = lane & 3;

    for (int r_off = z_slice * 32; r_off < cnt; r_off += 64) {
        const int m = min(32, cnt - r_off);
        if (tid < 32) {
            if (tid < m) {
                const int32_t tk = sorted_tok[row_base + r_off + tid];
                s_tok[tid] = tk;
                s_xs[tid] = x_scales[tk];
                s_xsum[tid] = x_sums[tk];
            } else {
                s_tok[tid] = 0;
                s_xs[tid] = 0.0f;
                s_xsum[tid] = uint32_t(n_embd) * 128u;
            }
        }
        __syncthreads();

        int32_t acc_g[4] = {0, 0, 0, 0};
        int32_t acc_u[4] = {0, 0, 0, 0};

        for (int kt = 0; kt < k128; ++kt) {
            const size_t k_off = size_t(kt) * 32u + size_t(w32);
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 16 + r_lo;
                sB[r][w32] = (r < m) ? x_u32_rows[size_t(s_tok[r]) * x_row_u32_stride + k_off] : 0x80808080u;
            }
            uint4 wg{}, wu{};
            if (lane < 64) {
                const size_t wi = w_base + size_t(kt) * 256u;
                wg = wg_u4[wi];
                wu = wu_u4[wi];
            }
            __syncthreads();

            const uint32_t wgw[4] = {wg.x, wg.y, wg.z, wg.w};
            const uint32_t wuw[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t age = wgw[p] & 0x0F0F0F0Fu, ago = (wgw[p] >> 4) & 0x0F0F0F0Fu;
                const uint32_t aue = wuw[p] & 0x0F0F0F0Fu, auo = (wuw[p] >> 4) & 0x0F0F0F0Fu;
                const int ke = (2 * p + 0) * 4 + b_k4;
                const int ko = (2 * p + 1) * 4 + b_k4;
#pragma unroll
                for (int ln = 0; ln < 4; ++ln) {
                    const int br = ln * 8 + b_c8;
                    const uint32_t be = sB[br][ke];
                    const uint32_t bo = sB[br][ko];
                    imma_u8_m16n8k16(age, be, acc_g[ln]); imma_u8_m16n8k16(ago, bo, acc_g[ln]);
                    imma_u8_m16n8k16(aue, be, acc_u[ln]); imma_u8_m16n8k16(auo, bo, acc_u[ln]);
                }
            }
            __syncthreads();
        }

        // All 128 lanes compute uniformly BEFORE conditional store!
#pragma unroll
        for (int ln = 0; ln < 4; ++ln) {
            const int r_loc = ln * 8 + col8;
            const float xs = s_xs[r_loc];
            const uint32_t xsu = s_xsum[r_loc];
            const int32_t sg = int32_t(uint32_t(acc_g[ln]) - (wgs_u << 7) - (xsu << 3) + bias_k);
            const int32_t su = int32_t(uint32_t(acc_u[ln]) - (wus_u << 7) - (xsu << 3) + bias_k);
            const float gv = fminf(float(sg) * (wgs_f * xs), clamp_limit);
            const float uv = fminf(fmaxf(float(su) * (wus_f * xs), -clamp_limit), clamp_limit);
            const float res = (gv / (1.0f + expf(-gv))) * uv;
            if (r_loc < m) {
                hx_buf[size_t(row_base + r_off + r_loc) * size_t(n_ff) + size_t(row_out)] = res;
            }
        }
        __syncthreads();
    }
}

// Grid: (n_embd/64, n_expert, 2), Block: 512 threads (4 waves x 128 lanes)
// Only 4 int32 accs/wave, 4.6 KiB SMEM, ZERO SPILL!
__global__ void __launch_bounds__(512, 2)
imma_u4_moe_prefill_down_scatter_kernel(const void* const* __restrict__ d_slots_layer,
                                        const int32_t* __restrict__ offsets,
                                        const int32_t* __restrict__ sorted_place,
                                        const uint32_t* __restrict__ h_u32_rows,
                                        const float* __restrict__ h_scales,
                                        const uint32_t* __restrict__ h_sums,
                                        float* __restrict__ dx_buf,
                                        size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                        int n_ff, int n_embd) {
    const int b64 = blockIdx.x;
    const int eid = blockIdx.y;
    const int z_slice = blockIdx.z;

    const int row_base = offsets[eid];
    const int cnt = offsets[eid + 1] - row_base;
    if (cnt <= z_slice * 32) return;

    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 7;
    const int lane = tid & 127;
    const int row_out = b64 * 64 + wave * 16 + (lane >> 3);
    const int col8 = lane & 7;

    const uint8_t* d_ptr = exp_base + down_off;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + d_scales_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + d_wsums_off);

    const int k128 = n_ff / 128;
    const size_t h_row_u32_stride = size_t(n_ff) >> 2;
    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(wave) * 64u + size_t(lane);
    const uint32_t bias_k = uint32_t(n_ff) << 10;

    const float wds_f = wd_sc[row_out];
    const uint32_t wds_u = wd_sum[row_out];

    __shared__ uint32_t sB[32][33];
    __shared__ int32_t s_place[32];
    __shared__ float s_hs[32];
    __shared__ uint32_t s_hsum[32];

    const int r_lo = tid >> 5;
    const int w32 = tid & 31;
    const int b_c8 = (lane & 31) >> 2;
    const int b_k4 = lane & 3;

    for (int r_off = z_slice * 32; r_off < cnt; r_off += 64) {
        const int m = min(32, cnt - r_off);
        if (tid < 32) {
            if (tid < m) {
                const int hr = row_base + r_off + tid;
                s_place[tid] = sorted_place[hr];
                s_hs[tid] = h_scales[hr];
                s_hsum[tid] = h_sums[hr];
            } else {
                s_place[tid] = 0;
                s_hs[tid] = 0.0f;
                s_hsum[tid] = uint32_t(n_ff) * 128u;
            }
        }
        __syncthreads();

        int32_t acc[4] = {0, 0, 0, 0};

        for (int kt = 0; kt < k128; ++kt) {
            const size_t k_off = size_t(kt) * 32u + size_t(w32);
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 16 + r_lo;
                sB[r][w32] = (r < m)
                    ? h_u32_rows[size_t(row_base + r_off + r) * h_row_u32_stride + k_off]
                    : 0x80808080u;
            }
            uint4 wd{};
            if (lane < 64) {
                wd = wd_u4[w_base + size_t(kt) * 256u];
            }
            __syncthreads();

            const uint32_t wdw[4] = {wd.x, wd.y, wd.z, wd.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t ae = wdw[p] & 0x0F0F0F0Fu, ao = (wdw[p] >> 4) & 0x0F0F0F0Fu;
                const int ke = (2 * p + 0) * 4 + b_k4;
                const int ko = (2 * p + 1) * 4 + b_k4;
#pragma unroll
                for (int ln = 0; ln < 4; ++ln) {
                    const int br = ln * 8 + b_c8;
                    imma_u8_m16n8k16(ae, sB[br][ke], acc[ln]);
                    imma_u8_m16n8k16(ao, sB[br][ko], acc[ln]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int ln = 0; ln < 4; ++ln) {
            const int r_loc = ln * 8 + col8;
            const int32_t sd = int32_t(uint32_t(acc[ln]) - (wds_u << 7) - (s_hsum[r_loc] << 3) + bias_k);
            const float val = float(sd) * (wds_f * s_hs[r_loc]);
            if (r_loc < m) {
                dx_buf[size_t(s_place[r_loc]) * size_t(n_embd) + size_t(row_out)] = val;
            }
        }
        __syncthreads();
    }
}
#else

static inline bool imma_rocm_moe_pf_r8_enabled() noexcept { return true; }

static inline bool imma_rocm_moe_pf_local_q_enabled() noexcept { return true; }

static inline bool imma_rocm_moe_pf_fast_exp_enabled() noexcept { return false; }

static inline bool imma_rocm_moe_pf_vec_sx_enabled() noexcept { return true; }

static inline bool imma_rocm_moe_pf_compact_grid_enabled() noexcept { return true; }

static inline bool imma_rocm_moe_pf_gu_fast128_enabled() noexcept { return true; }

static inline bool imma_rocm_moe_pf_down_fast128_enabled() noexcept { return false; }

static inline bool imma_rocm_moe_pf_down_prefetch_wcur_enabled() noexcept { return false; }

static inline bool imma_rocm_moe_pf_local_q_db_enabled() noexcept { return false; }

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static inline bool imma_rocm_moe_pf_r8_slice128_enabled() noexcept { return true; }

static inline tp3_r8::Plan* imma_rocm_get_r8_slice_plan(cudaStream_t st) noexcept {
    static std::mutex mu;
    static std::atomic<tp3_r8::Plan*> d_plans[16] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) {
        (void)hipGetLastError();
        return nullptr;
    }
    tp3_r8::Plan* p = d_plans[dev].load(std::memory_order_acquire);
    if (p) return p;
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(st, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) {
        (void)hipGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(mu);
    p = d_plans[dev].load(std::memory_order_relaxed);
    if (p) return p;
    if (hipMalloc(&p, sizeof(tp3_r8::Plan)) != hipSuccess || !p) {
        (void)hipGetLastError();
        return nullptr;
    }
    d_plans[dev].store(p, std::memory_order_release);
    return p;
}

// Fused counting sort + 128-row bucket slice planner (generalized for stride in {1,3}).
__global__ void __launch_bounds__(256)
moe_u4_gpu_counting_sort_and_slice_kernel(const int32_t* __restrict__ d_ids,
                                          int32_t* __restrict__ offsets,
                                          int32_t* __restrict__ sorted_tok,
                                          int32_t* __restrict__ sorted_place,
                                          int slots, int rem, int stride,
                                          tp3_r8::Plan* __restrict__ plan) {
    const int tid = int(threadIdx.x);
    __shared__ int cursor[256];
    __shared__ uint32_t scan[256];
    cursor[tid] = 0;
    __syncthreads();
    for (int i = tid; i < slots; i += 256) {
        const int e = d_ids[i];
        if (unsigned(e) < 256u) atomicAdd(&cursor[e], 1);
    }
    __syncthreads();
    const uint32_t val = tp3_r8::contribution(cursor[tid]);
    scan[tid] = val;
    __syncthreads();
    for (int step = 1; step < 256; step *= 2) {
        const uint32_t add = (tid < step) ? 0u : scan[tid - step];
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }
    const uint32_t prefix = scan[tid] - val;
    const uint32_t total = scan[255];
    const int start = int(prefix & 65535u);
    offsets[tid] = start;
    cursor[tid] = start;
    if (tid == 255) offsets[256] = int(total & 65535u);
    const int max_cap = tp3_r8::stride_capacity(stride);
    // No thread may return alone: the final barrier also protects cursors.
    const bool owned = (stride == 1) || (tid % stride == rem);
    const bool ok = (!val || owned) && tp3_r8::emit(*plan, tid, prefix, val, max_cap);
    const int failed = __syncthreads_or(!ok);
    if (tid == 255) plan->count = failed ? UINT32_MAX : (total >> 16);
    for (int i = tid; i < slots; i += 256) {
        const int e = d_ids[i];
        if (unsigned(e) < 256u) {
            const int pos = atomicAdd(&cursor[e], 1);
            sorted_tok[pos] = i >> 3;
            sorted_place[pos] = i;
        }
    }
}
#endif

// ROCm / 0-IMMA pure udot4 U4 MoE Prefill Gate+Up+SwiGLU (R=8 tokens per weight load, exact expf).
template <bool USE_SX, bool FAST_EXP = false, bool VEC_SX = false, bool GU_FAST128 = false, bool SLICED = false>
__global__ void __launch_bounds__(128, 4)
imma_u4_moe_prefill_gu_dp4a_r8_kernel(const void* const* __restrict__ d_slots_layer,
                                      const int32_t* __restrict__ offsets,
                                      const int32_t* __restrict__ sorted_tok,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ hx_buf,
                                      size_t gate_off, size_t up_off,
                                      size_t gu_scales_off, size_t gu_wsums_off,
                                      int n_embd, int n_ff, float clamp_limit,
                                      int eid_rem = 0, int eid_stride = 1,
                                      const tp3_r8::Plan* __restrict__ plan = nullptr) {
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    int eid, start, end;
    if constexpr (SLICED) {
        const unsigned idx = blockIdx.y;
        if (!plan || plan->count > unsigned(tp3_r8::capacity) || idx >= plan->count) return;
        const tp3_r8::Task task = tp3_r8::decode(plan->words[idx]);
        eid = task.expert;
        start = task.start;
        end = task.end;
    } else {
        eid = eid_rem + int(blockIdx.y) * eid_stride;
        start = offsets[eid];
        end = offsets[eid + 1];
        if (start >= end) return;
    }
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;

    const int tid = int(threadIdx.x);
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k128 = n_embd >> 7;
    const int k_u32 = n_embd >> 2;
    const int k4 = tid & 3;
    const int row_out = b32 * 32 + (tid >> 2);

    const uint8_t* g_ptr = exp_base + gate_off;
    const uint8_t* u_ptr = exp_base + up_off;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + gu_scales_off);
    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + gu_wsums_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + gu_scales_off);
    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + gu_wsums_off);

    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    const uint32_t wgs7 = wg_sum[row_out] << 7;
    const uint32_t wus7 = wu_sum[row_out] << 7;
    const float wgf = wg_sc[row_out];
    const float wuf = wu_sc[row_out];
    const uint32_t bias_k = uint32_t(n_embd) << 10;

    alignas(16) __shared__ uint32_t sx[USE_SX ? (8 * 512) : 1];

    for (int p0 = start; p0 < end; p0 += 8) {
        const int m = min(8, end - p0);
        int t[8];
        t[0] = sorted_tok[p0 + 0];
#pragma unroll
        for (int r = 1; r < 8; ++r) {
            t[r] = (r < m) ? sorted_tok[p0 + r] : t[0];
        }

        const uint32_t* gx[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            gx[r] = x_u32 + size_t(t[r]) * size_t(k_u32);
        }

        if constexpr (USE_SX) {
            if constexpr (VEC_SX) {
                if (((reinterpret_cast<uintptr_t>(x_u32) & 15u) == 0u) && ((k_u32 & 3) == 0)) {
                    const int k_u4 = k_u32 >> 2;
                    if constexpr (GU_FAST128) {
                        if (k_u4 == 128) {
                            const uint4 v0 = reinterpret_cast<const uint4*>(gx[0])[tid];
                            const uint4 v1 = reinterpret_cast<const uint4*>(gx[1])[tid];
                            const uint4 v2 = reinterpret_cast<const uint4*>(gx[2])[tid];
                            const uint4 v3 = reinterpret_cast<const uint4*>(gx[3])[tid];
                            reinterpret_cast<uint4*>(sx + 0 * 512)[tid] = v0;
                            reinterpret_cast<uint4*>(sx + 1 * 512)[tid] = v1;
                            reinterpret_cast<uint4*>(sx + 2 * 512)[tid] = v2;
                            reinterpret_cast<uint4*>(sx + 3 * 512)[tid] = v3;
                            if (m > 4) {
                                const uint4 v4 = reinterpret_cast<const uint4*>(gx[4])[tid];
                                const uint4 v5 = reinterpret_cast<const uint4*>(gx[5])[tid];
                                const uint4 v6 = reinterpret_cast<const uint4*>(gx[6])[tid];
                                const uint4 v7 = reinterpret_cast<const uint4*>(gx[7])[tid];
                                reinterpret_cast<uint4*>(sx + 4 * 512)[tid] = v4;
                                reinterpret_cast<uint4*>(sx + 5 * 512)[tid] = v5;
                                reinterpret_cast<uint4*>(sx + 6 * 512)[tid] = v6;
                                reinterpret_cast<uint4*>(sx + 7 * 512)[tid] = v7;
                            }
                        } else {
                            for (int g = 0; g < 2; ++g) {
                                const int r0 = g * 4;
                                for (int i = tid; i < k_u4; i += 128) {
                                    uint4 v[4];
#pragma unroll
                                    for (int r = 0; r < 4; ++r) {
                                        v[r] = reinterpret_cast<const uint4*>(gx[r0 + r])[i];
                                    }
#pragma unroll
                                    for (int r = 0; r < 4; ++r) {
                                        reinterpret_cast<uint4*>(sx + (r0 + r) * 512)[i] = v[r];
                                    }
                                }
                            }
                        }
                    } else {
                        for (int g = 0; g < 2; ++g) {
                            const int r0 = g * 4;
                            for (int i = tid; i < k_u4; i += 128) {
                                uint4 v[4];
#pragma unroll
                                for (int r = 0; r < 4; ++r) {
                                    v[r] = reinterpret_cast<const uint4*>(gx[r0 + r])[i];
                                }
#pragma unroll
                                for (int r = 0; r < 4; ++r) {
                                    reinterpret_cast<uint4*>(sx + (r0 + r) * 512)[i] = v[r];
                                }
                            }
                        }
                    }
                } else {
                    for (int i = tid; i < k_u32; i += 128) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            sx[r * 512 + i] = gx[r][i];
                        }
                    }
                }
            } else {
                for (int i = tid; i < k_u32; i += 128) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        sx[r * 512 + i] = gx[r][i];
                    }
                }
            }
            __syncthreads();
        }

        unsigned int ag[8];
        unsigned int au[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            ag[r] = 0u;
            au[r] = 0u;
        }
        uint4 g_cur = wg_u4[w_base], u_cur = wu_u4[w_base];
        for (int kt = 0; kt < k128; ++kt) {
            uint4 g_nxt{}, u_nxt{};
            if (kt + 1 < k128) {
                const size_t nw = w_base + size_t(kt + 1) * 256u;
                g_nxt = wg_u4[nw]; u_nxt = wu_u4[nw];
            }
            const uint32_t gl0 = g_cur.x & 0x0F0F0F0Fu, gh0 = (g_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t gl1 = g_cur.y & 0x0F0F0F0Fu, gh1 = (g_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t gl2 = g_cur.z & 0x0F0F0F0Fu, gh2 = (g_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t gl3 = g_cur.w & 0x0F0F0F0Fu, gh3 = (g_cur.w >> 4) & 0x0F0F0F0Fu;
            const uint32_t ul0 = u_cur.x & 0x0F0F0F0Fu, uh0 = (u_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t ul1 = u_cur.y & 0x0F0F0F0Fu, uh1 = (u_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t ul2 = u_cur.z & 0x0F0F0F0Fu, uh2 = (u_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t ul3 = u_cur.w & 0x0F0F0F0Fu, uh3 = (u_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = kt * 32 + k4;

            auto step_row = [&](const uint32_t* xp, unsigned int& ag_r, unsigned int& au_r) {
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                ag_r = __dp4a(gl0, x0, ag_r); ag_r = __dp4a(gh0, x1, ag_r);
                ag_r = __dp4a(gl1, x2, ag_r); ag_r = __dp4a(gh1, x3, ag_r);
                ag_r = __dp4a(gl2, x4, ag_r); ag_r = __dp4a(gh2, x5, ag_r);
                ag_r = __dp4a(gl3, x6, ag_r); ag_r = __dp4a(gh3, x7, ag_r);
                au_r = __dp4a(ul0, x0, au_r); au_r = __dp4a(uh0, x1, au_r);
                au_r = __dp4a(ul1, x2, au_r); au_r = __dp4a(uh1, x3, au_r);
                au_r = __dp4a(ul2, x4, au_r); au_r = __dp4a(uh2, x5, au_r);
                au_r = __dp4a(ul3, x6, au_r); au_r = __dp4a(uh3, x7, au_r);
            };
            if constexpr (GU_FAST128) {
                if (m == 8) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        step_row(USE_SX ? (sx + r * 512 + ko) : (gx[r] + ko), ag[r], au[r]);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < m) {
                            step_row(USE_SX ? (sx + r * 512 + ko) : (gx[r] + ko), ag[r], au[r]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    step_row(USE_SX ? (sx + r * 512 + ko) : (gx[r] + ko), ag[r], au[r]);
                }
            }

            g_cur = g_nxt; u_cur = u_nxt;
        }

        auto red4 = [](unsigned int& v) {
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
        };
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            red4(ag[r]);
            red4(au[r]);
        }

        if (k4 == 0) {
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                if (ri < m) {
                    const int tok = t[ri];
                    const uint32_t xsu3 = x_sums[tok] << 3;
                    const float xs = x_scales[tok];
                    float gv = float(int32_t(ag[ri] - wgs7 - xsu3 + bias_k)) * (wgf * xs);
                    float uv = float(int32_t(au[ri] - wus7 - xsu3 + bias_k)) * (wuf * xs);
                    if (clamp_limit > 0.0f) {
                        gv = fminf(gv, clamp_limit);
                        uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                    }
                    if constexpr (FAST_EXP) {
                        hx_buf[size_t(p0 + ri) * size_t(n_ff) + size_t(row_out)] = (gv / (1.0f + __expf(-gv))) * uv;
                    } else {
                        hx_buf[size_t(p0 + ri) * size_t(n_ff) + size_t(row_out)] = (gv / (1.0f + expf(-gv))) * uv;
                    }
                }
            }
        }
        if constexpr (USE_SX) {
            if (p0 + 8 < end) __syncthreads();
        }
    }
}

// ROCm / 0-IMMA pure udot4 U4 MoE Prefill Down + Scatter (R=8 tokens per weight load).
template <bool USE_SX, bool VEC_SX = false, bool DOWN_FAST128 = false, bool PREFETCH_WCUR = false, bool SLICED = false>
__global__ void __launch_bounds__(128, 4)
imma_u4_moe_prefill_down_dp4a_r8_kernel(const void* const* __restrict__ d_slots_layer,
                                        const int32_t* __restrict__ offsets,
                                        const int32_t* __restrict__ sorted_place,
                                        const uint32_t* __restrict__ h_u32_rows,
                                        const float* __restrict__ h_scales,
                                        const uint32_t* __restrict__ h_sums,
                                        float* __restrict__ dx_buf,
                                        size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                        int n_ff, int n_embd,
                                        int eid_rem = 0, int eid_stride = 1,
                                        const tp3_r8::Plan* __restrict__ plan = nullptr) {
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    int eid, start, end;
    if constexpr (SLICED) {
        const unsigned idx = blockIdx.y;
        if (!plan || plan->count > unsigned(tp3_r8::capacity) || idx >= plan->count) return;
        const tp3_r8::Task task = tp3_r8::decode(plan->words[idx]);
        eid = task.expert;
        start = task.start;
        end = task.end;
    } else {
        eid = eid_rem + int(blockIdx.y) * eid_stride;
        start = offsets[eid];
        end = offsets[eid + 1];
        if (start >= end) return;
    }
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;

    const int tid = int(threadIdx.x);
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k128 = n_ff >> 7;
    const int k_u32 = n_ff >> 2;
    const int k4 = tid & 3;
    const int row_out = b32 * 32 + (tid >> 2);

    const uint8_t* d_ptr = exp_base + down_off;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + d_scales_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + d_wsums_off);

    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    const uint32_t wds7 = wd_sum[row_out] << 7;
    const float wdf = wd_sc[row_out];
    const uint32_t bias_k = uint32_t(n_ff) << 10;

    alignas(16) __shared__ uint32_t sh[USE_SX ? (8 * 256) : 1];

    for (int p0 = start; p0 < end; p0 += 8) {
        const int m = min(8, end - p0);
        int r_idx[8];
        r_idx[0] = p0 + 0;
#pragma unroll
        for (int r = 1; r < 8; ++r) {
            r_idx[r] = (r < m) ? (p0 + r) : r_idx[0];
        }

        const uint32_t* gh[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            gh[r] = h_u32_rows + size_t(r_idx[r]) * size_t(k_u32);
        }

        uint4 w_cur;
        if constexpr (PREFETCH_WCUR) { w_cur = wd_u4[w_base]; }

        if constexpr (USE_SX) {
            if constexpr (VEC_SX) {
                if (((reinterpret_cast<uintptr_t>(h_u32_rows) & 15u) == 0u) && ((k_u32 & 3) == 0)) {
                    const int k_u4 = k_u32 >> 2;
                    if (k_u4 == 32) {
                        const int r_sub = tid >> 5;
                        const int c_sub = tid & 31;
                        if constexpr (DOWN_FAST128) {
                            uint4 v0 = reinterpret_cast<const uint4*>(gh[r_sub])[c_sub];
                            reinterpret_cast<uint4*>(sh + r_sub * 256)[c_sub] = v0;
                            if (m > 4) {
                                uint4 v1 = reinterpret_cast<const uint4*>(gh[r_sub + 4])[c_sub];
                                reinterpret_cast<uint4*>(sh + (r_sub + 4) * 256)[c_sub] = v1;
                            }
                        } else {
                            uint4 v0 = reinterpret_cast<const uint4*>(gh[r_sub])[c_sub];
                            uint4 v1 = reinterpret_cast<const uint4*>(gh[r_sub + 4])[c_sub];
                            reinterpret_cast<uint4*>(sh + r_sub * 256)[c_sub] = v0;
                            reinterpret_cast<uint4*>(sh + (r_sub + 4) * 256)[c_sub] = v1;
                        }
                    } else if (k_u4 == 64) {
                        const int r_sub = tid >> 6;
                        const int c_sub = tid & 63;
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            const int rr = g * 2 + r_sub;
                            reinterpret_cast<uint4*>(sh + rr * 256)[c_sub] =
                                reinterpret_cast<const uint4*>(gh[rr])[c_sub];
                        }
                    } else {
                        for (int g = 0; g < 2; ++g) {
                            const int r0 = g * 4;
                            for (int i = tid; i < k_u4; i += 128) {
                                uint4 v[4];
#pragma unroll
                                for (int r = 0; r < 4; ++r) {
                                    v[r] = reinterpret_cast<const uint4*>(gh[r0 + r])[i];
                                }
#pragma unroll
                                for (int r = 0; r < 4; ++r) {
                                    reinterpret_cast<uint4*>(sh + (r0 + r) * 256)[i] = v[r];
                                }
                            }
                        }
                    }
                } else {
                    for (int i = tid; i < k_u32; i += 128) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            sh[r * 256 + i] = gh[r][i];
                        }
                    }
                }
            } else {
                for (int i = tid; i < k_u32; i += 128) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        sh[r * 256 + i] = gh[r][i];
                    }
                }
            }
            __syncthreads();
        }

        unsigned int acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0u;

        if constexpr (!PREFETCH_WCUR) { w_cur = wd_u4[w_base]; }
        for (int kt = 0; kt < k128; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < k128) w_nxt = wd_u4[w_base + size_t(kt + 1) * 256u];
            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = kt * 32 + k4;

            auto step_row = [&](const uint32_t* hp, unsigned int& a) {
                a = __dp4a(l0, hp[0], a);  a = __dp4a(h0, hp[4], a);
                a = __dp4a(l1, hp[8], a);  a = __dp4a(h1, hp[12], a);
                a = __dp4a(l2, hp[16], a); a = __dp4a(h2, hp[20], a);
                a = __dp4a(l3, hp[24], a); a = __dp4a(h3, hp[28], a);
            };
            if constexpr (DOWN_FAST128) {
                if (m == 8) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        step_row(USE_SX ? (sh + r * 256 + ko) : (gh[r] + ko), acc[r]);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < m) {
                            step_row(USE_SX ? (sh + r * 256 + ko) : (gh[r] + ko), acc[r]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    step_row(USE_SX ? (sh + r * 256 + ko) : (gh[r] + ko), acc[r]);
                }
            }
            w_cur = w_nxt;
        }

        auto red4 = [](unsigned int& v) {
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
        };
#pragma unroll
        for (int r = 0; r < 8; ++r) red4(acc[r]);

        if (k4 == 0) {
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                if (ri < m) {
                    const int idx = r_idx[ri];
                    const int32_t sd = int32_t(acc[ri] - wds7 - (h_sums[idx] << 3) + bias_k);
                    dx_buf[size_t(sorted_place[idx]) * size_t(n_embd) + size_t(row_out)] =
                        float(sd) * (wdf * h_scales[idx]);
                }
            }
        }
        if constexpr (USE_SX) {
            if (p0 + 8 < end) __syncthreads();
        }
    }
}

// Lossless local-expert hx_buf -> compact U8 quantizer for n_ff=512 (k4=128).
// Quantizes ONLY rows r in [offsets[eid], offsets[eid+1]) where d_slots_layer[eid] != nullptr,
// matching imma_quant_compact_u8 layout & rounding bit-for-bit with zero idle threads.
template <bool DB_BARRIER = false, bool SLICED = false>
__global__ void __launch_bounds__(128, 8)
imma_u4_moe_prefill_local_quant_512_kernel(const void* const* __restrict__ d_slots_layer,
                                           const int32_t* __restrict__ offsets,
                                           const float* __restrict__ hx_buf,
                                           uint32_t* __restrict__ x_u32_out,
                                           float* __restrict__ x_scales,
                                           uint32_t* __restrict__ x_sums,
                                           int eid_rem = 0, int eid_stride = 1,
                                           const tp3_r8::Plan* __restrict__ plan = nullptr) {
    int eid, start, end;
    if constexpr (SLICED) {
        const unsigned idx = blockIdx.y;
        if (!plan || plan->count > unsigned(tp3_r8::capacity) || idx >= plan->count) return;
        const tp3_r8::Task task = tp3_r8::decode(plan->words[idx]);
        eid = task.expert;
        start = task.start;
        end = task.end;
        if (!d_slots_layer[eid]) return;
    } else {
        eid = eid_rem + int(blockIdx.y) * eid_stride;
        if (!d_slots_layer[eid]) return;
        start = offsets[eid];
        end = offsets[eid + 1];
        if (start >= end) return;
    }

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_max[DB_BARRIER ? 2 : 1][4];
    __shared__ uint32_t s_sum[DB_BARRIER ? 2 : 1][4];

    int iter = 0;
    for (int r = start + int(blockIdx.x); r < end; r += int(gridDim.x), ++iter) {
        const int slot = DB_BARRIER ? (iter & 1) : 0;
        const float4* rp4 = reinterpret_cast<const float4*>(hx_buf + size_t(r) * 512u);
        const float4 v = rp4[tid];
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (lane == 0) s_max[slot][warp] = amax;
        __syncthreads();

        float row_amax = fmaxf(fmaxf(s_max[slot][0], s_max[slot][1]), fmaxf(s_max[slot][2], s_max[slot][3]));
        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

        uint32_t lsum = 0u;
        uint32_t packed = 0x80808080u;
        if (row_amax > 0.0f) {
            int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
            int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
            int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
            int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
            const uint32_t u0 = uint32_t(q0 + 128);
            const uint32_t u1 = uint32_t(q1 + 128);
            const uint32_t u2 = uint32_t(q2 + 128);
            const uint32_t u3 = uint32_t(q3 + 128);
            lsum = u0 + u1 + u2 + u3;
            packed = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        } else {
            lsum = 4u * 128u;
        }
        x_u32_out[size_t(r) * 128u + size_t(tid)] = packed;

        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        if (lane == 0) s_sum[slot][warp] = lsum;
        __syncthreads();

        if (tid == 0) {
            x_scales[r] = scale;
            x_sums[r] = s_sum[slot][0] + s_sum[slot][1] + s_sum[slot][2] + s_sum[slot][3];
        }
        if constexpr (!DB_BARRIER) { if (r + int(gridDim.x) < end) __syncthreads(); }
    }
}

// ROCm / 0-IMMA pure udot4 U4 MoE Prefill Gate+Up+SwiGLU (R=4 tokens per weight load).
template <bool USE_SX>
__global__ void __launch_bounds__(128, 8)
imma_u4_moe_prefill_gu_dp4a_kernel(const void* const* __restrict__ d_slots_layer,
                                   const int32_t* __restrict__ offsets,
                                   const int32_t* __restrict__ sorted_tok,
                                   const uint32_t* __restrict__ x_u32,
                                   const float* __restrict__ x_scales,
                                   const uint32_t* __restrict__ x_sums,
                                   float* __restrict__ hx_buf,
                                   size_t gate_off, size_t up_off,
                                   size_t gu_scales_off, size_t gu_wsums_off,
                                   int n_embd, int n_ff, float clamp_limit) {
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int eid = int(blockIdx.y);
    const int start = offsets[eid];
    const int end = offsets[eid + 1];
    if (start >= end) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;

    const int tid = int(threadIdx.x);
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k128 = n_embd >> 7;
    const int k_u32 = n_embd >> 2;
    const int k4 = tid & 3;
    const int row_out = b32 * 32 + (tid >> 2);

    const uint8_t* g_ptr = exp_base + gate_off;
    const uint8_t* u_ptr = exp_base + up_off;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + gu_scales_off);
    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + gu_wsums_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + gu_scales_off);
    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + gu_wsums_off);

    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    const uint32_t wgs7 = wg_sum[row_out] << 7;
    const uint32_t wus7 = wu_sum[row_out] << 7;
    const float wgf = wg_sc[row_out];
    const float wuf = wu_sc[row_out];
    const uint32_t bias_k = uint32_t(n_embd) << 10;

    __shared__ uint32_t sx[USE_SX ? (4 * 512) : 1];

    for (int p0 = start; p0 < end; p0 += 4) {
        const int m = min(4, end - p0);
        const int t0 = sorted_tok[p0 + 0];
        const int t1 = (1 < m) ? sorted_tok[p0 + 1] : t0;
        const int t2 = (2 < m) ? sorted_tok[p0 + 2] : t0;
        const int t3 = (3 < m) ? sorted_tok[p0 + 3] : t0;

        const uint32_t* gx0 = x_u32 + size_t(t0) * size_t(k_u32);
        const uint32_t* gx1 = x_u32 + size_t(t1) * size_t(k_u32);
        const uint32_t* gx2 = x_u32 + size_t(t2) * size_t(k_u32);
        const uint32_t* gx3 = x_u32 + size_t(t3) * size_t(k_u32);

        if constexpr (USE_SX) {
            for (int i = tid; i < k_u32; i += 128) {
                sx[i] = gx0[i];
                sx[512 + i] = gx1[i];
                sx[1024 + i] = gx2[i];
                sx[1536 + i] = gx3[i];
            }
            __syncthreads();
        }

        unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
        unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
        uint4 g_cur = wg_u4[w_base], u_cur = wu_u4[w_base];
        for (int kt = 0; kt < k128; ++kt) {
            uint4 g_nxt, u_nxt;
            if (kt + 1 < k128) {
                const size_t nw = w_base + size_t(kt + 1) * 256u;
                g_nxt = wg_u4[nw]; u_nxt = wu_u4[nw];
            }
            const uint32_t gl0 = g_cur.x & 0x0F0F0F0Fu, gh0 = (g_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t gl1 = g_cur.y & 0x0F0F0F0Fu, gh1 = (g_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t gl2 = g_cur.z & 0x0F0F0F0Fu, gh2 = (g_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t gl3 = g_cur.w & 0x0F0F0F0Fu, gh3 = (g_cur.w >> 4) & 0x0F0F0F0Fu;
            const uint32_t ul0 = u_cur.x & 0x0F0F0F0Fu, uh0 = (u_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t ul1 = u_cur.y & 0x0F0F0F0Fu, uh1 = (u_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t ul2 = u_cur.z & 0x0F0F0F0Fu, uh2 = (u_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t ul3 = u_cur.w & 0x0F0F0F0Fu, uh3 = (u_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = kt * 32 + k4;

            auto step_row = [&](const uint32_t* xp, unsigned int& ag, unsigned int& au) {
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                ag = __dp4a(gl0, x0, ag); ag = __dp4a(gh0, x1, ag);
                ag = __dp4a(gl1, x2, ag); ag = __dp4a(gh1, x3, ag);
                ag = __dp4a(gl2, x4, ag); ag = __dp4a(gh2, x5, ag);
                ag = __dp4a(gl3, x6, ag); ag = __dp4a(gh3, x7, ag);
                au = __dp4a(ul0, x0, au); au = __dp4a(uh0, x1, au);
                au = __dp4a(ul1, x2, au); au = __dp4a(uh1, x3, au);
                au = __dp4a(ul2, x4, au); au = __dp4a(uh2, x5, au);
                au = __dp4a(ul3, x6, au); au = __dp4a(uh3, x7, au);
            };
            step_row(USE_SX ? (sx + ko) : (gx0 + ko), ag0, au0);
            step_row(USE_SX ? (sx + 512 + ko) : (gx1 + ko), ag1, au1);
            step_row(USE_SX ? (sx + 1024 + ko) : (gx2 + ko), ag2, au2);
            step_row(USE_SX ? (sx + 1536 + ko) : (gx3 + ko), ag3, au3);

            g_cur = g_nxt; u_cur = u_nxt;
        }

        auto red4 = [](unsigned int& v) {
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
        };
        red4(ag0); red4(au0);
        red4(ag1); red4(au1);
        red4(ag2); red4(au2);
        red4(ag3); red4(au3);

        if (k4 == 0) {
            auto emit = [&](int ri, int tok, unsigned int dg, unsigned int du) {
                if (ri >= m) return;
                const uint32_t xsu3 = x_sums[tok] << 3;
                const float xs = x_scales[tok];
                float gv = float(int32_t(dg - wgs7 - xsu3 + bias_k)) * (wgf * xs);
                float uv = float(int32_t(du - wus7 - xsu3 + bias_k)) * (wuf * xs);
                if (clamp_limit > 0.0f) {
                    gv = fminf(gv, clamp_limit);
                    uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                }
                hx_buf[size_t(p0 + ri) * size_t(n_ff) + size_t(row_out)] = (gv / (1.0f + expf(-gv))) * uv;
            };
            emit(0, t0, ag0, au0);
            emit(1, t1, ag1, au1);
            emit(2, t2, ag2, au2);
            emit(3, t3, ag3, au3);
        }
        if constexpr (USE_SX) {
            if (p0 + 4 < end) __syncthreads();
        }
    }
}

// ROCm / 0-IMMA pure udot4 U4 MoE Prefill Down + Scatter (R=4 tokens per weight load).
template <bool USE_SX>
__global__ void __launch_bounds__(128, 8)
imma_u4_moe_prefill_down_dp4a_kernel(const void* const* __restrict__ d_slots_layer,
                                     const int32_t* __restrict__ offsets,
                                     const int32_t* __restrict__ sorted_place,
                                     const uint32_t* __restrict__ h_u32_rows,
                                     const float* __restrict__ h_scales,
                                     const uint32_t* __restrict__ h_sums,
                                     float* __restrict__ dx_buf,
                                     size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                     int n_ff, int n_embd) {
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int eid = int(blockIdx.y);
    const int start = offsets[eid];
    const int end = offsets[eid + 1];
    if (start >= end) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;

    const int tid = int(threadIdx.x);
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k128 = n_ff >> 7;
    const int k_u32 = n_ff >> 2;
    const int k4 = tid & 3;
    const int row_out = b32 * 32 + (tid >> 2);

    const uint8_t* d_ptr = exp_base + down_off;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + d_scales_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + d_wsums_off);

    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    const uint32_t wds7 = wd_sum[row_out] << 7;
    const float wdf = wd_sc[row_out];
    const uint32_t bias_k = uint32_t(n_ff) << 10;

    __shared__ uint32_t sh[USE_SX ? (4 * 256) : 1];

    for (int p0 = start; p0 < end; p0 += 4) {
        const int m = min(4, end - p0);
        const int r0 = p0 + 0;
        const int r1 = (1 < m) ? (p0 + 1) : r0;
        const int r2 = (2 < m) ? (p0 + 2) : r0;
        const int r3 = (3 < m) ? (p0 + 3) : r0;

        const uint32_t* gh0 = h_u32_rows + size_t(r0) * size_t(k_u32);
        const uint32_t* gh1 = h_u32_rows + size_t(r1) * size_t(k_u32);
        const uint32_t* gh2 = h_u32_rows + size_t(r2) * size_t(k_u32);
        const uint32_t* gh3 = h_u32_rows + size_t(r3) * size_t(k_u32);

        if constexpr (USE_SX) {
            for (int i = tid; i < k_u32; i += 128) {
                sh[i] = gh0[i];
                sh[256 + i] = gh1[i];
                sh[512 + i] = gh2[i];
                sh[768 + i] = gh3[i];
            }
            __syncthreads();
        }

        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        uint4 w_cur = wd_u4[w_base];
        for (int kt = 0; kt < k128; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k128) w_nxt = wd_u4[w_base + size_t(kt + 1) * 256u];
            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = kt * 32 + k4;

            auto step_row = [&](const uint32_t* hp, unsigned int& acc) {
                acc = __dp4a(l0, hp[0], acc);  acc = __dp4a(h0, hp[4], acc);
                acc = __dp4a(l1, hp[8], acc);  acc = __dp4a(h1, hp[12], acc);
                acc = __dp4a(l2, hp[16], acc); acc = __dp4a(h2, hp[20], acc);
                acc = __dp4a(l3, hp[24], acc); acc = __dp4a(h3, hp[28], acc);
            };
            step_row(USE_SX ? (sh + ko) : (gh0 + ko), acc0);
            step_row(USE_SX ? (sh + 256 + ko) : (gh1 + ko), acc1);
            step_row(USE_SX ? (sh + 512 + ko) : (gh2 + ko), acc2);
            step_row(USE_SX ? (sh + 768 + ko) : (gh3 + ko), acc3);
            w_cur = w_nxt;
        }

        auto red4 = [](unsigned int& v) {
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
        };
        red4(acc0); red4(acc1); red4(acc2); red4(acc3);

        if (k4 == 0) {
            auto emit = [&](int ri, int r_idx, unsigned int acc) {
                if (ri >= m) return;
                const int32_t sd = int32_t(acc - wds7 - (h_sums[r_idx] << 3) + bias_k);
                dx_buf[size_t(sorted_place[r_idx]) * size_t(n_embd) + size_t(row_out)] =
                    float(sd) * (wdf * h_scales[r_idx]);
            };
            emit(0, r0, acc0);
            emit(1, r1, acc1);
            emit(2, r2, acc2);
            emit(3, r3, acc3);
        }
        if constexpr (USE_SX) {
            if (p0 + 4 < end) __syncthreads();
        }
    }
}
#endif // defined(__MUSA_BUILD__)

