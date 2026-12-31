// ============================================================================
// Wave X42-A: Device-indexed single-GPU/dual-GPU DRW2B & picks staging
// (decoupled from P2P sym_pp_is_ready() and hardcoded GPU1; safe on dev 0 or 1).
// ============================================================================
static bool sym_pp_drw2b_hptrs_buf_dev(int dev, int sb, const float*** out_d, const float*** out_h) noexcept {
    if (dev != 0 && dev != 1) return false;
    auto& rt = sym_rt();
    if (!rt.d_drw2b_hptrs_dev[dev][sb] || !rt.h_drw2b_hptrs_dev[dev][sb] || !rt.ev_drw2b_hptrs_dev[dev][sb]) {
        int prev_dev = 0;
        const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (!has_prev) (void)cudaGetLastError();
        if (!has_prev || prev_dev != dev) {
            if (cudaSetDevice(dev) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        struct DevRestore {
            int prev;
            bool active;
            ~DevRestore() noexcept {
                if (active) {
                    (void)cudaSetDevice(prev);
                    (void)cudaGetLastError();
                }
            }
        } dev_restore{prev_dev, has_prev && prev_dev != dev};
        const float** dp = nullptr;
        const float** hp = nullptr;
        cudaEvent_t ev = nullptr;
        if (cudaMalloc(&dp, 16u * sizeof(const float*)) != cudaSuccess || !dp ||
            cudaHostAlloc(&hp, 16u * sizeof(const float*), cudaHostAllocDefault) != cudaSuccess || !hp ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
            (void)cudaGetLastError();
            if (ev) (void)cudaEventDestroy(ev);
            if (hp) (void)cudaFreeHost(hp);
            if (dp) (void)cudaFree(dp);
            return false;
        }
        rt.d_drw2b_hptrs_dev[dev][sb] = dp;
        rt.h_drw2b_hptrs_dev[dev][sb] = hp;
        rt.ev_drw2b_hptrs_dev[dev][sb] = ev;
        rt.ev_drw2b_hptrs_dev_armed[dev][sb] = false;
        rt.dev_staging_active.store(true, std::memory_order_release);
        sym_ensure_cleanup_registered();
    }
    *out_d = rt.d_drw2b_hptrs_dev[dev][sb];
    *out_h = rt.h_drw2b_hptrs_dev[dev][sb];
    return true;
}

bool sym_pp_stage_drw2b_hptrs16_dev(int dev, int slot, const SymMtpHPtrs16& h_ptrs, int count, void* st,
                                    const float* const** out_d_ptrs) noexcept {
    if ((dev != 0 && dev != 1) || !st || !out_d_ptrs || count < 1 || count > 16) return false;
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drw2b_hptrs_dev_unusable[dev][sb]) return false;
    cudaStream_t s = static_cast<cudaStream_t>(st);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return false;
    }
    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!has_prev) (void)cudaGetLastError();
    if (cudaSetDevice(dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    struct DevRestore {
        int prev;
        bool active;
        ~DevRestore() noexcept {
            if (active) {
                (void)cudaSetDevice(prev);
                (void)cudaGetLastError();
            }
        }
    } dev_restore{prev_dev, has_prev && prev_dev != dev};
    const float** dp = nullptr;
    const float** hp = nullptr;
    if (!sym_pp_drw2b_hptrs_buf_dev(dev, sb, &dp, &hp)) return false;
    const auto event = rt.ev_drw2b_hptrs_dev[dev][sb];
    if (rt.ev_drw2b_hptrs_dev_armed[dev][sb]) {
        if (cudaEventSynchronize(event) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        rt.ev_drw2b_hptrs_dev_armed[dev][sb] = false;
    }
    for (int k = 0; k < count; ++k) hp[k] = h_ptrs.p[k];
    for (int k = count; k < 16; ++k) hp[k] = nullptr;
    if (cudaMemcpyAsync(dp, hp, 16u * sizeof(const float*), cudaMemcpyHostToDevice, s) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaEventRecord(event, s) != cudaSuccess) {
        (void)cudaGetLastError();
        rt.drw2b_hptrs_dev_unusable[dev][sb] = true;
        return false;
    }
    rt.ev_drw2b_hptrs_dev_armed[dev][sb] = true;
    *out_d_ptrs = dp;
    return true;
}

static bool sym_pp_drw2b_combo_ensure_dev(int dev, int sb) noexcept {
    if (dev != 0 && dev != 1) return false;
    auto& rt = sym_rt();
    if (!rt.d_drw2b_combo_dev[dev][sb] || !rt.h_drw2b_combo_dev[dev][sb] || !rt.ev_drw2b_combo_dev[dev][sb]) {
        int prev_dev = 0;
        const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (!has_prev) (void)cudaGetLastError();
        if (!has_prev || prev_dev != dev) {
            if (cudaSetDevice(dev) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        struct DevRestore {
            int prev;
            bool active;
            ~DevRestore() noexcept {
                if (active) {
                    (void)cudaSetDevice(prev);
                    (void)cudaGetLastError();
                }
            }
        } dev_restore{prev_dev, has_prev && prev_dev != dev};
        uint8_t* dp = nullptr;
        uint8_t* hp = nullptr;
        cudaEvent_t ev = nullptr;
        if (cudaMalloc(&dp, kDrw2bComboBytes) != cudaSuccess || !dp ||
            cudaHostAlloc(&hp, kDrw2bComboBytes, cudaHostAllocDefault) != cudaSuccess || !hp ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
            (void)cudaGetLastError();
            if (ev) (void)cudaEventDestroy(ev);
            if (hp) (void)cudaFreeHost(hp);
            if (dp) (void)cudaFree(dp);
            return false;
        }
        rt.d_drw2b_combo_dev[dev][sb] = dp;
        rt.h_drw2b_combo_dev[dev][sb] = hp;
        rt.ev_drw2b_combo_dev[dev][sb] = ev;
        rt.ev_drw2b_combo_dev_armed[dev][sb] = false;
        rt.dev_staging_active.store(true, std::memory_order_release);
        sym_ensure_cleanup_registered();
    }
    return true;
}

float* sym_pp_drw2b_combo_begin_dev(int dev, int slot) noexcept {
    if (dev != 0 && dev != 1) return nullptr;
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drw2b_combo_dev_unusable[dev][sb]) return nullptr;
    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!has_prev) (void)cudaGetLastError();
    if (cudaSetDevice(dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    struct DevRestore {
        int prev;
        bool active;
        ~DevRestore() noexcept {
            if (active) {
                (void)cudaSetDevice(prev);
                (void)cudaGetLastError();
            }
        }
    } dev_restore{prev_dev, has_prev && prev_dev != dev};
    if (!sym_pp_drw2b_combo_ensure_dev(dev, sb)) return nullptr;
    if (rt.ev_drw2b_combo_dev_armed[dev][sb]) {
        if (cudaEventSynchronize(rt.ev_drw2b_combo_dev[dev][sb]) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        rt.ev_drw2b_combo_dev_armed[dev][sb] = false;
    }
    return reinterpret_cast<float*>(rt.h_drw2b_combo_dev[dev][sb] + kDrw2bComboEmbOff);
}

bool sym_pp_drw2b_combo_stage16_dev(int dev, int slot, const SymMtpHPtrs16& h_ptrs, int count,
                                    const int64_t* all_pos, const int64_t* all_turn, void* st,
                                    float** out_cur, long long** out_at,
                                    const float* const** out_hptrs) noexcept {
    if ((dev != 0 && dev != 1) || !st || !all_pos || !all_turn || !out_cur || !out_at || !out_hptrs ||
        count < 1 || count > 16) {
        return false;
    }
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drw2b_combo_dev_unusable[dev][sb]) return false;
    cudaStream_t s = static_cast<cudaStream_t>(st);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return false;
    }
    if (!rt.d_drw2b_combo_dev[dev][sb] || !rt.h_drw2b_combo_dev[dev][sb] || !rt.ev_drw2b_combo_dev[dev][sb]) {
        return false;
    }
    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!has_prev) (void)cudaGetLastError();
    if (cudaSetDevice(dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    struct DevRestore {
        int prev;
        bool active;
        ~DevRestore() noexcept {
            if (active) {
                (void)cudaSetDevice(prev);
                (void)cudaGetLastError();
            }
        }
    } dev_restore{prev_dev, has_prev && prev_dev != dev};
    if (rt.ev_drw2b_combo_dev_armed[dev][sb]) {
        if (cudaEventSynchronize(rt.ev_drw2b_combo_dev[dev][sb]) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        rt.ev_drw2b_combo_dev_armed[dev][sb] = false;
    }
    uint8_t* h_base = rt.h_drw2b_combo_dev[dev][sb];
    uint8_t* d_base = rt.d_drw2b_combo_dev[dev][sb];
    auto* h_at = reinterpret_cast<long long*>(h_base + kDrw2bComboAtOff);
    for (int i = 0; i < count; ++i) {
        h_at[2 * i] = static_cast<long long>(all_pos[i]);
        h_at[2 * i + 1] = static_cast<long long>(all_turn[i]);
    }
    auto* hp = reinterpret_cast<const float**>(h_base + kDrw2bComboHptrsOff);
    for (int k = 0; k < count; ++k) hp[k] = h_ptrs.p[k];
    for (int k = count; k < 16; ++k) hp[k] = nullptr;

    if (cudaMemcpyAsync(d_base, h_base, kDrw2bComboBytes, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaEventRecord(rt.ev_drw2b_combo_dev[dev][sb], s) != cudaSuccess) {
        (void)cudaGetLastError();
        rt.drw2b_combo_dev_unusable[dev][sb] = true;
        return false;
    }
    rt.ev_drw2b_combo_dev_armed[dev][sb] = true;
    *out_cur = reinterpret_cast<float*>(d_base + kDrw2bComboEmbOff);
    *out_at = reinterpret_cast<long long*>(d_base + kDrw2bComboAtOff);
    *out_hptrs = reinterpret_cast<const float* const*>(d_base + kDrw2bComboHptrsOff);
    return true;
}

static inline SymPpRuntime& sym_pp_rt() noexcept { return sym_rt(); }

static bool sym_pp_gdn_parity_buf(int dev, int sb, uint8_t** out_d, uint8_t** out_h) noexcept {
    auto& rt = sym_pp_rt();
    // Critical Graph invariant: packed_graph_key omits mb_slot for 0 cold records, so BOTH mb_slots
    // on a given GPU MUST stage H2D into ONE fixed 8-byte device address (rt.d_gdn_parity[dev][0]),
    // while keeping host-pinned staging double-buffered (rt.h_gdn_parity[dev][sb]) behind sym_pp_wait_h2d_done.
    if (!rt.d_gdn_parity[dev][0] || !rt.h_gdn_parity[dev][sb]) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        uint8_t* dp = rt.d_gdn_parity[dev][0];
        bool alloc_dp = false;
        if (!dp) {
            if (cudaMalloc(reinterpret_cast<void**>(&dp), 8u) != cudaSuccess || !dp) {
                (void)cudaGetLastError();
                return false;
            }
            alloc_dp = true;
        }
        uint8_t* hp = rt.h_gdn_parity[dev][sb];
        if (!hp) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&hp), 8u, cudaHostAllocDefault) != cudaSuccess || !hp) {
                if (alloc_dp) cudaFree(dp);
                (void)cudaGetLastError();
                return false;
            }
            std::memset(hp, 0, 8u);
            rt.h_gdn_parity[dev][sb] = hp;
        }
        if (alloc_dp) rt.d_gdn_parity[dev][0] = dp;
    }
    *out_d = rt.d_gdn_parity[dev][0];
    *out_h = rt.h_gdn_parity[dev][sb];
    return true;
}

bool sym_pp_stage_gdn_parity(int dev, int mb_slot, const uint8_t* h_parity, int count,
                             void* stream, const uint8_t** out_d_parity) noexcept {
    if (dev < 0 || dev > 1 || !h_parity || count < 1 || count > 8 || !stream || !out_d_parity) {
        return false;
    }
    const int sb = mb_slot & 1;
    uint8_t* dp = nullptr;
    uint8_t* hp = nullptr;
    if (!sym_pp_gdn_parity_buf(dev, sb, &dp, &hp)) return false;
    for (int k = 0; k < count; ++k) hp[k] = h_parity[k] ? 1u : 0u;
    for (int k = count; k < 8; ++k) hp[k] = 0u;
    if (cudaMemcpyAsync(dp, hp, size_t(count), cudaMemcpyHostToDevice,
                        static_cast<cudaStream_t>(stream)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    *out_d_parity = dp;
    return true;
}

bool sym_mtp_eh_concat_dptrs(const float* e, const float* const* d_h_ptrs,
                             const float* w_enorm, const float* w_hnorm,
                             float* eh_in, int n_embd, int hc, int m, float eps,
                             void* stream) noexcept {
    if (!e || !d_h_ptrs || !w_enorm || !w_hnorm || !eh_in || n_embd <= 0 || hc <= 0 || m < 1 || m > 16 || m * hc > 64) return false;
    sym_mtp_eh_concat_dptrs_kernel<<<unsigned(m * hc), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        e, d_h_ptrs, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    return true;
}

bool sym_pp_draft_picks_buf(void** out_d, void** out_h, int* out_cap) noexcept {
    if (!out_d || !out_h || !out_cap) return false;
    auto& rt = sym_rt();
    if (!rt.dr_picks_d || !rt.dr_picks_h || rt.dr_picks_cap <= 0) {
        constexpr int kCap = 8;
        constexpr size_t kBytes = size_t(kCap) * 16u; // >= 8 * sizeof(Likeliest)
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(1);
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(nullptr, &cap_st) == cudaSuccess &&
            cap_st != cudaStreamCaptureStatusNone) {
            if (prev_dev != 1) cudaSetDevice(prev_dev);
            return false;
        }
        (void)cudaGetLastError();
        void* d_buf = nullptr;
        void* h_buf = nullptr;
        if (cudaMalloc(&d_buf, kBytes) != cudaSuccess || !d_buf) {
            (void)cudaGetLastError();
            if (prev_dev != 1) cudaSetDevice(prev_dev);
            return false;
        }
        if (cudaHostAlloc(&h_buf, kBytes, cudaHostAllocDefault) != cudaSuccess || !h_buf) {
            (void)cudaGetLastError();
            (void)cudaFree(d_buf);
            if (prev_dev != 1) cudaSetDevice(prev_dev);
            return false;
        }
        rt.dr_picks_d = d_buf;
        rt.dr_picks_h = h_buf;
        rt.dr_picks_cap = kCap;
        if (prev_dev != 1) cudaSetDevice(prev_dev);
    }
    *out_d = rt.dr_picks_d;
    *out_h = rt.dr_picks_h;
    *out_cap = rt.dr_picks_cap;
    return true;
}

bool sym_pp_draft_picks_buf_dev(int dev, void** out_d, void** out_h, int* out_cap) noexcept {
    if ((dev != 0 && dev != 1) || !out_d || !out_h || !out_cap) return false;
    auto& rt = sym_rt();
    if (!rt.dr_picks_d_dev[dev] || !rt.dr_picks_h_dev[dev] || rt.dr_picks_cap_dev[dev] <= 0) {
        constexpr int kCap = 16;
        constexpr size_t kBytes = size_t(kCap) * 16u; // >= 16 * sizeof(Likeliest)
        int prev_dev = 0;
        const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (!has_prev) (void)cudaGetLastError();
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        struct DevRestore {
            int prev;
            bool active;
            ~DevRestore() noexcept {
                if (active) {
                    (void)cudaSetDevice(prev);
                    (void)cudaGetLastError();
                }
            }
        } dev_restore{prev_dev, has_prev && prev_dev != dev};
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(nullptr, &cap_st) == cudaSuccess &&
            cap_st != cudaStreamCaptureStatusNone) {
            return false;
        }
        (void)cudaGetLastError();
        void* d_buf = nullptr;
        void* h_buf = nullptr;
        if (cudaMalloc(&d_buf, kBytes) != cudaSuccess || !d_buf) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaHostAlloc(&h_buf, kBytes, cudaHostAllocDefault) != cudaSuccess || !h_buf) {
            (void)cudaGetLastError();
            (void)cudaFree(d_buf);
            return false;
        }
        rt.dr_picks_d_dev[dev] = d_buf;
        rt.dr_picks_h_dev[dev] = h_buf;
        rt.dr_picks_cap_dev[dev] = kCap;
        rt.dev_staging_active.store(true, std::memory_order_release);
        sym_ensure_cleanup_registered();
    }
    *out_d = rt.dr_picks_d_dev[dev];
    *out_h = rt.dr_picks_h_dev[dev];
    *out_cap = rt.dr_picks_cap_dev[dev];
    return true;
}

// Wave CDM-9B (B1): 0-SMEM, 0-LMEM, 0-atomic float4 broadcast from compact cur_in [tot_rows, n_embd]
// to multi-stream r_out [tot_rows, streams, n_embd].
__global__ void __launch_bounds__(256, 4)
sym_broadcast_hc_rows_kernel(const float4* __restrict__ cur_in,
                             float4* __restrict__ r_out,
                             int streams, int n_embd4) {
    const int r = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const float4* src = cur_in + size_t(r) * size_t(n_embd4);
    float4* dst = r_out + (size_t(r) * size_t(streams) + size_t(h)) * size_t(n_embd4);
    for (int d = int(threadIdx.x); d < n_embd4; d += 256) {
        dst[d] = src[d];
    }
}

bool sym_pp_broadcast_hc_rows(const float* cur_in, float* r_out,
                              int tot_rows, int streams, int n_embd,
                              void* stream) noexcept {
    if (!cur_in || !r_out || !stream || tot_rows <= 0 || streams <= 0 || n_embd <= 0 || (n_embd & 3) != 0) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(cur_in) | reinterpret_cast<uintptr_t>(r_out)) & 15u) != 0u) {
        return false;
    }
    sym_broadcast_hc_rows_kernel<<<dim3(unsigned(tot_rows), unsigned(streams)), 256u, 0,
                                   static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(cur_in),
        reinterpret_cast<float4*>(r_out),
        streams, n_embd >> 2);
    return true;
}

// ============================================================================
// Wave X3-C: GPU-Resident Draft tok_embd + 1-CTA 0-shfl Device-Side Lookup Kernel
// ============================================================================
// Strict mp_21 invariants:
//   - 0 __shfl*, 0 __ballot*/__all_sync/__any_sync, 0 atomic*, static SMEM == 4 B (<= 64 B),
//     0 local stack arrays, __launch_bounds__(256).
//   - Exact 0-ULP IQ4_NL codebook matching third_party/upstream/.../strata/artifact/dequant.hpp:132-141.
//   - Supports F32(0), F16(1), Q4_0(2), Q5_0(6), Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14),
//     IQ4_NL(20), IQ4_XS(23), BF16(30); any other tok_type fails closed to host staging.
__constant__ int8_t kSymDevIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

__device__ __forceinline__ float sym_dev_u16_le_fp16(const uint8_t* p) {
    const uint16_t bits = static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                                (static_cast<uint16_t>(p[1]) << 8));
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float sym_dev_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ void sym_dev_k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__global__ void __launch_bounds__(256)
sym_dev_embed_from_pick_kernel(const uint8_t* __restrict__ tok_embd,
                               uint32_t tok_type,
                               int32_t dev_vocab,
                               int n_embd,
                               const int32_t* __restrict__ src_pick_token,
                               float* __restrict__ dst_cur,
                               long long* __restrict__ at_io,
                               int src_at_row) {
    __shared__ int32_t s_tok;
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        // Wave X65 Option B: when draft_vocab_remap is enabled, callers must keep full
        // dev_tok_embd with dev_vocab == n_vocab so remapped real_tok >= K is never clamped to 0.
        int32_t tok = src_pick_token[0];
        if (tok < 0 || tok >= dev_vocab) tok = 0;
        s_tok = tok;
        if (at_io != nullptr) {
            const long long prev_pos = at_io[2 * src_at_row];
            const long long prev_turn = at_io[2 * src_at_row + 1];
            at_io[0] = prev_pos + 1;
            at_io[1] = prev_turn + 1;
        }
    }
    __syncthreads();

    const int64_t tok = int64_t(s_tok);
    for (int i = tid; i < n_embd; i += 256) {
        float v = 0.0f;
        if (tok_type == 20u) { // IQ4_NL: 18 B / 32 elems
            const uint8_t* blk = tok_embd + (tok * int64_t(n_embd >> 5) + int64_t(i >> 5)) * 18;
            const float d = sym_dev_u16_le_fp16(blk);
            const int j = i & 31;
            const uint8_t b = blk[2 + (j & 15)];
            const int q = (j < 16) ? int(b & 0x0Fu) : int(b >> 4);
            v = d * float(kSymDevIq4NlValues[q]);
        } else if (tok_type == 0u) { // F32
            v = reinterpret_cast<const float*>(tok_embd)[tok * int64_t(n_embd) + int64_t(i)];
        } else if (tok_type == 1u) { // F16
            v = __half2float(reinterpret_cast<const __half*>(tok_embd)[tok * int64_t(n_embd) + int64_t(i)]);
        } else if (tok_type == 30u) { // BF16
            v = sym_dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(tok_embd)[tok * int64_t(n_embd) + int64_t(i)]);
        } else if (tok_type == 8u) { // Q8_0: 34 B / 32 elems
            const uint8_t* blk = tok_embd + (tok * int64_t(n_embd >> 5) + int64_t(i >> 5)) * 34;
            const float d = sym_dev_u16_le_fp16(blk);
            v = d * float(static_cast<int8_t>(blk[2 + (i & 31)]));
        } else if (tok_type == 2u) { // Q4_0: 18 B / 32 elems
            const uint8_t* blk = tok_embd + (tok * int64_t(n_embd >> 5) + int64_t(i >> 5)) * 18;
            const float d = sym_dev_u16_le_fp16(blk);
            const int j = i & 31;
            const uint8_t b = blk[2 + (j & 15)];
            const int q = (j < 16) ? int(b & 0x0Fu) : int(b >> 4);
            v = float(q - 8) * d;
        } else if (tok_type == 6u) { // Q5_0: 22 B / 32 elems
            const uint8_t* blk = tok_embd + (tok * int64_t(n_embd >> 5) + int64_t(i >> 5)) * 22;
            const float d = sym_dev_u16_le_fp16(blk);
            const uint32_t qh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8) |
                                (uint32_t(blk[4]) << 16) | (uint32_t(blk[5]) << 24);
            const int j = i & 31;
            const int jl = j & 15;
            const uint8_t b = blk[6 + jl];
            const int lo4 = (j < 16) ? int(b & 0x0Fu) : int(b >> 4);
            const int hi1 = (j < 16) ? int(((qh >> jl) & 1u) << 4) : int(((qh >> (jl + 16)) & 1u) << 4);
            v = float((lo4 | hi1) - 16) * d;
        } else if (tok_type == 12u) { // Q4_K: 144 B / 256 elems
            const uint8_t* blk = tok_embd + (tok * int64_t(n_embd >> 8) + int64_t(i >> 8)) * 144;
            const float d = sym_dev_u16_le_fp16(blk);
            const float dmin = sym_dev_u16_le_fp16(blk + 2);
            const int rem = i & 255, sb = rem >> 5, l = rem & 31;
            uint8_t s0 = 0, m0 = 0;
            sym_dev_k4_scale_min(sb, blk + 4, s0, m0);
            const uint8_t b = blk[16 + 32 * (sb >> 1) + l];
            const int qv = (sb & 1) ? int(b >> 4) : int(b & 0x0Fu);
            v = d * float(s0) * float(qv) - dmin * float(m0);
        } else if (tok_type == 13u) { // Q5_K: 176 B / 256 elems
            const uint8_t* blk = tok_embd + (tok * int64_t(n_embd >> 8) + int64_t(i >> 8)) * 176;
            const float d = sym_dev_u16_le_fp16(blk);
            const float dmin = sym_dev_u16_le_fp16(blk + 2);
            const int rem = i & 255, sb = rem >> 5, l = rem & 31;
            uint8_t s0 = 0, m0 = 0;
            sym_dev_k4_scale_min(sb, blk + 4, s0, m0);
            const uint8_t b = blk[48 + 32 * (sb >> 1) + l];
            const uint8_t qh = blk[16 + l];
            const int qv = ((sb & 1) ? int(b >> 4) : int(b & 0x0Fu)) + ((qh & (1u << sb)) ? 16 : 0);
            v = d * float(s0) * float(qv) - dmin * float(m0);
        } else if (tok_type == 14u) { // Q6_K: 210 B / 256 elems
            const uint8_t* blk = tok_embd + (tok * int64_t(n_embd >> 8) + int64_t(i >> 8)) * 210;
            const float d = sym_dev_u16_le_fp16(blk + 208);
            const int rem = i & 255;
            const int half = rem >> 7;
            const int rem128 = rem & 127;
            const int q_grp = rem128 >> 5;
            const int l = rem128 & 31;
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            const int is = l >> 4;
            int q = 0;
            if (q_grp == 0) q = (int(ql[l] & 0x0Fu) | int(((qh[l] >> 0) & 3u) << 4)) - 32;
            else if (q_grp == 1) q = (int(ql[l + 32] & 0x0Fu) | int(((qh[l] >> 2) & 3u) << 4)) - 32;
            else if (q_grp == 2) q = (int(ql[l] >> 4) | int(((qh[l] >> 4) & 3u) << 4)) - 32;
            else q = (int(ql[l + 32] >> 4) | int(((qh[l] >> 6) & 3u) << 4)) - 32;
            v = d * float(sc[is + q_grp * 2]) * float(q);
        } else if (tok_type == 23u) { // IQ4_XS: 136 B / 256 elems
            const uint8_t* blk = tok_embd + (tok * int64_t(n_embd >> 8) + int64_t(i >> 8)) * 136;
            const float d = sym_dev_u16_le_fp16(blk);
            const uint16_t sh = static_cast<uint16_t>(static_cast<uint16_t>(blk[2]) |
                                                      (static_cast<uint16_t>(blk[3]) << 8));
            const int rem = i & 255, ib = rem >> 5, j = rem & 31;
            const int ls = int((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) |
                           int(((sh >> (2 * ib)) & 3u) << 4);
            const float dl = d * float(ls - 32);
            const uint8_t b = blk[8 + ib * 16 + (j & 15)];
            const int q = (j < 16) ? int(b & 0x0Fu) : int(b >> 4);
            v = dl * float(kSymDevIq4NlValues[q]);
        }
        dst_cur[i] = v;
    }
}

static bool sym_dev_embed_type_valid(uint32_t tok_type, int n_embd, size_t tok_row_bytes) noexcept {
    if (n_embd <= 0 || tok_row_bytes == 0) return false;
    switch (tok_type) {
        case 0u:  return tok_row_bytes == size_t(n_embd) * 4u;
        case 1u:
        case 30u: return tok_row_bytes == size_t(n_embd) * 2u;
        case 2u:
        case 20u: return (n_embd & 31) == 0 && tok_row_bytes == size_t(n_embd >> 5) * 18u;
        case 6u:  return (n_embd & 31) == 0 && tok_row_bytes == size_t(n_embd >> 5) * 22u;
        case 8u:  return (n_embd & 31) == 0 && tok_row_bytes == size_t(n_embd >> 5) * 34u;
        case 12u: return (n_embd & 255) == 0 && tok_row_bytes == size_t(n_embd >> 8) * 144u;
        case 13u: return (n_embd & 255) == 0 && tok_row_bytes == size_t(n_embd >> 8) * 176u;
        case 14u: return (n_embd & 255) == 0 && tok_row_bytes == size_t(n_embd >> 8) * 210u;
        case 23u: return (n_embd & 255) == 0 && tok_row_bytes == size_t(n_embd >> 8) * 136u;
        default:  return false;
    }
}

void sym_pp_dev_embed_cleanup() noexcept {
    auto& rt = sym_rt();
    if (!rt.dev_tok_embd) {
        rt.dev_tok_key = nullptr;
        rt.dev_tok_type = 0u;
        rt.dev_tok_row_bytes = 0;
        rt.dev_tok_vocab = 0;
        rt.dev_tok_n_embd = 0;
        rt.dev_tok_dev = -1;
        rt.dev_tok_failed = false;
        return;
    }
    int prev_dev = 0;
    const bool got = (cudaGetDevice(&prev_dev) == cudaSuccess);
    const int target_dev = (rt.dev_tok_dev >= 0) ? rt.dev_tok_dev : 1;
    if (!got || prev_dev != target_dev) (void)cudaSetDevice(target_dev);
    (void)cudaFree(rt.dev_tok_embd);
    (void)cudaGetLastError();
    if (got && prev_dev != target_dev) (void)cudaSetDevice(prev_dev);
    rt.dev_tok_embd = nullptr;
    rt.dev_tok_key = nullptr;
    rt.dev_tok_type = 0u;
    rt.dev_tok_row_bytes = 0;
    rt.dev_tok_vocab = 0;
    rt.dev_tok_n_embd = 0;
    rt.dev_tok_dev = -1;
    rt.dev_tok_failed = false;
}

bool sym_pp_dev_embed_ensure(int dev, const void* host_tok_embd, uint32_t tok_type,
                             size_t tok_row_bytes, int dev_vocab, int n_embd) noexcept {
    if (dev < 0 || !host_tok_embd || dev_vocab <= 0 || !sym_dev_embed_type_valid(tok_type, n_embd, tok_row_bytes)) {
        return false;
    }
    auto& rt = sym_rt();
    if (rt.dev_tok_embd && rt.dev_tok_dev == dev && rt.dev_tok_key == host_tok_embd &&
        rt.dev_tok_type == tok_type && rt.dev_tok_row_bytes == tok_row_bytes &&
        rt.dev_tok_vocab >= dev_vocab && rt.dev_tok_n_embd == n_embd) {
        return true;
    }
    if (rt.dev_tok_failed && rt.dev_tok_dev == dev && rt.dev_tok_key == host_tok_embd &&
        rt.dev_tok_vocab == dev_vocab && rt.dev_tok_type == tok_type) {
        return false;
    }

    int prev_dev = 0;
    const bool got = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!got || prev_dev != dev) (void)cudaSetDevice(dev);
    struct DevRestore {
        bool ok;
        int prev;
        int cur;
        ~DevRestore() {
            if (ok && prev != cur) (void)cudaSetDevice(prev);
        }
    } dr{got, prev_dev, dev};

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(nullptr, &cap_st) == cudaSuccess &&
        cap_st != cudaStreamCaptureStatusNone) {
        return false; // Fail-closed: never allocate during MUSA Graph capture.
    }

    if (rt.dev_tok_embd) {
        sym_pp_dev_embed_cleanup();
        (void)cudaSetDevice(dev);
    }

    const size_t bytes = size_t(dev_vocab) * tok_row_bytes;
    constexpr size_t kMinVramHeadroomBytes = 512ull << 20;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < bytes + kMinVramHeadroomBytes) {
        (void)cudaGetLastError();
        rt.dev_tok_key = host_tok_embd;
        rt.dev_tok_type = tok_type;
        rt.dev_tok_vocab = dev_vocab;
        rt.dev_tok_dev = dev;
        rt.dev_tok_failed = true;
        return false;
    }

    void* d_buf = nullptr;
    if (cudaMalloc(&d_buf, bytes) != cudaSuccess || !d_buf) {
        (void)cudaGetLastError();
        rt.dev_tok_key = host_tok_embd;
        rt.dev_tok_type = tok_type;
        rt.dev_tok_vocab = dev_vocab;
        rt.dev_tok_dev = dev;
        rt.dev_tok_failed = true;
        return false;
    }
    const auto copy_emb_h2d = [&]() noexcept -> cudaError_t {
#if defined(__MUSA_BUILD__)
        return MusaWeightUpload::copy_pinned(d_buf, host_tok_embd, bytes);
#else
        return cudaMemcpy(d_buf, host_tok_embd, bytes, cudaMemcpyHostToDevice);
#endif
    };
    if (copy_emb_h2d() != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFree(d_buf);
        rt.dev_tok_key = host_tok_embd;
        rt.dev_tok_type = tok_type;
        rt.dev_tok_vocab = dev_vocab;
        rt.dev_tok_dev = dev;
        rt.dev_tok_failed = true;
        return false;
    }

    rt.dev_tok_embd = static_cast<uint8_t*>(d_buf);
    rt.dev_tok_key = host_tok_embd;
    rt.dev_tok_type = tok_type;
    rt.dev_tok_row_bytes = tok_row_bytes;
    rt.dev_tok_vocab = dev_vocab;
    rt.dev_tok_n_embd = n_embd;
    rt.dev_tok_dev = dev;
    rt.dev_tok_failed = false;
    return true;
}

bool sym_pp_dev_embed_from_pick(int dev, const void* src_pick_likeliest, float* dst_cur,
                                long long* at_io, int src_at_row, void* stream) noexcept {
    auto& rt = sym_rt();
    if (!rt.dev_tok_embd || rt.dev_tok_dev != dev || !src_pick_likeliest || !dst_cur || !stream) {
        return false;
    }
    if (at_io != nullptr && src_at_row < 0) return false;
    sym_dev_embed_from_pick_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        rt.dev_tok_embd,
        rt.dev_tok_type,
        rt.dev_tok_vocab,
        rt.dev_tok_n_embd,
        reinterpret_cast<const int32_t*>(src_pick_likeliest),
        dst_cur,
        at_io,
        src_at_row);
    return true;
}

