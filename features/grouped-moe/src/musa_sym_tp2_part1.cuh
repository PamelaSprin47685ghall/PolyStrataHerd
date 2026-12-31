namespace {

constexpr int kSymTp2Slots = 2;             // Double-buffered Ping-Pong (eliminates overwrite races!)
constexpr int kSymTp2ArMaxRows = 512;       // Covers full prefill chunks & decode batches
constexpr int kSymTp2ArMaxDim = 2048;       // Qwen4 n_embd = 2048
constexpr size_t kSymTp2ArElems = size_t(kSymTp2ArMaxRows) * size_t(kSymTp2ArMaxDim);
constexpr int kSymTp2CombMaxRows = 32;      // Max rows for fused decode combine+AR+GR-write
constexpr int kSymTp2LmMaxRows = 32;        // Max rows for BAR2 lm_head merge
constexpr int kSymTp2PerRowMaxRows = 16;    // Wave R11-A: Per-Row 1-Launch Fused FP16 AllReduce max rows
constexpr int kSymTp2PerRowFlagStride = 16; // 16 uint32 = 64B cacheline stride per row (zero false sharing)

// ~5 seconds at 1.8 GHz (MUSA clock64) / 5 seconds at 100 MHz (ROCm RDNA2 wall_clock64).
[[maybe_unused]] constexpr unsigned long long kSymTp2SpinLimitCycles = 9000000000ULL;
[[maybe_unused]] constexpr unsigned long long kSymTp2HipSpinLimitTicks = 500000000ULL;

struct SymTp2LmPartial {
    float max_val;
    int32_t global_tok;
    float sum_exp;
    uint32_t pad;
};
static_assert(sizeof(SymTp2LmPartial) == 16, "SymTp2LmPartial must stay 16-byte aligned");

static inline void sym_tp2_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Persistent single GPU1 worker thread so cold paths / prefill / parallel hipGraphLaunch run GPU0 & GPU1
// in true lockstep (atomic short spin with Dekker seq_cst CV fallback: <2 us hot wake, 0% idle CPU).
class SymTp2PeerWorker {
  public:
    static constexpr int kSpinIters = 4000;

    void ensure_started() {
        if (started_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (started_.load(std::memory_order_relaxed)) return;
        state_.store(0u, std::memory_order_relaxed);
        worker_sleeping_.store(false, std::memory_order_relaxed);
        main_sleeping_.store(false, std::memory_order_relaxed);
        th_ = std::thread([this]() { run_loop(); });
        started_.store(true, std::memory_order_release);
    }

    void stop_and_join() noexcept {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_.load(std::memory_order_relaxed)) return;
            started_.store(false, std::memory_order_release);
            state_.store(2u, std::memory_order_seq_cst);
            cv_.notify_one();
            to_join = std::move(th_);
        }
        if (to_join.joinable()) to_join.join();
    }

    void run_parallel(std::function<void()> fn0, std::function<void()> fn1) {
        ensure_started();
        std::exception_ptr ex1 = nullptr;
        job_ = std::move(fn1);
        job_ex_ = &ex1;
        state_.store(1u, std::memory_order_seq_cst);
        if (worker_sleeping_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_one();
        }

        std::exception_ptr ex0 = nullptr;
        try {
            (void)cudaSetDevice(0);
            if (fn0) fn0();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[herd-sym-tp2] rank=0 worker exception: %s\n", e.what());
            ex0 = std::current_exception();
        } catch (...) {
            std::fprintf(stderr, "[herd-sym-tp2] rank=0 worker unknown exception\n");
            ex0 = std::current_exception();
        }

        for (int s = 0; s < kSpinIters; ++s) {
            if (state_.load(std::memory_order_acquire) == 0u) break;
            sym_tp2_cpu_relax();
        }
        if (state_.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> lk(mu_);
            main_sleeping_.store(true, std::memory_order_seq_cst);
            cv_done_.wait(lk, [this]() { return state_.load(std::memory_order_seq_cst) == 0u; });
            main_sleeping_.store(false, std::memory_order_relaxed);
        }
        (void)cudaSetDevice(0);
        if (ex0) std::rethrow_exception(ex0);
        if (ex1) std::rethrow_exception(ex1);
    }

  private:
    void run_loop() {
        (void)cudaSetDevice(1);
        for (;;) {
            uint32_t st = state_.load(std::memory_order_acquire);
            if (st == 0u) {
                for (int s = 0; s < kSpinIters; ++s) {
                    st = state_.load(std::memory_order_acquire);
                    if (st != 0u) break;
                    sym_tp2_cpu_relax();
                }
                if (st == 0u) {
                    std::unique_lock<std::mutex> lk(mu_);
                    worker_sleeping_.store(true, std::memory_order_seq_cst);
                    cv_.wait(lk, [this]() { return state_.load(std::memory_order_seq_cst) != 0u; });
                    worker_sleeping_.store(false, std::memory_order_relaxed);
                    st = state_.load(std::memory_order_acquire);
                }
            }
            if (st == 2u) break;
            std::function<void()> task = std::move(job_);
            std::exception_ptr* out_ex = job_ex_;
            job_ = nullptr;
            job_ex_ = nullptr;
            try {
                (void)cudaSetDevice(1);
                if (task) task();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[herd-sym-tp2] rank=1 worker exception: %s\n", e.what());
                if (out_ex) *out_ex = std::current_exception();
            } catch (...) {
                std::fprintf(stderr, "[herd-sym-tp2] rank=1 worker unknown exception\n");
                if (out_ex) *out_ex = std::current_exception();
            }
            state_.store(0u, std::memory_order_seq_cst);
            if (main_sleeping_.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::thread th_;
    std::function<void()> job_;
    std::exception_ptr* job_ex_ = nullptr;
    std::atomic<bool> started_{false};
    std::atomic<uint32_t> state_{0u}; // 0=idle, 1=busy, 2=stop
    std::atomic<bool> worker_sleeping_{false};
    std::atomic<bool> main_sleeping_{false};
};

struct SymTp2Runtime {
    std::atomic<bool> init_attempted{false};
    std::atomic<bool> ready{false};
    bool peer_enabled[2] = {false, false};

    // Per-card Ping-Pong BAR2 AllReduce mailboxes (2 cards x 2 slots x 4 MiB = 8 MiB/card).
    float* ar_inbox[2][kSymTp2Slots] = {};
    // Per-card local partial scratch for fused combine+AR+gr_write (2 cards x 2 slots x 256 KiB).
    float* ar_local[2][kSymTp2Slots] = {};
    // GPU-resident monotonic flags & per-card sequence counter (100% MUSA/HIP Graph replayable!).
    volatile uint32_t* ar_flag[2][kSymTp2Slots] = {};
    uint32_t* ar_seq[2] = {};
    uint32_t* ar_done_cnt[2] = {};

    // Per-card Ping-Pong BAR2/Coherent-Host lm_head 16B/row partial mailboxes + flags + sequence counter.
    SymTp2LmPartial* lm_inbox[2][kSymTp2Slots] = {};
    volatile uint32_t* lm_flag[2][kSymTp2Slots] = {};
    uint32_t* lm_seq[2] = {};
    uint32_t* lm_done_cnt[2] = {};
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Host pointers backing hipHostMalloc(Portable|Mapped|Coherent) mailboxes & flags (freed via hipHostFree).
    void* ar_inbox_host[2][kSymTp2Slots] = {};
    void* ar_flag_host[2][kSymTp2Slots] = {};
    void* lm_inbox_host[2][kSymTp2Slots] = {};
    void* lm_flag_host[2][kSymTp2Slots] = {};
#endif

    SymTp2PeerWorker worker;
};

SymTp2Runtime& sym_tp2_rt() noexcept {
    static SymTp2Runtime rt;
    return rt;
}

struct SymTp2EngineRegistry {
    static constexpr int kMax = 16;
    std::atomic<bool> lock{false};
    std::atomic<int> count{0};
    SymTp2EngineInfo entries[kMax]{};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {}
    }
    void rel() noexcept {
        lock.store(false, std::memory_order_release);
    }
};

SymTp2EngineRegistry& sym_tp2_reg() noexcept {
    static SymTp2EngineRegistry r;
    return r;
}

// ============================================================================
// Device Helpers & Zero-Atomic BAR2-Spin Kernels (all priv==0, SMEM<=3072B)
// ============================================================================

__device__ __forceinline__ uint32_t sym_tp2_load_flag_acq(volatile uint32_t* flag_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(const_cast<uint32_t*>(flag_ptr),
                             __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *flag_ptr;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) || !defined(STRATA_USE_HIP)
__device__ __forceinline__ uint32_t sym_tp2_load_flag_rlx(volatile uint32_t* flag_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(const_cast<uint32_t*>(flag_ptr),
                             __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *flag_ptr;
#endif
}
#endif

__device__ __forceinline__ void sym_tp2_store_flag_rel(volatile uint32_t* flag_ptr,
                                                       uint32_t val) {
#if defined(__HIP_DEVICE_COMPILE__)
    __hip_atomic_store(const_cast<uint32_t*>(flag_ptr),
                       val,
                       __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *flag_ptr = val;
#endif
}

__device__ __forceinline__ void sym_tp2_wait_flag_backoff(volatile uint32_t* flag_ptr,
                                                          uint32_t target_seq) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Wave R13-A1: Poll with system-scope RELAXED load (0 buffer_gl0/1_inv inside spin loop)
    // and throttle wall_clock64() to every 16 iterations, then execute 1x ACQUIRE + system fence on exit.
    const unsigned long long t0 = wall_clock64();
    uint32_t spin = 0u;
    while (sym_tp2_load_flag_rlx(flag_ptr) < target_seq) {
        __builtin_amdgcn_s_sleep(1);
        if ((++spin & 15u) == 0u) {
            if (wall_clock64() - t0 > kSymTp2HipSpinLimitTicks) {
                break;
            }
        }
    }
    (void)sym_tp2_load_flag_acq(flag_ptr);
    __threadfence_system();
#else
    const unsigned long long t0 = clock64();
    while (sym_tp2_load_flag_acq(flag_ptr) < target_seq) {
        const unsigned long long w0 = clock64();
        while (clock64() - w0 < 8ULL) {}
        if (clock64() - t0 > kSymTp2SpinLimitCycles) {
            break;
        }
    }
    __threadfence_system();
#endif
}

#if defined(__HIP_DEVICE_COMPILE__)
typedef uint32_t sym_tp2_u32x4 __attribute__((ext_vector_type(4)));
typedef float    sym_tp2_f32x4 __attribute__((ext_vector_type(4)));
typedef sym_tp2_u32x4 __attribute__((address_space(1))) sym_tp2_u32x4_global;
#endif

__device__ __forceinline__ float4 sym_tp2_ld_vol_f4(const float4* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const sym_tp2_f32x4 v = *reinterpret_cast<const volatile sym_tp2_f32x4*>(ptr);
    return make_float4(v[0], v[1], v[2], v[3]);
#else
    const volatile float* vp = reinterpret_cast<const volatile float*>(ptr);
    return make_float4(vp[0], vp[1], vp[2], vp[3]);
#endif
}

template <bool FAST_LD>
__device__ __forceinline__ float4 sym_tp2_ld_peer_f4(const float4* ptr) {
    if constexpr (FAST_LD) {
        return *ptr;
    } else {
        return sym_tp2_ld_vol_f4(ptr);
    }
}

__device__ __forceinline__ float sym_tp2_ld_vol_f(const float* ptr) {
    return *reinterpret_cast<const volatile float*>(ptr);
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float sym_tp2_clamp_f16(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__device__ __forceinline__ uint32_t sym_tp2_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(sym_tp2_clamp_f16(a), sym_tp2_clamp_f16(b));
    uint32_t u = 0u;
    __builtin_memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ uint4 sym_tp2_pack_f4x2_to_h8(float4 a, float4 b) {
    uint4 out;
    out.x = sym_tp2_pack_h2(a.x, a.y);
    out.y = sym_tp2_pack_h2(a.z, a.w);
    out.z = sym_tp2_pack_h2(b.x, b.y);
    out.w = sym_tp2_pack_h2(b.z, b.w);
    return out;
}

__device__ __forceinline__ uint4 sym_tp2_ld_vol_u4(const uint4* raw_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Wave R13-A2: Preserve AMDGPU global address_space(1) so hipcc emits global_load_dwordx4 glc dlc (0 flat).
    const uint4 __attribute__((address_space(1)))* ptr =
        (const uint4 __attribute__((address_space(1)))*)(raw_ptr);
    (void)static_cast<const volatile sym_tp2_u32x4*>(nullptr);
    const sym_tp2_u32x4 v = *reinterpret_cast<const volatile sym_tp2_u32x4_global*>(ptr);
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    const volatile uint32_t* vp = reinterpret_cast<const volatile uint32_t*>(raw_ptr);
    return make_uint4(vp[0], vp[1], vp[2], vp[3]);
#endif
}

__device__ __forceinline__ void sym_tp2_unpack_h8_to_f4x2(uint4 u, float4& a, float4& b) {
    __half2 h0, h1, h2, h3;
    __builtin_memcpy(&h0, &u.x, sizeof(h0));
    __builtin_memcpy(&h1, &u.y, sizeof(h1));
    __builtin_memcpy(&h2, &u.z, sizeof(h2));
    __builtin_memcpy(&h3, &u.w, sizeof(h3));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    a = make_float4(f0.x, f0.y, f1.x, f1.y);
    b = make_float4(f2.x, f2.y, f3.x, f3.y);
}

template <typename T>
cudaError_t sym_tp2_alloc_coherent_host(void** host_out, T** dev_out, size_t bytes) noexcept {
    void* hp = nullptr;
    const hipError_t err = hipHostMalloc(
        &hp, bytes, hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
    if (err != hipSuccess || !hp) return (err != hipSuccess) ? err : hipErrorMemoryAllocation;
    std::memset(hp, 0, bytes);
    void* dp = nullptr;
    const hipError_t gerr = hipHostGetDevicePointer(&dp, hp, 0);
    if (gerr != hipSuccess || !dp) {
        (void)hipHostFree(hp);
        return (gerr != hipSuccess) ? gerr : hipErrorMemoryAllocation;
    }
    *host_out = hp;
    *dev_out = static_cast<T*>(dp);
    return hipSuccess;
}
#endif

// 1A. Single-CTA (256T) Zero-Atomic Ping-Pong BAR2 AllReduce for Decode/Window (rows <= 8, dim % 4 == 0).
//     - 0 B SMEM, 0 atomics, <= 24 VGPR, 100% MUSA/HIP Graph capturable/replayable!
__global__ void __launch_bounds__(256, 4)
sym_tp2_allreduce_1cta_f32_kernel(float* __restrict__ buf,
                                  float* __restrict__ peer_inbox0,
                                  float* __restrict__ peer_inbox1,
                                  const float* __restrict__ local_inbox0,
                                  const float* __restrict__ local_inbox1,
                                  volatile uint32_t* peer_flag0,
                                  volatile uint32_t* peer_flag1,
                                  volatile uint32_t* local_flag0,
                                  volatile uint32_t* local_flag1,
                                  uint32_t* __restrict__ local_seq,
                                  int n_vec4) {
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    float4* __restrict__ dst_peer = reinterpret_cast<float4*>(slot ? peer_inbox1 : peer_inbox0);
    const float4* __restrict__ src_local = reinterpret_cast<const float4*>(slot ? local_inbox1 : local_inbox0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    for (int i = tid; i < n_vec4; i += 256) {
        dst_peer[i] = io[i];
    }
#if defined(__HIP_DEVICE_COMPILE__)
    // Ensure every wave drains its VMEM BAR2 stores before wave 0 publishes peer_flag.
    __threadfence_system();
#endif
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        *local_seq = seq;
        volatile uint32_t* pf = slot ? peer_flag1 : peer_flag0;
        volatile uint32_t* lf = slot ? local_flag1 : local_flag0;
        sym_tp2_store_flag_rel(pf, seq);
        __threadfence_system();
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();
#if defined(__HIP_DEVICE_COMPILE__)
    __threadfence_system();
#endif

    for (int i = tid; i < n_vec4; i += 256) {
        const float4 a = io[i];
        const float4 b = sym_tp2_ld_vol_f4(src_local + i);
        io[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

// 1B. Multi-CTA Zero-Atomic BAR2 Push + 1-CTA Signal/Wait + Multi-CTA Add (Decode rows>=2 & Prefill).
__global__ void __launch_bounds__(256, 4)
sym_tp2_ar_push_vec4_kernel(const float* __restrict__ buf,
                            float* __restrict__ peer_inbox0,
                            float* __restrict__ peer_inbox1,
                            const uint32_t* __restrict__ local_seq,
                            int n_vec4) {
    const uint32_t next_seq = (*local_seq) + 1u;
    const uint32_t slot = (next_seq - 1u) & 1u;
    float4* __restrict__ dst_peer = reinterpret_cast<float4*>(slot ? peer_inbox1 : peer_inbox0);
    const float4* __restrict__ src = reinterpret_cast<const float4*>(buf);
    const int bdim = int(blockDim.x);
    const int stride = int(gridDim.x) * bdim;
    for (int i = int(blockIdx.x) * bdim + int(threadIdx.x); i < n_vec4; i += stride) {
        dst_peer[i] = src[i];
    }
}

__global__ void __launch_bounds__(32, 4)
sym_tp2_ar_signal_wait_kernel(volatile uint32_t* peer_flag0,
                              volatile uint32_t* peer_flag1,
                              volatile uint32_t* local_flag0,
                              volatile uint32_t* local_flag1,
                              uint32_t* __restrict__ local_seq) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t seq = (*local_seq) + 1u;
        *local_seq = seq;
        const uint32_t slot = (seq - 1u) & 1u;
        volatile uint32_t* pf = slot ? peer_flag1 : peer_flag0;
        volatile uint32_t* lf = slot ? local_flag1 : local_flag0;
        sym_tp2_store_flag_rel(pf, seq);
        __threadfence_system();
        sym_tp2_wait_flag_backoff(lf, seq);
    }
}

template <bool FAST_LD>
__global__ void __launch_bounds__(256, 4)
sym_tp2_ar_add_vec4_kernel(float* __restrict__ buf,
                           const float* __restrict__ local_inbox0,
                           const float* __restrict__ local_inbox1,
                           const uint32_t* __restrict__ local_seq,
                           int n_vec4) {
    const uint32_t seq = *local_seq;
    const uint32_t slot = (seq - 1u) & 1u;
    const float4* __restrict__ peer = reinterpret_cast<const float4*>(slot ? local_inbox1 : local_inbox0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);
    const int bdim = int(blockDim.x);
    const int stride = int(gridDim.x) * bdim;
    for (int i = int(blockIdx.x) * bdim + int(threadIdx.x); i < n_vec4; i += stride) {
        const float4 a = io[i];
        const float4 b = sym_tp2_ld_peer_f4<FAST_LD>(peer + i);
        io[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

// 2A-Vec4: Multi-CTA (128T/CTA, 4 CTA/row for n_embd=2048 -> 16 CTA @ rows=4) float4 Combine + BAR2 Push!
// Eliminates 1-CTA scalar bottleneck & 4B PCIe TLP amplification on tail_ar2 (12.68 ms -> ~1.5 ms target).
__global__ void __launch_bounds__(128, 8)
sym_tp2_moe_combine_push_vec4_kernel(const float* __restrict__ fo_partial,
                                     const float* __restrict__ sg,
                                     const float* __restrict__ d_buf,
                                     const float* __restrict__ wts,
                                     const int32_t* __restrict__ ids,
                                     float* __restrict__ local_tmp0,
                                     float* __restrict__ local_tmp1,
                                     float* __restrict__ peer_inbox0,
                                     float* __restrict__ peer_inbox1,
                                     const uint32_t* __restrict__ local_seq,
                                     int n_embd, int n_used, int rows) {
    const int row = int(blockIdx.y);
    const int n_vec4 = n_embd >> 2;
    const int j4 = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (row >= rows || j4 >= n_vec4) return;

    const uint32_t next_seq = (*local_seq) + 1u;
    const uint32_t slot = (next_seq - 1u) & 1u;
    float4* __restrict__ ltmp4 = reinterpret_cast<float4*>(slot ? local_tmp1 : local_tmp0);
    float4* __restrict__ dst_peer4 = reinterpret_cast<float4*>(slot ? peer_inbox1 : peer_inbox0);
    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);

    const float gate = 1.0f / (1.0f + __expf(-sg[row]));
    const size_t row_off4 = size_t(row) * size_t(n_vec4);
    const float4 fp = fo4[row_off4 + size_t(j4)];
    float ax = fp.x * gate;
    float ay = fp.y * gate;
    float az = fp.z * gate;
    float aw = fp.w * gate;

    const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
    const float* row_wts = wts + size_t(row) * size_t(n_used);
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            const float w = row_wts[k];
            const size_t slot_off4 = size_t(row * n_used + k) * size_t(n_vec4) + size_t(j4);
            const float4 dv = d4[slot_off4];
            ax = fmaf(w, dv.x, ax);
            ay = fmaf(w, dv.y, ay);
            az = fmaf(w, dv.z, az);
            aw = fmaf(w, dv.w, aw);
        }
    }
    const float4 out4 = make_float4(ax, ay, az, aw);
    ltmp4[row_off4 + size_t(j4)] = out4;
    dst_peer4[row_off4 + size_t(j4)] = out4;
}

template <bool FAST_LD>
__global__ void __launch_bounds__(128, 8)
sym_tp2_ar_gr_write_vec4_kernel(float* __restrict__ r_io,
                                const float* __restrict__ inject,
                                float* __restrict__ tap_out,
                                int64_t tap_stride,
                                const float* __restrict__ local_tmp0,
                                const float* __restrict__ local_tmp1,
                                const float* __restrict__ local_inbox0,
                                const float* __restrict__ local_inbox1,
                                const uint32_t* __restrict__ local_seq,
                                int n_embd, int hc, int rows) {
    const int row = int(blockIdx.y);
    const int n_vec4 = n_embd >> 2;
    const int j4 = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (row >= rows || j4 >= n_vec4) return;

    const uint32_t seq = *local_seq;
    const uint32_t slot = (seq - 1u) & 1u;
    const float4* __restrict__ ltmp4 = reinterpret_cast<const float4*>(slot ? local_tmp1 : local_tmp0);
    const float4* __restrict__ src_peer4 = reinterpret_cast<const float4*>(slot ? local_inbox1 : local_inbox0);
    const size_t row_off4 = size_t(row) * size_t(n_vec4);

    const float4 a = ltmp4[row_off4 + size_t(j4)];
    const float4 b = sym_tp2_ld_peer_f4<FAST_LD>(src_peer4 + row_off4 + size_t(j4));
    const float4 tot = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);

    const float* inj = inject + size_t(row) * size_t(hc);
    const float inv_hc = 1.0f / float(hc);
    float4* __restrict__ r_row4 = reinterpret_cast<float4*>(r_io + size_t(row) * size_t(hc) * size_t(n_embd));
    float mx = 0.0f, my = 0.0f, mz = 0.0f, mw = 0.0f;
    for (int h = 0; h < hc; ++h) {
        const float g = 2.0f / (1.0f + __expf(-inj[h] * inv_hc));
        float4* rp = r_row4 + size_t(h) * size_t(n_vec4) + size_t(j4);
        const float4 cur = *rp;
        const float4 nv = make_float4(fmaf(tot.x, g, cur.x), fmaf(tot.y, g, cur.y),
                                      fmaf(tot.z, g, cur.z), fmaf(tot.w, g, cur.w));
        *rp = nv;
        mx += nv.x; my += nv.y; mz += nv.z; mw += nv.w;
    }
    if (tap_out) {
        float* dst = tap_out + size_t(row) * size_t(tap_stride) + size_t(j4) * 4u;
        if (((reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
            *reinterpret_cast<float4*>(dst) = make_float4(mx * inv_hc, my * inv_hc, mz * inv_hc, mw * inv_hc);
        } else {
            dst[0] = mx * inv_hc;
            dst[1] = my * inv_hc;
            dst[2] = mz * inv_hc;
            dst[3] = mw * inv_hc;
        }
    }
}

// 2A. Single-CTA (256T) Fused MoE Combine (skips ids<0 -> 0*NaN immune!) + Shared Gate +
//     Ping-Pong BAR2 AllReduce + GR Residual Write (+ optional tap_out) for Decode/Window (rows <= 8).
__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_ar_gr_write_1cta_kernel(float* __restrict__ r_io,
                                            const float* __restrict__ fo_partial,
                                            const float* __restrict__ sg,
                                            const float* __restrict__ d_buf,
                                            const float* __restrict__ wts,
                                            const int32_t* __restrict__ ids,
                                            const float* __restrict__ inject,
                                            float* __restrict__ tap_out,
                                            int64_t tap_stride,
                                            float* __restrict__ local_tmp0,
                                            float* __restrict__ local_tmp1,
                                            float* __restrict__ peer_inbox0,
                                            float* __restrict__ peer_inbox1,
                                            const float* __restrict__ local_inbox0,
                                            const float* __restrict__ local_inbox1,
                                            volatile uint32_t* peer_flag0,
                                            volatile uint32_t* peer_flag1,
                                            volatile uint32_t* local_flag0,
                                            volatile uint32_t* local_flag1,
                                            uint32_t* __restrict__ local_seq,
                                            int n_embd, int n_used, int hc, int rows) {
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    float* __restrict__ ltmp = slot ? local_tmp1 : local_tmp0;
    float* __restrict__ dst_peer = slot ? peer_inbox1 : peer_inbox0;
    const float* __restrict__ src_peer = slot ? local_inbox1 : local_inbox0;

    // Step 1: Compute local partial sum (shared * sigmoid(sg) + local routed experts with ids >= 0),
    //         explicitly skipping ids[k] < 0 so stale/NaN non-local d_buf slots are never read.
    for (int row = 0; row < rows; ++row) {
        const float gate = 1.0f / (1.0f + __expf(-sg[row]));
        const size_t row_off = size_t(row) * size_t(n_embd);
        const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
        const float* row_wts = wts + size_t(row) * size_t(n_used);
        for (int j = tid; j < n_embd; j += 256) {
            float acc = fo_partial[row_off + size_t(j)] * gate;
            for (int k = 0; k < n_used; ++k) {
                const int eid = row_ids[k];
                if (eid >= 0) {
                    const size_t slot_idx = size_t(row * n_used + k);
                    acc += row_wts[k] * d_buf[slot_idx * size_t(n_embd) + size_t(j)];
                }
            }
            ltmp[row_off + size_t(j)] = acc;
            dst_peer[row_off + size_t(j)] = acc;
        }
    }
#if defined(__HIP_DEVICE_COMPILE__)
    // Ensure every wave drains its VMEM BAR2 stores before wave 0 publishes peer_flag.
    __threadfence_system();
#endif
    __syncthreads();

    // Step 2: Zero-host BAR2 fence + monotonic flag publish + backoff spin-wait.
    if (tid == 0) {
        __threadfence_system();
        *local_seq = seq;
        volatile uint32_t* pf = slot ? peer_flag1 : peer_flag0;
        volatile uint32_t* lf = slot ? local_flag1 : local_flag0;
        sym_tp2_store_flag_rel(pf, seq);
        __threadfence_system();
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();
#if defined(__HIP_DEVICE_COMPILE__)
    __threadfence_system();
#endif

    // Step 3: Global exact sum -> GR residual write (all hc streams) + optional tap_out.
    // Exact upstream Qwen4 q4_moe_combine_gr_write_kernel formula:
    //   gw_c = 2.0f * sigmoid(inject[row * hc + c] / float(hc))
    const size_t hc_dim = size_t(hc) * size_t(n_embd);
    const float inv_hc = 1.0f / float(hc);
    for (int row = 0; row < rows; ++row) {
        const size_t row_off = size_t(row) * size_t(n_embd);
        const float* inj = inject + size_t(row) * size_t(hc);
        float gw[8];
        for (int h = 0; h < hc && h < 8; ++h) {
            gw[h] = 2.0f / (1.0f + expf(-inj[h] * inv_hc));
        }
        float* r_row = r_io + size_t(row) * hc_dim;
        for (int j = tid; j < n_embd; j += 256) {
            const float tot = ltmp[row_off + size_t(j)] + sym_tp2_ld_vol_f(src_peer + row_off + size_t(j));
            float mean_r = 0.0f;
            for (int h = 0; h < hc; ++h) {
                const float g = (h < 8) ? gw[h] : (2.0f / (1.0f + expf(-inj[h] * inv_hc)));
                float* rp = r_row + size_t(h) * size_t(n_embd) + size_t(j);
                const float rv = fmaf(tot, g, *rp);
                *rp = rv;
                mean_r += rv;
            }
            if (tap_out) {
                tap_out[size_t(row) * size_t(tap_stride) + size_t(j)] = mean_r * inv_hc;
            }
        }
    }
}

// 2B. Multi-CTA Combine into local_tmp (for rows in [9..31]) before chunked AllReduce + GR write.
__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_local_kernel(float* __restrict__ out_local,
                                 const float* __restrict__ fo_partial,
                                 const float* __restrict__ sg,
                                 const float* __restrict__ d_buf,
                                 const float* __restrict__ wts,
                                 const int32_t* __restrict__ ids,
                                 int n_embd, int n_used, int rows) {
    const int row = int(blockIdx.y);
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (row >= rows || j >= n_embd) return;
    const float gate = 1.0f / (1.0f + expf(-sg[row]));
    const size_t row_off = size_t(row) * size_t(n_embd);
    const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
    const float* row_wts = wts + size_t(row) * size_t(n_used);
    float acc = fo_partial[row_off + size_t(j)] * gate;
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            acc += row_wts[k] * d_buf[size_t(row * n_used + k) * size_t(n_embd) + size_t(j)];
        }
    }
    out_local[row_off + size_t(j)] = acc;
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_gr_write_from_buf_kernel(float* __restrict__ r_io,
                                 const float* __restrict__ tot_buf,
                                 const float* __restrict__ inject,
                                 float* __restrict__ tap_out,
                                 int64_t tap_stride,
                                 int n_embd, int hc, int rows) {
    const int row = int(blockIdx.y);
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (row >= rows || j >= n_embd) return;
    const float tot = tot_buf[size_t(row) * size_t(n_embd) + size_t(j)];
    const float* inj = inject + size_t(row) * size_t(hc);
    const float inv_hc = 1.0f / float(hc);
    float* r_row = r_io + size_t(row) * size_t(hc) * size_t(n_embd);
    float mean_r = 0.0f;
    for (int h = 0; h < hc; ++h) {
        const float g = 2.0f / (1.0f + expf(-inj[h] * inv_hc));
        float* rp = r_row + size_t(h) * size_t(n_embd) + size_t(j);
        const float rv = fmaf(tot, g, *rp);
        *rp = rv;
        mean_r += rv;
    }
    if (tap_out) {
        tap_out[size_t(row) * size_t(tap_stride) + size_t(j)] = mean_r * inv_hc;
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// 1A-FP16: Single-CTA (256T) Coherent-Host FP16-Compressed Ping-Pong AllReduce (4 KiB/row!).
//          For rows == 1, n_embd == 2048 -> n_vec8 == 256 -> strictly 1 uint4 write + 1 volatile uint4 read/thread.
__global__ void __launch_bounds__(256, 4)
sym_tp2_allreduce_1cta_fp16_kernel(float* __restrict__ buf,
                                   float* __restrict__ peer_inbox0,
                                   float* __restrict__ peer_inbox1,
                                   const float* __restrict__ local_inbox0,
                                   const float* __restrict__ local_inbox1,
                                   volatile uint32_t* peer_flag0,
                                   volatile uint32_t* peer_flag1,
                                   volatile uint32_t* local_flag0,
                                   volatile uint32_t* local_flag1,
                                   uint32_t* __restrict__ local_seq,
                                   int n_vec8) {
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    float4 cached0[4] = {
        make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
    float4 cached1[4] = {
        make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
    if (n_vec8 <= 256) {
        if (tid < n_vec8) {
            cached0[0] = io[size_t(tid) * 2u];
            cached1[0] = io[size_t(tid) * 2u + 1u];
            dst_peer[tid] = sym_tp2_pack_f4x2_to_h8(cached0[0], cached1[0]);
        }
    } else if (n_vec8 <= 1024) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            if (i < n_vec8) {
                cached0[k] = io[size_t(i) * 2u];
                cached1[k] = io[size_t(i) * 2u + 1u];
                dst_peer[i] = sym_tp2_pack_f4x2_to_h8(cached0[k], cached1[k]);
            }
        }
    } else {
        for (int i = tid; i < n_vec8; i += 256) {
            const float4 a0 = io[size_t(i) * 2u];
            const float4 a1 = io[size_t(i) * 2u + 1u];
            dst_peer[i] = sym_tp2_pack_f4x2_to_h8(a0, a1);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        *local_seq = seq;
        volatile uint32_t* pf = slot ? peer_flag1 : peer_flag0;
        volatile uint32_t* lf = slot ? local_flag1 : local_flag0;
        sym_tp2_store_flag_rel(pf, seq);
        __threadfence_system();
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();
    __threadfence_system();

    if (n_vec8 <= 256) {
        if (tid < n_vec8) {
            float4 b0, b1;
            sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + tid), b0, b1);
            io[size_t(tid) * 2u]      = make_float4(cached0[0].x + b0.x, cached0[0].y + b0.y, cached0[0].z + b0.z, cached0[0].w + b0.w);
            io[size_t(tid) * 2u + 1u] = make_float4(cached1[0].x + b1.x, cached1[0].y + b1.y, cached1[0].z + b1.z, cached1[0].w + b1.w);
        }
    } else if (n_vec8 <= 1024) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            if (i < n_vec8) {
                float4 b0, b1;
                sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + i), b0, b1);
                io[size_t(i) * 2u]      = make_float4(cached0[k].x + b0.x, cached0[k].y + b0.y, cached0[k].z + b0.z, cached0[k].w + b0.w);
                io[size_t(i) * 2u + 1u] = make_float4(cached1[k].x + b1.x, cached1[k].y + b1.y, cached1[k].z + b1.z, cached1[k].w + b1.w);
            }
        }
    } else {
        for (int i = tid; i < n_vec8; i += 256) {
            const float4 a0 = io[size_t(i) * 2u];
            const float4 a1 = io[size_t(i) * 2u + 1u];
            float4 b0, b1;
            sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + i), b0, b1);
            io[size_t(i) * 2u]      = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
            io[size_t(i) * 2u + 1u] = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
        }
    }
}

// 1B-FP16: Multi-CTA FP16-Compressed Coherent-Host Push & Volatile Pull+Add (2x PCIe bandwidth for rows >= 2!).
__global__ void __launch_bounds__(256, 4)
sym_tp2_ar_push_fp16_kernel(const float* __restrict__ buf,
                            float* __restrict__ peer_inbox0,
                            float* __restrict__ peer_inbox1,
                            const uint32_t* __restrict__ local_seq,
                            int n_vec8) {
    const uint32_t next_seq = (*local_seq) + 1u;
    const uint32_t slot = (next_seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const float4* __restrict__ src = reinterpret_cast<const float4*>(buf);
    const int bdim = int(blockDim.x);
    const int stride = int(gridDim.x) * bdim;
    for (int i = int(blockIdx.x) * bdim + int(threadIdx.x); i < n_vec8; i += stride) {
        const float4 a0 = src[size_t(i) * 2u];
        const float4 a1 = src[size_t(i) * 2u + 1u];
        dst_peer[i] = sym_tp2_pack_f4x2_to_h8(a0, a1);
    }
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_ar_add_fp16_kernel(float* __restrict__ buf,
                           const float* __restrict__ local_inbox0,
                           const float* __restrict__ local_inbox1,
                           const uint32_t* __restrict__ local_seq,
                           int n_vec8) {
    const uint32_t seq = *local_seq;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint4* __restrict__ peer = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);
    const int bdim = int(blockDim.x);
    const int stride = int(gridDim.x) * bdim;
    for (int i = int(blockIdx.x) * bdim + int(threadIdx.x); i < n_vec8; i += stride) {
        const float4 a0 = io[size_t(i) * 2u];
        const float4 a1 = io[size_t(i) * 2u + 1u];
        float4 b0, b1;
        sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(peer + i), b0, b1);
        io[size_t(i) * 2u]      = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
        io[size_t(i) * 2u + 1u] = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
    }
}

// 2A-1CTA-FP16: Single-CTA (256T) Fused MoE Combine (skips eid < 0!) + Shared Gate + 4 KiB/row FP16 Push +
//               System-Scope Sync + 128-bit Volatile Pull + GR Residual Write (+ optional tap_out) for rows in [1..8].
//               For rows <= 4 && n_vec8 <= 256, keeps local partial strictly in registers (zero local_tmp VRAM traffic)!
__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel(float* __restrict__ r_io,
                                                 const float* __restrict__ fo_partial,
                                                 const float* __restrict__ sg,
                                                 const float* __restrict__ d_buf,
                                                 const float* __restrict__ wts,
                                                 const int32_t* __restrict__ ids,
                                                 const float* __restrict__ inject,
                                                 float* __restrict__ tap_out,
                                                 int64_t tap_stride,
                                                 float* __restrict__ local_tmp0,
                                                 float* __restrict__ local_tmp1,
                                                 float* __restrict__ peer_inbox0,
                                                 float* __restrict__ peer_inbox1,
                                                 const float* __restrict__ local_inbox0,
                                                 const float* __restrict__ local_inbox1,
                                                 volatile uint32_t* peer_flag0,
                                                 volatile uint32_t* peer_flag1,
                                                 volatile uint32_t* local_flag0,
                                                 volatile uint32_t* local_flag1,
                                                 uint32_t* __restrict__ local_seq,
                                                 int n_embd, int n_used, int hc, int rows) {
    const int tid = int(threadIdx.x);
    const int n_vec4 = n_embd >> 2;
    const int n_vec8 = n_embd >> 3;
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    float4* __restrict__ ltmp4 = reinterpret_cast<float4*>(slot ? local_tmp1 : local_tmp0);
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_peer = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);

    const bool reg_direct = (rows <= 4 && n_vec8 <= 256);
    float4 reg_a0[4] = {
        make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
    float4 reg_a1[4] = {
        make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};

    auto combine_vec8 = [&](int row, int j8, float4& out0, float4& out1) {
        const float gate = 1.0f / (1.0f + __expf(-sg[row]));
        const size_t row_off4 = size_t(row) * size_t(n_vec4);
        const size_t j4_0 = size_t(j8) * 2u;
        const size_t j4_1 = j4_0 + 1u;
        const float4 fp0 = fo4[row_off4 + j4_0];
        const float4 fp1 = fo4[row_off4 + j4_1];
        float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
        float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;
        const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
        const float* row_wts = wts + size_t(row) * size_t(n_used);
        for (int k = 0; k < n_used; ++k) {
            const int eid = row_ids[k];
            if (eid >= 0) {
                const float w = row_wts[k];
                const size_t base4 = size_t(row * n_used + k) * size_t(n_vec4);
                const float4 dv0 = d4[base4 + j4_0];
                const float4 dv1 = d4[base4 + j4_1];
                a0x = fmaf(w, dv0.x, a0x); a0y = fmaf(w, dv0.y, a0y);
                a0z = fmaf(w, dv0.z, a0z); a0w = fmaf(w, dv0.w, a0w);
                a1x = fmaf(w, dv1.x, a1x); a1y = fmaf(w, dv1.y, a1y);
                a1z = fmaf(w, dv1.z, a1z); a1w = fmaf(w, dv1.w, a1w);
            }
        }
        out0 = make_float4(a0x, a0y, a0z, a0w);
        out1 = make_float4(a1x, a1y, a1z, a1w);
    };

    if (reg_direct) {
        if (tid < n_vec8) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < rows) {
                    combine_vec8(r, tid, reg_a0[r], reg_a1[r]);
                    dst_peer[size_t(r) * size_t(n_vec8) + size_t(tid)] =
                        sym_tp2_pack_f4x2_to_h8(reg_a0[r], reg_a1[r]);
                }
            }
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            const size_t r_off8 = size_t(r) * size_t(n_vec8);
            for (int j8 = tid; j8 < n_vec8; j8 += 256) {
                float4 out0, out1;
                combine_vec8(r, j8, out0, out1);
                const size_t idx8 = r_off8 + size_t(j8);
                ltmp4[idx8 * 2u]      = out0;
                ltmp4[idx8 * 2u + 1u] = out1;
                dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(out0, out1);
            }
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        *local_seq = seq;
        volatile uint32_t* pf = slot ? peer_flag1 : peer_flag0;
        volatile uint32_t* lf = slot ? local_flag1 : local_flag0;
        sym_tp2_store_flag_rel(pf, seq);
        __threadfence_system();
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();
    __threadfence_system();

    const float inv_hc = 1.0f / float(hc);
    auto write_gr_vec8 = [&](int row, int j8, float4 a0, float4 a1, const float* gw_row, const float* inj_row) {
        float4 b0, b1;
        sym_tp2_unpack_h8_to_f4x2(
            sym_tp2_ld_vol_u4(src_peer + size_t(row) * size_t(n_vec8) + size_t(j8)), b0, b1);
        const float4 tot0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
        const float4 tot1 = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
        const size_t j4_0 = size_t(j8) * 2u;
        const size_t j4_1 = j4_0 + 1u;
        float4* __restrict__ r_row4 =
            reinterpret_cast<float4*>(r_io + size_t(row) * size_t(hc) * size_t(n_embd));
        float m0x = 0.0f, m0y = 0.0f, m0z = 0.0f, m0w = 0.0f;
        float m1x = 0.0f, m1y = 0.0f, m1z = 0.0f, m1w = 0.0f;
        for (int h = 0; h < hc; ++h) {
            const float g = (h < 8) ? gw_row[h] : (2.0f / (1.0f + __expf(-inj_row[h] * inv_hc)));
            float4* rp0 = r_row4 + size_t(h) * size_t(n_vec4) + j4_0;
            float4* rp1 = r_row4 + size_t(h) * size_t(n_vec4) + j4_1;
            const float4 c0 = *rp0;
            const float4 c1 = *rp1;
            const float4 nv0 = make_float4(fmaf(tot0.x, g, c0.x), fmaf(tot0.y, g, c0.y),
                                           fmaf(tot0.z, g, c0.z), fmaf(tot0.w, g, c0.w));
            const float4 nv1 = make_float4(fmaf(tot1.x, g, c1.x), fmaf(tot1.y, g, c1.y),
                                           fmaf(tot1.z, g, c1.z), fmaf(tot1.w, g, c1.w));
            *rp0 = nv0;
            *rp1 = nv1;
            m0x += nv0.x; m0y += nv0.y; m0z += nv0.z; m0w += nv0.w;
            m1x += nv1.x; m1y += nv1.y; m1z += nv1.z; m1w += nv1.w;
        }
        if (tap_out) {
            float* dst0 = tap_out + size_t(row) * size_t(tap_stride) + size_t(j8) * 8u;
            if ((reinterpret_cast<uintptr_t>(dst0) & 15u) == 0u) {
                reinterpret_cast<float4*>(dst0)[0] = make_float4(m0x * inv_hc, m0y * inv_hc, m0z * inv_hc, m0w * inv_hc);
                reinterpret_cast<float4*>(dst0)[1] = make_float4(m1x * inv_hc, m1y * inv_hc, m1z * inv_hc, m1w * inv_hc);
            } else {
                dst0[0] = m0x * inv_hc; dst0[1] = m0y * inv_hc; dst0[2] = m0z * inv_hc; dst0[3] = m0w * inv_hc;
                dst0[4] = m1x * inv_hc; dst0[5] = m1y * inv_hc; dst0[6] = m1z * inv_hc; dst0[7] = m1w * inv_hc;
            }
        }
    };

    if (reg_direct) {
        if (tid < n_vec8) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < rows) {
                    const float* inj_row = inject + size_t(r) * size_t(hc);
                    float gw_row[8];
                    for (int h = 0; h < hc && h < 8; ++h) {
                        gw_row[h] = 2.0f / (1.0f + __expf(-inj_row[h] * inv_hc));
                    }
                    write_gr_vec8(r, tid, reg_a0[r], reg_a1[r], gw_row, inj_row);
                }
            }
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            const float* inj_row = inject + size_t(r) * size_t(hc);
            float gw_row[8];
            for (int h = 0; h < hc && h < 8; ++h) {
                gw_row[h] = 2.0f / (1.0f + __expf(-inj_row[h] * inv_hc));
            }
            const size_t r_off8 = size_t(r) * size_t(n_vec8);
            for (int j8 = tid; j8 < n_vec8; j8 += 256) {
                const size_t idx8 = r_off8 + size_t(j8);
                write_gr_vec8(r, j8, ltmp4[idx8 * 2u], ltmp4[idx8 * 2u + 1u], gw_row, inj_row);
            }
        }
    }
}

// 2A-MultiCTA-FP16: Multi-CTA Combine (FP32 local_tmp + FP16 4 KiB/row Coherent-Host Push) & Volatile Pull+GR Write.
__global__ void __launch_bounds__(128, 8)
sym_tp2_moe_combine_push_fp16_kernel(const float* __restrict__ fo_partial,
                                     const float* __restrict__ sg,
                                     const float* __restrict__ d_buf,
                                     const float* __restrict__ wts,
                                     const int32_t* __restrict__ ids,
                                     float* __restrict__ local_tmp0,
                                     float* __restrict__ local_tmp1,
                                     float* __restrict__ peer_inbox0,
                                     float* __restrict__ peer_inbox1,
                                     const uint32_t* __restrict__ local_seq,
                                     int n_embd, int n_used, int rows) {
    const int row = int(blockIdx.y);
    const int n_vec4 = n_embd >> 2;
    const int n_vec8 = n_embd >> 3;
    const int j8 = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (row >= rows || j8 >= n_vec8) return;

    const uint32_t next_seq = (*local_seq) + 1u;
    const uint32_t slot = (next_seq - 1u) & 1u;
    float4* __restrict__ ltmp4 = reinterpret_cast<float4*>(slot ? local_tmp1 : local_tmp0);
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);

    const float gate = 1.0f / (1.0f + __expf(-sg[row]));
    const size_t row_off4 = size_t(row) * size_t(n_vec4);
    const size_t j4_0 = size_t(j8) * 2u;
    const size_t j4_1 = j4_0 + 1u;
    const float4 fp0 = fo4[row_off4 + j4_0];
    const float4 fp1 = fo4[row_off4 + j4_1];
    float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
    float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;

    const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
    const float* row_wts = wts + size_t(row) * size_t(n_used);
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            const float w = row_wts[k];
            const size_t base4 = size_t(row * n_used + k) * size_t(n_vec4);
            const float4 dv0 = d4[base4 + j4_0];
            const float4 dv1 = d4[base4 + j4_1];
            a0x = fmaf(w, dv0.x, a0x); a0y = fmaf(w, dv0.y, a0y);
            a0z = fmaf(w, dv0.z, a0z); a0w = fmaf(w, dv0.w, a0w);
            a1x = fmaf(w, dv1.x, a1x); a1y = fmaf(w, dv1.y, a1y);
            a1z = fmaf(w, dv1.z, a1z); a1w = fmaf(w, dv1.w, a1w);
        }
    }
    const float4 out0 = make_float4(a0x, a0y, a0z, a0w);
    const float4 out1 = make_float4(a1x, a1y, a1z, a1w);
    ltmp4[row_off4 + j4_0] = out0;
    ltmp4[row_off4 + j4_1] = out1;
    dst_peer[size_t(row) * size_t(n_vec8) + size_t(j8)] = sym_tp2_pack_f4x2_to_h8(out0, out1);
}

__global__ void __launch_bounds__(128, 8)
sym_tp2_ar_gr_write_fp16_kernel(float* __restrict__ r_io,
                                const float* __restrict__ inject,
                                float* __restrict__ tap_out,
                                int64_t tap_stride,
                                const float* __restrict__ local_tmp0,
                                const float* __restrict__ local_tmp1,
                                const float* __restrict__ local_inbox0,
                                const float* __restrict__ local_inbox1,
                                const uint32_t* __restrict__ local_seq,
                                int n_embd, int hc, int rows) {
    const int row = int(blockIdx.y);
    const int n_vec4 = n_embd >> 2;
    const int n_vec8 = n_embd >> 3;
    const int j8 = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (row >= rows || j8 >= n_vec8) return;

    const uint32_t seq = *local_seq;
    const uint32_t slot = (seq - 1u) & 1u;
    const float4* __restrict__ ltmp4 = reinterpret_cast<const float4*>(slot ? local_tmp1 : local_tmp0);
    const uint4* __restrict__ src_peer = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    const size_t row_off4 = size_t(row) * size_t(n_vec4);
    const size_t j4_0 = size_t(j8) * 2u;
    const size_t j4_1 = j4_0 + 1u;

    const float4 a0 = ltmp4[row_off4 + j4_0];
    const float4 a1 = ltmp4[row_off4 + j4_1];
    float4 b0, b1;
    sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_peer + size_t(row) * size_t(n_vec8) + size_t(j8)), b0, b1);
    const float4 tot0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
    const float4 tot1 = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);

    const float* inj = inject + size_t(row) * size_t(hc);
    const float inv_hc = 1.0f / float(hc);
    float4* __restrict__ r_row4 = reinterpret_cast<float4*>(r_io + size_t(row) * size_t(hc) * size_t(n_embd));
    float m0x = 0.0f, m0y = 0.0f, m0z = 0.0f, m0w = 0.0f;
    float m1x = 0.0f, m1y = 0.0f, m1z = 0.0f, m1w = 0.0f;
    for (int h = 0; h < hc; ++h) {
        const float g = 2.0f / (1.0f + __expf(-inj[h] * inv_hc));
        float4* rp0 = r_row4 + size_t(h) * size_t(n_vec4) + j4_0;
        float4* rp1 = r_row4 + size_t(h) * size_t(n_vec4) + j4_1;
        const float4 c0 = *rp0;
        const float4 c1 = *rp1;
        const float4 nv0 = make_float4(fmaf(tot0.x, g, c0.x), fmaf(tot0.y, g, c0.y),
                                       fmaf(tot0.z, g, c0.z), fmaf(tot0.w, g, c0.w));
        const float4 nv1 = make_float4(fmaf(tot1.x, g, c1.x), fmaf(tot1.y, g, c1.y),
                                       fmaf(tot1.z, g, c1.z), fmaf(tot1.w, g, c1.w));
        *rp0 = nv0;
        *rp1 = nv1;
        m0x += nv0.x; m0y += nv0.y; m0z += nv0.z; m0w += nv0.w;
        m1x += nv1.x; m1y += nv1.y; m1z += nv1.z; m1w += nv1.w;
    }
    if (tap_out) {
        float* dst0 = tap_out + size_t(row) * size_t(tap_stride) + j4_0 * 4u;
        if ((reinterpret_cast<uintptr_t>(dst0) & 15u) == 0u) {
            reinterpret_cast<float4*>(dst0)[0] = make_float4(m0x * inv_hc, m0y * inv_hc, m0z * inv_hc, m0w * inv_hc);
            reinterpret_cast<float4*>(dst0)[1] = make_float4(m1x * inv_hc, m1y * inv_hc, m1z * inv_hc, m1w * inv_hc);
        } else {
            dst0[0] = m0x * inv_hc; dst0[1] = m0y * inv_hc; dst0[2] = m0z * inv_hc; dst0[3] = m0w * inv_hc;
            dst0[4] = m1x * inv_hc; dst0[5] = m1y * inv_hc; dst0[6] = m1z * inv_hc; dst0[7] = m1w * inv_hc;
        }
    }
}

// Wave R11-A (1C-FP16): Per-Row Multi-CTA (grid=rows, block=256) 1-Launch Fused FP16 AllReduce!
//   - Cuts 3-kernel (push -> signal_wait -> add) to 1 kernel (saves 80 launches/step on Attn/GDN o_proj).
//   - Register-resident local a0/a1 (eliminates 2nd VRAM read of buf; VGPR <= 28, 0 B LDS, 0 spill).
//   - Independent 64B cacheline-strided per-row flags enable full-duplex PCIe push/pull overlap with 0 cross-CTA deadlock.
//   - Last-CTA atomicAdd(local_done_cnt, 1u) == rows - 1 resets counter to 0 and advances *local_seq (100% HIP Graph replayable).
__global__ void __launch_bounds__(256, 4)
sym_tp2_allreduce_perrow_fp16_kernel(float* __restrict__ buf,
                                     float* __restrict__ peer_inbox0,
                                     float* __restrict__ peer_inbox1,
                                     const float* __restrict__ local_inbox0,
                                     const float* __restrict__ local_inbox1,
                                     volatile uint32_t* peer_flag0,
                                     volatile uint32_t* peer_flag1,
                                     volatile uint32_t* local_flag0,
                                     volatile uint32_t* local_flag1,
                                     uint32_t* __restrict__ local_seq,
                                     uint32_t* __restrict__ local_done_cnt,
                                     int n_vec8, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    const size_t row_off8 = size_t(row) * size_t(n_vec8);
    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < n_vec8) {
        const size_t idx8 = row_off8 + size_t(tid);
        a0 = io[idx8 * 2u];
        a1 = io[idx8 * 2u + 1u];
        dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(a0, a1);
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

    if (tid < n_vec8) {
        const size_t idx8 = row_off8 + size_t(tid);
        float4 b0, b1;
        sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + idx8), b0, b1);
        io[idx8 * 2u]      = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
        io[idx8 * 2u + 1u] = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
    }
    __syncthreads();
    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}


// Wave R11-A (2B-FP16): Per-Row Multi-CTA (grid=rows, block=256) 1-Launch Fused MoE Combine + FP16 AR + GR Write!
//   - Eliminates 80 launches/step + 10 MiB/step local_tmp VRAM traffic (out0/out1 stay purely in registers!).
//   - Explicitly skips eid < 0 (immune to 0*NaN) and updates all hc streams + optional tap_out in one pass.
//   - Independent 64B cacheline-strided per-row flags + Last-CTA atomicAdd sequence advance (100% Graph replayable).
__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel(float* __restrict__ r_io,
                                                   const float* __restrict__ fo_partial,
                                                   const float* __restrict__ sg,
                                                   const float* __restrict__ d_buf,
                                                   const float* __restrict__ wts,
                                                   const int32_t* __restrict__ ids,
                                                   const float* __restrict__ inject,
                                                   float* __restrict__ tap_out,
                                                   int64_t tap_stride,
                                                   float* __restrict__ peer_inbox0,
                                                   float* __restrict__ peer_inbox1,
                                                   const float* __restrict__ local_inbox0,
                                                   const float* __restrict__ local_inbox1,
                                                   volatile uint32_t* peer_flag0,
                                                   volatile uint32_t* peer_flag1,
                                                   volatile uint32_t* local_flag0,
                                                   volatile uint32_t* local_flag1,
                                                   uint32_t* __restrict__ local_seq,
                                                   uint32_t* __restrict__ local_done_cnt,
                                                   int n_embd, int n_used, int hc, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const int n_vec4 = n_embd >> 2;
    const int n_vec8 = n_embd >> 3;
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);

    const size_t row_off8 = size_t(row) * size_t(n_vec8);
    float4 out0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 out1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < n_vec8) {
        const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
        const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
        const float gate = 1.0f / (1.0f + __expf(-sg[row]));
        const size_t row_off4 = size_t(row) * size_t(n_vec4);
        const size_t j4_0 = size_t(tid) * 2u;
        const size_t j4_1 = j4_0 + 1u;
        const float4 fp0 = fo4[row_off4 + j4_0];
        const float4 fp1 = fo4[row_off4 + j4_1];
        float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
        float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;

        const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
        const float* row_wts = wts + size_t(row) * size_t(n_used);
        for (int k = 0; k < n_used; ++k) {
            const int eid = row_ids[k];
            if (eid >= 0) {
                const float w = row_wts[k];
                const size_t base4 = size_t(row * n_used + k) * size_t(n_vec4);
                const float4 dv0 = d4[base4 + j4_0];
                const float4 dv1 = d4[base4 + j4_1];
                a0x = fmaf(w, dv0.x, a0x); a0y = fmaf(w, dv0.y, a0y);
                a0z = fmaf(w, dv0.z, a0z); a0w = fmaf(w, dv0.w, a0w);
                a1x = fmaf(w, dv1.x, a1x); a1y = fmaf(w, dv1.y, a1y);
                a1z = fmaf(w, dv1.z, a1z); a1w = fmaf(w, dv1.w, a1w);
            }
        }
        out0 = make_float4(a0x, a0y, a0z, a0w);
        out1 = make_float4(a1x, a1y, a1z, a1w);
        dst_peer[row_off8 + size_t(tid)] = sym_tp2_pack_f4x2_to_h8(out0, out1);
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

    if (tid < n_vec8) {
        float4 b0, b1;
        sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + row_off8 + size_t(tid)), b0, b1);
        const float4 tot0 = make_float4(out0.x + b0.x, out0.y + b0.y, out0.z + b0.z, out0.w + b0.w);
        const float4 tot1 = make_float4(out1.x + b1.x, out1.y + b1.y, out1.z + b1.z, out1.w + b1.w);

        const float* inj = inject + size_t(row) * size_t(hc);
        const float inv_hc = 1.0f / float(hc);
        const size_t j4_0 = size_t(tid) * 2u;
        const size_t j4_1 = j4_0 + 1u;
        float4* __restrict__ r_row4 =
            reinterpret_cast<float4*>(r_io + size_t(row) * size_t(hc) * size_t(n_embd));
        float m0x = 0.0f, m0y = 0.0f, m0z = 0.0f, m0w = 0.0f;
        float m1x = 0.0f, m1y = 0.0f, m1z = 0.0f, m1w = 0.0f;
        for (int h = 0; h < hc; ++h) {
            const float g = 2.0f / (1.0f + __expf(-inj[h] * inv_hc));
            float4* rp0 = r_row4 + size_t(h) * size_t(n_vec4) + j4_0;
            float4* rp1 = r_row4 + size_t(h) * size_t(n_vec4) + j4_1;
            const float4 c0 = *rp0;
            const float4 c1 = *rp1;
            const float4 nv0 = make_float4(fmaf(tot0.x, g, c0.x), fmaf(tot0.y, g, c0.y),
                                           fmaf(tot0.z, g, c0.z), fmaf(tot0.w, g, c0.w));
            const float4 nv1 = make_float4(fmaf(tot1.x, g, c1.x), fmaf(tot1.y, g, c1.y),
                                           fmaf(tot1.z, g, c1.z), fmaf(tot1.w, g, c1.w));
            *rp0 = nv0;
            *rp1 = nv1;
            m0x += nv0.x; m0y += nv0.y; m0z += nv0.z; m0w += nv0.w;
            m1x += nv1.x; m1y += nv1.y; m1z += nv1.z; m1w += nv1.w;
        }
        if (tap_out) {
            float* dst0 = tap_out + size_t(row) * size_t(tap_stride) + size_t(tid) * 8u;
            if ((reinterpret_cast<uintptr_t>(dst0) & 15u) == 0u) {
                reinterpret_cast<float4*>(dst0)[0] = make_float4(m0x * inv_hc, m0y * inv_hc, m0z * inv_hc, m0w * inv_hc);
                reinterpret_cast<float4*>(dst0)[1] = make_float4(m1x * inv_hc, m1y * inv_hc, m1z * inv_hc, m1w * inv_hc);
            } else {
                dst0[0] = m0x * inv_hc; dst0[1] = m0y * inv_hc; dst0[2] = m0z * inv_hc; dst0[3] = m0w * inv_hc;
                dst0[4] = m1x * inv_hc; dst0[5] = m1y * inv_hc; dst0[6] = m1z * inv_hc; dst0[7] = m1w * inv_hc;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}


#endif

// 3. Prefill / Host-MoE local sum (explicitly skipping ids < 0 -> 0*NaN immune!).
__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_sum_local_skip_neg_kernel(const float* __restrict__ d_buf,
                                      const int32_t* __restrict__ ids,
                                      const float* __restrict__ wts,
                                      float* __restrict__ fo_inout,
                                      int n_embd, int n_used, int rows) {
    const int row = int(blockIdx.y);
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (row >= rows || j >= n_embd) return;
    const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
    const float* row_wts = wts + size_t(row) * size_t(n_used);
    float acc = fo_inout[size_t(row) * size_t(n_embd) + size_t(j)];
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            acc += row_wts[k] * d_buf[size_t(row * n_used + k) * size_t(n_embd) + size_t(j)];
        }
    }
    fo_inout[size_t(row) * size_t(n_embd) + size_t(j)] = acc;
}

// 4. Exact Global Top-8 Even/Odd Parity Filter: keeps local global-normalized weights verbatim,
//    sets non-local slots ((eid & 1) != rank) to eid = -1, wt = 0.0f.
__global__ void __launch_bounds__(256, 4)
sym_tp2_filter_parity_ids_kernel(int32_t* __restrict__ ids,
                                 float* __restrict__ wts,
                                 int total_slots,
                                 int rank) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= total_slots) return;
    const int eid = ids[i];
    if (eid >= 0 && ((eid & 1) != rank)) {
        ids[i] = -1;
        if (wts) wts[i] = 0.0f;
    }
}

// 5. Segmented-Balanced lm_head block reduction + local->global ID mapping + Ping-Pong BAR2 merge.
//    - 1 CTA (256T), 96 B SMEM, 0 atomics, deterministic tie-breaking (smaller global token ID wins).
__global__ void __launch_bounds__(256, 4)
sym_tp2_lmhead_reduce_bar2_merge_kernel(const float* __restrict__ d_bmax,
                                        const int32_t* __restrict__ d_bidx,
                                        const float* __restrict__ d_bsum,
                                        int num_blocks,
                                        int rows,
                                        int rank,
                                        int half_draft,
                                        int seg_b_start0,
                                        int seg_b_start1,
                                        SymTp2LmPartial* __restrict__ peer_inbox0,
                                        SymTp2LmPartial* __restrict__ peer_inbox1,
                                        const SymTp2LmPartial* __restrict__ local_inbox0,
                                        const SymTp2LmPartial* __restrict__ local_inbox1,
                                        volatile uint32_t* peer_flag0,
                                        volatile uint32_t* peer_flag1,
                                        volatile uint32_t* local_flag0,
                                        volatile uint32_t* local_flag1,
                                        uint32_t* __restrict__ local_seq,
                                        U3LikeliestOut* __restrict__ out_likeliest) {
    __shared__ float s_m[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_s[8];
    __shared__ SymTp2LmPartial s_my[kSymTp2LmMaxRows];

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    SymTp2LmPartial* __restrict__ dst_peer = slot ? peer_inbox1 : peer_inbox0;
    const SymTp2LmPartial* __restrict__ src_peer = slot ? local_inbox1 : local_inbox0;

    for (int r = 0; r < rows; ++r) {
        const float* bm = d_bmax + size_t(r) * size_t(num_blocks);
        const int32_t* bi = d_bidx + size_t(r) * size_t(num_blocks);
        const float* bs = d_bsum + size_t(r) * size_t(num_blocks);

        float m = -3.402823466e+38f;
        int32_t idx = 0x7fffffff;
        float s = 0.0f;
        for (int b = tid; b < num_blocks; b += 256) {
            const float mb = bm[b];
            const int32_t lb = bi[b];
            const int32_t gb = (lb < half_draft)
                                   ? ((rank == 0) ? lb : (half_draft + lb))
                                   : ((rank == 0) ? (seg_b_start0 + (lb - half_draft))
                                                  : (seg_b_start1 + (lb - half_draft)));
            const float sb = bs[b];
            if (sb > 0.0f || mb > -3.0e+38f) {
                const float mx = fmaxf(m, mb);
                const float ns = (s > 0.0f ? s * __expf(m - mx) : 0.0f) +
                                 (sb > 0.0f ? sb * __expf(mb - mx) : 0.0f);
                if (mb > m || (mb == m && gb < idx)) {
                    idx = gb;
                }
                m = mx;
                s = ns;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#if defined(__HIP_DEVICE_COMPILE__)
            const float mp = __shfl_xor(m, off, 32);
            const int32_t ip = __shfl_xor(idx, off, 32);
            const float sp = __shfl_xor(s, off, 32);
#else
            const float mp = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t ip = __shfl_xor_sync(0xffffffffu, idx, off);
            const float sp = __shfl_xor_sync(0xffffffffu, s, off);
#endif
            const float mx = fmaxf(m, mp);
            const float ns = (s > 0.0f ? s * __expf(m - mx) : 0.0f) +
                             (sp > 0.0f ? sp * __expf(mp - mx) : 0.0f);
            if (mp > m || (mp == m && ip < idx)) {
                idx = ip;
            }
            m = mx;
            s = ns;
        }
        if (lane == 0) {
            s_m[wid] = m;
            s_i[wid] = idx;
            s_s[wid] = s;
        }
        __syncthreads();

        if (tid == 0) {
            float fm = s_m[0];
            int32_t fi = s_i[0];
            float fs = s_s[0];
            for (int w = 1; w < 8; ++w) {
                const float mw = s_m[w];
                const int32_t iw = s_i[w];
                const float sw = s_s[w];
                const float mx = fmaxf(fm, mw);
                const float ns = (fs > 0.0f ? fs * __expf(fm - mx) : 0.0f) +
                                 (sw > 0.0f ? sw * __expf(mw - mx) : 0.0f);
                if (mw > fm || (mw == fm && iw < fi)) {
                    fi = iw;
                }
                fm = mx;
                fs = ns;
            }
            SymTp2LmPartial p{fm, fi, fs, 0u};
            s_my[r] = p;
            dst_peer[r] = p;
        }
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence_system();
        *local_seq = seq;
        volatile uint32_t* pf = slot ? peer_flag1 : peer_flag0;
        volatile uint32_t* lf = slot ? local_flag1 : local_flag0;
        sym_tp2_store_flag_rel(pf, seq);
        __threadfence_system();
        sym_tp2_wait_flag_backoff(lf, seq);

        if (out_likeliest) {
            for (int r = 0; r < rows; ++r) {
                const SymTp2LmPartial a = s_my[r];
                const volatile SymTp2LmPartial* bp = reinterpret_cast<const volatile SymTp2LmPartial*>(src_peer + r);
                const float b_max = bp->max_val;
                const int32_t b_tok = bp->global_tok;
                const float b_sum = bp->sum_exp;
                const float mx = fmaxf(a.max_val, b_max);
                const float s_tot = (a.sum_exp > 0.0f ? a.sum_exp * __expf(a.max_val - mx) : 0.0f) +
                                    (b_sum > 0.0f ? b_sum * __expf(b_max - mx) : 0.0f);
                const int32_t best_tok = (b_max > a.max_val ||
                                          (b_max == a.max_val && b_tok < a.global_tok))
                                             ? b_tok
                                             : a.global_tok;
                out_likeliest[r].token = best_tok;
                out_likeliest[r].prob = (s_tot > 0.0f) ? (1.0f / s_tot) : 0.0f;
            }
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R12-A1: Per-Row Multi-CTA 1-Launch LM Head BAR2 Merge (grid = rows, block = 256, 96 B LDS).
// Replaces sequential 1-CTA 16-row loop (32 barriers, ~105 us) with rows parallel CTAs (2 barriers, ~15 us).
// Uses 64B cacheline-strided per-row coherent host flags (zero false sharing, deadlock-free across
// arbitrary CTA scheduling) and Last-CTA atomicAdd(local_done_cnt) to reset counter and advance *local_seq
// for 100% HIP Graph Replay compatibility.
__global__ void __launch_bounds__(256, 4)
sym_tp2_lmhead_reduce_bar2_merge_perrow_kernel(const float* __restrict__ d_bmax,
                                               const int32_t* __restrict__ d_bidx,
                                               const float* __restrict__ d_bsum,
                                               int num_blocks,
                                               int rows,
                                               int rank,
                                               int half_draft,
                                               int seg_b_start0,
                                               int seg_b_start1,
                                               SymTp2LmPartial* __restrict__ peer_inbox0,
                                               SymTp2LmPartial* __restrict__ peer_inbox1,
                                               const SymTp2LmPartial* __restrict__ local_inbox0,
                                               const SymTp2LmPartial* __restrict__ local_inbox1,
                                               volatile uint32_t* peer_flag0,
                                               volatile uint32_t* peer_flag1,
                                               volatile uint32_t* local_flag0,
                                               volatile uint32_t* local_flag1,
                                               uint32_t* __restrict__ local_seq,
                                               uint32_t* __restrict__ local_done_cnt,
                                               U3LikeliestOut* __restrict__ out_likeliest) {
    const int r = int(blockIdx.x);
    if (r >= rows) return;

    __shared__ float s_m[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_s[8];

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    SymTp2LmPartial* __restrict__ dst_peer = slot ? peer_inbox1 : peer_inbox0;
    const SymTp2LmPartial* __restrict__ src_peer = slot ? local_inbox1 : local_inbox0;

    const float* bm = d_bmax + size_t(r) * size_t(num_blocks);
    const int32_t* bi = d_bidx + size_t(r) * size_t(num_blocks);
    const float* bs = d_bsum + size_t(r) * size_t(num_blocks);

    float m = -3.402823466e+38f;
    int32_t idx = 0x7fffffff;
    float s = 0.0f;
    for (int b = tid; b < num_blocks; b += 256) {
        const float mb = bm[b];
        const float sb = bs[b];
        if (sb > 0.0f || mb > -3.0e+38f) {
            const int32_t lb = bi[b];
            const int32_t gb = (lb < half_draft)
                                   ? ((rank == 0) ? lb : (half_draft + lb))
                                   : ((rank == 0) ? (seg_b_start0 + (lb - half_draft))
                                                  : (seg_b_start1 + (lb - half_draft)));
            const float mx = fmaxf(m, mb);
            const float ns = (s > 0.0f ? s * __expf(m - mx) : 0.0f) +
                             (sb > 0.0f ? sb * __expf(mb - mx) : 0.0f);
            if (mb > m || (mb == m && gb < idx)) {
                idx = gb;
            }
            m = mx;
            s = ns;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float mp = __shfl_xor(m, off, 32);
        const int32_t ip = __shfl_xor(idx, off, 32);
        const float sp = __shfl_xor(s, off, 32);
        const float mx = fmaxf(m, mp);
        const float ns = (s > 0.0f ? s * __expf(m - mx) : 0.0f) +
                         (sp > 0.0f ? sp * __expf(mp - mx) : 0.0f);
        if (mp > m || (mp == m && ip < idx)) {
            idx = ip;
        }
        m = mx;
        s = ns;
    }
    if (lane == 0) {
        s_m[wid] = m;
        s_i[wid] = idx;
        s_s[wid] = s;
    }
    __syncthreads();

    if (tid == 0) {
        float fm = s_m[0];
        int32_t fi = s_i[0];
        float fs = s_s[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float mw = s_m[w];
            const int32_t iw = s_i[w];
            const float sw = s_s[w];
            const float mx = fmaxf(fm, mw);
            const float ns = (fs > 0.0f ? fs * __expf(fm - mx) : 0.0f) +
                             (sw > 0.0f ? sw * __expf(mw - mx) : 0.0f);
            if (mw > fm || (mw == fm && iw < fi)) {
                fi = iw;
            }
            fm = mx;
            fs = ns;
        }
        const SymTp2LmPartial a{fm, fi, fs, 0u};
        dst_peer[r] = a;
        __threadfence_system();
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + size_t(r) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + size_t(r) * size_t(kSymTp2PerRowFlagStride);
        sym_tp2_store_flag_rel(pf, seq);
        __threadfence_system();
        sym_tp2_wait_flag_backoff(lf, seq);

        if (out_likeliest) {
            const volatile SymTp2LmPartial* bp = reinterpret_cast<const volatile SymTp2LmPartial*>(src_peer + r);
#if defined(__HIP_DEVICE_COMPILE__)
            const float b_max = __hip_atomic_load(
                const_cast<float*>(&bp->max_val), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const int32_t b_tok = __hip_atomic_load(
                const_cast<int32_t*>(&bp->global_tok), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float b_sum = __hip_atomic_load(
                const_cast<float*>(&bp->sum_exp), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
            const float b_max = bp->max_val;
            const int32_t b_tok = bp->global_tok;
            const float b_sum = bp->sum_exp;
#endif
            const float mx = fmaxf(a.max_val, b_max);
            const float s_tot = (a.sum_exp > 0.0f ? a.sum_exp * __expf(a.max_val - mx) : 0.0f) +
                                (b_sum > 0.0f ? b_sum * __expf(b_max - mx) : 0.0f);
            const int32_t best_tok = (b_max > a.max_val ||
                                      (b_max == a.max_val && b_tok < a.global_tok))
                                         ? b_tok
                                         : a.global_tok;
            out_likeliest[r].token = best_tok;
            out_likeliest[r].prob = (s_tot > 0.0f) ? (1.0f / s_tot) : 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(local_done_cnt, 1u) == unsigned(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}
#endif

void sym_tp2_cleanup_impl() noexcept {
    auto& rt = sym_tp2_rt();
    rt.worker.stop_and_join();
    if (!rt.ready.exchange(false, std::memory_order_acq_rel)) return;

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Drain BOTH devices before freeing shared Coherent-Host mailboxes/flags.
    for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) == cudaSuccess) {
            (void)cudaDeviceSynchronize();
        } else {
            (void)cudaGetLastError();
        }
    }
    for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        for (int s = 0; s < kSymTp2Slots; ++s) {
            if (rt.ar_inbox_host[d][s]) {
                (void)hipHostFree(rt.ar_inbox_host[d][s]);
                rt.ar_inbox_host[d][s] = nullptr;
            }
            rt.ar_inbox[d][s] = nullptr;
            if (rt.ar_local[d][s]) {
                (void)cudaFree(rt.ar_local[d][s]);
                rt.ar_local[d][s] = nullptr;
            }
            if (rt.ar_flag_host[d][s]) {
                (void)hipHostFree(rt.ar_flag_host[d][s]);
                rt.ar_flag_host[d][s] = nullptr;
            }
            rt.ar_flag[d][s] = nullptr;
            if (rt.lm_inbox_host[d][s]) {
                (void)hipHostFree(rt.lm_inbox_host[d][s]);
                rt.lm_inbox_host[d][s] = nullptr;
            }
            rt.lm_inbox[d][s] = nullptr;
            if (rt.lm_flag_host[d][s]) {
                (void)hipHostFree(rt.lm_flag_host[d][s]);
                rt.lm_flag_host[d][s] = nullptr;
            }
            rt.lm_flag[d][s] = nullptr;
        }
        if (rt.ar_seq[d]) { (void)cudaFree(rt.ar_seq[d]); rt.ar_seq[d] = nullptr; }
        if (rt.ar_done_cnt[d]) { (void)cudaFree(rt.ar_done_cnt[d]); rt.ar_done_cnt[d] = nullptr; }
        if (rt.lm_seq[d]) { (void)cudaFree(rt.lm_seq[d]); rt.lm_seq[d] = nullptr; }
        if (rt.lm_done_cnt[d]) { (void)cudaFree(rt.lm_done_cnt[d]); rt.lm_done_cnt[d] = nullptr; }
    }
#else
    for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        (void)cudaDeviceSynchronize();
        for (int s = 0; s < kSymTp2Slots; ++s) {
            if (rt.ar_inbox[d][s]) { (void)cudaFree(rt.ar_inbox[d][s]); rt.ar_inbox[d][s] = nullptr; }
            if (rt.ar_local[d][s]) { (void)cudaFree(rt.ar_local[d][s]); rt.ar_local[d][s] = nullptr; }
            if (rt.ar_flag[d][s]) {
                (void)cudaFree(const_cast<uint32_t*>(rt.ar_flag[d][s]));
                rt.ar_flag[d][s] = nullptr;
            }
            if (rt.lm_inbox[d][s]) { (void)cudaFree(rt.lm_inbox[d][s]); rt.lm_inbox[d][s] = nullptr; }
            if (rt.lm_flag[d][s]) {
                (void)cudaFree(const_cast<uint32_t*>(rt.lm_flag[d][s]));
                rt.lm_flag[d][s] = nullptr;
            }
        }
        if (rt.ar_seq[d]) { (void)cudaFree(rt.ar_seq[d]); rt.ar_seq[d] = nullptr; }
        if (rt.ar_done_cnt[d]) { (void)cudaFree(rt.ar_done_cnt[d]); rt.ar_done_cnt[d] = nullptr; }
        if (rt.lm_seq[d]) { (void)cudaFree(rt.lm_seq[d]); rt.lm_seq[d] = nullptr; }
        if (rt.lm_done_cnt[d]) { (void)cudaFree(rt.lm_done_cnt[d]); rt.lm_done_cnt[d] = nullptr; }
        if (rt.peer_enabled[d]) {
            (void)cudaDeviceDisablePeerAccess(1 - d);
            (void)cudaGetLastError();
            rt.peer_enabled[d] = false;
        }
    }
#endif
    (void)cudaSetDevice(prev_dev);
    (void)cudaGetLastError();
    rt.init_attempted.store(false, std::memory_order_release);
}

} // namespace

// ============================================================================
// Public Host API
// ============================================================================

