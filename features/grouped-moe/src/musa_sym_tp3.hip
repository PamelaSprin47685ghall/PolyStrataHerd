// Wave R21-C: Symmetric Zero-Host Coherent-Host Direct All-to-All TP+EP=3 Runtime &
// 2-Bank Split-Phase Ping-Pong Kernels for Triple ROCm GPUs (3x RX 6800 / gfx1030).
// Compiled as an independent HIP translation unit under STRATA_USE_HIP / __HIP_PLATFORM_AMD__.

#include "musa_sym_tp3.hpp"

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include "imma_u4_experts.hpp"
#include <cuda_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "herd_rocm_compat.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

namespace herd::grouped_moe {

namespace {

// 5 seconds at 100 MHz RDNA2 wall_clock64() tick rate.
constexpr unsigned long long kSymTp3HipSpinLimitTicks = 500000000ULL;
constexpr int kSymTp3LmMaxRows = 32;
// Each decode bank/slot buffer covers both FP16 (4096 B/row = 1024 u32/row) and i8g256 (528 u32/row).
constexpr size_t kSymTp3DecodeSlotU32 = size_t(kSymTp3MaxRows) * 1024u; // 16 rows * 4096 B = 64 KiB
constexpr size_t kSymTp3PrefillSlotU32 = size_t(kSymTp3PrefillMaxRows) * 1024u; // 512 rows * 4096 B = 2 MiB
constexpr size_t kSymTp3FlagElemsPerSlot = size_t(kSymTp3MaxRows) * size_t(kSymTp3FlagStride);
constexpr size_t kSymTp3LmFlagElemsPerSlot = size_t(kSymTp3LmMaxRows) * size_t(kSymTp3FlagStride);

struct SymTp3LmPartial {
    float max_val;
    int32_t global_tok;
    float sum_exp;
    uint32_t pad;
};
static_assert(sizeof(SymTp3LmPartial) == 16, "SymTp3LmPartial must remain 16-byte aligned");

static inline void sym_tp3_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// ============================================================================
// 1. 2-Thread Persistent PeerWorker Pool (GPU0 main + persistent GPU1 & GPU2)
// ============================================================================

class SymTp3SingleWorker {
  public:
    static constexpr int kSpinIters = 4000;

    void ensure_started(int dev_id) {
        if (started_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (started_.load(std::memory_order_relaxed)) return;
        dev_id_ = dev_id;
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

    void submit(std::function<void()> fn, std::exception_ptr* out_ex) {
        job_ = std::move(fn);
        job_ex_ = out_ex;
        state_.store(1u, std::memory_order_seq_cst);
        if (worker_sleeping_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_one();
        }
    }

    void wait_done() {
        for (int s = 0; s < kSpinIters; ++s) {
            if (state_.load(std::memory_order_acquire) == 0u) return;
            sym_tp3_cpu_relax();
        }
        if (state_.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> lk(mu_);
            main_sleeping_.store(true, std::memory_order_seq_cst);
            cv_done_.wait(lk, [this]() { return state_.load(std::memory_order_seq_cst) == 0u; });
            main_sleeping_.store(false, std::memory_order_relaxed);
        }
    }

  private:
    void run_loop() {
        (void)hipSetDevice(dev_id_);
        for (;;) {
            uint32_t st = state_.load(std::memory_order_acquire);
            if (st == 0u) {
                for (int s = 0; s < kSpinIters; ++s) {
                    st = state_.load(std::memory_order_acquire);
                    if (st != 0u) break;
                    sym_tp3_cpu_relax();
                }
            }
            if (st == 0u) {
                std::unique_lock<std::mutex> lk(mu_);
                worker_sleeping_.store(true, std::memory_order_seq_cst);
                cv_.wait(lk, [this]() { return state_.load(std::memory_order_seq_cst) != 0u; });
                worker_sleeping_.store(false, std::memory_order_relaxed);
                st = state_.load(std::memory_order_acquire);
            }
            if (st == 2u) return;
            if (st == 1u) {
                (void)hipSetDevice(dev_id_);
                std::function<void()> fn = std::move(job_);
                std::exception_ptr* ex_out = job_ex_;
                try {
                    if (fn) fn();
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[herd-sym-tp3] rank=%d worker exception: %s\n", dev_id_, e.what());
                    if (ex_out) *ex_out = std::current_exception();
                } catch (...) {
                    std::fprintf(stderr, "[herd-sym-tp3] rank=%d worker unknown exception\n", dev_id_);
                    if (ex_out) *ex_out = std::current_exception();
                }
                state_.store(0u, std::memory_order_seq_cst);
                if (main_sleeping_.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int dev_id_ = 1;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::thread th_;
    std::atomic<bool> started_{false};
    std::atomic<uint32_t> state_{0u}; // 0=idle, 1=work, 2=stop
    std::atomic<bool> worker_sleeping_{false};
    std::atomic<bool> main_sleeping_{false};
    std::function<void()> job_;
    std::exception_ptr* job_ex_ = nullptr;
};

class SymTp3PeerPool {
  public:
    void ensure_started() {
        w1_.ensure_started(1);
        w2_.ensure_started(2);
    }
    void stop_and_join() noexcept {
        w1_.stop_and_join();
        w2_.stop_and_join();
    }
    void run_parallel_3(std::function<void()> fn0,
                        std::function<void()> fn1,
                        std::function<void()> fn2) {
        ensure_started();
        std::exception_ptr ex1 = nullptr;
        std::exception_ptr ex2 = nullptr;
        w1_.submit(std::move(fn1), &ex1);
        w2_.submit(std::move(fn2), &ex2);

        std::exception_ptr ex0 = nullptr;
        try {
            (void)hipSetDevice(0);
            if (fn0) fn0();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[herd-sym-tp3] rank=0 worker exception: %s\n", e.what());
            ex0 = std::current_exception();
        } catch (...) {
            std::fprintf(stderr, "[herd-sym-tp3] rank=0 worker unknown exception\n");
            ex0 = std::current_exception();
        }

        w1_.wait_done();
        w2_.wait_done();
        (void)hipSetDevice(0);
        if (ex0) std::rethrow_exception(ex0);
        if (ex1) std::rethrow_exception(ex1);
        if (ex2) std::rethrow_exception(ex2);
    }

  private:
    SymTp3SingleWorker w1_;
    SymTp3SingleWorker w2_;
};

// ============================================================================
// 2. Coherent-Host Runtime State (Zero PeerAccess / Zero Cross-GPU Copies)
// ============================================================================

struct SymTp3Runtime {
    std::mutex mu;
    std::atomic<bool> ready{false};
    bool atexit_registered = false;
    SymTp3PeerPool pool;

    // Decode 2-Bank x 2-Slot Direct All-to-All Coherent-Host mailboxes:
    //   tx_buf_h[src][bank][slot] -> mapped to dev ptr tx_buf_d[viewer_dev][src][bank][slot]
    void* tx_buf_h[kSymTp3World][kSymTp3Banks][kSymTp3Slots] = {};
    uint32_t* tx_buf_d[kSymTp3World][kSymTp3World][kSymTp3Banks][kSymTp3Slots] = {};

    // Per-rank VRAM local copy for Split-Phase Ping-Pong (avoids re-reading own PCIe tx_buf on WaitReduce)
    uint32_t* local_buf_d[kSymTp3World][kSymTp3Banks][kSymTp3Slots] = {};

    // Per-row 64B cacheline-strided Coherent-Host flags: tx_flag_h[src][bank][slot]
    void* tx_flag_h[kSymTp3World][kSymTp3Banks][kSymTp3Slots] = {};
    uint32_t* tx_flag_d[kSymTp3World][kSymTp3World][kSymTp3Banks][kSymTp3Slots] = {};

    // Independent per-rank, per-bank monotonic sequence & Last-CTA done counters (VRAM)
    //   push_seq_d/push_done_d used by Split-Phase Push (and by Sync fused kernels on bank 0)
    //   wait_seq_d/wait_done_d used by Split-Phase WaitReduce
    uint32_t* push_seq_d[kSymTp3World][kSymTp3Banks] = {};
    uint32_t* push_done_d[kSymTp3World][kSymTp3Banks] = {};
    uint32_t* wait_seq_d[kSymTp3World][kSymTp3Banks] = {};
    uint32_t* wait_done_d[kSymTp3World][kSymTp3Banks] = {};

    // Dedicated sync-mode mailbox (bank 0 sync fused calls stay isolated from 2-bank Ping-Pong seqs)
    void* sync_buf_h[kSymTp3World][kSymTp3Slots] = {};
    uint32_t* sync_buf_d[kSymTp3World][kSymTp3World][kSymTp3Slots] = {};
    void* sync_flag_h[kSymTp3World][kSymTp3Slots] = {};
    uint32_t* sync_flag_d[kSymTp3World][kSymTp3World][kSymTp3Slots] = {};
    uint32_t* sync_seq_d[kSymTp3World] = {};
    uint32_t* sync_done_d[kSymTp3World] = {};

    // Bulk prefill AllReduce mailbox (rows in 17..512)
    void* prefill_buf_h[kSymTp3World][kSymTp3Slots] = {};
    uint32_t* prefill_buf_d[kSymTp3World][kSymTp3World][kSymTp3Slots] = {};
    void* prefill_flag_h[kSymTp3World][kSymTp3Slots] = {};
    uint32_t* prefill_flag_d[kSymTp3World][kSymTp3World][kSymTp3Slots] = {};
    uint32_t* prefill_seq_d[kSymTp3World] = {};
    uint32_t* prefill_done_d[kSymTp3World] = {};

    // 3-Way LM-Head partial argmax Coherent-Host mailbox
    void* lm_buf_h[kSymTp3World][kSymTp3Slots] = {};
    SymTp3LmPartial* lm_buf_d[kSymTp3World][kSymTp3World][kSymTp3Slots] = {};
    void* lm_flag_h[kSymTp3World][kSymTp3Slots] = {};
    uint32_t* lm_flag_d[kSymTp3World][kSymTp3World][kSymTp3Slots] = {};
    uint32_t* lm_seq_d[kSymTp3World] = {};
    uint32_t* lm_done_d[kSymTp3World] = {};
};

SymTp3Runtime& tp3_rt() noexcept {
    static SymTp3Runtime* rt = new SymTp3Runtime();
    return *rt;
}

struct SymTp3Registry {
    static constexpr int kMax = 12;
    std::mutex mu;
    SymTp3EngineInfo entries[kMax]{};
    bool used[kMax]{};
};

SymTp3Registry& tp3_reg() noexcept {
    static SymTp3Registry* r = new SymTp3Registry();
    return *r;
}

static bool sym_tp3_alloc_coherent_all3(void*& host_out, void* dev_out[kSymTp3World], size_t bytes) noexcept {
    const unsigned kFlags = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
    void* h_ptr = nullptr;
    if (hipHostMalloc(&h_ptr, bytes, kFlags) != hipSuccess || !h_ptr) {
        (void)hipGetLastError();
        return false;
    }
    std::memset(h_ptr, 0, bytes);
    for (int d = 0; d < kSymTp3World; ++d) {
        if (hipSetDevice(d) != hipSuccess || hipHostGetDevicePointer(&dev_out[d], h_ptr, 0) != hipSuccess ||
            !dev_out[d]) {
            (void)hipGetLastError();
            (void)hipHostFree(h_ptr);
            for (int k = 0; k < kSymTp3World; ++k) dev_out[k] = nullptr;
            return false;
        }
    }
    host_out = h_ptr;
    return true;
}

static bool sym_tp3_alloc_dev_zero(int dev, void** out_ptr, size_t bytes) noexcept {
    if (hipSetDevice(dev) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    void* p = nullptr;
    if (hipMalloc(&p, bytes) != hipSuccess || !p) {
        (void)hipGetLastError();
        return false;
    }
    if (hipMemset(p, 0, bytes) != hipSuccess) {
        (void)hipGetLastError();
        (void)hipFree(p);
        return false;
    }
    *out_ptr = p;
    return true;
}

static void sym_tp3_free_all_locked(SymTp3Runtime& rt) noexcept {
    int prev_dev = 0;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);

    auto free_host = [](void*& p) noexcept {
        if (p) {
            (void)hipHostFree(p);
            p = nullptr;
        }
    };
    auto free_dev = [](int d, auto*& p) noexcept {
        if (p) {
            (void)hipSetDevice(d);
            (void)hipFree(p);
            p = nullptr;
        }
    };

    for (int d = 0; d < kSymTp3World; ++d) {
        (void)hipSetDevice(d);
        (void)hipDeviceSynchronize();
    }

    for (int src = 0; src < kSymTp3World; ++src) {
        for (int b = 0; b < kSymTp3Banks; ++b) {
            for (int s = 0; s < kSymTp3Slots; ++s) {
                free_host(rt.tx_buf_h[src][b][s]);
                free_host(rt.tx_flag_h[src][b][s]);
                free_dev(src, rt.local_buf_d[src][b][s]);
                for (int v = 0; v < kSymTp3World; ++v) {
                    rt.tx_buf_d[v][src][b][s] = nullptr;
                    rt.tx_flag_d[v][src][b][s] = nullptr;
                }
            }
            free_dev(src, rt.push_seq_d[src][b]);
            free_dev(src, rt.push_done_d[src][b]);
            free_dev(src, rt.wait_seq_d[src][b]);
            free_dev(src, rt.wait_done_d[src][b]);
        }
        for (int s = 0; s < kSymTp3Slots; ++s) {
            free_host(rt.sync_buf_h[src][s]);
            free_host(rt.sync_flag_h[src][s]);
            free_host(rt.prefill_buf_h[src][s]);
            free_host(rt.prefill_flag_h[src][s]);
            free_host(rt.lm_buf_h[src][s]);
            free_host(rt.lm_flag_h[src][s]);
            for (int v = 0; v < kSymTp3World; ++v) {
                rt.sync_buf_d[v][src][s] = nullptr;
                rt.sync_flag_d[v][src][s] = nullptr;
                rt.prefill_buf_d[v][src][s] = nullptr;
                rt.prefill_flag_d[v][src][s] = nullptr;
                rt.lm_buf_d[v][src][s] = nullptr;
                rt.lm_flag_d[v][src][s] = nullptr;
            }
        }
        free_dev(src, rt.sync_seq_d[src]);
        free_dev(src, rt.sync_done_d[src]);
        free_dev(src, rt.prefill_seq_d[src]);
        free_dev(src, rt.prefill_done_d[src]);
        free_dev(src, rt.lm_seq_d[src]);
        free_dev(src, rt.lm_done_d[src]);
    }

    (void)hipGetLastError();
    if (have_prev) (void)hipSetDevice(prev_dev);
}

// ============================================================================
// 3. Device Primitives: System-Scope Atomics, Coherent Loads, Strict (v0+v1)+v2
// ============================================================================

#if defined(__HIP_DEVICE_COMPILE__)
typedef uint32_t sym_tp3_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t sym_tp3_u32x2 __attribute__((ext_vector_type(2)));
typedef sym_tp3_u32x4 __attribute__((address_space(1))) sym_tp3_u32x4_global;
typedef sym_tp3_u32x2 __attribute__((address_space(1))) sym_tp3_u32x2_global;
typedef uint32_t __attribute__((address_space(1))) sym_tp3_u32_global;
#endif

__device__ __forceinline__ void sym_tp3_store_flag_rel(volatile uint32_t* flag_ptr, uint32_t seq) {
#if defined(__HIP_DEVICE_COMPILE__)
    __hip_atomic_store(const_cast<uint32_t*>(flag_ptr), seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *flag_ptr = seq;
#endif
}

__device__ __forceinline__ uint32_t sym_tp3_load_flag_acq(volatile uint32_t* flag_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(const_cast<uint32_t*>(flag_ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *flag_ptr;
#endif
}

__device__ __forceinline__ void sym_tp3_wait_flag_backoff(volatile uint32_t* flag_ptr, uint32_t target_seq) {
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned long long t0 = wall_clock64();
    while (sym_tp3_load_flag_acq(flag_ptr) < target_seq) {
        __builtin_amdgcn_s_sleep(1);
        if (wall_clock64() - t0 > kSymTp3HipSpinLimitTicks) {
            break;
        }
    }
    __threadfence_system();
#else
    const unsigned long long t0 = wall_clock64();
    while (sym_tp3_load_flag_acq(flag_ptr) < target_seq) {
        __builtin_amdgcn_s_sleep(1);
        if (wall_clock64() - t0 > kSymTp3HipSpinLimitTicks) {
            break;
        }
    }
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint4 sym_tp3_ld_vol_u4(const void* raw_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint4 __attribute__((address_space(1)))* ptr =
        (const uint4 __attribute__((address_space(1)))*)(raw_ptr);
    const sym_tp3_u32x4 v = *reinterpret_cast<const volatile sym_tp3_u32x4_global*>(ptr);
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    const volatile uint32_t* vp = reinterpret_cast<const volatile uint32_t*>(raw_ptr);
    return make_uint4(vp[0], vp[1], vp[2], vp[3]);
#endif
}

__device__ __forceinline__ uint2 sym_tp3_ld_vol_u2(const void* raw_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint2 __attribute__((address_space(1)))* ptr =
        (const uint2 __attribute__((address_space(1)))*)(raw_ptr);
    const sym_tp3_u32x2 v = *reinterpret_cast<const volatile sym_tp3_u32x2_global*>(ptr);
    return make_uint2(v[0], v[1]);
#else
    const volatile uint32_t* vp = reinterpret_cast<const volatile uint32_t*>(raw_ptr);
    return make_uint2(vp[0], vp[1]);
#endif
}

__device__ __forceinline__ uint32_t sym_tp3_ld_vol_u32(const void* raw_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t __attribute__((address_space(1)))* ptr =
        (const uint32_t __attribute__((address_space(1)))*)(raw_ptr);
    return *reinterpret_cast<const volatile sym_tp3_u32_global*>(ptr);
#else
    return *reinterpret_cast<const volatile uint32_t*>(raw_ptr);
#endif
}

// 0-ULP Associativity Invariant: strict left-to-right ((v0 + v1) + v2) on ALL 3 ranks!
// Eliminates floating-point non-associativity drift across ranks.
__device__ __forceinline__ float sym_tp3_sum3_exact(float v0, float v1, float v2) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float s01 = __fadd_rn(v0, v1);
    return __fadd_rn(s01, v2);
#else
    const volatile float s01 = v0 + v1;
    return float(s01) + v2;
#endif
}

__device__ __forceinline__ float4 sym_tp3_sum3_f4_exact(float4 v0, float4 v1, float4 v2) {
    return make_float4(sym_tp3_sum3_exact(v0.x, v1.x, v2.x),
                       sym_tp3_sum3_exact(v0.y, v1.y, v2.y),
                       sym_tp3_sum3_exact(v0.z, v1.z, v2.z),
                       sym_tp3_sum3_exact(v0.w, v1.w, v2.w));
}

// Canonicalizes (my, peer_a=(rank+1)%3, peer_b=(rank+2)%3) -> (r0, r1, r2) with 0-ULP determinism.
__device__ __forceinline__ void sym_tp3_order3_f4(int rank, float4 my, float4 pa, float4 pb,
                                                  float4& r0, float4& r1, float4& r2) {
    if (rank == 0) {
        r0 = my; r1 = pa; r2 = pb;
    } else if (rank == 1) {
        r0 = pb; r1 = my; r2 = pa;
    } else {
        r0 = pa; r1 = pb; r2 = my;
    }
}

__device__ __forceinline__ float sym_tp3_clamp_f16(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__device__ __forceinline__ uint32_t sym_tp3_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(sym_tp3_clamp_f16(a), sym_tp3_clamp_f16(b));
    uint32_t u = 0u;
    __builtin_memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ uint4 sym_tp3_pack_f4x2_to_h8(float4 a, float4 b) {
    uint4 out;
    out.x = sym_tp3_pack_h2(a.x, a.y);
    out.y = sym_tp3_pack_h2(a.z, a.w);
    out.z = sym_tp3_pack_h2(b.x, b.y);
    out.w = sym_tp3_pack_h2(b.z, b.w);
    return out;
}

__device__ __forceinline__ void sym_tp3_unpack_h8_to_f4x2(uint4 u, float4& a, float4& b) {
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

// Symmetric Wave32 0-barrier i8g256 pack/unpack (256 cols/group = 1 Wave32, FP32 scale -> 0 subnormal cliff).
__device__ __forceinline__ void sym_tp3_i8g256_pack_write(
    float4 a0, float4 a1, uint32_t* __restrict__ row_dst_u32,
    uint32_t* __restrict__ local_dst_u32, int tid,
    uint2& my_pk, float& my_sc) {
    float am = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))),
                     fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 8, 32));
    am = fmaxf(am, __shfl_xor(am, 16, 32));

    const bool pos = (am > 0.0f);
    const float sc = pos ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv = pos ? (127.0f / am) : 0.0f;
    auto q1 = [&](float v) -> uint32_t {
        const int qi = max(-127, min(127, __float2int_rn(v * inv)));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    uint2 pk = make_uint2(0u, 0u);
    if (pos) {
        pk.x = q1(a0.x) | (q1(a0.y) << 8) | (q1(a0.z) << 16) | (q1(a0.w) << 24);
        pk.y = q1(a1.x) | (q1(a1.y) << 8) | (q1(a1.z) << 16) | (q1(a1.w) << 24);
    }
    reinterpret_cast<uint2*>(row_dst_u32)[tid] = pk;
    if (local_dst_u32) reinterpret_cast<uint2*>(local_dst_u32)[tid] = pk;
    if ((tid & 31) == 0) {
        uint32_t bits = 0u;
        __builtin_memcpy(&bits, &sc, sizeof(bits));
        row_dst_u32[512u + size_t(tid >> 5)] = bits;
        if (local_dst_u32) local_dst_u32[512u + size_t(tid >> 5)] = bits;
    }
    my_pk = pk;
    my_sc = sc;
}

__device__ __forceinline__ void sym_tp3_i8g256_unpack_f4x2(uint2 pk, float sc, float4& o0, float4& o1) {
    auto b_to_f = [](uint32_t w, int shift) -> float {
        return float(static_cast<int8_t>((w >> shift) & 0xFFu));
    };
    o0 = make_float4(b_to_f(pk.x, 0) * sc, b_to_f(pk.x, 8) * sc,
                     b_to_f(pk.x, 16) * sc, b_to_f(pk.x, 24) * sc);
    o1 = make_float4(b_to_f(pk.y, 0) * sc, b_to_f(pk.y, 8) * sc,
                     b_to_f(pk.y, 16) * sc, b_to_f(pk.y, 24) * sc);
}

__device__ __forceinline__ void sym_tp3_i8g256_read_f4x2(
    const uint32_t* __restrict__ row_src_u32, int tid, float4& o0, float4& o1) {
    const uint2 pk = sym_tp3_ld_vol_u2(row_src_u32 + size_t(tid) * 2u);
    uint32_t sc_bits = 0u;
    if ((tid & 31) == 0) {
        sc_bits = sym_tp3_ld_vol_u32(row_src_u32 + 512u + size_t(tid >> 5));
    }
    sc_bits = __shfl(sc_bits, 0, 32);
    float sc = 0.0f;
    __builtin_memcpy(&sc, &sc_bits, sizeof(sc));
    sym_tp3_i8g256_unpack_f4x2(pk, sc, o0, o1);
}

// Local MoE combine helper (strictly skips ids<0 to avoid 0*NaN, and skips fo when !run_shared!).
__device__ __forceinline__ void sym_tp3_moe_combine_local_f4x2(
    int row, int tid, int run_shared,
    const float* __restrict__ fo_partial,
    const float* __restrict__ sg,
    const float* __restrict__ d_buf,
    const float* __restrict__ wts,
    const int32_t* __restrict__ ids,
    int n_used, float4& out0, float4& out1) {
    constexpr int kVec4 = 512; // 2048 / 4
    const size_t j4_0 = size_t(tid) * 2u;
    const size_t j4_1 = j4_0 + 1u;

    float a0x = 0.0f, a0y = 0.0f, a0z = 0.0f, a0w = 0.0f;
    float a1x = 0.0f, a1y = 0.0f, a1z = 0.0f, a1w = 0.0f;
    if (run_shared && fo_partial && sg) {
        const float gate = 1.0f / (1.0f + __expf(-sg[row]));
        const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
        const size_t row_off4 = size_t(row) * size_t(kVec4);
        const float4 fp0 = fo4[row_off4 + j4_0];
        const float4 fp1 = fo4[row_off4 + j4_1];
        a0x = fp0.x * gate; a0y = fp0.y * gate; a0z = fp0.z * gate; a0w = fp0.w * gate;
        a1x = fp1.x * gate; a1y = fp1.y * gate; a1z = fp1.z * gate; a1w = fp1.w * gate;
    }

    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
    const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
    const float* row_wts = wts + size_t(row) * size_t(n_used);
#pragma unroll 1
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            const float w = row_wts[k];
            const size_t base4 = size_t(row * n_used + k) * size_t(kVec4);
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
}

// Shared DRY 0-ULP GR-Prep device helper (matches sym_tp2_gr_prep_stream_s8 bit-for-bit, 2176 B LDS).
template <int G>
__device__ __forceinline__ void sym_tp3_gr_prep_stream_s8(
    float4 f0, float4 f1,
    const float* __restrict__ w_norm_ks,
    float* __restrict__ gr_xn_stream,
    uint32_t* __restrict__ seg_u32_row,
    float* __restrict__ seg_sc_out,
    float* __restrict__ seg_gsum_row,
    int32_t* __restrict__ seg_xsum_out,
    float* s_red_f, float* s_wrms, float* s_wmax, int* s_wsum,
    int tid, float eps) {
    static_assert(G == 64 || G == 128);
    const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    s_red_f[tid * 2] = ss0;
    s_red_f[tid * 2 + 1] = ss1;
    __syncthreads();
    if (tid < 8) {
        auto tree32 = [](const float* p) -> float {
            const float u0 = (p[0] + p[16]) + (p[8]  + p[24]);
            const float u1 = (p[1] + p[17]) + (p[9]  + p[25]);
            const float u2 = (p[2] + p[18]) + (p[10] + p[26]);
            const float u3 = (p[3] + p[19]) + (p[11] + p[27]);
            const float u4 = (p[4] + p[20]) + (p[12] + p[28]);
            const float u5 = (p[5] + p[21]) + (p[13] + p[29]);
            const float u6 = (p[6] + p[22]) + (p[14] + p[30]);
            const float u7 = (p[7] + p[23]) + (p[15] + p[31]);
            return ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7));
        };
        s_wrms[tid] = tree32(s_red_f + tid * 32);
        s_wrms[8 + tid] = tree32(s_red_f + 256 + tid * 32);
    }
    __syncthreads();
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);

    const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm_ks);
    float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn_stream);
    {
        const float4 w0 = wn4[tid * 2];
        f0 = make_float4((f0.x * inv) * w0.x, (f0.y * inv) * w0.y,
                         (f0.z * inv) * w0.z, (f0.w * inv) * w0.w);
        xn4[tid * 2] = f0;
    }
    {
        const float4 w1 = wn4[tid * 2 + 1];
        f1 = make_float4((f1.x * inv) * w1.x, (f1.y * inv) * w1.y,
                         (f1.z * inv) * w1.z, (f1.w * inv) * w1.w);
        xn4[tid * 2 + 1] = f1;
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    am = fmaxf(am, __shfl_xor(am, 16, 32));
    am = fmaxf(am, __shfl_xor(am, 8, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = am;
    __syncthreads();
    float amax = s_wmax[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, s_wmax[i]);

    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qsum = 0;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        auto pack4 = [&](float4 fv) -> uint32_t {
            const int q0 = max(-127, min(127, __float2int_rn(fv.x * qinv)));
            const int q1 = max(-127, min(127, __float2int_rn(fv.y * qinv)));
            const int q2 = max(-127, min(127, __float2int_rn(fv.z * qinv)));
            const int q3 = max(-127, min(127, __float2int_rn(fv.w * qinv)));
            qsum += (q0 + q1) + (q2 + q3);
            return uint32_t(q0 + 128)
                 | (uint32_t(q1 + 128) << 8)
                 | (uint32_t(q2 + 128) << 16)
                 | (uint32_t(q3 + 128) << 24);
        };
        v_lo = pack4(f0);
        v_hi = pack4(f1);
    }
    seg_u32_row[tid * 2] = v_lo;
    seg_u32_row[tid * 2 + 1] = v_hi;

    int gs = qsum;
    gs += __shfl_xor(gs, 1, 32);
    gs += __shfl_xor(gs, 2, 32);
    gs += __shfl_xor(gs, 4, 32);
    if constexpr (G == 64) {
        if ((tid & 7) == 0) seg_gsum_row[tid >> 3] = float(gs) * 0.25f;
        gs += __shfl_xor(gs, 8, 32);
    } else {
        gs += __shfl_xor(gs, 8, 32);
        if ((tid & 15) == 0) seg_gsum_row[tid >> 4] = float(gs) * 0.25f;
    }
    gs += __shfl_xor(gs, 16, 32);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = gs;
    __syncthreads();
    if (tid == 0) {
        int seg_tot = s_wsum[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) seg_tot += s_wsum[i];
        *seg_xsum_out = seg_tot;
        *seg_sc_out = xsc;
    }
}

template <int G>
__device__ __forceinline__ void sym_tp3_apply_gr_residual_and_prep(
    float4 tot0, float4 tot1,
    float* __restrict__ r_io,
    const float* __restrict__ inject,
    const float* __restrict__ w_norm,
    float* __restrict__ gr_xn,
    uint32_t* __restrict__ seg_u32,
    float* __restrict__ seg_sc,
    float* __restrict__ seg_gsum,
    int32_t* __restrict__ seg_xsum,
    float* s_red_f, float* s_wrms, float* s_wmax, int* s_wsum, float* s_gw,
    int row, int rows, int tid, float eps) {
    static_assert(G == 64 || G == 128);
    constexpr int kSegGroups = 2048 / G;
    if (tid < 4) {
        s_gw[tid] = 2.0f / (1.0f + __expf(-inject[size_t(row) * 4u + size_t(tid)] * 0.25f));
    }
    __syncthreads();

    float4* __restrict__ r_row4 = reinterpret_cast<float4*>(r_io + size_t(row) * 8192u);
    const size_t j4_0 = size_t(tid) * 2u;
    const size_t j4_1 = j4_0 + 1u;

#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        const float g = s_gw[ks];
        float4* rp0 = r_row4 + size_t(ks) * 512u + j4_0;
        float4* rp1 = r_row4 + size_t(ks) * 512u + j4_1;
        const float4 c0 = *rp0;
        const float4 c1 = *rp1;
        const float4 nv0 = make_float4(fmaf(tot0.x, g, c0.x), fmaf(tot0.y, g, c0.y),
                                       fmaf(tot0.z, g, c0.z), fmaf(tot0.w, g, c0.w));
        const float4 nv1 = make_float4(fmaf(tot1.x, g, c1.x), fmaf(tot1.y, g, c1.y),
                                       fmaf(tot1.z, g, c1.z), fmaf(tot1.w, g, c1.w));
        *rp0 = nv0;
        *rp1 = nv1;
        const size_t seg_row = size_t(ks) * size_t(rows) + size_t(row);
        sym_tp3_gr_prep_stream_s8<G>(
            nv0, nv1,
            w_norm + size_t(ks) * 2048u,
            gr_xn + (size_t(row) * 4u + size_t(ks)) * 2048u,
            seg_u32 + seg_row * 512u,
            seg_sc + seg_row,
            seg_gsum + seg_row * size_t(kSegGroups),
            seg_xsum + seg_row,
            s_red_f, s_wrms, s_wmax, s_wsum, tid, eps);
    }
}

__device__ __forceinline__ void sym_tp3_apply_gr_write_only(
    float4 tot0, float4 tot1,
    float* __restrict__ r_io,
    const float* __restrict__ inject,
    float* __restrict__ tap_out,
    int64_t tap_stride,
    int hc, int row, int tid) {
    const float* inj = inject + size_t(row) * size_t(hc);
    const float inv_hc = 1.0f / float(hc);
    const size_t j4_0 = size_t(tid) * 2u;
    const size_t j4_1 = j4_0 + 1u;
    float4* __restrict__ r_row4 =
        reinterpret_cast<float4*>(r_io + size_t(row) * size_t(hc) * 2048u);
    float m0x = 0.0f, m0y = 0.0f, m0z = 0.0f, m0w = 0.0f;
    float m1x = 0.0f, m1y = 0.0f, m1z = 0.0f, m1w = 0.0f;
#pragma unroll 1
    for (int h = 0; h < hc; ++h) {
        const float g = 2.0f / (1.0f + __expf(-inj[h] * inv_hc));
        float4* rp0 = r_row4 + size_t(h) * 512u + j4_0;
        float4* rp1 = r_row4 + size_t(h) * 512u + j4_1;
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

__device__ __forceinline__ void sym_tp3_advance_seq_last_cta(
    uint32_t* __restrict__ local_seq, uint32_t* __restrict__ local_done_cnt,
    uint32_t seq, uint32_t n_ctas) {
    if (n_ctas == 1u) {
        *local_seq = seq;
    } else if (atomicAdd(local_done_cnt, 1u) == n_ctas - 1u) {
        *local_done_cnt = 0u;
        *local_seq = seq;
    }
}

// ============================================================================
// 4. Synchronous 1-Launch Direct All-to-All Kernels (FP16 & i8g256)
// ============================================================================

// 4A-FP16: Per-Row Inplace AllReduce (rows in 1..16, dim == 2048).
__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_perrow_fp16_kernel(int rank,
                                     float* __restrict__ buf,
                                     uint32_t* __restrict__ my_tx0,
                                     uint32_t* __restrict__ my_tx1,
                                     const uint32_t* __restrict__ peer_a_tx0,
                                     const uint32_t* __restrict__ peer_a_tx1,
                                     const uint32_t* __restrict__ peer_b_tx0,
                                     const uint32_t* __restrict__ peer_b_tx1,
                                     volatile uint32_t* my_flag0,
                                     volatile uint32_t* my_flag1,
                                     volatile uint32_t* peer_a_flag0,
                                     volatile uint32_t* peer_a_flag1,
                                     volatile uint32_t* peer_b_flag0,
                                     volatile uint32_t* peer_b_flag1,
                                     uint32_t* __restrict__ local_seq,
                                     uint32_t* __restrict__ local_done_cnt,
                                     int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);

    float4* __restrict__ io = reinterpret_cast<float4*>(buf);
    const size_t row_off8 = size_t(row) * 256u;
    const size_t idx8 = row_off8 + size_t(tid);

    const uint4 my_pk = sym_tp3_pack_f4x2_to_h8(io[idx8 * 2u], io[idx8 * 2u + 1u]);
    dst_my[idx8] = my_pk;
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
    __syncthreads();

    float4 m0, m1, a0, a1, b0, b1;
    sym_tp3_unpack_h8_to_f4x2(my_pk, m0, m1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + idx8), a0, a1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + idx8), b0, b1);

    float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
    sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
    sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
    io[idx8 * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    io[idx8 * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
}

// 4A-i8g256: Per-Row Inplace i8g256 AllReduce (rows in 1..16, dim == 2048).
__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_perrow_i8g256_kernel(int rank,
                                       float* __restrict__ buf,
                                       uint32_t* __restrict__ my_tx0,
                                       uint32_t* __restrict__ my_tx1,
                                       const uint32_t* __restrict__ peer_a_tx0,
                                       const uint32_t* __restrict__ peer_a_tx1,
                                       const uint32_t* __restrict__ peer_b_tx0,
                                       const uint32_t* __restrict__ peer_b_tx1,
                                       volatile uint32_t* my_flag0,
                                       volatile uint32_t* my_flag1,
                                       volatile uint32_t* peer_a_flag0,
                                       volatile uint32_t* peer_a_flag1,
                                       volatile uint32_t* peer_b_flag0,
                                       volatile uint32_t* peer_b_flag1,
                                       uint32_t* __restrict__ local_seq,
                                       uint32_t* __restrict__ local_done_cnt,
                                       int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    const size_t row_off = size_t(row) * kSymTp3I8RowStrideU32;
    uint32_t* __restrict__ dst_my = (slot ? my_tx1 : my_tx0) + row_off;
    const uint32_t* __restrict__ src_a = (slot ? peer_a_tx1 : peer_a_tx0) + row_off;
    const uint32_t* __restrict__ src_b = (slot ? peer_b_tx1 : peer_b_tx0) + row_off;

    float4* __restrict__ io = reinterpret_cast<float4*>(buf);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    uint2 my_pk{};
    float my_sc = 0.0f;
    sym_tp3_i8g256_pack_write(io[idx8 * 2u], io[idx8 * 2u + 1u], dst_my, nullptr, tid, my_pk, my_sc);
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
    __syncthreads();

    float4 m0, m1, a0, a1, b0, b1;
    sym_tp3_i8g256_unpack_f4x2(my_pk, my_sc, m0, m1);
    sym_tp3_i8g256_read_f4x2(src_a, tid, a0, a1);
    sym_tp3_i8g256_read_f4x2(src_b, tid, b0, b1);

    float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
    sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
    sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
    io[idx8 * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    io[idx8 * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
}

// 4B-FP16: Bulk Prefill FP16 AllReduce (rows in 1..512, dim == 2048, grid=16 CTAs).
__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_bulk_fp16_kernel(int rank,
                                   float* __restrict__ buf,
                                   uint32_t* __restrict__ my_tx0,
                                   uint32_t* __restrict__ my_tx1,
                                   const uint32_t* __restrict__ peer_a_tx0,
                                   const uint32_t* __restrict__ peer_a_tx1,
                                   const uint32_t* __restrict__ peer_b_tx0,
                                   const uint32_t* __restrict__ peer_b_tx1,
                                   volatile uint32_t* my_flag0,
                                   volatile uint32_t* my_flag1,
                                   volatile uint32_t* peer_a_flag0,
                                   volatile uint32_t* peer_a_flag1,
                                   volatile uint32_t* peer_b_flag0,
                                   volatile uint32_t* peer_b_flag1,
                                   uint32_t* __restrict__ local_seq,
                                   uint32_t* __restrict__ local_done_cnt,
                                   int n_vec8) {
    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int beg = cta * chunk;
    const int end = min(n_vec8, beg + chunk);

    for (int i = beg + tid; i < end; i += 256) {
        dst_my[i] = sym_tp3_pack_f4x2_to_h8(io[size_t(i) * 2u], io[size_t(i) * 2u + 1u]);
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
    __syncthreads();

    for (int i = beg + tid; i < end; i += 256) {
        float4 m0, m1, a0, a1, b0, b1;
        // Re-quantize own local input via pack->unpack so all 3 ranks see identical FP16 bits.
        const uint4 my_pk = sym_tp3_pack_f4x2_to_h8(io[size_t(i) * 2u], io[size_t(i) * 2u + 1u]);
        sym_tp3_unpack_h8_to_f4x2(my_pk, m0, m1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
        sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
        sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
        io[size_t(i) * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
        io[size_t(i) * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
    }
    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(n_ctas));
}

// 4C-FP16: Per-Row Attn AR + GR Residual Update + 4-Stream GR-Prep (0-ULP (v0+v1)+v2).
template <int G>
__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_perrow_fp16_gr_prep_kernel(int rank,
                                             float* __restrict__ r_io,
                                             const float* __restrict__ block_out,
                                             const float* __restrict__ prev_inj,
                                             const float* __restrict__ w_norm,
                                             float* __restrict__ gr_xn,
                                             uint32_t* __restrict__ seg_u32,
                                             float* __restrict__ seg_sc,
                                             float* __restrict__ seg_gsum,
                                             int32_t* __restrict__ seg_xsum,
                                             uint32_t* __restrict__ my_tx0,
                                             uint32_t* __restrict__ my_tx1,
                                             const uint32_t* __restrict__ peer_a_tx0,
                                             const uint32_t* __restrict__ peer_a_tx1,
                                             const uint32_t* __restrict__ peer_b_tx0,
                                             const uint32_t* __restrict__ peer_b_tx1,
                                             volatile uint32_t* my_flag0,
                                             volatile uint32_t* my_flag1,
                                             volatile uint32_t* peer_a_flag0,
                                             volatile uint32_t* peer_a_flag1,
                                             volatile uint32_t* peer_b_flag0,
                                             volatile uint32_t* peer_b_flag1,
                                             uint32_t* __restrict__ local_seq,
                                             uint32_t* __restrict__ local_done_cnt,
                                             int rows, float eps) {
    static_assert(G == 64 || G == 128);
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ float s_gw[4];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);
    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);

    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const uint4 my_pk = sym_tp3_pack_f4x2_to_h8(bo4[idx8 * 2u], bo4[idx8 * 2u + 1u]);
    dst_my[idx8] = my_pk;
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
    __syncthreads();

    float4 m0, m1, a0, a1, b0, b1;
    sym_tp3_unpack_h8_to_f4x2(my_pk, m0, m1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + idx8), a0, a1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + idx8), b0, b1);

    float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
    sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
    sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_residual_and_prep<G>(
        tot0, tot1, r_io, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        s_red_f, s_wrms, s_wmax, s_wsum, s_gw, row, rows, tid, eps);

    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
}

// 4C-i8g256: Per-Row Attn i8g256 AR + GR Residual Update + 4-Stream GR-Prep.
template <int G>
__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_perrow_i8g256_gr_prep_kernel(int rank,
                                               float* __restrict__ r_io,
                                               const float* __restrict__ block_out,
                                               const float* __restrict__ prev_inj,
                                               const float* __restrict__ w_norm,
                                               float* __restrict__ gr_xn,
                                               uint32_t* __restrict__ seg_u32,
                                               float* __restrict__ seg_sc,
                                               float* __restrict__ seg_gsum,
                                               int32_t* __restrict__ seg_xsum,
                                               uint32_t* __restrict__ my_tx0,
                                               uint32_t* __restrict__ my_tx1,
                                               const uint32_t* __restrict__ peer_a_tx0,
                                               const uint32_t* __restrict__ peer_a_tx1,
                                               const uint32_t* __restrict__ peer_b_tx0,
                                               const uint32_t* __restrict__ peer_b_tx1,
                                               volatile uint32_t* my_flag0,
                                               volatile uint32_t* my_flag1,
                                               volatile uint32_t* peer_a_flag0,
                                               volatile uint32_t* peer_a_flag1,
                                               volatile uint32_t* peer_b_flag0,
                                               volatile uint32_t* peer_b_flag1,
                                               uint32_t* __restrict__ local_seq,
                                               uint32_t* __restrict__ local_done_cnt,
                                               int rows, float eps) {
    static_assert(G == 64 || G == 128);
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ float s_gw[4];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    const size_t row_off = size_t(row) * kSymTp3I8RowStrideU32;
    uint32_t* __restrict__ dst_my = (slot ? my_tx1 : my_tx0) + row_off;
    const uint32_t* __restrict__ src_a = (slot ? peer_a_tx1 : peer_a_tx0) + row_off;
    const uint32_t* __restrict__ src_b = (slot ? peer_b_tx1 : peer_b_tx0) + row_off;

    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    uint2 my_pk{};
    float my_sc = 0.0f;
    sym_tp3_i8g256_pack_write(bo4[idx8 * 2u], bo4[idx8 * 2u + 1u], dst_my, nullptr, tid, my_pk, my_sc);
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
    __syncthreads();

    float4 m0, m1, a0, a1, b0, b1;
    sym_tp3_i8g256_unpack_f4x2(my_pk, my_sc, m0, m1);
    sym_tp3_i8g256_read_f4x2(src_a, tid, a0, a1);
    sym_tp3_i8g256_read_f4x2(src_b, tid, b0, b1);

    float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
    sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
    sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_residual_and_prep<G>(
        tot0, tot1, r_io, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        s_red_f, s_wrms, s_wmax, s_wsum, s_gw, row, rows, tid, eps);

    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
}

// 4D-FP16: Per-Row MoE Combine + FP16 AR + GR Residual Write [+ tap_out].
__global__ void __launch_bounds__(256, 4)
sym_tp3_moe_combine_ar_gr_write_perrow_fp16_kernel(int rank,
                                                   int run_shared,
                                                   float* __restrict__ r_io,
                                                   const float* __restrict__ fo_partial,
                                                   const float* __restrict__ sg,
                                                   const float* __restrict__ d_buf,
                                                   const float* __restrict__ wts,
                                                   const int32_t* __restrict__ ids,
                                                   const float* __restrict__ inject,
                                                   float* __restrict__ tap_out,
                                                   int64_t tap_stride,
                                                   uint32_t* __restrict__ my_tx0,
                                                   uint32_t* __restrict__ my_tx1,
                                                   const uint32_t* __restrict__ peer_a_tx0,
                                                   const uint32_t* __restrict__ peer_a_tx1,
                                                   const uint32_t* __restrict__ peer_b_tx0,
                                                   const uint32_t* __restrict__ peer_b_tx1,
                                                   volatile uint32_t* my_flag0,
                                                   volatile uint32_t* my_flag1,
                                                   volatile uint32_t* peer_a_flag0,
                                                   volatile uint32_t* peer_a_flag1,
                                                   volatile uint32_t* peer_b_flag0,
                                                   volatile uint32_t* peer_b_flag1,
                                                   uint32_t* __restrict__ local_seq,
                                                   uint32_t* __restrict__ local_done_cnt,
                                                   int n_used, int hc, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);

    float4 out0, out1;
    sym_tp3_moe_combine_local_f4x2(row, tid, run_shared, fo_partial, sg, d_buf, wts, ids, n_used, out0, out1);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const uint4 my_pk = sym_tp3_pack_f4x2_to_h8(out0, out1);
    dst_my[idx8] = my_pk;
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
    __syncthreads();

    float4 m0, m1, a0, a1, b0, b1;
    sym_tp3_unpack_h8_to_f4x2(my_pk, m0, m1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + idx8), a0, a1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + idx8), b0, b1);

    float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
    sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
    sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_write_only(tot0, tot1, r_io, inject, tap_out, tap_stride, hc, row, tid);
    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
}

// 4D-i8g256: Per-Row MoE Combine + i8g256 AR + GR Residual Write [+ tap_out].
__global__ void __launch_bounds__(256, 4)
sym_tp3_moe_combine_ar_gr_write_perrow_i8g256_kernel(int rank,
                                                     int run_shared,
                                                     float* __restrict__ r_io,
                                                     const float* __restrict__ fo_partial,
                                                     const float* __restrict__ sg,
                                                     const float* __restrict__ d_buf,
                                                     const float* __restrict__ wts,
                                                     const int32_t* __restrict__ ids,
                                                     const float* __restrict__ inject,
                                                     float* __restrict__ tap_out,
                                                     int64_t tap_stride,
                                                     uint32_t* __restrict__ my_tx0,
                                                     uint32_t* __restrict__ my_tx1,
                                                     const uint32_t* __restrict__ peer_a_tx0,
                                                     const uint32_t* __restrict__ peer_a_tx1,
                                                     const uint32_t* __restrict__ peer_b_tx0,
                                                     const uint32_t* __restrict__ peer_b_tx1,
                                                     volatile uint32_t* my_flag0,
                                                     volatile uint32_t* my_flag1,
                                                     volatile uint32_t* peer_a_flag0,
                                                     volatile uint32_t* peer_a_flag1,
                                                     volatile uint32_t* peer_b_flag0,
                                                     volatile uint32_t* peer_b_flag1,
                                                     uint32_t* __restrict__ local_seq,
                                                     uint32_t* __restrict__ local_done_cnt,
                                                     int n_used, int hc, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    const size_t row_off = size_t(row) * kSymTp3I8RowStrideU32;
    uint32_t* __restrict__ dst_my = (slot ? my_tx1 : my_tx0) + row_off;
    const uint32_t* __restrict__ src_a = (slot ? peer_a_tx1 : peer_a_tx0) + row_off;
    const uint32_t* __restrict__ src_b = (slot ? peer_b_tx1 : peer_b_tx0) + row_off;

    float4 out0, out1;
    sym_tp3_moe_combine_local_f4x2(row, tid, run_shared, fo_partial, sg, d_buf, wts, ids, n_used, out0, out1);
    uint2 my_pk{};
    float my_sc = 0.0f;
    sym_tp3_i8g256_pack_write(out0, out1, dst_my, nullptr, tid, my_pk, my_sc);
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
    __syncthreads();

    float4 m0, m1, a0, a1, b0, b1;
    sym_tp3_i8g256_unpack_f4x2(my_pk, my_sc, m0, m1);
    sym_tp3_i8g256_read_f4x2(src_a, tid, a0, a1);
    sym_tp3_i8g256_read_f4x2(src_b, tid, b0, b1);

    float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
    sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
    sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_write_only(tot0, tot1, r_io, inject, tap_out, tap_stride, hc, row, tid);
    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
}

// 4E-FP16: Per-Row MoE Combine + FP16 AR + GR Residual Write + 4-Stream GR-Prep.
template <int G>
__global__ void __launch_bounds__(256, 4)
sym_tp3_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel(int rank,
                                                           int run_shared,
                                                           float* __restrict__ r_io,
                                                           const float* __restrict__ fo_partial,
                                                           const float* __restrict__ sg,
                                                           const float* __restrict__ d_buf,
                                                           const float* __restrict__ wts,
                                                           const int32_t* __restrict__ ids,
                                                           const float* __restrict__ inject,
                                                           const float* __restrict__ w_norm,
                                                           float* __restrict__ gr_xn,
                                                           uint32_t* __restrict__ seg_u32,
                                                           float* __restrict__ seg_sc,
                                                           float* __restrict__ seg_gsum,
                                                           int32_t* __restrict__ seg_xsum,
                                                           uint32_t* __restrict__ my_tx0,
                                                           uint32_t* __restrict__ my_tx1,
                                                           const uint32_t* __restrict__ peer_a_tx0,
                                                           const uint32_t* __restrict__ peer_a_tx1,
                                                           const uint32_t* __restrict__ peer_b_tx0,
                                                           const uint32_t* __restrict__ peer_b_tx1,
                                                           volatile uint32_t* my_flag0,
                                                           volatile uint32_t* my_flag1,
                                                           volatile uint32_t* peer_a_flag0,
                                                           volatile uint32_t* peer_a_flag1,
                                                           volatile uint32_t* peer_b_flag0,
                                                           volatile uint32_t* peer_b_flag1,
                                                           uint32_t* __restrict__ local_seq,
                                                           uint32_t* __restrict__ local_done_cnt,
                                                           int n_used, int rows, float eps) {
    static_assert(G == 64 || G == 128);
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ float s_gw[4];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);

    float4 out0, out1;
    sym_tp3_moe_combine_local_f4x2(row, tid, run_shared, fo_partial, sg, d_buf, wts, ids, n_used, out0, out1);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const uint4 my_pk = sym_tp3_pack_f4x2_to_h8(out0, out1);
    dst_my[idx8] = my_pk;
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
    __syncthreads();

    float4 m0, m1, a0, a1, b0, b1;
    sym_tp3_unpack_h8_to_f4x2(my_pk, m0, m1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + idx8), a0, a1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + idx8), b0, b1);

    float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
    sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
    sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_residual_and_prep<G>(
        tot0, tot1, r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        s_red_f, s_wrms, s_wmax, s_wsum, s_gw, row, rows, tid, eps);

    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
}

// 4E-i8g256: Per-Row MoE Combine + i8g256 AR + GR Residual Write + 4-Stream GR-Prep.
template <int G>
__global__ void __launch_bounds__(256, 4)
sym_tp3_moe_combine_ar_gr_write_perrow_i8g256_gr_prep_kernel(int rank,
                                                             int run_shared,
                                                             float* __restrict__ r_io,
                                                             const float* __restrict__ fo_partial,
                                                             const float* __restrict__ sg,
                                                             const float* __restrict__ d_buf,
                                                             const float* __restrict__ wts,
                                                             const int32_t* __restrict__ ids,
                                                             const float* __restrict__ inject,
                                                             const float* __restrict__ w_norm,
                                                             float* __restrict__ gr_xn,
                                                             uint32_t* __restrict__ seg_u32,
                                                             float* __restrict__ seg_sc,
                                                             float* __restrict__ seg_gsum,
                                                             int32_t* __restrict__ seg_xsum,
                                                             uint32_t* __restrict__ my_tx0,
                                                             uint32_t* __restrict__ my_tx1,
                                                             const uint32_t* __restrict__ peer_a_tx0,
                                                             const uint32_t* __restrict__ peer_a_tx1,
                                                             const uint32_t* __restrict__ peer_b_tx0,
                                                             const uint32_t* __restrict__ peer_b_tx1,
                                                             volatile uint32_t* my_flag0,
                                                             volatile uint32_t* my_flag1,
                                                             volatile uint32_t* peer_a_flag0,
                                                             volatile uint32_t* peer_a_flag1,
                                                             volatile uint32_t* peer_b_flag0,
                                                             volatile uint32_t* peer_b_flag1,
                                                             uint32_t* __restrict__ local_seq,
                                                             uint32_t* __restrict__ local_done_cnt,
                                                             int n_used, int rows, float eps) {
    static_assert(G == 64 || G == 128);
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ float s_gw[4];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    const size_t row_off = size_t(row) * kSymTp3I8RowStrideU32;
    uint32_t* __restrict__ dst_my = (slot ? my_tx1 : my_tx0) + row_off;
    const uint32_t* __restrict__ src_a = (slot ? peer_a_tx1 : peer_a_tx0) + row_off;
    const uint32_t* __restrict__ src_b = (slot ? peer_b_tx1 : peer_b_tx0) + row_off;

    float4 out0, out1;
    sym_tp3_moe_combine_local_f4x2(row, tid, run_shared, fo_partial, sg, d_buf, wts, ids, n_used, out0, out1);
    uint2 my_pk{};
    float my_sc = 0.0f;
    sym_tp3_i8g256_pack_write(out0, out1, dst_my, nullptr, tid, my_pk, my_sc);
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
    __syncthreads();

    float4 m0, m1, a0, a1, b0, b1;
    sym_tp3_i8g256_unpack_f4x2(my_pk, my_sc, m0, m1);
    sym_tp3_i8g256_read_f4x2(src_a, tid, a0, a1);
    sym_tp3_i8g256_read_f4x2(src_b, tid, b0, b1);

    float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
    sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
    sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_residual_and_prep<G>(
        tot0, tot1, r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        s_red_f, s_wrms, s_wmax, s_wsum, s_gw, row, rows, tid, eps);

    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
}

// ============================================================================
// 5. 2-Bank Split-Phase Ping-Pong Kernels (Non-blocking Push + WaitReduce)
//    Zero deadlock by construction; Bank 0 and Bank 1 carry fully disjoint
//    mailboxes, flags, push_seq, and wait_seq counters (100% hipGraph safe).
// ============================================================================

// 5A-FP16: Non-blocking Push Attn AR (0 spin, returns immediately after releasing per-row flag).
__global__ void __launch_bounds__(256, 4)
sym_tp3_push_attn_ar_fp16_kernel(const float* __restrict__ block_out,
                                 uint32_t* __restrict__ my_tx0,
                                 uint32_t* __restrict__ my_tx1,
                                 uint32_t* __restrict__ my_local0,
                                 uint32_t* __restrict__ my_local1,
                                 volatile uint32_t* my_flag0,
                                 volatile uint32_t* my_flag1,
                                 uint32_t* __restrict__ push_seq,
                                 uint32_t* __restrict__ push_done_cnt,
                                 int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*push_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_tx = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ dst_loc = reinterpret_cast<uint4*>(slot ? my_local1 : my_local0);
    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);

    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const uint4 pk = sym_tp3_pack_f4x2_to_h8(bo4[idx8 * 2u], bo4[idx8 * 2u + 1u]);
    dst_tx[idx8] = pk;
    if (dst_loc) dst_loc[idx8] = pk;
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + size_t(row) * size_t(kSymTp3FlagStride), seq);
        sym_tp3_advance_seq_last_cta(push_seq, push_done_cnt, seq, uint32_t(rows));
    }
}

// 5A-i8g256: Non-blocking Push Attn AR (i8g256 wire).
__global__ void __launch_bounds__(256, 4)
sym_tp3_push_attn_ar_i8g256_kernel(const float* __restrict__ block_out,
                                   uint32_t* __restrict__ my_tx0,
                                   uint32_t* __restrict__ my_tx1,
                                   uint32_t* __restrict__ my_local0,
                                   uint32_t* __restrict__ my_local1,
                                   volatile uint32_t* my_flag0,
                                   volatile uint32_t* my_flag1,
                                   uint32_t* __restrict__ push_seq,
                                   uint32_t* __restrict__ push_done_cnt,
                                   int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*push_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    const size_t row_off = size_t(row) * kSymTp3I8RowStrideU32;
    uint32_t* __restrict__ dst_tx = (slot ? my_tx1 : my_tx0) + row_off;
    uint32_t* __restrict__ dst_loc = (slot ? my_local1 : my_local0);
    if (dst_loc) dst_loc += row_off;

    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    uint2 pk{};
    float sc = 0.0f;
    sym_tp3_i8g256_pack_write(bo4[idx8 * 2u], bo4[idx8 * 2u + 1u], dst_tx, dst_loc, tid, pk, sc);
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + size_t(row) * size_t(kSymTp3FlagStride), seq);
        sym_tp3_advance_seq_last_cta(push_seq, push_done_cnt, seq, uint32_t(rows));
    }
}

// 5B-FP16: Non-blocking Push MoE Combine AR (skips ids<0 and !run_shared).
__global__ void __launch_bounds__(256, 4)
sym_tp3_push_moe_combine_ar_fp16_kernel(int run_shared,
                                        const float* __restrict__ fo_partial,
                                        const float* __restrict__ sg,
                                        const float* __restrict__ d_buf,
                                        const float* __restrict__ wts,
                                        const int32_t* __restrict__ ids,
                                        uint32_t* __restrict__ my_tx0,
                                        uint32_t* __restrict__ my_tx1,
                                        uint32_t* __restrict__ my_local0,
                                        uint32_t* __restrict__ my_local1,
                                        volatile uint32_t* my_flag0,
                                        volatile uint32_t* my_flag1,
                                        uint32_t* __restrict__ push_seq,
                                        uint32_t* __restrict__ push_done_cnt,
                                        int n_used, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*push_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_tx = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ dst_loc = reinterpret_cast<uint4*>(slot ? my_local1 : my_local0);

    float4 out0, out1;
    sym_tp3_moe_combine_local_f4x2(row, tid, run_shared, fo_partial, sg, d_buf, wts, ids, n_used, out0, out1);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const uint4 pk = sym_tp3_pack_f4x2_to_h8(out0, out1);
    dst_tx[idx8] = pk;
    if (dst_loc) dst_loc[idx8] = pk;
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + size_t(row) * size_t(kSymTp3FlagStride), seq);
        sym_tp3_advance_seq_last_cta(push_seq, push_done_cnt, seq, uint32_t(rows));
    }
}

// 5B-i8g256: Non-blocking Push MoE Combine AR (i8g256 wire).
__global__ void __launch_bounds__(256, 4)
sym_tp3_push_moe_combine_ar_i8g256_kernel(int run_shared,
                                          const float* __restrict__ fo_partial,
                                          const float* __restrict__ sg,
                                          const float* __restrict__ d_buf,
                                          const float* __restrict__ wts,
                                          const int32_t* __restrict__ ids,
                                          uint32_t* __restrict__ my_tx0,
                                          uint32_t* __restrict__ my_tx1,
                                          uint32_t* __restrict__ my_local0,
                                          uint32_t* __restrict__ my_local1,
                                          volatile uint32_t* my_flag0,
                                          volatile uint32_t* my_flag1,
                                          uint32_t* __restrict__ push_seq,
                                          uint32_t* __restrict__ push_done_cnt,
                                          int n_used, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*push_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    const size_t row_off = size_t(row) * kSymTp3I8RowStrideU32;
    uint32_t* __restrict__ dst_tx = (slot ? my_tx1 : my_tx0) + row_off;
    uint32_t* __restrict__ dst_loc = (slot ? my_local1 : my_local0);
    if (dst_loc) dst_loc += row_off;

    float4 out0, out1;
    sym_tp3_moe_combine_local_f4x2(row, tid, run_shared, fo_partial, sg, d_buf, wts, ids, n_used, out0, out1);
    uint2 pk{};
    float sc = 0.0f;
    sym_tp3_i8g256_pack_write(out0, out1, dst_tx, dst_loc, tid, pk, sc);
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + size_t(row) * size_t(kSymTp3FlagStride), seq);
        sym_tp3_advance_seq_last_cta(push_seq, push_done_cnt, seq, uint32_t(rows));
    }
}

// 5C-FP16: Split-Phase WaitReduce -> Inplace buf (strict (v0+v1)+v2).
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_inplace_fp16_kernel(float* __restrict__ buf,
                                        const uint32_t* __restrict__ src0_s0,
                                        const uint32_t* __restrict__ src0_s1,
                                        const uint32_t* __restrict__ src1_s0,
                                        const uint32_t* __restrict__ src1_s1,
                                        const uint32_t* __restrict__ src2_s0,
                                        const uint32_t* __restrict__ src2_s1,
                                        volatile uint32_t* pflag_a0,
                                        volatile uint32_t* pflag_a1,
                                        volatile uint32_t* pflag_b0,
                                        volatile uint32_t* pflag_b1,
                                        uint32_t* __restrict__ wait_seq,
                                        uint32_t* __restrict__ wait_done_cnt,
                                        int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*wait_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_wait_flag_backoff((slot ? pflag_a1 : pflag_a0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_b1 : pflag_b0) + f_off, seq);
    }
    __syncthreads();

    const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(slot ? src0_s1 : src0_s0);
    const uint4* __restrict__ s1 = reinterpret_cast<const uint4*>(slot ? src1_s1 : src1_s0);
    const uint4* __restrict__ s2 = reinterpret_cast<const uint4*>(slot ? src2_s1 : src2_s0);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);

    float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1;
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s0 + idx8), v0_0, v0_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s1 + idx8), v1_0, v1_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s2 + idx8), v2_0, v2_1);

    float4* __restrict__ io = reinterpret_cast<float4*>(buf);
    io[idx8 * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    io[idx8 * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(wait_seq, wait_done_cnt, seq, uint32_t(rows));
}

// 5C-i8g256: Split-Phase WaitReduce -> Inplace buf (i8g256, strict (v0+v1)+v2).
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_inplace_i8g256_kernel(float* __restrict__ buf,
                                          const uint32_t* __restrict__ src0_s0,
                                          const uint32_t* __restrict__ src0_s1,
                                          const uint32_t* __restrict__ src1_s0,
                                          const uint32_t* __restrict__ src1_s1,
                                          const uint32_t* __restrict__ src2_s0,
                                          const uint32_t* __restrict__ src2_s1,
                                          volatile uint32_t* pflag_a0,
                                          volatile uint32_t* pflag_a1,
                                          volatile uint32_t* pflag_b0,
                                          volatile uint32_t* pflag_b1,
                                          uint32_t* __restrict__ wait_seq,
                                          uint32_t* __restrict__ wait_done_cnt,
                                          int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*wait_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_wait_flag_backoff((slot ? pflag_a1 : pflag_a0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_b1 : pflag_b0) + f_off, seq);
    }
    __syncthreads();

    const size_t row_off = size_t(row) * kSymTp3I8RowStrideU32;
    const uint32_t* __restrict__ s0 = (slot ? src0_s1 : src0_s0) + row_off;
    const uint32_t* __restrict__ s1 = (slot ? src1_s1 : src1_s0) + row_off;
    const uint32_t* __restrict__ s2 = (slot ? src2_s1 : src2_s0) + row_off;

    float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1;
    sym_tp3_i8g256_read_f4x2(s0, tid, v0_0, v0_1);
    sym_tp3_i8g256_read_f4x2(s1, tid, v1_0, v1_1);
    sym_tp3_i8g256_read_f4x2(s2, tid, v2_0, v2_1);

    float4* __restrict__ io = reinterpret_cast<float4*>(buf);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    io[idx8 * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    io[idx8 * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(wait_seq, wait_done_cnt, seq, uint32_t(rows));
}

// 5D-FP16: Split-Phase WaitReduce -> GR Residual Write [+ tap_out].
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_gr_write_fp16_kernel(float* __restrict__ r_io,
                                         const float* __restrict__ inject,
                                         float* __restrict__ tap_out,
                                         int64_t tap_stride,
                                         const uint32_t* __restrict__ src0_s0,
                                         const uint32_t* __restrict__ src0_s1,
                                         const uint32_t* __restrict__ src1_s0,
                                         const uint32_t* __restrict__ src1_s1,
                                         const uint32_t* __restrict__ src2_s0,
                                         const uint32_t* __restrict__ src2_s1,
                                         volatile uint32_t* pflag_a0,
                                         volatile uint32_t* pflag_a1,
                                         volatile uint32_t* pflag_b0,
                                         volatile uint32_t* pflag_b1,
                                         uint32_t* __restrict__ wait_seq,
                                         uint32_t* __restrict__ wait_done_cnt,
                                         int hc, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*wait_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_wait_flag_backoff((slot ? pflag_a1 : pflag_a0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_b1 : pflag_b0) + f_off, seq);
    }
    __syncthreads();

    const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(slot ? src0_s1 : src0_s0);
    const uint4* __restrict__ s1 = reinterpret_cast<const uint4*>(slot ? src1_s1 : src1_s0);
    const uint4* __restrict__ s2 = reinterpret_cast<const uint4*>(slot ? src2_s1 : src2_s0);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);

    float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1;
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s0 + idx8), v0_0, v0_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s1 + idx8), v1_0, v1_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s2 + idx8), v2_0, v2_1);

    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_write_only(tot0, tot1, r_io, inject, tap_out, tap_stride, hc, row, tid);
    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(wait_seq, wait_done_cnt, seq, uint32_t(rows));
}

// 5D-i8g256: Split-Phase WaitReduce -> GR Residual Write [+ tap_out] (i8g256).
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_gr_write_i8g256_kernel(float* __restrict__ r_io,
                                           const float* __restrict__ inject,
                                           float* __restrict__ tap_out,
                                           int64_t tap_stride,
                                           const uint32_t* __restrict__ src0_s0,
                                           const uint32_t* __restrict__ src0_s1,
                                           const uint32_t* __restrict__ src1_s0,
                                           const uint32_t* __restrict__ src1_s1,
                                           const uint32_t* __restrict__ src2_s0,
                                           const uint32_t* __restrict__ src2_s1,
                                           volatile uint32_t* pflag_a0,
                                           volatile uint32_t* pflag_a1,
                                           volatile uint32_t* pflag_b0,
                                           volatile uint32_t* pflag_b1,
                                           uint32_t* __restrict__ wait_seq,
                                           uint32_t* __restrict__ wait_done_cnt,
                                           int hc, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*wait_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_wait_flag_backoff((slot ? pflag_a1 : pflag_a0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_b1 : pflag_b0) + f_off, seq);
    }
    __syncthreads();

    const size_t row_off = size_t(row) * kSymTp3I8RowStrideU32;
    const uint32_t* __restrict__ s0 = (slot ? src0_s1 : src0_s0) + row_off;
    const uint32_t* __restrict__ s1 = (slot ? src1_s1 : src1_s0) + row_off;
    const uint32_t* __restrict__ s2 = (slot ? src2_s1 : src2_s0) + row_off;

    float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1;
    sym_tp3_i8g256_read_f4x2(s0, tid, v0_0, v0_1);
    sym_tp3_i8g256_read_f4x2(s1, tid, v1_0, v1_1);
    sym_tp3_i8g256_read_f4x2(s2, tid, v2_0, v2_1);

    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_write_only(tot0, tot1, r_io, inject, tap_out, tap_stride, hc, row, tid);
    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(wait_seq, wait_done_cnt, seq, uint32_t(rows));
}

// 5E-FP16: Split-Phase WaitReduce -> GR Residual Update + 4-Stream GR-Prep (shared by Attn & MoE).
template <int G>
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_gr_prep_fp16_kernel(float* __restrict__ r_io,
                                        const float* __restrict__ inject,
                                        const float* __restrict__ w_norm,
                                        float* __restrict__ gr_xn,
                                        uint32_t* __restrict__ seg_u32,
                                        float* __restrict__ seg_sc,
                                        float* __restrict__ seg_gsum,
                                        int32_t* __restrict__ seg_xsum,
                                        const uint32_t* __restrict__ src0_s0,
                                        const uint32_t* __restrict__ src0_s1,
                                        const uint32_t* __restrict__ src1_s0,
                                        const uint32_t* __restrict__ src1_s1,
                                        const uint32_t* __restrict__ src2_s0,
                                        const uint32_t* __restrict__ src2_s1,
                                        volatile uint32_t* pflag_a0,
                                        volatile uint32_t* pflag_a1,
                                        volatile uint32_t* pflag_b0,
                                        volatile uint32_t* pflag_b1,
                                        uint32_t* __restrict__ wait_seq,
                                        uint32_t* __restrict__ wait_done_cnt,
                                        int rows, float eps) {
    static_assert(G == 64 || G == 128);
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ float s_gw[4];

    const uint32_t seq = (*wait_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_wait_flag_backoff((slot ? pflag_a1 : pflag_a0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_b1 : pflag_b0) + f_off, seq);
    }
    __syncthreads();

    const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(slot ? src0_s1 : src0_s0);
    const uint4* __restrict__ s1 = reinterpret_cast<const uint4*>(slot ? src1_s1 : src1_s0);
    const uint4* __restrict__ s2 = reinterpret_cast<const uint4*>(slot ? src2_s1 : src2_s0);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);

    float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1;
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s0 + idx8), v0_0, v0_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s1 + idx8), v1_0, v1_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s2 + idx8), v2_0, v2_1);

    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_residual_and_prep<G>(
        tot0, tot1, r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        s_red_f, s_wrms, s_wmax, s_wsum, s_gw, row, rows, tid, eps);

    if (tid == 0) sym_tp3_advance_seq_last_cta(wait_seq, wait_done_cnt, seq, uint32_t(rows));
}

// 5E-i8g256: Split-Phase WaitReduce -> GR Residual Update + 4-Stream GR-Prep (i8g256).
template <int G>
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_gr_prep_i8g256_kernel(float* __restrict__ r_io,
                                          const float* __restrict__ inject,
                                          const float* __restrict__ w_norm,
                                          float* __restrict__ gr_xn,
                                          uint32_t* __restrict__ seg_u32,
                                          float* __restrict__ seg_sc,
                                          float* __restrict__ seg_gsum,
                                          int32_t* __restrict__ seg_xsum,
                                          const uint32_t* __restrict__ src0_s0,
                                          const uint32_t* __restrict__ src0_s1,
                                          const uint32_t* __restrict__ src1_s0,
                                          const uint32_t* __restrict__ src1_s1,
                                          const uint32_t* __restrict__ src2_s0,
                                          const uint32_t* __restrict__ src2_s1,
                                          volatile uint32_t* pflag_a0,
                                          volatile uint32_t* pflag_a1,
                                          volatile uint32_t* pflag_b0,
                                          volatile uint32_t* pflag_b1,
                                          uint32_t* __restrict__ wait_seq,
                                          uint32_t* __restrict__ wait_done_cnt,
                                          int rows, float eps) {
    static_assert(G == 64 || G == 128);
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ float s_gw[4];

    const uint32_t seq = (*wait_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_wait_flag_backoff((slot ? pflag_a1 : pflag_a0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_b1 : pflag_b0) + f_off, seq);
    }
    __syncthreads();

    const size_t row_off = size_t(row) * kSymTp3I8RowStrideU32;
    const uint32_t* __restrict__ s0 = (slot ? src0_s1 : src0_s0) + row_off;
    const uint32_t* __restrict__ s1 = (slot ? src1_s1 : src1_s0) + row_off;
    const uint32_t* __restrict__ s2 = (slot ? src2_s1 : src2_s0) + row_off;

    float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1;
    sym_tp3_i8g256_read_f4x2(s0, tid, v0_0, v0_1);
    sym_tp3_i8g256_read_f4x2(s1, tid, v1_0, v1_1);
    sym_tp3_i8g256_read_f4x2(s2, tid, v2_0, v2_1);

    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_residual_and_prep<G>(
        tot0, tot1, r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        s_red_f, s_wrms, s_wmax, s_wsum, s_gw, row, rows, tid, eps);

    if (tid == 0) sym_tp3_advance_seq_last_cta(wait_seq, wait_done_cnt, seq, uint32_t(rows));
}

// ============================================================================
// 6. 3-Way LM-Head Partial Argmax Merge (tie -> smallest global_tok) & Mod-3 Filter
// ============================================================================

__device__ __forceinline__ void sym_tp3_load_lm_partial(
    const SymTp3LmPartial* ptr, float& out_max, int32_t& out_tok, float& out_sum) {
    const uint4 u = sym_tp3_ld_vol_u4(ptr);
    __builtin_memcpy(&out_max, &u.x, sizeof(out_max));
    __builtin_memcpy(&out_tok, &u.y, sizeof(out_tok));
    __builtin_memcpy(&out_sum, &u.z, sizeof(out_sum));
}

__global__ void __launch_bounds__(256, 4)
sym_tp3_lmhead_reduce_merge_perrow_kernel(const float* __restrict__ d_bmax,
                                          const int32_t* __restrict__ d_bidx,
                                          const float* __restrict__ d_bsum,
                                          int num_blocks,
                                          int rows,
                                          int rank,
                                          int local_draft,
                                          int draft_start,
                                          int tail_start,
                                          SymTp3LmPartial* __restrict__ my_tx0,
                                          SymTp3LmPartial* __restrict__ my_tx1,
                                          const SymTp3LmPartial* __restrict__ src0_s0,
                                          const SymTp3LmPartial* __restrict__ src0_s1,
                                          const SymTp3LmPartial* __restrict__ src1_s0,
                                          const SymTp3LmPartial* __restrict__ src1_s1,
                                          const SymTp3LmPartial* __restrict__ src2_s0,
                                          const SymTp3LmPartial* __restrict__ src2_s1,
                                          volatile uint32_t* my_flag0,
                                          volatile uint32_t* my_flag1,
                                          volatile uint32_t* pflag_a0,
                                          volatile uint32_t* pflag_a1,
                                          volatile uint32_t* pflag_b0,
                                          volatile uint32_t* pflag_b1,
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
            const int32_t gb = (lb < local_draft) ? (draft_start + lb) : (tail_start + (lb - local_draft));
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
        const SymTp3LmPartial mine{fm, fi, fs, 0u};
        SymTp3LmPartial* __restrict__ dst_my = slot ? my_tx1 : my_tx0;
        dst_my[r] = mine;
        __threadfence_system();
        const size_t f_off = size_t(r) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_a1 : pflag_a0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_b1 : pflag_b0) + f_off, seq);

        if (out_likeliest) {
            const SymTp3LmPartial* p0_ptr = (slot ? src0_s1 : src0_s0) + r;
            const SymTp3LmPartial* p1_ptr = (slot ? src1_s1 : src1_s0) + r;
            const SymTp3LmPartial* p2_ptr = (slot ? src2_s1 : src2_s0) + r;
            float m0, s0, m1, s1, m2, s2;
            int32_t i0, i1, i2;
            if (rank == 0) {
                m0 = mine.max_val; i0 = mine.global_tok; s0 = mine.sum_exp;
                sym_tp3_load_lm_partial(p1_ptr, m1, i1, s1);
                sym_tp3_load_lm_partial(p2_ptr, m2, i2, s2);
            } else if (rank == 1) {
                sym_tp3_load_lm_partial(p0_ptr, m0, i0, s0);
                m1 = mine.max_val; i1 = mine.global_tok; s1 = mine.sum_exp;
                sym_tp3_load_lm_partial(p2_ptr, m2, i2, s2);
            } else {
                sym_tp3_load_lm_partial(p0_ptr, m0, i0, s0);
                sym_tp3_load_lm_partial(p1_ptr, m1, i1, s1);
                m2 = mine.max_val; i2 = mine.global_tok; s2 = mine.sum_exp;
            }
            const float mx = fmaxf(fmaxf(m0, m1), m2);
            const float e0 = (s0 > 0.0f) ? (s0 * __expf(m0 - mx)) : 0.0f;
            const float e1 = (s1 > 0.0f) ? (s1 * __expf(m1 - mx)) : 0.0f;
            const float e2 = (s2 > 0.0f) ? (s2 * __expf(m2 - mx)) : 0.0f;
            const float s_tot = sym_tp3_sum3_exact(e0, e1, e2);

            float bm_f = m0;
            int32_t bi_f = i0;
            if (m1 > bm_f || (m1 == bm_f && i1 < bi_f)) { bm_f = m1; bi_f = i1; }
            if (m2 > bm_f || (m2 == bm_f && i2 < bi_f)) { bm_f = m2; bi_f = i2; }
            out_likeliest[r].token = bi_f;
            out_likeliest[r].prob = (s_tot > 0.0f) ? (1.0f / s_tot) : 0.0f;
        }
        sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
    }
}

__global__ void __launch_bounds__(256, 4)
sym_tp3_filter_experts_mod3_kernel(int32_t* __restrict__ ids,
                                   float* __restrict__ wts,
                                   int total,
                                   int target_rem) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= total) return;
    const int32_t eid = ids[i];
    if (eid < 0 || (eid % 3) != target_rem) {
        ids[i] = -1;
        wts[i] = 0.0f;
    }
}

} // namespace

// ============================================================================
// 7. Public Host API Implementation
// ============================================================================

bool sym_tp3_enabled_by_env() noexcept {
    static const bool on = sym_tp3_parse_rocm_env_value(std::getenv("HERD_ROCM_SYM_TP3"));
    return on;
}

int sym_tp3_ar_fmt_mode() noexcept {
    static const int mode = sym_tp3_parse_rocm_ar_fmt_env_value(std::getenv("HERD_ROCM_SYM_TP3_AR_FMT"));
    return mode;
}

bool sym_tp3_pingpong_enabled_by_env() noexcept {
    static const bool on = sym_tp3_parse_rocm_pingpong_env_value(std::getenv("HERD_ROCM_SYM_TP3_PINGPONG"));
    return on;
}

bool sym_tp3_is_ready() noexcept {
    return tp3_rt().ready.load(std::memory_order_acquire);
}

void sym_tp3_cleanup_all() noexcept {
    SymTp3Runtime& rt = tp3_rt();
    std::lock_guard<std::mutex> lk(rt.mu);
    rt.ready.store(false, std::memory_order_release);
    rt.pool.stop_and_join();
    sym_tp3_free_all_locked(rt);
}

bool sym_tp3_init_runtime() noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (rt.ready.load(std::memory_order_acquire)) return true;

    std::lock_guard<std::mutex> lk(rt.mu);
    if (rt.ready.load(std::memory_order_relaxed)) return true;

    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < kSymTp3World) {
        (void)hipGetLastError();
        std::fprintf(stderr, "[herd-sym-tp3] requires >= 3 ROCm GPUs, found %d\n", count);
        return false;
    }

    int prev_dev = 0;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
    bool ok = true;

    for (int src = 0; src < kSymTp3World && ok; ++src) {
        for (int b = 0; b < kSymTp3Banks && ok; ++b) {
            for (int s = 0; s < kSymTp3Slots && ok; ++s) {
                void* devs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.tx_buf_h[src][b][s], devs, kSymTp3DecodeSlotU32 * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) rt.tx_buf_d[v][src][b][s] = static_cast<uint32_t*>(devs[v]);
                }
                if (ok) {
                    void* fdevs[kSymTp3World] = {};
                    ok = sym_tp3_alloc_coherent_all3(rt.tx_flag_h[src][b][s], fdevs,
                                                     kSymTp3FlagElemsPerSlot * sizeof(uint32_t));
                    if (ok) {
                        for (int v = 0; v < kSymTp3World; ++v) {
                            rt.tx_flag_d[v][src][b][s] = static_cast<uint32_t*>(fdevs[v]);
                        }
                    }
                }
                if (ok) {
                    void* lp = nullptr;
                    ok = sym_tp3_alloc_dev_zero(src, &lp, kSymTp3DecodeSlotU32 * sizeof(uint32_t));
                    if (ok) rt.local_buf_d[src][b][s] = static_cast<uint32_t*>(lp);
                }
            }
            if (ok) {
                void* p = nullptr;
                ok = sym_tp3_alloc_dev_zero(src, &p, sizeof(uint32_t));
                if (ok) rt.push_seq_d[src][b] = static_cast<uint32_t*>(p);
            }
            if (ok) {
                void* p = nullptr;
                ok = sym_tp3_alloc_dev_zero(src, &p, sizeof(uint32_t));
                if (ok) rt.push_done_d[src][b] = static_cast<uint32_t*>(p);
            }
            if (ok) {
                void* p = nullptr;
                ok = sym_tp3_alloc_dev_zero(src, &p, sizeof(uint32_t));
                if (ok) rt.wait_seq_d[src][b] = static_cast<uint32_t*>(p);
            }
            if (ok) {
                void* p = nullptr;
                ok = sym_tp3_alloc_dev_zero(src, &p, sizeof(uint32_t));
                if (ok) rt.wait_done_d[src][b] = static_cast<uint32_t*>(p);
            }
        }
        for (int s = 0; s < kSymTp3Slots && ok; ++s) {
            void* devs[kSymTp3World] = {};
            ok = sym_tp3_alloc_coherent_all3(rt.sync_buf_h[src][s], devs, kSymTp3DecodeSlotU32 * sizeof(uint32_t));
            if (ok) {
                for (int v = 0; v < kSymTp3World; ++v) rt.sync_buf_d[v][src][s] = static_cast<uint32_t*>(devs[v]);
            }
            if (ok) {
                void* fdevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.sync_flag_h[src][s], fdevs,
                                                 kSymTp3FlagElemsPerSlot * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) rt.sync_flag_d[v][src][s] = static_cast<uint32_t*>(fdevs[v]);
                }
            }
            if (ok) {
                void* pdevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.prefill_buf_h[src][s], pdevs,
                                                 kSymTp3PrefillSlotU32 * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) rt.prefill_buf_d[v][src][s] = static_cast<uint32_t*>(pdevs[v]);
                }
            }
            if (ok) {
                void* pfdevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.prefill_flag_h[src][s], pfdevs,
                                                 kSymTp3FlagElemsPerSlot * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) {
                        rt.prefill_flag_d[v][src][s] = static_cast<uint32_t*>(pfdevs[v]);
                    }
                }
            }
            if (ok) {
                void* ldevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.lm_buf_h[src][s], ldevs,
                                                 size_t(kSymTp3LmMaxRows) * sizeof(SymTp3LmPartial));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) {
                        rt.lm_buf_d[v][src][s] = static_cast<SymTp3LmPartial*>(ldevs[v]);
                    }
                }
            }
            if (ok) {
                void* lfdevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.lm_flag_h[src][s], lfdevs,
                                                 kSymTp3LmFlagElemsPerSlot * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) rt.lm_flag_d[v][src][s] = static_cast<uint32_t*>(lfdevs[v]);
                }
            }
        }
        auto alloc_pair = [&](uint32_t*& sq, uint32_t*& dn) {
            if (!ok) return;
            void* p0 = nullptr;
            void* p1 = nullptr;
            ok = sym_tp3_alloc_dev_zero(src, &p0, sizeof(uint32_t)) &&
                 sym_tp3_alloc_dev_zero(src, &p1, sizeof(uint32_t));
            if (ok) {
                sq = static_cast<uint32_t*>(p0);
                dn = static_cast<uint32_t*>(p1);
            } else {
                if (p0) { (void)hipSetDevice(src); (void)hipFree(p0); }
                if (p1) { (void)hipSetDevice(src); (void)hipFree(p1); }
            }
        };
        alloc_pair(rt.sync_seq_d[src], rt.sync_done_d[src]);
        alloc_pair(rt.prefill_seq_d[src], rt.prefill_done_d[src]);
        alloc_pair(rt.lm_seq_d[src], rt.lm_done_d[src]);
    }

    if (!ok) {
        sym_tp3_free_all_locked(rt);
        if (have_prev) (void)hipSetDevice(prev_dev);
        std::fprintf(stderr, "[herd-sym-tp3] failed allocating Coherent-Host 3-GPU mailboxes\n");
        return false;
    }

    if (!rt.atexit_registered) {
        std::atexit(sym_tp3_cleanup_all);
        rt.atexit_registered = true;
    }
    rt.pool.ensure_started();
    rt.ready.store(true, std::memory_order_release);
    if (have_prev) (void)hipSetDevice(prev_dev);
    std::fprintf(stderr,
                 "[herd-sym-tp3] ROCm 3-GPU Coherent-Host Direct All-to-All ready "
                 "(fmt=%s, pingpong=%d, 0-ULP (v0+v1)+v2)\n",
                 sym_tp3_ar_fmt_mode() == 1 ? "i8g256" : "fp16",
                 sym_tp3_pingpong_enabled_by_env() ? 1 : 0);
    return true;
}

void sym_tp3_register_engine(const SymTp3EngineInfo& info) noexcept {
    SymTp3Registry& reg = tp3_reg();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (int i = 0; i < SymTp3Registry::kMax; ++i) {
        if (reg.used[i] && reg.entries[i].engine == info.engine) {
            reg.entries[i] = info;
            return;
        }
    }
    for (int i = 0; i < SymTp3Registry::kMax; ++i) {
        if (!reg.used[i]) {
            reg.entries[i] = info;
            reg.used[i] = true;
            return;
        }
    }
}

void sym_tp3_unregister_engine(const void* engine) noexcept {
    if (!engine) return;
    SymTp3Registry& reg = tp3_reg();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (int i = 0; i < SymTp3Registry::kMax; ++i) {
        if (reg.used[i] && reg.entries[i].engine == engine) {
            reg.used[i] = false;
            reg.entries[i] = {};
        }
    }
}

const SymTp3EngineInfo* sym_tp3_lookup_engine(const void* engine) noexcept {
    if (!engine) return nullptr;
    SymTp3Registry& reg = tp3_reg();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (int i = 0; i < SymTp3Registry::kMax; ++i) {
        if (reg.used[i] && reg.entries[i].engine == engine) return &reg.entries[i];
    }
    return nullptr;
}

const SymTp3EngineInfo* sym_tp3_lookup_stream(const void* stream) noexcept {
    if (!stream) return nullptr;
    SymTp3Registry& reg = tp3_reg();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (int i = 0; i < SymTp3Registry::kMax; ++i) {
        if (reg.used[i] && reg.entries[i].stream == stream) return &reg.entries[i];
    }
    return nullptr;
}

void sym_tp3_run_parallel_3(std::function<void()> fn0,
                            std::function<void()> fn1,
                            std::function<void()> fn2) {
    tp3_rt().pool.run_parallel_3(std::move(fn0), std::move(fn1), std::move(fn2));
}

bool sym_tp3_allreduce_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (!buf || !stream || rows < 1 || rows > kSymTp3PrefillMaxRows || dim != kSymTp3MaxDim) return false;
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (rows <= kSymTp3MaxRows) {
        if (sym_tp3_ar_fmt_mode() == 1) {
            sym_tp3_allreduce_perrow_i8g256_kernel<<<unsigned(rows), 256u, 0, st>>>(
                rank, buf,
                rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
                rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
                rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
                rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
                rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
                rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
                rt.sync_seq_d[rank], rt.sync_done_d[rank], rows);
        } else {
            sym_tp3_allreduce_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
                rank, buf,
                rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
                rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
                rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
                rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
                rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
                rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
                rt.sync_seq_d[rank], rt.sync_done_d[rank], rows);
        }
        return hipGetLastError() == hipSuccess;
    }

    const int n_vec8 = rows * (dim >> 3);
    sym_tp3_allreduce_bulk_fp16_kernel<<<16u, 256u, 0, st>>>(
        rank, buf,
        rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
        rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
        rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
        rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
        rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
        rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
        rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8);
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_allreduce_gr_prep(int rank,
                               float* r_io,
                               const float* block_out,
                               const float* prev_inj,
                               const float* w_norm,
                               float* gr_xn,
                               uint32_t* seg_u32,
                               float* seg_sc,
                               float* seg_gsum,
                               int32_t* seg_xsum,
                               int group_size,
                               int rows,
                               float eps,
                               void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (!r_io || !block_out || !prev_inj || !w_norm || !gr_xn || !seg_u32 || !seg_sc || !seg_gsum || !seg_xsum ||
        !stream || rows < 1 || rows > kSymTp3MaxRows || (group_size != 64 && group_size != 128)) {
        return false;
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const bool use_i8 = (sym_tp3_ar_fmt_mode() == 1);

    if (use_i8) {
        if (group_size == 64) {
            sym_tp3_allreduce_perrow_i8g256_gr_prep_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
                rank, r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
                rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
                rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
                rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
                rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
                rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
                rt.sync_seq_d[rank], rt.sync_done_d[rank], rows, eps);
        } else {
            sym_tp3_allreduce_perrow_i8g256_gr_prep_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
                rank, r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
                rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
                rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
                rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
                rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
                rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
                rt.sync_seq_d[rank], rt.sync_done_d[rank], rows, eps);
        }
    } else {
        if (group_size == 64) {
            sym_tp3_allreduce_perrow_fp16_gr_prep_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
                rank, r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
                rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
                rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
                rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
                rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
                rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
                rt.sync_seq_d[rank], rt.sync_done_d[rank], rows, eps);
        } else {
            sym_tp3_allreduce_perrow_fp16_gr_prep_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
                rank, r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
                rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
                rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
                rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
                rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
                rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
                rt.sync_seq_d[rank], rt.sync_done_d[rank], rows, eps);
        }
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_moe_combine_allreduce_gr_write(int rank,
                                            bool run_shared,
                                            float* r_io,
                                            const float* fo_partial,
                                            const float* sg,
                                            const float* d_buf,
                                            const float* wts,
                                            const int32_t* ids,
                                            const float* inject,
                                            float* tap_out,
                                            int64_t tap_stride,
                                            int n_embd,
                                            int n_used,
                                            int hc,
                                            int rows,
                                            void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (!r_io || !d_buf || !wts || !ids || !inject || !stream ||
        n_embd != kSymTp3MaxDim || n_used < 1 || hc < 1 || rows < 1 || rows > kSymTp3MaxRows) {
        return false;
    }
    if (run_shared && (!fo_partial || !sg)) return false;
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (sym_tp3_ar_fmt_mode() == 1) {
        sym_tp3_moe_combine_ar_gr_write_perrow_i8g256_kernel<<<unsigned(rows), 256u, 0, st>>>(
            rank, run_shared ? 1 : 0, r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
            rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
            rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
            rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
            rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
            rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
            rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
            rt.sync_seq_d[rank], rt.sync_done_d[rank], n_used, hc, rows);
    } else {
        sym_tp3_moe_combine_ar_gr_write_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
            rank, run_shared ? 1 : 0, r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
            rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
            rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
            rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
            rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
            rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
            rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
            rt.sync_seq_d[rank], rt.sync_done_d[rank], n_used, hc, rows);
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_moe_combine_allreduce_gr_prep(int rank,
                                           bool run_shared,
                                           float* r_io,
                                           const float* fo_partial,
                                           const float* sg,
                                           const float* d_buf,
                                           const float* wts,
                                           const int32_t* ids,
                                           const float* inject,
                                           const float* w_norm,
                                           float* gr_xn,
                                           uint32_t* seg_u32,
                                           float* seg_sc,
                                           float* seg_gsum,
                                           int32_t* seg_xsum,
                                           int group_size,
                                           int n_used,
                                           int rows,
                                           float eps,
                                           void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (!r_io || !d_buf || !wts || !ids || !inject || !w_norm || !gr_xn || !seg_u32 || !seg_sc ||
        !seg_gsum || !seg_xsum || !stream || n_used < 1 || rows < 1 || rows > kSymTp3MaxRows ||
        (group_size != 64 && group_size != 128)) {
        return false;
    }
    if (run_shared && (!fo_partial || !sg)) return false;
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const bool use_i8 = (sym_tp3_ar_fmt_mode() == 1);

    if (use_i8) {
        if (group_size == 64) {
            sym_tp3_moe_combine_ar_gr_write_perrow_i8g256_gr_prep_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
                rank, run_shared ? 1 : 0, r_io, fo_partial, sg, d_buf, wts, ids, inject,
                w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
                rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
                rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
                rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
                rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
                rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
                rt.sync_seq_d[rank], rt.sync_done_d[rank], n_used, rows, eps);
        } else {
            sym_tp3_moe_combine_ar_gr_write_perrow_i8g256_gr_prep_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
                rank, run_shared ? 1 : 0, r_io, fo_partial, sg, d_buf, wts, ids, inject,
                w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
                rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
                rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
                rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
                rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
                rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
                rt.sync_seq_d[rank], rt.sync_done_d[rank], n_used, rows, eps);
        }
    } else {
        if (group_size == 64) {
            sym_tp3_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
                rank, run_shared ? 1 : 0, r_io, fo_partial, sg, d_buf, wts, ids, inject,
                w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
                rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
                rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
                rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
                rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
                rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
                rt.sync_seq_d[rank], rt.sync_done_d[rank], n_used, rows, eps);
        } else {
            sym_tp3_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
                rank, run_shared ? 1 : 0, r_io, fo_partial, sg, d_buf, wts, ids, inject,
                w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
                rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
                rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
                rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
                rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
                rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
                rt.sync_seq_d[rank], rt.sync_done_d[rank], n_used, rows, eps);
        }
    }
    return hipGetLastError() == hipSuccess;
}

// ============================================================================
// 8. 2-Bank Split-Phase Ping-Pong Host Wrappers
// ============================================================================

static inline void sym_tp3_select_src3(const SymTp3Runtime& rt, int rank, int bank,
                                       const uint32_t*& s0_0, const uint32_t*& s0_1,
                                       const uint32_t*& s1_0, const uint32_t*& s1_1,
                                       const uint32_t*& s2_0, const uint32_t*& s2_1) noexcept {
    s0_0 = (rank == 0) ? rt.local_buf_d[0][bank][0] : rt.tx_buf_d[rank][0][bank][0];
    s0_1 = (rank == 0) ? rt.local_buf_d[0][bank][1] : rt.tx_buf_d[rank][0][bank][1];
    s1_0 = (rank == 1) ? rt.local_buf_d[1][bank][0] : rt.tx_buf_d[rank][1][bank][0];
    s1_1 = (rank == 1) ? rt.local_buf_d[1][bank][1] : rt.tx_buf_d[rank][1][bank][1];
    s2_0 = (rank == 2) ? rt.local_buf_d[2][bank][0] : rt.tx_buf_d[rank][2][bank][0];
    s2_1 = (rank == 2) ? rt.local_buf_d[2][bank][1] : rt.tx_buf_d[rank][2][bank][1];
}

bool sym_tp3_push_attn_ar(int rank, int bank, const float* block_out, int rows, void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        bank < 0 || bank >= kSymTp3Banks || !block_out || !stream || rows < 1 || rows > kSymTp3MaxRows) {
        return false;
    }
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (sym_tp3_ar_fmt_mode() == 1) {
        sym_tp3_push_attn_ar_i8g256_kernel<<<unsigned(rows), 256u, 0, st>>>(
            block_out,
            rt.tx_buf_d[rank][rank][bank][0], rt.tx_buf_d[rank][rank][bank][1],
            rt.local_buf_d[rank][bank][0], rt.local_buf_d[rank][bank][1],
            rt.tx_flag_d[rank][rank][bank][0], rt.tx_flag_d[rank][rank][bank][1],
            rt.push_seq_d[rank][bank], rt.push_done_d[rank][bank], rows);
    } else {
        sym_tp3_push_attn_ar_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
            block_out,
            rt.tx_buf_d[rank][rank][bank][0], rt.tx_buf_d[rank][rank][bank][1],
            rt.local_buf_d[rank][bank][0], rt.local_buf_d[rank][bank][1],
            rt.tx_flag_d[rank][rank][bank][0], rt.tx_flag_d[rank][rank][bank][1],
            rt.push_seq_d[rank][bank], rt.push_done_d[rank][bank], rows);
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_wait_reduce_attn_inplace(int rank, int bank, float* buf, int rows, void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        bank < 0 || bank >= kSymTp3Banks || !buf || !stream || rows < 1 || rows > kSymTp3MaxRows) {
        return false;
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const uint32_t *s0_0, *s0_1, *s1_0, *s1_1, *s2_0, *s2_1;
    sym_tp3_select_src3(rt, rank, bank, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1);
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (sym_tp3_ar_fmt_mode() == 1) {
        sym_tp3_wait_reduce_inplace_i8g256_kernel<<<unsigned(rows), 256u, 0, st>>>(
            buf, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
            rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
            rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
            rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], rows);
    } else {
        sym_tp3_wait_reduce_inplace_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
            buf, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
            rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
            rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
            rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], rows);
    }
    return hipGetLastError() == hipSuccess;
}

static bool sym_tp3_wait_reduce_gr_prep_common(int rank, int bank,
                                               float* r_io,
                                               const float* inject,
                                               const float* w_norm,
                                               float* gr_xn,
                                               uint32_t* seg_u32,
                                               float* seg_sc,
                                               float* seg_gsum,
                                               int32_t* seg_xsum,
                                               int group_size,
                                               int rows,
                                               float eps,
                                               void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        bank < 0 || bank >= kSymTp3Banks || !r_io || !inject || !w_norm || !gr_xn || !seg_u32 ||
        !seg_sc || !seg_gsum || !seg_xsum || !stream || rows < 1 || rows > kSymTp3MaxRows ||
        (group_size != 64 && group_size != 128)) {
        return false;
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const uint32_t *s0_0, *s0_1, *s1_0, *s1_1, *s2_0, *s2_1;
    sym_tp3_select_src3(rt, rank, bank, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1);
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (sym_tp3_ar_fmt_mode() == 1) {
        if (group_size == 64) {
            sym_tp3_wait_reduce_gr_prep_i8g256_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
                r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
                rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
                rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
                rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], rows, eps);
        } else {
            sym_tp3_wait_reduce_gr_prep_i8g256_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
                r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
                rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
                rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
                rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], rows, eps);
        }
    } else {
        if (group_size == 64) {
            sym_tp3_wait_reduce_gr_prep_fp16_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
                r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
                rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
                rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
                rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], rows, eps);
        } else {
            sym_tp3_wait_reduce_gr_prep_fp16_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
                r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
                rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
                rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
                rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], rows, eps);
        }
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_wait_reduce_attn_gr_prep(int rank, int bank,
                                      float* r_io,
                                      const float* prev_inj,
                                      const float* w_norm,
                                      float* gr_xn,
                                      uint32_t* seg_u32,
                                      float* seg_sc,
                                      float* seg_gsum,
                                      int32_t* seg_xsum,
                                      int group_size,
                                      int rows,
                                      float eps,
                                      void* stream) noexcept {
    return sym_tp3_wait_reduce_gr_prep_common(
        rank, bank, r_io, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        group_size, rows, eps, stream);
}

bool sym_tp3_push_moe_combine_ar(int rank, int bank, bool run_shared,
                                 const float* fo_partial,
                                 const float* sg,
                                 const float* d_buf,
                                 const float* wts,
                                 const int32_t* ids,
                                 int n_used,
                                 int rows,
                                 void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        bank < 0 || bank >= kSymTp3Banks || !d_buf || !wts || !ids || !stream ||
        n_used < 1 || rows < 1 || rows > kSymTp3MaxRows) {
        return false;
    }
    if (run_shared && (!fo_partial || !sg)) return false;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (sym_tp3_ar_fmt_mode() == 1) {
        sym_tp3_push_moe_combine_ar_i8g256_kernel<<<unsigned(rows), 256u, 0, st>>>(
            run_shared ? 1 : 0, fo_partial, sg, d_buf, wts, ids,
            rt.tx_buf_d[rank][rank][bank][0], rt.tx_buf_d[rank][rank][bank][1],
            rt.local_buf_d[rank][bank][0], rt.local_buf_d[rank][bank][1],
            rt.tx_flag_d[rank][rank][bank][0], rt.tx_flag_d[rank][rank][bank][1],
            rt.push_seq_d[rank][bank], rt.push_done_d[rank][bank], n_used, rows);
    } else {
        sym_tp3_push_moe_combine_ar_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
            run_shared ? 1 : 0, fo_partial, sg, d_buf, wts, ids,
            rt.tx_buf_d[rank][rank][bank][0], rt.tx_buf_d[rank][rank][bank][1],
            rt.local_buf_d[rank][bank][0], rt.local_buf_d[rank][bank][1],
            rt.tx_flag_d[rank][rank][bank][0], rt.tx_flag_d[rank][rank][bank][1],
            rt.push_seq_d[rank][bank], rt.push_done_d[rank][bank], n_used, rows);
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_wait_reduce_moe_gr_write(int rank, int bank,
                                      float* r_io,
                                      const float* inject,
                                      float* tap_out,
                                      int64_t tap_stride,
                                      int hc,
                                      int rows,
                                      void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        bank < 0 || bank >= kSymTp3Banks || !r_io || !inject || !stream ||
        hc < 1 || rows < 1 || rows > kSymTp3MaxRows) {
        return false;
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const uint32_t *s0_0, *s0_1, *s1_0, *s1_1, *s2_0, *s2_1;
    sym_tp3_select_src3(rt, rank, bank, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1);
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (sym_tp3_ar_fmt_mode() == 1) {
        sym_tp3_wait_reduce_gr_write_i8g256_kernel<<<unsigned(rows), 256u, 0, st>>>(
            r_io, inject, tap_out, tap_stride, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
            rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
            rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
            rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], hc, rows);
    } else {
        sym_tp3_wait_reduce_gr_write_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
            r_io, inject, tap_out, tap_stride, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
            rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
            rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
            rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], hc, rows);
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_wait_reduce_moe_gr_prep(int rank, int bank,
                                     float* r_io,
                                     const float* inject,
                                     const float* w_norm,
                                     float* gr_xn,
                                     uint32_t* seg_u32,
                                     float* seg_sc,
                                     float* seg_gsum,
                                     int32_t* seg_xsum,
                                     int group_size,
                                     int rows,
                                     float eps,
                                     void* stream) noexcept {
    return sym_tp3_wait_reduce_gr_prep_common(
        rank, bank, r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        group_size, rows, eps, stream);
}

bool sym_tp3_lmhead_reduce_merge(int rank,
                                 const float* d_bmax,
                                 const int32_t* d_bidx,
                                 const float* d_bsum,
                                 int num_blocks,
                                 int rows,
                                 const SymTp3VocabLayout& vocab,
                                 void* out_likeliest,
                                 void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (!d_bmax || !d_bidx || !d_bsum || !stream || num_blocks < 1 ||
        rows < 1 || rows > kSymTp3LmMaxRows || !vocab.valid()) {
        return false;
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);
    sym_tp3_lmhead_reduce_merge_perrow_kernel<<<unsigned(rows), 256u, 0, st>>>(
        d_bmax, d_bidx, d_bsum, num_blocks, rows, rank,
        vocab.local_draft[rank], vocab.draft_start[rank], vocab.tail_start[rank],
        rt.lm_buf_d[rank][rank][0], rt.lm_buf_d[rank][rank][1],
        rt.lm_buf_d[rank][0][0], rt.lm_buf_d[rank][0][1],
        rt.lm_buf_d[rank][1][0], rt.lm_buf_d[rank][1][1],
        rt.lm_buf_d[rank][2][0], rt.lm_buf_d[rank][2][1],
        rt.lm_flag_d[rank][rank][0], rt.lm_flag_d[rank][rank][1],
        rt.lm_flag_d[rank][pa][0], rt.lm_flag_d[rank][pa][1],
        rt.lm_flag_d[rank][pb][0], rt.lm_flag_d[rank][pb][1],
        rt.lm_seq_d[rank], rt.lm_done_d[rank],
        static_cast<U3LikeliestOut*>(out_likeliest));
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_filter_experts_mod3(int32_t* ids, float* wts, int total, int target_rem, void* stream) noexcept {
    if (!ids || !wts || !stream || total <= 0 || target_rem < 0 || target_rem >= kSymTp3World) return false;
    const unsigned blocks = unsigned((total + 255) / 256);
    sym_tp3_filter_experts_mod3_kernel<<<blocks, 256u, 0, static_cast<hipStream_t>(stream)>>>(
        ids, wts, total, target_rem);
    return hipGetLastError() == hipSuccess;
}

} // namespace herd::grouped_moe

#include "rocm_tp3_gr_u8_rows.cuh"

namespace herd::grouped_moe {
bool try_rocm_tp3_gr_u8(const RocmTp3GrU8& p, void* stream) {
    if (!stream || p.rank < 0 || p.rank >= kSymTp3World || !sym_tp3_is_ready() ||
        sym_tp3_ar_fmt_mode() != 0 || !gr_row_buffers_valid(p)) return false;
    launch_gr_u8_rows(p, static_cast<hipStream_t>(stream));
    return true;
}
} // namespace herd::grouped_moe

#endif // defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
