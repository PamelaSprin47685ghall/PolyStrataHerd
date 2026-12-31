// Wave R21-C: Symmetric Zero-Host Coherent-Host Direct All-to-All TP+EP=3 Runtime &
// 2-Bank Split-Phase Ping-Pong Kernels for Triple ROCm GPUs (3x RX 6800 / gfx1030).
// Compiled as an independent HIP translation unit under STRATA_USE_HIP / __HIP_PLATFORM_AMD__.

#include "musa_sym_tp3.hpp"

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include "imma_u4_experts.hpp"
#include <herd/env.hpp>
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
// Each decode bank/slot buffer covers FP16 (4096 B/row = 1024 u32/row).
constexpr size_t kSymTp3DecodeSlotU32 = size_t(kSymTp3MaxRows) * 1024u; // 16 rows * 4096 B = 64 KiB
static inline size_t sym_tp3_prefill_slot_u32() noexcept {
    return size_t(sym_tp3_prefill_max_rows()) * 1024u; // 4096 B/row for FP16
}
constexpr int kSymTp3PrefillMaxCtas = 64;
constexpr unsigned kSymTp3PrefillCtas = 16u;
constexpr size_t kSymTp3FlagElemsPerSlot = size_t(kSymTp3MaxRows) * size_t(kSymTp3FlagStride);
constexpr size_t kSymTp3PrefillFlagElemsPerSlot = size_t(kSymTp3PrefillMaxCtas) * size_t(kSymTp3FlagStride);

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
    uint32_t* prefill_local_d[kSymTp3World] = {};
    void* prefill_ack_h[kSymTp3World][kSymTp3Slots] = {};
    uint32_t* prefill_ack_d[kSymTp3World][kSymTp3World][kSymTp3Slots] = {};
    uint32_t* prefill_tt_epoch_d[kSymTp3World] = {};
    uint32_t* prefill_tt_done_d[kSymTp3World] = {};

    // Optional BAR2 P2P Direct-VRAM Mutual Push state (HERD_ROCM_SYM_TP3_P2P=1):
    // Receiver-owned VRAM mailboxes [dst][src][slot]; sender writes via posted write, dst reads local VRAM only.
    bool p2p_active = false;
    bool peer_enabled[kSymTp3World][kSymTp3World] = {};
    uint32_t* p2p_prefill_buf_d[kSymTp3World][kSymTp3World][kSymTp3Slots] = {};
    uint32_t* p2p_prefill_flag_d[kSymTp3World][kSymTp3World][kSymTp3Slots] = {};
    uint32_t* p2p_prefill_ack_d[kSymTp3World][kSymTp3World][kSymTp3Slots] = {};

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
            free_host(rt.prefill_ack_h[src][s]);
            free_host(rt.lm_buf_h[src][s]);
            free_host(rt.lm_flag_h[src][s]);
            for (int v = 0; v < kSymTp3World; ++v) {
                rt.sync_buf_d[v][src][s] = nullptr;
                rt.sync_flag_d[v][src][s] = nullptr;
                rt.prefill_buf_d[v][src][s] = nullptr;
                rt.prefill_flag_d[v][src][s] = nullptr;
                rt.prefill_ack_d[v][src][s] = nullptr;
                rt.lm_buf_d[v][src][s] = nullptr;
                rt.lm_flag_d[v][src][s] = nullptr;
            }
        }
        free_dev(src, rt.sync_seq_d[src]);
        free_dev(src, rt.sync_done_d[src]);
        free_dev(src, rt.prefill_seq_d[src]);
        free_dev(src, rt.prefill_done_d[src]);
        free_dev(src, rt.prefill_local_d[src]);
        free_dev(src, rt.prefill_tt_epoch_d[src]);
        free_dev(src, rt.prefill_tt_done_d[src]);
        free_dev(src, rt.lm_seq_d[src]);
        free_dev(src, rt.lm_done_d[src]);
    }

    for (int dst = 0; dst < kSymTp3World; ++dst) {
        for (int src = 0; src < kSymTp3World; ++src) {
            for (int s = 0; s < kSymTp3Slots; ++s) {
                free_dev(dst, rt.p2p_prefill_buf_d[dst][src][s]);
                free_dev(dst, rt.p2p_prefill_flag_d[dst][src][s]);
                free_dev(dst, rt.p2p_prefill_ack_d[dst][src][s]);
            }
        }
    }
    for (int src = 0; src < kSymTp3World; ++src) {
        for (int dst = 0; dst < kSymTp3World; ++dst) {
            if (rt.peer_enabled[src][dst]) {
                (void)hipSetDevice(src);
                (void)hipDeviceDisablePeerAccess(dst);
                rt.peer_enabled[src][dst] = false;
            }
        }
    }
    rt.p2p_active = false;

    (void)hipGetLastError();
    if (have_prev) (void)hipSetDevice(prev_dev);
}

// ============================================================================
// 3. Device Primitives: System-Scope Atomics, Coherent Loads, Strict (v0+v1)+v2
// ============================================================================

#if defined(__HIP_DEVICE_COMPILE__)
typedef uint32_t sym_tp3_u32x4 __attribute__((ext_vector_type(4)));
typedef sym_tp3_u32x4 __attribute__((address_space(1))) sym_tp3_u32x4_global;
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

__device__ __forceinline__ void sym_tp3_wait_flag_backoff_nofence(volatile uint32_t* flag_ptr, uint32_t target_seq) {
    const unsigned long long t0 = wall_clock64();
    while (sym_tp3_load_flag_acq(flag_ptr) < target_seq) {
        __builtin_amdgcn_s_sleep(1);
        if (wall_clock64() - t0 > kSymTp3HipSpinLimitTicks) {
            break;
        }
    }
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
// 4. Synchronous 1-Launch Direct All-to-All Kernels (FP16)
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

// 4B-FP16: Bulk Prefill FP16 AllReduce (rows in 1..512, dim == 2048, grid=16 CTAs).
template <bool FUSE_MOE, bool NOFENCE = false, int REG_CAP = 0, bool RING_STAGGER = false>
#include "musa_sym_tp3_part1.cuh"
#include "musa_sym_tp3_part2.cuh"
#include "musa_sym_tp3_part3.cuh"
#include "musa_sym_tp3_part4.cuh"
#include "musa_sym_tp3_part5.cuh"
__global__ void gdn_norm_split_kernel(float* __restrict__ qkv, int dim, int k_heads, size_t row_n, float norm_eps) {
    __shared__ float part[8];
    const int hk = blockIdx.x % k_heads, j = threadIdx.x;
    float* x = qkv + size_t(blockIdx.x / k_heads) * row_n;
    float* qp = x + size_t(hk) * dim + j;
    float* kp = x + size_t(dim) * k_heads + size_t(hk) * dim + j;
    const float q = *qp, k = *kp;
    const float qs = gdn_block_sum(q * q, part);
    const float ks = gdn_block_sum(k * k, part);
    *qp = q / sqrtf(qs + norm_eps) * (1.0f / sqrtf(float(dim)));
    *kp = k / sqrtf(ks + norm_eps);
}


__global__ void gdn_gates_split_kernel(float* __restrict__ alpha, float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ a,
                                       int n_head, int n) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    const int h = at % n_head;
    const float g = alpha[at] + dt[h];
    alpha[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
    beta[at] = gdn_sigmoid(beta[at]);
}

template <int PER>
__device__ __forceinline__ void gdn_state_reg_split_body(const float* __restrict__ qkv,
                                                         const float* __restrict__ decay,
                                                         const float* __restrict__ share,
                                                         float* __restrict__ s,
                                                         float* __restrict__ out,
                                                         int dim, int n_head, int k_heads, int rows,
                                                         float* __restrict__ snap, size_t stride,
                                                         unsigned snaps) {
    const int per_head = dim / int(blockDim.x / kGdnWarp);
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j = (blockIdx.x % per_head) * int(blockDim.x / kGdnWarp) + int(threadIdx.x / kGdnWarp);
    const int lane = threadIdx.x & (kGdnWarp - 1);
    if (j >= dim) return;
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, row_n = 2 * keys + d_inner;
    const size_t mine = (size_t(h) * dim + j) * dim;
    float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * kGdnWarp];
    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + size_t(row) * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[size_t(hk) * dim + lane + k * kGdnWarp];
            kk[k] = x[keys + size_t(hk) * dim + lane + k * kGdnWarp];
        }
        v = x[2 * keys + size_t(h) * dim + j];
        dc = decay[size_t(row) * n_head + h];
        sh = share[size_t(row) * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = __fmaf_rn(__fmul_rn(da, c[k]), ka[k], sk);
        sk = gdn_warp_sum(sk);
        const float d = __fmul_rn(__fsub_rn(va, sk), sa);
        float o = 0.0f;
        float* m = gdn_snap_of(snap, stride, snaps, row);
        if (m) m += mine;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + k * kGdnWarp;
            const float n = __fmaf_rn(da, c[k], __fmul_rn(ka[k], d));
            c[k] = n;
            if (m) m[i] = n;
            o = __fmaf_rn(n, qa[k], o);
        }
        o = gdn_warp_sum(o);
        if (lane == 0) out[size_t(row) * d_inner + size_t(h) * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb, da = db, sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * kGdnWarp] = c[k];
}

template <int PER, int COLS>
__global__ void __launch_bounds__(COLS * 32)
gdn_state_reg_split_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                           const float* __restrict__ share, float* __restrict__ s,
                           float* __restrict__ out, int dim, int n_head, int k_heads, int rows,
                           float* __restrict__ snap, size_t stride, unsigned snaps) {
    gdn_state_reg_split_body<PER>(qkv, decay, share, s, out, dim, n_head, k_heads, rows, snap, stride, snaps);
}

template <bool SIGMOID = true>
__global__ void gdn_out_split_kernel(float* __restrict__ out, const float* __restrict__ z,
                                     const float* __restrict__ o_norm, int dim, float norm_eps) {
    __shared__ float part[8];
    const size_t at = size_t(blockIdx.x) * dim + threadIdx.x;
    const float o = out[at];
    const float os = gdn_block_sum(o * o, part);
    const float gate = z[at];
    const float g = SIGMOID ? gdn_sigmoid(gate) : (gate * gdn_sigmoid(gate));
    out[at] = o / sqrtf(os / float(dim) + norm_eps) * o_norm[threadIdx.x] * g;
}


template <int COLS>
static void launch_gdn_state_split_cols(int blocks, hipStream_t st,
                                        const float* qkv, const float* alpha, const float* beta,
                                        float* s, float* out,
                                        int dim, int n_head, int k_heads, int rows,
                                        float* snap, size_t stride, unsigned sn) {
    constexpr int threads = COLS * kGdnWarp;
    switch (dim / kGdnWarp) {
    case 1:
        gdn_state_reg_split_kernel<1, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
        break;
    case 2:
        gdn_state_reg_split_kernel<2, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
        break;
    case 4:
        gdn_state_reg_split_kernel<4, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
        break;
    case 8:
        gdn_state_reg_split_kernel<8, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
        break;
    default:
        break;
    }
}





} // namespace

bool rocm_gdn_step_sigmoid_split(float* qkv, float* alpha, float* beta,
                                 const float* dt, const float* a, float* s,
                                 const float* z, const float* o_norm, float* out,
                                 int dim, int n_head, int k_heads, int rows,
                                 float norm_eps, void* stream,
                                 float* snap, size_t stride, unsigned snaps) noexcept {
    constexpr int cols = 8;
    if (rows <= kSymTp3MaxRows || dim <= 0 || (dim % kGdnWarp) != 0 || dim > 256 ||
        (dim % cols) != 0 || n_head <= 0 || k_heads <= 0) {
        return false;
    }
    const int per_w = dim / kGdnWarp;
    if (per_w != 1 && per_w != 2 && per_w != 4 && per_w != 8) return false;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    const int gates = rows * n_head;
    const int blocks = n_head * (dim / cols);
    const unsigned sn = snap ? snaps : 0u;
    gdn_norm_split_kernel<<<rows * k_heads, dim, 0, st>>>(qkv, dim, k_heads, row_n, norm_eps);
    gdn_gates_split_kernel<<<(gates + 255) / 256, 256, 0, st>>>(alpha, beta, dt, a, n_head, gates);
    launch_gdn_state_split_cols<cols>(blocks, st, qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
    gdn_out_split_kernel<true><<<rows * n_head, dim, 0, st>>>(out, z, o_norm, dim, norm_eps);
    return hipGetLastError() == hipSuccess;
}

bool rocm_gdn_step_seqs_sigmoid_split(float*, float*, float*,
                                      const float*, const float*,
                                      int, const int*, const int*,
                                      float* const*, float* const*,
                                      const float*, const float*, float*,
                                      int, int, int, int,
                                      float, void*) noexcept {
    return false;
}

} // namespace herd::grouped_moe


namespace herd::grouped_moe {

static constexpr int kAvsDim = 256;
static constexpr int kAvsMaxParts = 32;
static constexpr int kAvsMaxRows = 4;
static constexpr int kAvsMaxHeads = 16;
static constexpr int kAvsMaxDevs = 8;


static float* avs_get_partial(int dev, hipStream_t st) {
    static float* bufs[kAvsMaxDevs]{};
    if (dev < 0 || dev >= kAvsMaxDevs) return nullptr;
    if (bufs[dev]) return bufs[dev];
    if (st) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(st, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) {
            std::fprintf(stderr, "[avs] SKIP dev=%d (capturing before prealloc)\n", dev);
            return nullptr;
        }
    }
    const size_t bytes = size_t(kAvsMaxRows) * kAvsMaxHeads * kAvsMaxParts * kAvsDim * sizeof(float);
    float* p = nullptr;
    if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
    bufs[dev] = p;
    std::fprintf(stderr, "[avs] PREALLOC dev=%d bytes=%zu\n", dev, bytes);
    return p;
}





template <int PER>
__global__ void __launch_bounds__(256)
herd_attn_score_d256_k4_0ulp_kernel(const float* __restrict__ q,
                                    const half* __restrict__ kcache,
                                    float* __restrict__ score,
                                    int n_keys, int n_head, int kv_heads,
                                    long long pos, int tokens, float scale,
                                    const long long* __restrict__ at) {
    // 1 warp processes 4 consecutive keys reusing Q in registers, strict 0-ULP.
    const int warp_in_blk = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int unit = int(blockIdx.x) * (int(blockDim.x) >> 5) + warp_in_blk;
    const int k_groups = (n_keys + 3) >> 2;
    const int k_grp = unit % k_groups;
    const int g = unit / k_groups;
    if (g >= kv_heads) return;
    const int key0 = k_grp << 2;
    const long long p = at ? *at : pos;
    const int span = int(p + tokens);
    if (key0 >= span) return;
    const size_t k_stride = size_t(kv_heads) * kAvsDim;
    const half* k_base = kcache + (size_t(key0) * kv_heads + g) * kAvsDim + 4 * lane;
    const bool v1 = (key0 + 1) < span;
    const bool v2 = (key0 + 2) < span;
    const bool v3 = (key0 + 3) < span;
    unsigned long long b0[4], b1[4];
    b0[0] = *reinterpret_cast<const unsigned long long*>(k_base);
    b1[0] = *reinterpret_cast<const unsigned long long*>(k_base + 128);
    b0[1] = v1 ? *reinterpret_cast<const unsigned long long*>(k_base + k_stride) : 0ull;
    b1[1] = v1 ? *reinterpret_cast<const unsigned long long*>(k_base + k_stride + 128) : 0ull;
    b0[2] = v2 ? *reinterpret_cast<const unsigned long long*>(k_base + 2u * k_stride) : 0ull;
    b1[2] = v2 ? *reinterpret_cast<const unsigned long long*>(k_base + 2u * k_stride + 128) : 0ull;
    b0[3] = v3 ? *reinterpret_cast<const unsigned long long*>(k_base + 3u * k_stride) : 0ull;
    b1[3] = v3 ? *reinterpret_cast<const unsigned long long*>(k_base + 3u * k_stride + 128) : 0ull;
    float x0[4][4], x1[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x0[kk][j] = __half2float(__ushort_as_half((unsigned short)(b0[kk] >> (16 * j))));
            x1[kk][j] = __half2float(__ushort_as_half((unsigned short)(b1[kk] >> (16 * j))));
        }
    }
    const float* q_base = q + size_t(g * PER) * kAvsDim + 4 * lane;
    float* s_base = score + size_t(g * PER) * n_keys + key0;
    for (int t = 0; t < tokens; ++t, q_base += size_t(n_head) * kAvsDim, s_base += size_t(n_head) * n_keys) {
#pragma unroll
        for (int h = 0; h < PER; ++h) {
            const float* qh = q_base + size_t(h) * kAvsDim;
            const float4 y0 = *reinterpret_cast<const float4*>(qh);
            const float4 y1 = *reinterpret_cast<const float4*>(qh + 128);
            float acc[4];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float a = 0.0f;
                a += y0.x * x0[kk][0];
                a += y0.y * x0[kk][1];
                a += y0.z * x0[kk][2];
                a += y0.w * x0[kk][3];
                a += y1.x * x1[kk][0];
                a += y1.y * x1[kk][1];
                a += y1.z * x1[kk][2];
                a += y1.w * x1[kk][3];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
                acc[kk] = a;
            }
            if (lane == 0) {
                float* sh = s_base + size_t(h) * n_keys;
                sh[0] = acc[0] * scale;
                if (v1) sh[1] = acc[1] * scale;
                if (v2) sh[2] = acc[2] * scale;
                if (v3) sh[3] = acc[3] * scale;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
herd_attn_softmax_d256_reg8_0ulp_kernel(float* __restrict__ score,
                                        int n_keys, int n_head,
                                        long long pos, int tokens,
                                        const long long* __restrict__ at) {
    // Register-cached softmax for n <= 2048: 1 global read + 1 global write, strict 0-ULP!
    __shared__ float part[8];
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long p = at ? *at : pos;
    const int n = int(p + t + 1);
    const int span = int(p + tokens);
    float* row = score + (size_t(t) * n_head + h) * n_keys;
    if (n > 2048) {
        float mx = -INFINITY;
        for (int j = tid; j < n; j += 256) mx = fmaxf(mx, row[j]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) part[warp] = mx;
        __syncthreads();
        mx = part[0];
        for (int k = 1; k < 8; ++k) mx = fmaxf(mx, part[k]);
        __syncthreads();
        float sum = 0.0f;
        for (int j = tid; j < n; j += 256) {
            const float e = (mx == -INFINITY) ? 0.0f : expf(row[j] - mx);
            row[j] = e;
            sum += e;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) part[warp] = sum;
        __syncthreads();
        sum = 0.0f;
        for (int k = 0; k < 8; ++k) sum += part[k];
        __syncthreads();
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int j = tid; j < n; j += 256) row[j] *= inv;
        for (int j = n + tid; j < span; j += 256) row[j] = 0.0f;
        return;
    }
    float val[8];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = tid + i * 256;
        if (j < n) {
            const float v = row[j];
            val[i] = v;
            mx = fmaxf(mx, v);
        } else {
            val[i] = 0.0f;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) part[warp] = mx;
    __syncthreads();
    mx = part[0];
    for (int k = 1; k < 8; ++k) mx = fmaxf(mx, part[k]);
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = tid + i * 256;
        if (j < n) {
            const float e = (mx == -INFINITY) ? 0.0f : expf(val[i] - mx);
            val[i] = e;
            sum += e;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) part[warp] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int k = 0; k < 8; ++k) sum += part[k];
    __syncthreads();
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = tid + i * 256;
        if (j < n) row[j] = val[i] * inv;
    }
    for (int j = n + tid; j < span; j += 256) row[j] = 0.0f;
}




template <int HP>
__global__ void __launch_bounds__(128)
herd_attn_value_s32_hsplit_u4_0ulp_kernel(const float* __restrict__ score,
                                          const half* __restrict__ vcache,
                                          float* __restrict__ partial,
                                          int n_keys, int n_head, int kv_heads, int per,
                                          long long pos,
                                          const long long* __restrict__ at) {
    // 128 threads = 4 shares x 32 dims
    // grid = (kv_heads * 8 * (per / HP), 8, rows)
    // Exact j = s, s+32, ... order with 4-deep unroll MLP + head splitting -> 100% 0-ULP!
    const int lane = int(threadIdx.x) & 31;
    const int s = (int(blockIdx.y) << 2) + (int(threadIdx.x) >> 5);
    const int hgroups = per / HP;
    const int bx = int(blockIdx.x);
    const int d_tile = bx & 7;
    const int gh = bx >> 3;
    const int g = gh / hgroups;
    const int h0 = (gh % hgroups) * HP;
    const int d = d_tile * 32 + lane;
    const int tok = int(blockIdx.z);
    const long long p = at ? *at : pos;
    const int span = int(p + tok + 1);
    const size_t v_stride = size_t(kv_heads) * kAvsDim;
    const half* vp = vcache + size_t(g) * kAvsDim + d;
    const float* s_base = score + (size_t(tok) * n_head + g * per + h0) * n_keys;
    float acc[HP];
#pragma unroll
    for (int h = 0; h < HP; ++h) acc[h] = 0.0f;
    int j = s;
    for (; j + 96 < span; j += 128) {
        const float v0 = __half2float(vp[size_t(j + 0) * v_stride]);
        const float v1 = __half2float(vp[size_t(j + 32) * v_stride]);
        const float v2 = __half2float(vp[size_t(j + 64) * v_stride]);
        const float v3 = __half2float(vp[size_t(j + 96) * v_stride]);
#pragma unroll
        for (int h = 0; h < HP; ++h) {
            const float* sh = s_base + size_t(h) * n_keys + size_t(j);
            const float s0 = sh[0];
            const float s1 = sh[32];
            const float s2 = sh[64];
            const float s3 = sh[96];
            acc[h] += s0 * v0;
            acc[h] += s1 * v1;
            acc[h] += s2 * v2;
            acc[h] += s3 * v3;
        }
    }
    for (; j < span; j += 32) {
        const float v = __half2float(vp[size_t(j) * v_stride]);
#pragma unroll
        for (int h = 0; h < HP; ++h) acc[h] += s_base[size_t(h) * n_keys + size_t(j)] * v;
    }
#pragma unroll
    for (int h = 0; h < HP; ++h) {
        partial[((size_t(tok) * n_head + g * per + h0 + h) * 32u + size_t(s)) * kAvsDim + d] = acc[h];
    }
}



__global__ void __launch_bounds__(256)
herd_attn_value_join32_0ulp_kernel(const float* __restrict__ partial,
                                   float* __restrict__ out,
                                   int n_head) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int d = int(threadIdx.x);
    const float* base = partial + (size_t(t) * n_head + h) * 32u * kAvsDim + d;
    float sum = base[0];
    for (int k = 1; k < 32; ++k) sum += base[size_t(k) * kAvsDim];
    out[(size_t(t) * n_head + h) * kAvsDim + d] = sum;
}


bool herd_rocm_try_attn_value_split(const float* q, const uint16_t* kcache, const uint16_t* vcache,
                                    int64_t pos, int rows, float* score, int chunk, float* out,
                                    int dim, int n_head, int kv_heads, float scale, void* stream,
                                    int window, int ring, bool whole, const long long* at, int room,
                                    size_t score_floats, const float* sinks, float* ml_out) {
    if (!score || chunk < 1 || rows > chunk) return false;
    if (dim != kAvsDim || window != 0 || ring != 0 || whole || sinks || ml_out) return false;
    if (rows < 1 || rows > kAvsMaxRows || kv_heads < 1 || n_head < 1 || n_head > kAvsMaxHeads) return false;
    if (n_head % kv_heads != 0) return false;
    const int per = n_head / kv_heads;
    if (per != 2 && per != 4 && per != 6 && per != 8) return false;
    const int keys = int(at ? room : (pos + rows));
    if (keys <= 0) return false;
    if (score_floats > 0 && size_t(rows) * size_t(n_head) * size_t(keys) > score_floats) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    hipStream_t st = static_cast<hipStream_t>(stream);
    float* partial = avs_get_partial(dev, st);
    if (!partial) return false;
    static bool logged[kAvsMaxDevs]{};
    if (dev >= 0 && dev < kAvsMaxDevs && !logged[dev]) {
        logged[dev] = true;
        std::fprintf(stderr, "[avs] ACTIVE dev=%d keys=%d kv_heads=%d per=%d rows=%d\n",
                     dev, keys, kv_heads, per, rows);
    }
    const int k_groups = (keys + 3) >> 2;
    const int sc4_blocks = (k_groups * kv_heads + 7) / 8;
    if (per == 2) herd_attn_score_d256_k4_0ulp_kernel<2><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
    else if (per == 4) herd_attn_score_d256_k4_0ulp_kernel<4><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
    else if (per == 6) herd_attn_score_d256_k4_0ulp_kernel<6><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
    else herd_attn_score_d256_k4_0ulp_kernel<8><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
    herd_attn_softmax_d256_reg8_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
        score, keys, n_head, (long long)pos, rows, at);
    const int hp = (per % 3 == 0) ? 3 : ((per % 2 == 0) ? 2 : 1);
    const dim3 vg4(kv_heads * 8 * (per / hp), 8, rows);
    if (hp == 3) {
        herd_attn_value_s32_hsplit_u4_0ulp_kernel<3><<<vg4, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, per, (long long)pos, at);
    } else if (hp == 2) {
        herd_attn_value_s32_hsplit_u4_0ulp_kernel<2><<<vg4, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, per, (long long)pos, at);
    } else {
        herd_attn_value_s32_hsplit_u4_0ulp_kernel<1><<<vg4, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, per, (long long)pos, at);
    }
    herd_attn_value_join32_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(partial, out, n_head);
    return true;
}
} // namespace herd::grouped_moe

#include "rocm_tp3_gr_u8_rows.cuh"

namespace herd::grouped_moe {
bool try_rocm_tp3_gr_u8(const RocmTp3GrU8& p, void* stream) {
    if (!stream || p.rank < 0 || p.rank >= kSymTp3World || !sym_tp3_is_ready() ||
        !gr_row_buffers_valid(p)) return false;
    const auto st = static_cast<hipStream_t>(stream);
    const int idx = sym_tp3_vprof_begin(p.rank, gr_rows, p.moe ? 2 : 1, st);
    launch_gr_u8_rows(p, st);
    sym_tp3_vprof_end(idx, st);
    return true;
}
} // namespace herd::grouped_moe

#endif // defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
