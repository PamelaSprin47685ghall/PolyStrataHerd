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
// Each decode bank/slot buffer covers FP16 (4096 B/row = 1024 u32/row).
constexpr size_t kSymTp3DecodeSlotU32 = size_t(kSymTp3MaxRows) * 1024u; // 16 rows * 4096 B = 64 KiB
static bool sym_tp3_ar_fp32_causal_enabled() noexcept {
    static const bool kOn = []() {
        const char* v = std::getenv("HERD_ROCM_TP3_AR_FP32_CAUSAL");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_TP3_AR_FP32_CAUSAL=\"%s\" (expected 0 or 1)\n", v);
        std::abort();
    }();
    return kOn;
}
static inline size_t sym_tp3_prefill_slot_u32() noexcept {
    const size_t per_row = sym_tp3_ar_fp32_causal_enabled() ? 2048u : 1024u;
    return size_t(sym_tp3_prefill_max_rows()) * per_row; // 8192 B/row for FP32 causal, 4096 B/row for FP16
}
constexpr int kSymTp3PrefillMaxCtas = 64;
constexpr size_t kSymTp3FlagElemsPerSlot = size_t(kSymTp3MaxRows) * size_t(kSymTp3FlagStride);
constexpr size_t kSymTp3PrefillFlagElemsPerSlot = size_t(kSymTp3PrefillMaxCtas) * size_t(kSymTp3FlagStride);

static int sym_tp3_prefill_ctas() noexcept {
    static const int kCtas = []() {
        const char* v = std::getenv("HERD_ROCM_SYM_TP3_PREFILL_CTAS");
        if (!v || v[0] == '\0') return 16;
        char* end = nullptr;
        long n = std::strtol(v, &end, 10);
        if (end && *end == '\0' && (n == 4 || n == 8 || n == 16 || n == 32 || n == 48 || n == 60 || n == 64)) {
            return static_cast<int>(n);
        }
        std::fprintf(stderr, "[herd-rocm] FATAL: invalid HERD_ROCM_SYM_TP3_PREFILL_CTAS=%s (expected 4, 8, 16, 32, 48, 60, or 64)\n", v);
        std::fflush(stderr);
        std::abort();
    }();
    return kCtas;
}

static bool sym_tp3_parse_toggle_01_env(const char* name, const char* v, bool default_on = false) noexcept {
    if (!v || v[0] == '\0') return default_on;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr, "[herd-rocm] FATAL: invalid %s=%s (expected unset, \"\", '0', or '1')\n", name, v);
    std::fflush(stderr);
    std::abort();
}

static bool sym_tp3_ar_gr_norm_batch4_rms_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_AR_GR_NORM_BATCH4_RMS", std::getenv("HERD_ROCM_SYM_TP3_AR_GR_NORM_BATCH4_RMS"));
    return kOn;
}

static bool gdn_pf_norm_out_sync_opt_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_GDN_PF_NORM_OUT_SYNC_OPT", std::getenv("HERD_ROCM_GDN_PF_NORM_OUT_SYNC_OPT"));
    return kOn;
}

static bool sym_tp3_moe_presum_fullcu_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_MOE_PRESUM_FULLCU", std::getenv("HERD_ROCM_SYM_TP3_MOE_PRESUM_FULLCU"));
    return kOn;
}

static bool sym_tp3_ar_ring_stagger_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_AR_RING_STAGGER", std::getenv("HERD_ROCM_SYM_TP3_AR_RING_STAGGER"));
    return kOn;
}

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
static bool sym_tp3_ar_nofence_enabled() noexcept {
    static const bool kOn = []() {
        const char* v = std::getenv("HERD_ROCM_SYM_TP3_AR_NOFENCE");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_SYM_TP3_AR_NOFENCE='%s' (expected 0 or 1)\n", v);
        std::abort();
    }();
    return kOn;
}

static int sym_tp3_ar_reg_local_cap() noexcept {
    static const int kCap = []() {
        const char* v = std::getenv("HERD_ROCM_SYM_TP3_AR_REG_LOCAL");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 8;
        if (v[0] == '4' && v[1] == '\0') return 4;
        if (v[0] == '8' && v[1] == '\0') return 8;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_SYM_TP3_AR_REG_LOCAL='%s' (expected 0, 1, 4, or 8)\n", v);
        std::abort();
    }();
    return kCap;
}

template <bool FUSE_MOE, bool NOFENCE = false, int REG_CAP = 0, bool RING_STAGGER = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_bulk_fp16_kernel(int rank,
                                   float* __restrict__ buf,
                                   uint32_t* __restrict__ my_local,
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
                                   int n_vec8,
                                   const float* __restrict__ d_buf,
                                   const int32_t* __restrict__ ids,
                                   const float* __restrict__ wts,
                                   int n_used) {
    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int beg = cta * chunk;
    const int end = min(n_vec8, beg + chunk);

    uint4 pk_reg[(REG_CAP > 0) ? REG_CAP : 1];
    if constexpr (REG_CAP > 0) {
        int k_idx = 0;
        for (int i = beg + tid; i < end; i += 256) {
            float4 a0 = io[size_t(i) * 2u];
            float4 a1 = io[size_t(i) * 2u + 1u];
            if constexpr (FUSE_MOE) {
                const int row = i >> 8;
                const int col8 = i & 255;
                const size_t j4_0 = size_t(col8) * 2u;
                const size_t j4_1 = j4_0 + 1u;
                const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
                const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
                const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
                for (int k = 0; k < n_used; ++k) {
                    if (row_ids[k] >= 0) {
                        const float w = row_wts[k];
                        const size_t base = size_t(row * n_used + k) * 512u;
                        const float4 dv0 = d4[base + j4_0];
                        const float4 dv1 = d4[base + j4_1];
                        a0.x += w * dv0.x; a0.y += w * dv0.y; a0.z += w * dv0.z; a0.w += w * dv0.w;
                        a1.x += w * dv1.x; a1.y += w * dv1.y; a1.z += w * dv1.z; a1.w += w * dv1.w;
                    }
                }
            }
            const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
            dst_my[i] = pk;
            if (k_idx < REG_CAP) {
#pragma unroll
                for (int r = 0; r < REG_CAP; ++r) {
                    if (r == k_idx) pk_reg[r] = pk;
                }
            } else {
                loc_my[i] = pk;
            }
            ++k_idx;
        }
    } else {
        for (int i = beg + tid; i < end; i += 256) {
            float4 a0 = io[size_t(i) * 2u];
            float4 a1 = io[size_t(i) * 2u + 1u];
            if constexpr (FUSE_MOE) {
                const int row = i >> 8;
                const int col8 = i & 255;
                const size_t j4_0 = size_t(col8) * 2u;
                const size_t j4_1 = j4_0 + 1u;
                const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
                const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
                const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
                for (int k = 0; k < n_used; ++k) {
                    if (row_ids[k] >= 0) {
                        const float w = row_wts[k];
                        const size_t base = size_t(row * n_used + k) * 512u;
                        const float4 dv0 = d4[base + j4_0];
                        const float4 dv1 = d4[base + j4_1];
                        a0.x += w * dv0.x; a0.y += w * dv0.y; a0.z += w * dv0.z; a0.w += w * dv0.w;
                        a1.x += w * dv1.x; a1.y += w * dv1.y; a1.z += w * dv1.z; a1.w += w * dv1.w;
                    }
                }
            }
            const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
            dst_my[i] = pk;
            loc_my[i] = pk;
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        if constexpr (NOFENCE) {
            sym_tp3_wait_flag_backoff_nofence((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
            sym_tp3_wait_flag_backoff_nofence((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
            __threadfence_system();
        } else {
            sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
            sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
        }
    }
    __syncthreads();

    uint4* __restrict__ scratch_a = loc_my + size_t(n_vec8);
    if constexpr (RING_STAGGER) {
        for (int i = beg + tid; i < end; i += 256) {
            scratch_a[i] = sym_tp3_ld_vol_u4(src_a + i);
        }
        __syncthreads();
        if (tid == 0) {
            const size_t f_off1 = size_t(cta) * size_t(kSymTp3FlagStride) + 1u;
            sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off1, seq);
            if constexpr (NOFENCE) {
                sym_tp3_wait_flag_backoff_nofence((slot ? peer_a_flag1 : peer_a_flag0) + f_off1, seq);
                __threadfence_system();
            } else {
                sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off1, seq);
            }
        }
        __syncthreads();
    }

    if constexpr (REG_CAP > 0) {
        int k_idx = 0;
        for (int i = beg + tid; i < end; i += 256) {
            float4 m0, m1, a0, a1, b0, b1;
            uint4 pk_m;
            if (k_idx < REG_CAP) {
                pk_m = pk_reg[0];
#pragma unroll
                for (int r = 1; r < REG_CAP; ++r) {
                    if (r == k_idx) pk_m = pk_reg[r];
                }
            } else {
                pk_m = loc_my[i];
            }
            sym_tp3_unpack_h8_to_f4x2(pk_m, m0, m1);
            if constexpr (RING_STAGGER) {
                sym_tp3_unpack_h8_to_f4x2(scratch_a[i], a0, a1);
            } else {
                sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
            }
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
            float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
            sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
            sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
            io[size_t(i) * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
            io[size_t(i) * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
            ++k_idx;
        }
    } else {
        for (int i = beg + tid; i < end; i += 256) {
            float4 m0, m1, a0, a1, b0, b1;
            sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
            if constexpr (RING_STAGGER) {
                sym_tp3_unpack_h8_to_f4x2(scratch_a[i], a0, a1);
            } else {
                sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
            }
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
            float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
            sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
            sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
            io[size_t(i) * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
            io[size_t(i) * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
        }
    }
    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(n_ctas));
}

// Rank 2(b) Plan A: Row-aligned Bulk FP16 AllReduce + GR residual + RMSNorm -> r_io, gr_xn.
// Fixed dim=2048, hc=4. Uses 8 KiB SMEM s_tot[2048] to transpose from idx8 to stride=256 float4
// so RMSNorm reduction order matches q4_gr_norm_musa_kernel bit-for-bit (0-ULP).
// Empty-range CTAs (row_beg >= row_end) MUST still execute flag handshake and advance seq.
// Prefill gr_norm NO_LOCAL toggle (default ON, fail-closed): skip loc_my write/read and re-pack bo4 in loop2.
static bool sym_tp3_gr_norm_no_local_enabled() noexcept {
    static const bool kOn = []() {
        const char* v = std::getenv("HERD_ROCM_SYM_TP3_GR_NORM_NO_LOCAL");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_SYM_TP3_GR_NORM_NO_LOCAL='%s' (expected unset, empty, '0', or '1')\n", v);
        std::abort();
    }();
    return kOn;
}

__device__ __forceinline__ float sym_tp3_block_max_256_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3])),
                 fmaxf(fmaxf(sw[4], sw[5]), fmaxf(sw[6], sw[7])));
}

__device__ __forceinline__ uint32_t sym_tp3_block_sum_u_256_shfl(uint32_t v, uint32_t* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
}

__device__ __forceinline__ float sym_tp3_block_sum_f_256_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
}

__device__ __forceinline__ uint32_t sym_tp3_pack4_u8_from_f4(float4 v, float inv, uint32_t& lsum) {
    int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
    const uint32_t u0 = uint32_t(q0 + 128);
    const uint32_t u1 = uint32_t(q1 + 128);
    const uint32_t u2 = uint32_t(q2 + 128);
    const uint32_t u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

__device__ __forceinline__ float4 sym_tp3_ld_vol_f4(const float4* p) {
    const uint4 u = sym_tp3_ld_vol_u4(reinterpret_cast<const uint4*>(p));
    float4 f; f.x = __uint_as_float(u.x); f.y = __uint_as_float(u.y); f.z = __uint_as_float(u.z); f.w = __uint_as_float(u.w); return f;
}

template <bool NOFENCE = false, bool NO_LOCAL = false, bool QUANT_XN = false, bool RING_STAGGER = false, bool BATCH4_RMS = false, bool FP32_CAUSAL = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_bulk_fp16_gr_norm_kernel(int rank,
                                           float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inject,
                                           const float* __restrict__ w_norm,
                                           float* __restrict__ gr_xn,
                                           uint32_t* __restrict__ my_local,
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
                                           int rows,
                                           float eps,
                                           uint32_t* __restrict__ x_u32_out,
                                           float* __restrict__ x_scales,
                                           uint32_t* __restrict__ x_sums) {
    __shared__ float s_tot[2048];
    __shared__ float s_a[256];
    __shared__ float s_inv;
    __shared__ float s_gw[4];
    __shared__ float s_qmax[8];
    __shared__ uint32_t s_qsum[8];

    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);
    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);

    const int rows_per_cta = (rows + n_ctas - 1) / n_ctas;
    const int row_beg = cta * rows_per_cta;
    const int row_end = min(rows, row_beg + rows_per_cta);

    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        const float4 a0 = bo4[size_t(i) * 2u];
        const float4 a1 = bo4[size_t(i) * 2u + 1u];
        if constexpr (FP32_CAUSAL) {
            float4* __restrict__ df = reinterpret_cast<float4*>(dst_my);
            df[size_t(i) * 2u] = a0;
            df[size_t(i) * 2u + 1u] = a1;
            if constexpr (!NO_LOCAL) {
                float4* __restrict__ lf = reinterpret_cast<float4*>(loc_my);
                lf[size_t(i) * 2u] = a0;
                lf[size_t(i) * 2u + 1u] = a1;
            }
        } else {
            const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
            dst_my[i] = pk;
            if constexpr (!NO_LOCAL) {
                loc_my[i] = pk;
            }
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        if constexpr (NOFENCE) {
            sym_tp3_wait_flag_backoff_nofence((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
            sym_tp3_wait_flag_backoff_nofence((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
            __threadfence_system();
        } else {
            sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
            sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
        }
    }
    __syncthreads();

    uint4* __restrict__ scratch_a = loc_my + size_t(rows) * 256u;
    if constexpr (RING_STAGGER) {
        for (int row = row_beg; row < row_end; ++row) {
            const int i = row * 256 + tid;
            scratch_a[i] = sym_tp3_ld_vol_u4(src_a + i);
        }
        __syncthreads();
        if (tid == 0) {
            const size_t f_off1 = size_t(cta) * size_t(kSymTp3FlagStride) + 1u;
            sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off1, seq);
            if constexpr (NOFENCE) {
                sym_tp3_wait_flag_backoff_nofence((slot ? peer_a_flag1 : peer_a_flag0) + f_off1, seq);
                __threadfence_system();
            } else {
                sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off1, seq);
            }
        }
        __syncthreads();
    }

    float4* __restrict__ s_tot4 = reinterpret_cast<float4*>(s_tot);
    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        float4 m0, m1, a0, a1, b0, b1;
        if constexpr (FP32_CAUSAL) {
            if constexpr (NO_LOCAL) {
                m0 = bo4[size_t(i) * 2u];
                m1 = bo4[size_t(i) * 2u + 1u];
            } else {
                const float4* __restrict__ lf = reinterpret_cast<const float4*>(loc_my);
                m0 = lf[size_t(i) * 2u];
                m1 = lf[size_t(i) * 2u + 1u];
            }
            const float4* __restrict__ saf = reinterpret_cast<const float4*>(src_a);
            const float4* __restrict__ sbf = reinterpret_cast<const float4*>(src_b);
            a0 = sym_tp3_ld_vol_f4(saf + size_t(i) * 2u);
            a1 = sym_tp3_ld_vol_f4(saf + size_t(i) * 2u + 1u);
            b0 = sym_tp3_ld_vol_f4(sbf + size_t(i) * 2u);
            b1 = sym_tp3_ld_vol_f4(sbf + size_t(i) * 2u + 1u);
        } else {
            if constexpr (NO_LOCAL) {
                const float4 la0 = bo4[size_t(i) * 2u];
                const float4 la1 = bo4[size_t(i) * 2u + 1u];
                const uint4 pk_m = sym_tp3_pack_f4x2_to_h8(la0, la1);
                sym_tp3_unpack_h8_to_f4x2(pk_m, m0, m1);
            } else {
                sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
            }
            if constexpr (RING_STAGGER) {
                sym_tp3_unpack_h8_to_f4x2(scratch_a[i], a0, a1);
            } else {
                sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
            }
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        }
        float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
        sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
        sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
        s_tot4[tid * 2]     = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
        s_tot4[tid * 2 + 1] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
        if (tid < 4) {
            s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-(prev_inject[size_t(row) * 4u + size_t(tid)] / 4.0f))));
        }
        __syncthreads();

        const float4 t0 = s_tot4[tid];
        const float4 t1 = s_tot4[256 + tid];
        float4 qv0, qv1, qv2, qv3, qv4, qv5, qv6, qv7;

        if constexpr (BATCH4_RMS) {
            float ss_arr[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float gw = s_gw[c];
                const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
                float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io) + rc_off;
                float4 c0 = r4[tid];
                float4 c1 = r4[256 + tid];
                c0.x = fmaf(t0.x, gw, c0.x); c0.y = fmaf(t0.y, gw, c0.y);
                c0.z = fmaf(t0.z, gw, c0.z); c0.w = fmaf(t0.w, gw, c0.w);
                c1.x = fmaf(t1.x, gw, c1.x); c1.y = fmaf(t1.y, gw, c1.y);
                c1.z = fmaf(t1.z, gw, c1.z); c1.w = fmaf(t1.w, gw, c1.w);
                r4[tid] = c0;
                r4[256 + tid] = c1;
                if (c == 0) { qv0 = c0; qv1 = c1; }
                else if (c == 1) { qv2 = c0; qv3 = c1; }
                else if (c == 2) { qv4 = c0; qv5 = c1; }
                else { qv6 = c0; qv7 = c1; }
                float ss = 0.0f;
                ss = fmaf(c0.x, c0.x, ss);
                ss = fmaf(c0.y, c0.y, ss);
                ss = fmaf(c0.z, c0.z, ss);
                ss = fmaf(c0.w, c0.w, ss);
                ss = fmaf(c1.x, c1.x, ss);
                ss = fmaf(c1.y, c1.y, ss);
                ss = fmaf(c1.z, c1.z, ss);
                ss = fmaf(c1.w, c1.w, ss);
                ss_arr[c] = ss;
            }
            // 无竞态复用: t0/t1 已读完，每线程只写自己的 s_tot4[tid]
            s_tot4[tid] = make_float4(ss_arr[0], ss_arr[1], ss_arr[2], ss_arr[3]);
            __syncthreads();
            if (tid < 16) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float4 v = s_tot4[tid + (k << 4)];
                    acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
                }
                s_a[tid]      = acc0;
                s_a[16 + tid] = acc1;
                s_a[32 + tid] = acc2;
                s_a[48 + tid] = acc3;
            }
            __syncthreads();
            if (tid < 4) {
                const float* a = s_a + (tid << 4);
                const float s0 = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
                const float s1 = ((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15]));
                s_a[64 + tid] = rsqrtf((s0 + s1) / 2048.0f + eps);
            }
            __syncthreads();
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float inv = s_a[64 + c];
                const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
                const size_t wn_off = size_t(c) * 512u;
                float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn) + rc_off;
                const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm) + wn_off;
                const float4 c0 = (c == 0) ? qv0 : ((c == 1) ? qv2 : ((c == 2) ? qv4 : qv6));
                const float4 c1 = (c == 0) ? qv1 : ((c == 1) ? qv3 : ((c == 2) ? qv5 : qv7));
                const float4 w0 = wn4[tid];
                const float4 w1 = wn4[256 + tid];
                float4 x0, x1;
                x0.x = (c0.x * inv) * w0.x; x0.y = (c0.y * inv) * w0.y; x0.z = (c0.z * inv) * w0.z; x0.w = (c0.w * inv) * w0.w;
                x1.x = (c1.x * inv) * w1.x; x1.y = (c1.y * inv) * w1.y; x1.z = (c1.z * inv) * w1.z; x1.w = (c1.w * inv) * w1.w;
                xn4[tid] = x0;
                xn4[256 + tid] = x1;
                if constexpr (QUANT_XN) {
                    if (c == 0) { qv0 = x0; qv1 = x1; }
                    else if (c == 1) { qv2 = x0; qv3 = x1; }
                    else if (c == 2) { qv4 = x0; qv5 = x1; }
                    else { qv6 = x0; qv7 = x1; }
                }
            }
            if constexpr (!QUANT_XN) {
                __syncthreads();
            }
        } else {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float gw = s_gw[c];
            const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
            const size_t wn_off = size_t(c) * 512u;
            float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io) + rc_off;
            float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn) + rc_off;
            const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm) + wn_off;

            float4 c0 = r4[tid];
            float4 c1 = r4[256 + tid];
            c0.x = fmaf(t0.x, gw, c0.x); c0.y = fmaf(t0.y, gw, c0.y);
            c0.z = fmaf(t0.z, gw, c0.z); c0.w = fmaf(t0.w, gw, c0.w);
            c1.x = fmaf(t1.x, gw, c1.x); c1.y = fmaf(t1.y, gw, c1.y);
            c1.z = fmaf(t1.z, gw, c1.z); c1.w = fmaf(t1.w, gw, c1.w);
            r4[tid] = c0;
            r4[256 + tid] = c1;

            float ss = 0.0f;
            ss = fmaf(c0.x, c0.x, ss);
            ss = fmaf(c0.y, c0.y, ss);
            ss = fmaf(c0.z, c0.z, ss);
            ss = fmaf(c0.w, c0.w, ss);
            ss = fmaf(c1.x, c1.x, ss);
            ss = fmaf(c1.y, c1.y, ss);
            ss = fmaf(c1.z, c1.z, ss);
            ss = fmaf(c1.w, c1.w, ss);
            s_a[tid] = ss;
            __syncthreads();
            if (tid < 16) {
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k) acc += s_a[tid + (k << 4)];
                s_a[tid] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                const float s0 = ((s_a[0] + s_a[1]) + (s_a[2] + s_a[3])) + ((s_a[4] + s_a[5]) + (s_a[6] + s_a[7]));
                const float s1 = ((s_a[8] + s_a[9]) + (s_a[10] + s_a[11])) + ((s_a[12] + s_a[13]) + (s_a[14] + s_a[15]));
                s_inv = rsqrtf((s0 + s1) / 2048.0f + eps);
            }
            __syncthreads();
            const float inv = s_inv;
            const float4 w0 = wn4[tid];
            const float4 w1 = wn4[256 + tid];
            float4 x0, x1;
            x0.x = c0.x * inv * w0.x; x0.y = c0.y * inv * w0.y; x0.z = c0.z * inv * w0.z; x0.w = c0.w * inv * w0.w;
            x1.x = c1.x * inv * w1.x; x1.y = c1.y * inv * w1.y; x1.z = c1.z * inv * w1.z; x1.w = c1.w * inv * w1.w;
            xn4[tid] = x0;
            xn4[256 + tid] = x1;
            if constexpr (QUANT_XN) {
                if (c == 0) { qv0 = x0; qv1 = x1; }
                else if (c == 1) { qv2 = x0; qv3 = x1; }
                else if (c == 2) { qv4 = x0; qv5 = x1; }
                else { qv6 = x0; qv7 = x1; }
            }
            if constexpr (NO_LOCAL) {
                if (c < 3) __syncthreads();
            } else {
                __syncthreads();
            }
        }
        }
        if constexpr (QUANT_XN) {
            float amax = fmaxf(fmaxf(fabsf(qv0.x), fabsf(qv0.y)), fmaxf(fabsf(qv0.z), fabsf(qv0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv1.x), fabsf(qv1.y)), fmaxf(fabsf(qv1.z), fabsf(qv1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv2.x), fabsf(qv2.y)), fmaxf(fabsf(qv2.z), fabsf(qv2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv3.x), fabsf(qv3.y)), fmaxf(fabsf(qv3.z), fabsf(qv3.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv4.x), fabsf(qv4.y)), fmaxf(fabsf(qv4.z), fabsf(qv4.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv5.x), fabsf(qv5.y)), fmaxf(fabsf(qv5.z), fabsf(qv5.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv6.x), fabsf(qv6.y)), fmaxf(fabsf(qv6.z), fabsf(qv6.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv7.x), fabsf(qv7.y)), fmaxf(fabsf(qv7.z), fabsf(qv7.w))));
            const float row_amax = sym_tp3_block_max_256_shfl(amax, s_qmax);
            const float qscale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t* qdst = x_u32_out + size_t(row) * 2048u;
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                qdst[tid]        = sym_tp3_pack4_u8_from_f4(qv0, qinv, lsum);
                qdst[tid + 256]  = sym_tp3_pack4_u8_from_f4(qv1, qinv, lsum);
                qdst[tid + 512]  = sym_tp3_pack4_u8_from_f4(qv2, qinv, lsum);
                qdst[tid + 768]  = sym_tp3_pack4_u8_from_f4(qv3, qinv, lsum);
                qdst[tid + 1024] = sym_tp3_pack4_u8_from_f4(qv4, qinv, lsum);
                qdst[tid + 1280] = sym_tp3_pack4_u8_from_f4(qv5, qinv, lsum);
                qdst[tid + 1536] = sym_tp3_pack4_u8_from_f4(qv6, qinv, lsum);
                qdst[tid + 1792] = sym_tp3_pack4_u8_from_f4(qv7, qinv, lsum);
            } else {
                qdst[tid] = 0x80808080u; qdst[tid + 256] = 0x80808080u;
                qdst[tid + 512] = 0x80808080u; qdst[tid + 768] = 0x80808080u;
                qdst[tid + 1024] = 0x80808080u; qdst[tid + 1280] = 0x80808080u;
                qdst[tid + 1536] = 0x80808080u; qdst[tid + 1792] = 0x80808080u;
                lsum = 32u * 128u;
            }
            const uint32_t qsum = sym_tp3_block_sum_u_256_shfl(lsum, s_qsum);
            if (tid == 0) {
                x_scales[row] = qscale;
                x_sums[row] = qsum;
            }
            __syncthreads();
        }
    }
    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(n_ctas));
}

template <bool NOFENCE = false, bool QUANT_XN = false, bool NO_LOCAL = false, bool SHFL_RMS = false, bool BATCH4_RMS = false, bool FP32_CAUSAL = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_kernel(int rank,
                                                   float* __restrict__ r_io,
                                                   const float* __restrict__ fo_in,
                                                   const float* __restrict__ d_buf,
                                                   const int32_t* __restrict__ ids,
                                                   const float* __restrict__ wts,
                                                   int n_used,
                                                   const float* __restrict__ prev_inject,
                                                   const float* __restrict__ w_norm,
                                                   float* __restrict__ gr_xn,
                                                   uint32_t* __restrict__ my_local,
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
                                                   int rows,
                                                   float eps,
                                                   uint32_t* __restrict__ x_u32_out,
                                                   float* __restrict__ x_scales,
                                                   uint32_t* __restrict__ x_sums) {
    __shared__ float s_tot[2048];
    __shared__ float s_a[256];
    __shared__ float s_inv;
    __shared__ float s_gw[4];
    __shared__ float s_qmax[8];
    __shared__ uint32_t s_qsum[8];

    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);
    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_in);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);

    const int rows_per_cta = (rows + n_ctas - 1) / n_ctas;
    const int row_beg = cta * rows_per_cta;
    const int row_end = min(rows, row_beg + rows_per_cta);
    const size_t j4_0 = size_t(tid) * 2u;
    const size_t j4_1 = j4_0 + 1u;

    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        float4 a0 = fo4[size_t(i) * 2u];
        float4 a1 = fo4[size_t(i) * 2u + 1u];
        const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
        const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
        for (int k = 0; k < n_used; ++k) {
            if (row_ids[k] >= 0) {
                const float w = row_wts[k];
                const size_t base = size_t(row * n_used + k) * 512u;
                const float4 dv0 = d4[base + j4_0];
                const float4 dv1 = d4[base + j4_1];
                a0.x += w * dv0.x; a0.y += w * dv0.y; a0.z += w * dv0.z; a0.w += w * dv0.w;
                a1.x += w * dv1.x; a1.y += w * dv1.y; a1.z += w * dv1.z; a1.w += w * dv1.w;
            }
        }
        if constexpr (FP32_CAUSAL) {
            float4* __restrict__ df = reinterpret_cast<float4*>(dst_my);
            df[size_t(i) * 2u] = a0;
            df[size_t(i) * 2u + 1u] = a1;
            if constexpr (!NO_LOCAL) {
                float4* __restrict__ lf = reinterpret_cast<float4*>(loc_my);
                lf[size_t(i) * 2u] = a0;
                lf[size_t(i) * 2u + 1u] = a1;
            }
        } else {
            const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
            dst_my[i] = pk;
            if constexpr (!NO_LOCAL) {
                loc_my[i] = pk;
            }
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        if constexpr (NOFENCE) {
            sym_tp3_wait_flag_backoff_nofence((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
            sym_tp3_wait_flag_backoff_nofence((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
            __threadfence_system();
        } else {
            sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
            sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
        }
    }
    __syncthreads();

    float4* __restrict__ s_tot4 = reinterpret_cast<float4*>(s_tot);
    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        float4 m0, m1, a0, a1, b0, b1;
        if constexpr (FP32_CAUSAL) {
            const float4* __restrict__ mf = reinterpret_cast<const float4*>(NO_LOCAL ? dst_my : loc_my);
            const float4* __restrict__ saf = reinterpret_cast<const float4*>(src_a);
            const float4* __restrict__ sbf = reinterpret_cast<const float4*>(src_b);
            m0 = mf[size_t(i) * 2u];
            m1 = mf[size_t(i) * 2u + 1u];
            a0 = sym_tp3_ld_vol_f4(saf + size_t(i) * 2u);
            a1 = sym_tp3_ld_vol_f4(saf + size_t(i) * 2u + 1u);
            b0 = sym_tp3_ld_vol_f4(sbf + size_t(i) * 2u);
            b1 = sym_tp3_ld_vol_f4(sbf + size_t(i) * 2u + 1u);
        } else {
            if constexpr (NO_LOCAL) {
                sym_tp3_unpack_h8_to_f4x2(dst_my[i], m0, m1);
            } else {
                sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
            }
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        }
        float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
        sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
        sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
        s_tot4[tid * 2]     = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
        s_tot4[tid * 2 + 1] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
        if (tid < 4) {
            s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-(prev_inject[size_t(row) * 4u + size_t(tid)] / 4.0f))));
        }
        __syncthreads();

        const float4 t0 = s_tot4[tid];
        const float4 t1 = s_tot4[256 + tid];
        float4 qv0, qv1, qv2, qv3, qv4, qv5, qv6, qv7;

        if constexpr (BATCH4_RMS) {
            float ss_arr[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float gw = s_gw[c];
                const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
                float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io) + rc_off;
                float4 c0 = r4[tid];
                float4 c1 = r4[256 + tid];
                c0.x = fmaf(t0.x, gw, c0.x); c0.y = fmaf(t0.y, gw, c0.y);
                c0.z = fmaf(t0.z, gw, c0.z); c0.w = fmaf(t0.w, gw, c0.w);
                c1.x = fmaf(t1.x, gw, c1.x); c1.y = fmaf(t1.y, gw, c1.y);
                c1.z = fmaf(t1.z, gw, c1.z); c1.w = fmaf(t1.w, gw, c1.w);
                r4[tid] = c0;
                r4[256 + tid] = c1;
                if (c == 0) { qv0 = c0; qv1 = c1; }
                else if (c == 1) { qv2 = c0; qv3 = c1; }
                else if (c == 2) { qv4 = c0; qv5 = c1; }
                else { qv6 = c0; qv7 = c1; }
                float ss = 0.0f;
                ss = fmaf(c0.x, c0.x, ss);
                ss = fmaf(c0.y, c0.y, ss);
                ss = fmaf(c0.z, c0.z, ss);
                ss = fmaf(c0.w, c0.w, ss);
                ss = fmaf(c1.x, c1.x, ss);
                ss = fmaf(c1.y, c1.y, ss);
                ss = fmaf(c1.z, c1.z, ss);
                ss = fmaf(c1.w, c1.w, ss);
                ss_arr[c] = ss;
            }
            // 无竞态复用: t0/t1 已读完，每线程只写自己的 s_tot4[tid]
            s_tot4[tid] = make_float4(ss_arr[0], ss_arr[1], ss_arr[2], ss_arr[3]);
            __syncthreads();
            if (tid < 16) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float4 v = s_tot4[tid + (k << 4)];
                    acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
                }
                s_a[tid]      = acc0;
                s_a[16 + tid] = acc1;
                s_a[32 + tid] = acc2;
                s_a[48 + tid] = acc3;
            }
            __syncthreads();
            if (tid < 4) {
                const float* a = s_a + (tid << 4);
                const float s0 = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
                const float s1 = ((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15]));
                s_a[64 + tid] = rsqrtf((s0 + s1) / 2048.0f + eps);
            }
            __syncthreads();
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float inv = s_a[64 + c];
                const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
                const size_t wn_off = size_t(c) * 512u;
                float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn) + rc_off;
                const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm) + wn_off;
                const float4 c0 = (c == 0) ? qv0 : ((c == 1) ? qv2 : ((c == 2) ? qv4 : qv6));
                const float4 c1 = (c == 0) ? qv1 : ((c == 1) ? qv3 : ((c == 2) ? qv5 : qv7));
                const float4 w0 = wn4[tid];
                const float4 w1 = wn4[256 + tid];
                float4 x0, x1;
                x0.x = (c0.x * inv) * w0.x; x0.y = (c0.y * inv) * w0.y; x0.z = (c0.z * inv) * w0.z; x0.w = (c0.w * inv) * w0.w;
                x1.x = (c1.x * inv) * w1.x; x1.y = (c1.y * inv) * w1.y; x1.z = (c1.z * inv) * w1.z; x1.w = (c1.w * inv) * w1.w;
                xn4[tid] = x0;
                xn4[256 + tid] = x1;
                if constexpr (QUANT_XN) {
                    if (c == 0) { qv0 = x0; qv1 = x1; }
                    else if (c == 1) { qv2 = x0; qv3 = x1; }
                    else if (c == 2) { qv4 = x0; qv5 = x1; }
                    else { qv6 = x0; qv7 = x1; }
                }
            }
            if constexpr (!QUANT_XN) {
                __syncthreads();
            }
        } else {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float gw = s_gw[c];
            const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
            const size_t wn_off = size_t(c) * 512u;
            float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io) + rc_off;
            float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn) + rc_off;
            const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm) + wn_off;

            float4 c0 = r4[tid];
            float4 c1 = r4[256 + tid];
            c0.x = fmaf(t0.x, gw, c0.x); c0.y = fmaf(t0.y, gw, c0.y);
            c0.z = fmaf(t0.z, gw, c0.z); c0.w = fmaf(t0.w, gw, c0.w);
            c1.x = fmaf(t1.x, gw, c1.x); c1.y = fmaf(t1.y, gw, c1.y);
            c1.z = fmaf(t1.z, gw, c1.z); c1.w = fmaf(t1.w, gw, c1.w);
            r4[tid] = c0;
            r4[256 + tid] = c1;

            float ss = 0.0f;
            ss = fmaf(c0.x, c0.x, ss);
            ss = fmaf(c0.y, c0.y, ss);
            ss = fmaf(c0.z, c0.z, ss);
            ss = fmaf(c0.w, c0.w, ss);
            ss = fmaf(c1.x, c1.x, ss);
            ss = fmaf(c1.y, c1.y, ss);
            ss = fmaf(c1.z, c1.z, ss);
            ss = fmaf(c1.w, c1.w, ss);
            float inv;
            if constexpr (SHFL_RMS) {
                const float sum_ss = sym_tp3_block_sum_f_256_shfl(ss, s_a + (c << 3));
                inv = rsqrtf(sum_ss / 2048.0f + eps);
            } else {
                s_a[tid] = ss;
                __syncthreads();
                if (tid < 16) {
                    float acc = 0.0f;
#pragma unroll
                    for (int k = 0; k < 16; ++k) acc += s_a[tid + (k << 4)];
                    s_a[tid] = acc;
                }
                __syncthreads();
                if (tid == 0) {
                    const float s0 = ((s_a[0] + s_a[1]) + (s_a[2] + s_a[3])) + ((s_a[4] + s_a[5]) + (s_a[6] + s_a[7]));
                    const float s1 = ((s_a[8] + s_a[9]) + (s_a[10] + s_a[11])) + ((s_a[12] + s_a[13]) + (s_a[14] + s_a[15]));
                    s_inv = rsqrtf((s0 + s1) / 2048.0f + eps);
                }
                __syncthreads();
                inv = s_inv;
            }
            const float4 w0 = wn4[tid];
            const float4 w1 = wn4[256 + tid];
            float4 x0, x1;
            x0.x = c0.x * inv * w0.x; x0.y = c0.y * inv * w0.y; x0.z = c0.z * inv * w0.z; x0.w = c0.w * inv * w0.w;
            x1.x = c1.x * inv * w1.x; x1.y = c1.y * inv * w1.y; x1.z = c1.z * inv * w1.z; x1.w = c1.w * inv * w1.w;
            xn4[tid] = x0;
            xn4[256 + tid] = x1;
            if constexpr (QUANT_XN) {
                if (c == 0) { qv0 = x0; qv1 = x1; }
                else if (c == 1) { qv2 = x0; qv3 = x1; }
                else if (c == 2) { qv4 = x0; qv5 = x1; }
                else { qv6 = x0; qv7 = x1; }
            }
            if constexpr (!SHFL_RMS) {
                __syncthreads();
            }
        }
        }
        if constexpr (QUANT_XN) {
            float amax = fmaxf(fmaxf(fabsf(qv0.x), fabsf(qv0.y)), fmaxf(fabsf(qv0.z), fabsf(qv0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv1.x), fabsf(qv1.y)), fmaxf(fabsf(qv1.z), fabsf(qv1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv2.x), fabsf(qv2.y)), fmaxf(fabsf(qv2.z), fabsf(qv2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv3.x), fabsf(qv3.y)), fmaxf(fabsf(qv3.z), fabsf(qv3.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv4.x), fabsf(qv4.y)), fmaxf(fabsf(qv4.z), fabsf(qv4.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv5.x), fabsf(qv5.y)), fmaxf(fabsf(qv5.z), fabsf(qv5.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv6.x), fabsf(qv6.y)), fmaxf(fabsf(qv6.z), fabsf(qv6.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv7.x), fabsf(qv7.y)), fmaxf(fabsf(qv7.z), fabsf(qv7.w))));
            const float row_amax = sym_tp3_block_max_256_shfl(amax, s_qmax);
            const float qscale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t* qdst = x_u32_out + size_t(row) * 2048u;
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                qdst[tid]        = sym_tp3_pack4_u8_from_f4(qv0, qinv, lsum);
                qdst[tid + 256]  = sym_tp3_pack4_u8_from_f4(qv1, qinv, lsum);
                qdst[tid + 512]  = sym_tp3_pack4_u8_from_f4(qv2, qinv, lsum);
                qdst[tid + 768]  = sym_tp3_pack4_u8_from_f4(qv3, qinv, lsum);
                qdst[tid + 1024] = sym_tp3_pack4_u8_from_f4(qv4, qinv, lsum);
                qdst[tid + 1280] = sym_tp3_pack4_u8_from_f4(qv5, qinv, lsum);
                qdst[tid + 1536] = sym_tp3_pack4_u8_from_f4(qv6, qinv, lsum);
                qdst[tid + 1792] = sym_tp3_pack4_u8_from_f4(qv7, qinv, lsum);
            } else {
                qdst[tid] = 0x80808080u; qdst[tid + 256] = 0x80808080u;
                qdst[tid + 512] = 0x80808080u; qdst[tid + 768] = 0x80808080u;
                qdst[tid + 1024] = 0x80808080u; qdst[tid + 1280] = 0x80808080u;
                qdst[tid + 1536] = 0x80808080u; qdst[tid + 1792] = 0x80808080u;
                lsum = 32u * 128u;
            }
            const uint32_t qsum = sym_tp3_block_sum_u_256_shfl(lsum, s_qsum);
            if (tid == 0) {
                x_scales[row] = qscale;
                x_sums[row] = qsum;
            }
            __syncthreads();
        }
    }
    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(n_ctas));
}

template <bool NOFENCE = false, bool NO_LOCAL = false, bool QUANT_XN = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_bulk_fp16_gr_norm_p2p_kernel(int rank,
                                           float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inject,
                                           const float* __restrict__ w_norm,
                                           float* __restrict__ gr_xn,
                                           uint32_t* __restrict__ my_local,
                                           uint32_t* __restrict__ peer_a_rx0,
                                           uint32_t* __restrict__ peer_a_rx1,
                                           uint32_t* __restrict__ peer_b_rx0,
                                           uint32_t* __restrict__ peer_b_rx1,
                                           const uint32_t* __restrict__ my_rx_from_a0,
                                           const uint32_t* __restrict__ my_rx_from_a1,
                                           const uint32_t* __restrict__ my_rx_from_b0,
                                           const uint32_t* __restrict__ my_rx_from_b1,
                                           volatile uint32_t* peer_a_flag0,
                                           volatile uint32_t* peer_a_flag1,
                                           volatile uint32_t* peer_b_flag0,
                                           volatile uint32_t* peer_b_flag1,
                                           volatile uint32_t* my_flag_from_a0,
                                           volatile uint32_t* my_flag_from_a1,
                                           volatile uint32_t* my_flag_from_b0,
                                           volatile uint32_t* my_flag_from_b1,
                                           volatile uint32_t* my_ack_from_a0,
                                           volatile uint32_t* my_ack_from_a1,
                                           volatile uint32_t* my_ack_from_b0,
                                           volatile uint32_t* my_ack_from_b1,
                                           volatile uint32_t* peer_a_ack0,
                                           volatile uint32_t* peer_a_ack1,
                                           volatile uint32_t* peer_b_ack0,
                                           volatile uint32_t* peer_b_ack1,
                                           uint32_t* __restrict__ local_seq,
                                           uint32_t* __restrict__ local_done_cnt,
                                           int rows,
                                           float eps,
                                           uint32_t* __restrict__ x_u32_out,
                                           float* __restrict__ x_scales,
                                           uint32_t* __restrict__ x_sums) {
    __shared__ float s_tot[2048];
    __shared__ float s_a[256];
    __shared__ float s_inv;
    __shared__ float s_gw[4];
    __shared__ float s_qmax[8];
    __shared__ uint32_t s_qsum[8];

    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint32_t wait_seq = (seq > 2u) ? (seq - 2u) : 0u;
    if (wait_seq > 0u) {
        if (tid == 0) {
            const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_a1 : my_ack_from_a0) + f_off, wait_seq);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_b1 : my_ack_from_b0) + f_off, wait_seq);
        }
        __syncthreads();
    }
    uint4* __restrict__ dst_pa = reinterpret_cast<uint4*>(slot ? peer_a_rx1 : peer_a_rx0);
    uint4* __restrict__ dst_pb = reinterpret_cast<uint4*>(slot ? peer_b_rx1 : peer_b_rx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? my_rx_from_a1 : my_rx_from_a0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? my_rx_from_b1 : my_rx_from_b0);
    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);

    const int rows_per_cta = (rows + n_ctas - 1) / n_ctas;
    const int row_beg = cta * rows_per_cta;
    const int row_end = min(rows, row_beg + rows_per_cta);

    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        const float4 a0 = bo4[size_t(i) * 2u];
        const float4 a1 = bo4[size_t(i) * 2u + 1u];
        const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
        dst_pa[i] = pk;
        dst_pb[i] = pk;
        if constexpr (!NO_LOCAL) {
            loc_my[i] = pk;
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
        if constexpr (NOFENCE) {
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
            __threadfence_system();
        } else {
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
        }
    }
    __syncthreads();

    float4* __restrict__ s_tot4 = reinterpret_cast<float4*>(s_tot);
    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        float4 m0, m1, a0, a1, b0, b1;
        if constexpr (NO_LOCAL) {
            const float4 la0 = bo4[size_t(i) * 2u];
            const float4 la1 = bo4[size_t(i) * 2u + 1u];
            const uint4 pk_m = sym_tp3_pack_f4x2_to_h8(la0, la1);
            sym_tp3_unpack_h8_to_f4x2(pk_m, m0, m1);
        } else {
            sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
        }
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
        sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
        sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
        s_tot4[tid * 2]     = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
        s_tot4[tid * 2 + 1] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
        if (tid < 4) {
            s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-(prev_inject[size_t(row) * 4u + size_t(tid)] / 4.0f))));
        }
        __syncthreads();

        const float4 t0 = s_tot4[tid];
        const float4 t1 = s_tot4[256 + tid];
        float4 qv0, qv1, qv2, qv3, qv4, qv5, qv6, qv7;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float gw = s_gw[c];
            const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
            const size_t wn_off = size_t(c) * 512u;
            float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io) + rc_off;
            float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn) + rc_off;
            const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm) + wn_off;

            float4 c0 = r4[tid];
            float4 c1 = r4[256 + tid];
            c0.x = fmaf(t0.x, gw, c0.x); c0.y = fmaf(t0.y, gw, c0.y);
            c0.z = fmaf(t0.z, gw, c0.z); c0.w = fmaf(t0.w, gw, c0.w);
            c1.x = fmaf(t1.x, gw, c1.x); c1.y = fmaf(t1.y, gw, c1.y);
            c1.z = fmaf(t1.z, gw, c1.z); c1.w = fmaf(t1.w, gw, c1.w);
            r4[tid] = c0;
            r4[256 + tid] = c1;

            float ss = 0.0f;
            ss = fmaf(c0.x, c0.x, ss);
            ss = fmaf(c0.y, c0.y, ss);
            ss = fmaf(c0.z, c0.z, ss);
            ss = fmaf(c0.w, c0.w, ss);
            ss = fmaf(c1.x, c1.x, ss);
            ss = fmaf(c1.y, c1.y, ss);
            ss = fmaf(c1.z, c1.z, ss);
            ss = fmaf(c1.w, c1.w, ss);
            s_a[tid] = ss;
            __syncthreads();
            if (tid < 16) {
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k) acc += s_a[tid + (k << 4)];
                s_a[tid] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                const float s0 = ((s_a[0] + s_a[1]) + (s_a[2] + s_a[3])) + ((s_a[4] + s_a[5]) + (s_a[6] + s_a[7]));
                const float s1 = ((s_a[8] + s_a[9]) + (s_a[10] + s_a[11])) + ((s_a[12] + s_a[13]) + (s_a[14] + s_a[15]));
                s_inv = rsqrtf((s0 + s1) / 2048.0f + eps);
            }
            __syncthreads();
            const float inv = s_inv;
            const float4 w0 = wn4[tid];
            const float4 w1 = wn4[256 + tid];
            float4 x0, x1;
            x0.x = c0.x * inv * w0.x; x0.y = c0.y * inv * w0.y; x0.z = c0.z * inv * w0.z; x0.w = c0.w * inv * w0.w;
            x1.x = c1.x * inv * w1.x; x1.y = c1.y * inv * w1.y; x1.z = c1.z * inv * w1.z; x1.w = c1.w * inv * w1.w;
            xn4[tid] = x0;
            xn4[256 + tid] = x1;
            if constexpr (QUANT_XN) {
                if (c == 0) { qv0 = x0; qv1 = x1; }
                else if (c == 1) { qv2 = x0; qv3 = x1; }
                else if (c == 2) { qv4 = x0; qv5 = x1; }
                else { qv6 = x0; qv7 = x1; }
            }
            if constexpr (NO_LOCAL) {
                if (c < 3) __syncthreads();
            } else {
                __syncthreads();
            }
        }
        if constexpr (QUANT_XN) {
            float amax = fmaxf(fmaxf(fabsf(qv0.x), fabsf(qv0.y)), fmaxf(fabsf(qv0.z), fabsf(qv0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv1.x), fabsf(qv1.y)), fmaxf(fabsf(qv1.z), fabsf(qv1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv2.x), fabsf(qv2.y)), fmaxf(fabsf(qv2.z), fabsf(qv2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv3.x), fabsf(qv3.y)), fmaxf(fabsf(qv3.z), fabsf(qv3.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv4.x), fabsf(qv4.y)), fmaxf(fabsf(qv4.z), fabsf(qv4.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv5.x), fabsf(qv5.y)), fmaxf(fabsf(qv5.z), fabsf(qv5.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv6.x), fabsf(qv6.y)), fmaxf(fabsf(qv6.z), fabsf(qv6.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv7.x), fabsf(qv7.y)), fmaxf(fabsf(qv7.z), fabsf(qv7.w))));
            const float row_amax = sym_tp3_block_max_256_shfl(amax, s_qmax);
            const float qscale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t* qdst = x_u32_out + size_t(row) * 2048u;
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                qdst[tid]        = sym_tp3_pack4_u8_from_f4(qv0, qinv, lsum);
                qdst[tid + 256]  = sym_tp3_pack4_u8_from_f4(qv1, qinv, lsum);
                qdst[tid + 512]  = sym_tp3_pack4_u8_from_f4(qv2, qinv, lsum);
                qdst[tid + 768]  = sym_tp3_pack4_u8_from_f4(qv3, qinv, lsum);
                qdst[tid + 1024] = sym_tp3_pack4_u8_from_f4(qv4, qinv, lsum);
                qdst[tid + 1280] = sym_tp3_pack4_u8_from_f4(qv5, qinv, lsum);
                qdst[tid + 1536] = sym_tp3_pack4_u8_from_f4(qv6, qinv, lsum);
                qdst[tid + 1792] = sym_tp3_pack4_u8_from_f4(qv7, qinv, lsum);
            } else {
                qdst[tid] = 0x80808080u; qdst[tid + 256] = 0x80808080u;
                qdst[tid + 512] = 0x80808080u; qdst[tid + 768] = 0x80808080u;
                qdst[tid + 1024] = 0x80808080u; qdst[tid + 1280] = 0x80808080u;
                qdst[tid + 1536] = 0x80808080u; qdst[tid + 1792] = 0x80808080u;
                lsum = 32u * 128u;
            }
            const uint32_t qsum = sym_tp3_block_sum_u_256_shfl(lsum, s_qsum);
            if (tid == 0) {
                x_scales[row] = qscale;
                x_sums[row] = qsum;
            }
            __syncthreads();
        }
    }
    __syncthreads();
        if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_ack1 : peer_a_ack0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_ack1 : peer_b_ack0) + f_off, seq);
        sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(n_ctas));
    }
}

template <bool NOFENCE = false, bool QUANT_XN = false, bool SHFL_RMS = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_p2p_kernel(int rank,
                                                   float* __restrict__ r_io,
                                                   const float* __restrict__ fo_in,
                                                   const float* __restrict__ d_buf,
                                                   const int32_t* __restrict__ ids,
                                                   const float* __restrict__ wts,
                                                   int n_used,
                                                   const float* __restrict__ prev_inject,
                                                   const float* __restrict__ w_norm,
                                                   float* __restrict__ gr_xn,
                                                   uint32_t* __restrict__ my_local,
                                                   uint32_t* __restrict__ peer_a_rx0,
                                                   uint32_t* __restrict__ peer_a_rx1,
                                                   uint32_t* __restrict__ peer_b_rx0,
                                                   uint32_t* __restrict__ peer_b_rx1,
                                                   const uint32_t* __restrict__ my_rx_from_a0,
                                                   const uint32_t* __restrict__ my_rx_from_a1,
                                                   const uint32_t* __restrict__ my_rx_from_b0,
                                                   const uint32_t* __restrict__ my_rx_from_b1,
                                                   volatile uint32_t* peer_a_flag0,
                                                   volatile uint32_t* peer_a_flag1,
                                                   volatile uint32_t* peer_b_flag0,
                                                   volatile uint32_t* peer_b_flag1,
                                                   volatile uint32_t* my_flag_from_a0,
                                                   volatile uint32_t* my_flag_from_a1,
                                                   volatile uint32_t* my_flag_from_b0,
                                                   volatile uint32_t* my_flag_from_b1,
                                                   volatile uint32_t* my_ack_from_a0,
                                                   volatile uint32_t* my_ack_from_a1,
                                                   volatile uint32_t* my_ack_from_b0,
                                                   volatile uint32_t* my_ack_from_b1,
                                                   volatile uint32_t* peer_a_ack0,
                                                   volatile uint32_t* peer_a_ack1,
                                                   volatile uint32_t* peer_b_ack0,
                                                   volatile uint32_t* peer_b_ack1,
                                                   uint32_t* __restrict__ local_seq,
                                                   uint32_t* __restrict__ local_done_cnt,
                                                   int rows,
                                                   float eps,
                                                   uint32_t* __restrict__ x_u32_out,
                                                   float* __restrict__ x_scales,
                                                   uint32_t* __restrict__ x_sums) {
    __shared__ float s_tot[2048];
    __shared__ float s_a[256];
    __shared__ float s_inv;
    __shared__ float s_gw[4];
    __shared__ float s_qmax[8];
    __shared__ uint32_t s_qsum[8];

    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint32_t wait_seq = (seq > 2u) ? (seq - 2u) : 0u;
    if (wait_seq > 0u) {
        if (tid == 0) {
            const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_a1 : my_ack_from_a0) + f_off, wait_seq);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_b1 : my_ack_from_b0) + f_off, wait_seq);
        }
        __syncthreads();
    }
    uint4* __restrict__ dst_pa = reinterpret_cast<uint4*>(slot ? peer_a_rx1 : peer_a_rx0);
    uint4* __restrict__ dst_pb = reinterpret_cast<uint4*>(slot ? peer_b_rx1 : peer_b_rx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? my_rx_from_a1 : my_rx_from_a0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? my_rx_from_b1 : my_rx_from_b0);
    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_in);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);

    const int rows_per_cta = (rows + n_ctas - 1) / n_ctas;
    const int row_beg = cta * rows_per_cta;
    const int row_end = min(rows, row_beg + rows_per_cta);
    const size_t j4_0 = size_t(tid) * 2u;
    const size_t j4_1 = j4_0 + 1u;

    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        float4 a0 = fo4[size_t(i) * 2u];
        float4 a1 = fo4[size_t(i) * 2u + 1u];
        const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
        const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
        for (int k = 0; k < n_used; ++k) {
            if (row_ids[k] >= 0) {
                const float w = row_wts[k];
                const size_t base = size_t(row * n_used + k) * 512u;
                const float4 dv0 = d4[base + j4_0];
                const float4 dv1 = d4[base + j4_1];
                a0.x += w * dv0.x; a0.y += w * dv0.y; a0.z += w * dv0.z; a0.w += w * dv0.w;
                a1.x += w * dv1.x; a1.y += w * dv1.y; a1.z += w * dv1.z; a1.w += w * dv1.w;
            }
        }
        const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
        loc_my[i] = pk;
        dst_pa[i] = pk;
        dst_pb[i] = pk;
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
        if constexpr (NOFENCE) {
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
            __threadfence_system();
        } else {
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
        }
    }
    __syncthreads();

    float4* __restrict__ s_tot4 = reinterpret_cast<float4*>(s_tot);
    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        float4 m0, m1, a0, a1, b0, b1;
        sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
        sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
        sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
        s_tot4[tid * 2]     = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
        s_tot4[tid * 2 + 1] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
        if (tid < 4) {
            s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-(prev_inject[size_t(row) * 4u + size_t(tid)] / 4.0f))));
        }
        __syncthreads();

        const float4 t0 = s_tot4[tid];
        const float4 t1 = s_tot4[256 + tid];
        float4 qv0, qv1, qv2, qv3, qv4, qv5, qv6, qv7;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float gw = s_gw[c];
            const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
            const size_t wn_off = size_t(c) * 512u;
            float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io) + rc_off;
            float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn) + rc_off;
            const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm) + wn_off;

            float4 c0 = r4[tid];
            float4 c1 = r4[256 + tid];
            c0.x = fmaf(t0.x, gw, c0.x); c0.y = fmaf(t0.y, gw, c0.y);
            c0.z = fmaf(t0.z, gw, c0.z); c0.w = fmaf(t0.w, gw, c0.w);
            c1.x = fmaf(t1.x, gw, c1.x); c1.y = fmaf(t1.y, gw, c1.y);
            c1.z = fmaf(t1.z, gw, c1.z); c1.w = fmaf(t1.w, gw, c1.w);
            r4[tid] = c0;
            r4[256 + tid] = c1;

            float ss = 0.0f;
            ss = fmaf(c0.x, c0.x, ss);
            ss = fmaf(c0.y, c0.y, ss);
            ss = fmaf(c0.z, c0.z, ss);
            ss = fmaf(c0.w, c0.w, ss);
            ss = fmaf(c1.x, c1.x, ss);
            ss = fmaf(c1.y, c1.y, ss);
            ss = fmaf(c1.z, c1.z, ss);
            ss = fmaf(c1.w, c1.w, ss);
            float inv;
            if constexpr (SHFL_RMS) {
                const float sum_ss = sym_tp3_block_sum_f_256_shfl(ss, s_a + (c << 3));
                inv = rsqrtf(sum_ss / 2048.0f + eps);
            } else {
                s_a[tid] = ss;
                __syncthreads();
                if (tid < 16) {
                    float acc = 0.0f;
#pragma unroll
                    for (int k = 0; k < 16; ++k) acc += s_a[tid + (k << 4)];
                    s_a[tid] = acc;
                }
                __syncthreads();
                if (tid == 0) {
                    const float s0 = ((s_a[0] + s_a[1]) + (s_a[2] + s_a[3])) + ((s_a[4] + s_a[5]) + (s_a[6] + s_a[7]));
                    const float s1 = ((s_a[8] + s_a[9]) + (s_a[10] + s_a[11])) + ((s_a[12] + s_a[13]) + (s_a[14] + s_a[15]));
                    s_inv = rsqrtf((s0 + s1) / 2048.0f + eps);
                }
                __syncthreads();
                inv = s_inv;
            }
            const float4 w0 = wn4[tid];
            const float4 w1 = wn4[256 + tid];
            float4 x0, x1;
            x0.x = c0.x * inv * w0.x; x0.y = c0.y * inv * w0.y; x0.z = c0.z * inv * w0.z; x0.w = c0.w * inv * w0.w;
            x1.x = c1.x * inv * w1.x; x1.y = c1.y * inv * w1.y; x1.z = c1.z * inv * w1.z; x1.w = c1.w * inv * w1.w;
            xn4[tid] = x0;
            xn4[256 + tid] = x1;
            if constexpr (QUANT_XN) {
                if (c == 0) { qv0 = x0; qv1 = x1; }
                else if (c == 1) { qv2 = x0; qv3 = x1; }
                else if (c == 2) { qv4 = x0; qv5 = x1; }
                else { qv6 = x0; qv7 = x1; }
            }
            if constexpr (!SHFL_RMS) {
                __syncthreads();
            }
        }
        if constexpr (QUANT_XN) {
            float amax = fmaxf(fmaxf(fabsf(qv0.x), fabsf(qv0.y)), fmaxf(fabsf(qv0.z), fabsf(qv0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv1.x), fabsf(qv1.y)), fmaxf(fabsf(qv1.z), fabsf(qv1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv2.x), fabsf(qv2.y)), fmaxf(fabsf(qv2.z), fabsf(qv2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv3.x), fabsf(qv3.y)), fmaxf(fabsf(qv3.z), fabsf(qv3.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv4.x), fabsf(qv4.y)), fmaxf(fabsf(qv4.z), fabsf(qv4.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv5.x), fabsf(qv5.y)), fmaxf(fabsf(qv5.z), fabsf(qv5.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv6.x), fabsf(qv6.y)), fmaxf(fabsf(qv6.z), fabsf(qv6.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv7.x), fabsf(qv7.y)), fmaxf(fabsf(qv7.z), fabsf(qv7.w))));
            const float row_amax = sym_tp3_block_max_256_shfl(amax, s_qmax);
            const float qscale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t* qdst = x_u32_out + size_t(row) * 2048u;
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                qdst[tid]        = sym_tp3_pack4_u8_from_f4(qv0, qinv, lsum);
                qdst[tid + 256]  = sym_tp3_pack4_u8_from_f4(qv1, qinv, lsum);
                qdst[tid + 512]  = sym_tp3_pack4_u8_from_f4(qv2, qinv, lsum);
                qdst[tid + 768]  = sym_tp3_pack4_u8_from_f4(qv3, qinv, lsum);
                qdst[tid + 1024] = sym_tp3_pack4_u8_from_f4(qv4, qinv, lsum);
                qdst[tid + 1280] = sym_tp3_pack4_u8_from_f4(qv5, qinv, lsum);
                qdst[tid + 1536] = sym_tp3_pack4_u8_from_f4(qv6, qinv, lsum);
                qdst[tid + 1792] = sym_tp3_pack4_u8_from_f4(qv7, qinv, lsum);
            } else {
                qdst[tid] = 0x80808080u; qdst[tid + 256] = 0x80808080u;
                qdst[tid + 512] = 0x80808080u; qdst[tid + 768] = 0x80808080u;
                qdst[tid + 1024] = 0x80808080u; qdst[tid + 1280] = 0x80808080u;
                qdst[tid + 1536] = 0x80808080u; qdst[tid + 1792] = 0x80808080u;
                lsum = 32u * 128u;
            }
            const uint32_t qsum = sym_tp3_block_sum_u_256_shfl(lsum, s_qsum);
            if (tid == 0) {
                x_scales[row] = qscale;
                x_sums[row] = qsum;
            }
            __syncthreads();
        }
    }
    __syncthreads();
        if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_ack1 : peer_a_ack0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_ack1 : peer_b_ack0) + f_off, seq);
        sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(n_ctas));
    }
}

// Prefill Bulk Tik-Tok toggle (default OFF, fail-closed).
static bool sym_tp3_pf_tiktok_enabled() noexcept {
    static const bool kOn = []() {
        const char* v = std::getenv("HERD_ROCM_TP3_PF_TIKTOK");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_TP3_PF_TIKTOK='%s' (expected unset, empty, '0', or '1')\n", v);
        std::abort();
    }();
    return kOn;
}

template <bool FUSE_MOE>
__global__ void __launch_bounds__(256, 4)
sym_tp3_push_bulk_fp16_kernel(int rank,
                              const float* __restrict__ buf,
                              uint32_t* __restrict__ my_local,
                              size_t local_slot_u4,
                              uint32_t* __restrict__ my_tx0,
                              uint32_t* __restrict__ my_tx1,
                              volatile uint32_t* my_flag0,
                              volatile uint32_t* my_flag1,
                              volatile uint32_t* peer_a_ack0,
                              volatile uint32_t* peer_a_ack1,
                              volatile uint32_t* peer_b_ack0,
                              volatile uint32_t* peer_b_ack1,
                              const uint32_t* __restrict__ tt_epoch,
                              const uint32_t* __restrict__ local_seq,
                              uint32_t seq_off,
                              int n_vec8,
                              const float* __restrict__ d_buf,
                              const int32_t* __restrict__ ids,
                              const float* __restrict__ wts,
                              int n_used) {
    (void)rank;
    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u + seq_off;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint32_t prev_epoch = *tt_epoch;
    if (prev_epoch > 0u) {
        if (tid == 0) {
            const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
            sym_tp3_wait_flag_backoff((slot ? peer_a_ack1 : peer_a_ack0) + f_off, prev_epoch);
            sym_tp3_wait_flag_backoff((slot ? peer_b_ack1 : peer_b_ack0) + f_off, prev_epoch);
        }
        __syncthreads();
    }
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local) + (slot ? local_slot_u4 : 0u);
    const float4* __restrict__ io = reinterpret_cast<const float4*>(buf);

    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int beg = cta * chunk;
    const int end = min(n_vec8, beg + chunk);

    for (int i = beg + tid; i < end; i += 256) {
        float4 a0 = io[size_t(i) * 2u];
        float4 a1 = io[size_t(i) * 2u + 1u];
        if constexpr (FUSE_MOE) {
            const int row = i >> 8;
            const int col8 = i & 255;
            const size_t j4_0 = size_t(col8) * 2u;
            const size_t j4_1 = j4_0 + 1u;
            const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
            const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
            const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
            for (int k = 0; k < n_used; ++k) {
                if (row_ids[k] >= 0) {
                    const float w = row_wts[k];
                    const size_t base = size_t(row * n_used + k) * 512u;
                    const float4 dv0 = d4[base + j4_0];
                    const float4 dv1 = d4[base + j4_1];
                    a0.x += w * dv0.x; a0.y += w * dv0.y; a0.z += w * dv0.z; a0.w += w * dv0.w;
                    a1.x += w * dv1.x; a1.y += w * dv1.y; a1.z += w * dv1.z; a1.w += w * dv1.w;
                }
            }
        }
        const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
        dst_my[i] = pk;
        loc_my[i] = pk;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
    }
}

template <bool NOFENCE = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_bulk_fp16_kernel(int rank,
                                     float* __restrict__ buf,
                                     const uint32_t* __restrict__ my_local,
                                     size_t local_slot_u4,
                                     const uint32_t* __restrict__ peer_a_tx0,
                                     const uint32_t* __restrict__ peer_a_tx1,
                                     const uint32_t* __restrict__ peer_b_tx0,
                                     const uint32_t* __restrict__ peer_b_tx1,
                                     volatile uint32_t* peer_a_flag0,
                                     volatile uint32_t* peer_a_flag1,
                                     volatile uint32_t* peer_b_flag0,
                                     volatile uint32_t* peer_b_flag1,
                                     volatile uint32_t* my_ack0,
                                     volatile uint32_t* my_ack1,
                                     uint32_t* __restrict__ tt_epoch,
                                     uint32_t* __restrict__ tt_done_cnt,
                                     uint32_t* __restrict__ local_seq,
                                     uint32_t* __restrict__ local_done_cnt,
                                     uint32_t seq_off,
                                     uint32_t advance_n,
                                     int n_vec8) {
    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t base_seq = *local_seq;
    const uint32_t seq = base_seq + 1u + seq_off;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint32_t cur_epoch = (*tt_epoch) + 1u;
    const uint4* __restrict__ loc_my = reinterpret_cast<const uint4*>(my_local) + (slot ? local_slot_u4 : 0u);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        if constexpr (NOFENCE) {
            sym_tp3_wait_flag_backoff_nofence((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
            sym_tp3_wait_flag_backoff_nofence((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
            __threadfence_system();
        } else {
            sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
            sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
        }
    }
    __syncthreads();

    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int beg = cta * chunk;
    const int end = min(n_vec8, beg + chunk);

    for (int i = beg + tid; i < end; i += 256) {
        float4 m0, m1, a0, a1, b0, b1;
        sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
        sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
        sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
        io[size_t(i) * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
        io[size_t(i) * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
    }
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_ack1 : my_ack0) + f_off, cur_epoch);
        if (advance_n > 0u) {
            sym_tp3_advance_seq_last_cta(tt_epoch, tt_done_cnt, cur_epoch, uint32_t(n_ctas));
            sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, base_seq + advance_n, uint32_t(n_ctas));
        }
    }
}

// BAR2 P2P Direct-VRAM Mutual Push kernel:
// Writes packed FP16x8 payloads directly into peer_a & peer_b VRAM via PCIe posted writes
// (zero Host-RAM bounce, zero cross-PCIe reads). Waits for local VRAM ACKs before slot reuse.
template <bool FUSE_MOE>
__global__ void __launch_bounds__(256, 4)
sym_tp3_push_bulk_fp16_p2p_kernel(int rank,
                                  const float* __restrict__ buf,
                                  uint32_t* __restrict__ my_local,
                                  size_t local_slot_u4,
                                  uint32_t* __restrict__ peer_a_rx0,
                                  uint32_t* __restrict__ peer_a_rx1,
                                  uint32_t* __restrict__ peer_b_rx0,
                                  uint32_t* __restrict__ peer_b_rx1,
                                  volatile uint32_t* peer_a_flag0,
                                  volatile uint32_t* peer_a_flag1,
                                  volatile uint32_t* peer_b_flag0,
                                  volatile uint32_t* peer_b_flag1,
                                  volatile uint32_t* my_ack_from_a0,
                                  volatile uint32_t* my_ack_from_a1,
                                  volatile uint32_t* my_ack_from_b0,
                                  volatile uint32_t* my_ack_from_b1,
                                  const uint32_t* __restrict__ tt_epoch,
                                  const uint32_t* __restrict__ local_seq,
                                  uint32_t seq_off,
                                  int n_vec8,
                                  const float* __restrict__ d_buf,
                                  const int32_t* __restrict__ ids,
                                  const float* __restrict__ wts,
                                  int n_used) {
    (void)rank;
    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u + seq_off;
    const uint32_t slot = (seq - 1u) & 1u;
    (void)tt_epoch;
    const uint32_t wait_seq = (seq > 2u) ? (seq - 2u) : 0u;
    if (wait_seq > 0u) {
        if (tid == 0) {
            const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_a1 : my_ack_from_a0) + f_off, wait_seq);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_b1 : my_ack_from_b0) + f_off, wait_seq);
        }
        __syncthreads();
    }
    uint4* __restrict__ dst_pa = reinterpret_cast<uint4*>(slot ? peer_a_rx1 : peer_a_rx0);
    uint4* __restrict__ dst_pb = reinterpret_cast<uint4*>(slot ? peer_b_rx1 : peer_b_rx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local) + (slot ? local_slot_u4 : 0u);
    const float4* __restrict__ io = reinterpret_cast<const float4*>(buf);

    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int beg = cta * chunk;
    const int end = min(n_vec8, beg + chunk);

    for (int i = beg + tid; i < end; i += 256) {
        float4 a0 = io[size_t(i) * 2u];
        float4 a1 = io[size_t(i) * 2u + 1u];
        if constexpr (FUSE_MOE) {
            const int row = i >> 8;
            const int col8 = i & 255;
            const size_t j4_0 = size_t(col8) * 2u;
            const size_t j4_1 = j4_0 + 1u;
            const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
            const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
            const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
            for (int k = 0; k < n_used; ++k) {
                if (row_ids[k] >= 0) {
                    const float w = row_wts[k];
                    const size_t base = size_t(row * n_used + k) * 512u;
                    const float4 dv0 = d4[base + j4_0];
                    const float4 dv1 = d4[base + j4_1];
                    a0.x += w * dv0.x; a0.y += w * dv0.y; a0.z += w * dv0.z; a0.w += w * dv0.w;
                    a1.x += w * dv1.x; a1.y += w * dv1.y; a1.z += w * dv1.z; a1.w += w * dv1.w;
                }
            }
        }
        const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
        loc_my[i] = pk;
        dst_pa[i] = pk;
        dst_pb[i] = pk;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
}

// BAR2 P2P Wait-Reduce kernel:
// Spins strictly on local VRAM flags, reads strictly local VRAM rx buffers, reduces (v0+v1)+v2,
// and posts ACKs back to peer_a & peer_b VRAM via posted writes.
template <bool NOFENCE = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_bulk_fp16_p2p_kernel(int rank,
                                         float* __restrict__ buf,
                                         const uint32_t* __restrict__ my_local,
                                         size_t local_slot_u4,
                                         const uint32_t* __restrict__ my_rx_from_a0,
                                         const uint32_t* __restrict__ my_rx_from_a1,
                                         const uint32_t* __restrict__ my_rx_from_b0,
                                         const uint32_t* __restrict__ my_rx_from_b1,
                                         volatile uint32_t* my_flag_from_a0,
                                         volatile uint32_t* my_flag_from_a1,
                                         volatile uint32_t* my_flag_from_b0,
                                         volatile uint32_t* my_flag_from_b1,
                                         volatile uint32_t* peer_a_ack0,
                                         volatile uint32_t* peer_a_ack1,
                                         volatile uint32_t* peer_b_ack0,
                                         volatile uint32_t* peer_b_ack1,
                                         uint32_t* __restrict__ tt_epoch,
                                         uint32_t* __restrict__ tt_done_cnt,
                                         uint32_t* __restrict__ local_seq,
                                         uint32_t* __restrict__ local_done_cnt,
                                         uint32_t seq_off,
                                         uint32_t advance_n,
                                         int n_vec8) {
    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t base_seq = *local_seq;
    const uint32_t seq = base_seq + 1u + seq_off;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint32_t cur_epoch = (*tt_epoch) + 1u;
    const uint4* __restrict__ loc_my = reinterpret_cast<const uint4*>(my_local) + (slot ? local_slot_u4 : 0u);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? my_rx_from_a1 : my_rx_from_a0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? my_rx_from_b1 : my_rx_from_b0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        if constexpr (NOFENCE) {
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
            __threadfence_system();
        } else {
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
        }
    }
    __syncthreads();

    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int beg = cta * chunk;
    const int end = min(n_vec8, beg + chunk);

    for (int i = beg + tid; i < end; i += 256) {
        float4 m0, m1, a0, a1, b0, b1;
        sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
        sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
        sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
        io[size_t(i) * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
        io[size_t(i) * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
    }
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_ack1 : peer_a_ack0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_ack1 : peer_b_ack0) + f_off, seq);
        if (advance_n > 0u) {
            sym_tp3_advance_seq_last_cta(tt_epoch, tt_done_cnt, cur_epoch, uint32_t(n_ctas));
            sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, base_seq + advance_n, uint32_t(n_ctas));
        }
    }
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

// 4E-FP16: Per-Row MoE Combine + FP16 AR + GR Residual Write + 4-Stream GR-Prep.
// HIP __launch_bounds__(256, 12) requests >=12 waves/EU on gfx1030 wave32, capping VGPR at 63 (0 spills).
template <int G>
__global__ void __launch_bounds__(256, 12)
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

bool sym_tp3_pingpong_enabled_by_env() noexcept {
    static const bool on = sym_tp3_parse_rocm_pingpong_env_value(std::getenv("HERD_ROCM_SYM_TP3_PINGPONG"));
    return on;
}

bool sym_tp3_is_ready() noexcept {
    return tp3_rt().ready.load(std::memory_order_acquire);
}

bool sym_tp3_p2p_enabled_by_env() noexcept {
    static const bool kOn = sym_tp3_parse_rocm_p2p_env_value(std::getenv("HERD_ROCM_SYM_TP3_P2P"));
    return kOn;
}

bool sym_tp3_p2p_active() noexcept {
    return tp3_rt().p2p_active;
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
                                                 sym_tp3_prefill_slot_u32() * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) rt.prefill_buf_d[v][src][s] = static_cast<uint32_t*>(pdevs[v]);
                }
            }
            if (ok) {
                void* pfdevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.prefill_flag_h[src][s], pfdevs,
                                                 kSymTp3PrefillFlagElemsPerSlot * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) {
                        rt.prefill_flag_d[v][src][s] = static_cast<uint32_t*>(pfdevs[v]);
                    }
                }
            }
            if (ok) {
                void* padevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.prefill_ack_h[src][s], padevs,
                                                 kSymTp3PrefillFlagElemsPerSlot * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) {
                        rt.prefill_ack_d[v][src][s] = static_cast<uint32_t*>(padevs[v]);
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
        alloc_pair(rt.prefill_tt_epoch_d[src], rt.prefill_tt_done_d[src]);
        if (ok) {
            void* lp = nullptr;
            ok = sym_tp3_alloc_dev_zero(src, &lp, 2u * sym_tp3_prefill_slot_u32() * sizeof(uint32_t));
            if (ok) {
                rt.prefill_local_d[src] = static_cast<uint32_t*>(lp);
            } else if (lp) {
                (void)hipSetDevice(src);
                (void)hipFree(lp);
            }
        }
        alloc_pair(rt.lm_seq_d[src], rt.lm_done_d[src]);
    }

    if (!ok) {
        sym_tp3_free_all_locked(rt);
        if (have_prev) (void)hipSetDevice(prev_dev);
        std::fprintf(stderr, "[herd-sym-tp3] failed allocating Coherent-Host 3-GPU mailboxes\n");
        return false;
    }

    // Optional BAR2 P2P Direct-VRAM Mutual Push initialization (fail-soft fallback to Coherent-Host).
    if (sym_tp3_p2p_enabled_by_env()) {
        bool all_can = true;
        for (int src = 0; src < kSymTp3World && all_can; ++src) {
            for (int dst = 0; dst < kSymTp3World && all_can; ++dst) {
                if (src == dst) continue;
                int can = 0;
                hipError_t ce = hipDeviceCanAccessPeer(&can, src, dst);
                if (ce != hipSuccess || !can) {
                    (void)hipGetLastError();
                    std::fprintf(stderr,
                                 "[herd-sym-tp3] P2P requested but hipDeviceCanAccessPeer(%d->%d)=%d (err=%d); "
                                 "falling back to Coherent-Host\n",
                                 src, dst, can, static_cast<int>(ce));
                    all_can = false;
                }
            }
        }
        bool p2p_ok = all_can;
        if (p2p_ok) {
            for (int src = 0; src < kSymTp3World && p2p_ok; ++src) {
                if (hipSetDevice(src) != hipSuccess) {
                    (void)hipGetLastError();
                    p2p_ok = false;
                    break;
                }
                for (int dst = 0; dst < kSymTp3World && p2p_ok; ++dst) {
                    if (src == dst) continue;
                    hipError_t pe = hipDeviceEnablePeerAccess(dst, 0);
                    bool borrowed_peer_edge = false;
                    if (pe == hipErrorPeerAccessAlreadyEnabled) {
                        (void)hipGetLastError();
                        pe = hipSuccess;
                        borrowed_peer_edge = true;
                    }
                    if (pe != hipSuccess) {
                        (void)hipGetLastError();
                        std::fprintf(stderr,
                                     "[herd-sym-tp3] P2P requested but hipDeviceEnablePeerAccess(%d->%d) failed: %s; "
                                     "falling back to Coherent-Host\n",
                                     src, dst, hipGetErrorString(pe));
                        p2p_ok = false;
                        break;
                    }
                    // Track only self-owned edges so teardown never disables pre-existing borrowed peer edges.
                    if (!borrowed_peer_edge) {
                        rt.peer_enabled[src][dst] = true;
                    }
                }
            }
        }
        if (p2p_ok) {
            const size_t buf_bytes = sym_tp3_prefill_slot_u32() * sizeof(uint32_t);
            const size_t flag_bytes = kSymTp3PrefillFlagElemsPerSlot * sizeof(uint32_t);
            for (int dst = 0; dst < kSymTp3World && p2p_ok; ++dst) {
                for (int src = 0; src < kSymTp3World && p2p_ok; ++src) {
                    if (src == dst) continue;
                    for (int s = 0; s < kSymTp3Slots && p2p_ok; ++s) {
                        void* pb = nullptr;
                        void* pf = nullptr;
                        void* pa = nullptr;
                        auto alloc_uc = [](int dev, void** out, size_t bytes) -> bool {
                            *out = nullptr;
                            if (hipSetDevice(dev) != hipSuccess) return false;
                            if (hipExtMallocWithFlags(out, bytes, hipDeviceMallocUncached) != hipSuccess || !*out) return false;
                            if (hipMemset(*out, 0, bytes) != hipSuccess) { (void)hipFree(*out); *out = nullptr; return false; }
                            return true;
                        };
                        p2p_ok = alloc_uc(dst, &pb, buf_bytes) &&
                                 alloc_uc(dst, &pf, flag_bytes) &&
                                 alloc_uc(dst, &pa, flag_bytes);
                        if (p2p_ok) {
                            rt.p2p_prefill_buf_d[dst][src][s] = static_cast<uint32_t*>(pb);
                            rt.p2p_prefill_flag_d[dst][src][s] = static_cast<uint32_t*>(pf);
                            rt.p2p_prefill_ack_d[dst][src][s] = static_cast<uint32_t*>(pa);
                        } else {
                            if (pb) { (void)hipSetDevice(dst); (void)hipFree(pb); }
                            if (pf) { (void)hipSetDevice(dst); (void)hipFree(pf); }
                            if (pa) { (void)hipSetDevice(dst); (void)hipFree(pa); }
                        }
                    }
                }
            }
        }
        if (p2p_ok) {
            rt.p2p_active = true;
        } else {
            for (int dst = 0; dst < kSymTp3World; ++dst) {
                for (int src = 0; src < kSymTp3World; ++src) {
                    for (int s = 0; s < kSymTp3Slots; ++s) {
                        if (rt.p2p_prefill_buf_d[dst][src][s]) {
                            (void)hipSetDevice(dst);
                            (void)hipFree(rt.p2p_prefill_buf_d[dst][src][s]);
                            rt.p2p_prefill_buf_d[dst][src][s] = nullptr;
                        }
                        if (rt.p2p_prefill_flag_d[dst][src][s]) {
                            (void)hipSetDevice(dst);
                            (void)hipFree(rt.p2p_prefill_flag_d[dst][src][s]);
                            rt.p2p_prefill_flag_d[dst][src][s] = nullptr;
                        }
                        if (rt.p2p_prefill_ack_d[dst][src][s]) {
                            (void)hipSetDevice(dst);
                            (void)hipFree(rt.p2p_prefill_ack_d[dst][src][s]);
                            rt.p2p_prefill_ack_d[dst][src][s] = nullptr;
                        }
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
            (void)hipGetLastError();
            rt.p2p_active = false;
        }
    }

    if (!rt.atexit_registered) {
        std::atexit(sym_tp3_cleanup_all);
        rt.atexit_registered = true;
    }
    rt.pool.ensure_started();
    rt.ready.store(true, std::memory_order_release);
    if (have_prev) (void)hipSetDevice(prev_dev);
    const bool _pf_tiktok_on = sym_tp3_pf_tiktok_enabled();
    std::fprintf(stderr,
                 "[herd-sym-tp3] ROCm 3-GPU %s Direct All-to-All ready "
                 "(fmt=fp16, pingpong=%d, pf_tiktok=%d, p2p=%d, 0-ULP (v0+v1)+v2)\n",
                 rt.p2p_active ? "BAR2-P2P" : "Coherent-Host",
                 sym_tp3_pingpong_enabled_by_env() ? 1 : 0,
                 _pf_tiktok_on ? 1 : 0,
                 rt.p2p_active ? 1 : 0);
    return true;
}

static bool avs_enabled() noexcept;
static float* avs_get_partial(int dev, hipStream_t st);

void sym_tp3_register_engine(const SymTp3EngineInfo& info) noexcept {
    if (avs_enabled()) {
        int d = 0;
        if (hipGetDevice(&d) == hipSuccess) (void)avs_get_partial(d, nullptr);
    }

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

static int sym_tp3_vprof_begin(int rank, int rows, int k, hipStream_t st) noexcept;
static void sym_tp3_vprof_end(int idx, hipStream_t st) noexcept;

template <bool FUSE_MOE, bool NOFENCE, typename... Args>
static inline void launch_sym_tp3_bulk_fp16(int pf_ctas, hipStream_t st, Args... args) {
    const int cap = sym_tp3_ar_reg_local_cap();
    const bool rs = sym_tp3_ar_ring_stagger_enabled();
    if (rs) {
        if (cap == 4) {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 4, true><<<pf_ctas, 256u, 0, st>>>(args...);
        } else if (cap == 8) {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 8, true><<<pf_ctas, 256u, 0, st>>>(args...);
        } else {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 0, true><<<pf_ctas, 256u, 0, st>>>(args...);
        }
    } else {
        if (cap == 4) {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 4, false><<<pf_ctas, 256u, 0, st>>>(args...);
        } else if (cap == 8) {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 8, false><<<pf_ctas, 256u, 0, st>>>(args...);
        } else {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 0, false><<<pf_ctas, 256u, 0, st>>>(args...);
        }
    }
}

static bool sym_tp3_allreduce_inplace_impl(int rank, float* buf, int rows, int dim, void* stream, int vprof_kind = 1) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!buf || !stream || rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim) return false;
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (rows <= kSymTp3MaxRows) {
        const int _vp_idx = sym_tp3_vprof_begin(rank, rows, vprof_kind, st);
        sym_tp3_allreduce_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
            rank, buf,
            rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
            rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
            rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
            rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
            rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
            rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
            rt.sync_seq_d[rank], rt.sync_done_d[rank], rows);
        sym_tp3_vprof_end(_vp_idx, st);
        return hipGetLastError() == hipSuccess;
    }

    const unsigned pf_ctas = static_cast<unsigned>(sym_tp3_prefill_ctas());
    if ((sym_tp3_pf_tiktok_enabled() || rt.p2p_active) && rows >= 256) {
        const int m0 = rows / 2;
        const int m1 = rows - m0;
        float* buf1 = buf + size_t(m0) * size_t(dim);
        if (!sym_tp3_push_bulk_fp16(rank, buf, m0, dim, 0u, stream)) return false;
        if (!sym_tp3_push_bulk_fp16(rank, buf1, m1, dim, 1u, stream)) return false;
        if (!sym_tp3_wait_reduce_bulk_fp16(rank, buf, m0, dim, 0u, 0u, stream)) return false;
        if (!sym_tp3_wait_reduce_bulk_fp16(rank, buf1, m1, dim, 1u, 2u, stream)) return false;
        return true;
    }
    const int n_vec8 = rows * (dim >> 3);
    if (sym_tp3_ar_nofence_enabled()) {
        launch_sym_tp3_bulk_fp16<false, true>(pf_ctas, st,
            rank, buf, rt.prefill_local_d[rank],
            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
            rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
            rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
            rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
            rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
            rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
            nullptr, nullptr, nullptr, 0);
    } else {
        launch_sym_tp3_bulk_fp16<false, false>(pf_ctas, st,
            rank, buf, rt.prefill_local_d[rank],
            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
            rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
            rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
            rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
            rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
            rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
            nullptr, nullptr, nullptr, 0);
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_push_bulk_fp16(int rank, const float* buf, int rows, int dim, uint32_t seq_off, void* stream,
                            const float* d_buf, const int32_t* ids,
                            const float* wts, int n_used) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!buf || !stream || rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim) return false;
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const unsigned pf_ctas = static_cast<unsigned>(sym_tp3_prefill_ctas());
    const int n_vec8 = rows * (dim >> 3);
    const size_t local_slot_u4 = sym_tp3_prefill_slot_u32() / 4u;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (rt.p2p_active) {
        if (d_buf && ids && wts && n_used > 0) {
            sym_tp3_push_bulk_fp16_p2p_kernel<true><<<pf_ctas, 256u, 0, st>>>(
                rank, buf, rt.prefill_local_d[rank], local_slot_u4,
                rt.p2p_prefill_buf_d[pa][rank][0], rt.p2p_prefill_buf_d[pa][rank][1],
                rt.p2p_prefill_buf_d[pb][rank][0], rt.p2p_prefill_buf_d[pb][rank][1],
                rt.p2p_prefill_flag_d[pa][rank][0], rt.p2p_prefill_flag_d[pa][rank][1],
                rt.p2p_prefill_flag_d[pb][rank][0], rt.p2p_prefill_flag_d[pb][rank][1],
                rt.p2p_prefill_ack_d[rank][pa][0], rt.p2p_prefill_ack_d[rank][pa][1],
                rt.p2p_prefill_ack_d[rank][pb][0], rt.p2p_prefill_ack_d[rank][pb][1],
                rt.prefill_tt_epoch_d[rank],
                rt.prefill_seq_d[rank], seq_off, n_vec8,
                d_buf, ids, wts, n_used);
        } else {
            sym_tp3_push_bulk_fp16_p2p_kernel<false><<<pf_ctas, 256u, 0, st>>>(
                rank, buf, rt.prefill_local_d[rank], local_slot_u4,
                rt.p2p_prefill_buf_d[pa][rank][0], rt.p2p_prefill_buf_d[pa][rank][1],
                rt.p2p_prefill_buf_d[pb][rank][0], rt.p2p_prefill_buf_d[pb][rank][1],
                rt.p2p_prefill_flag_d[pa][rank][0], rt.p2p_prefill_flag_d[pa][rank][1],
                rt.p2p_prefill_flag_d[pb][rank][0], rt.p2p_prefill_flag_d[pb][rank][1],
                rt.p2p_prefill_ack_d[rank][pa][0], rt.p2p_prefill_ack_d[rank][pa][1],
                rt.p2p_prefill_ack_d[rank][pb][0], rt.p2p_prefill_ack_d[rank][pb][1],
                rt.prefill_tt_epoch_d[rank],
                rt.prefill_seq_d[rank], seq_off, n_vec8,
                nullptr, nullptr, nullptr, 0);
        }
        return hipGetLastError() == hipSuccess;
    }
    if (d_buf && ids && wts && n_used > 0) {
        sym_tp3_push_bulk_fp16_kernel<true><<<pf_ctas, 256u, 0, st>>>(
            rank, buf, rt.prefill_local_d[rank], local_slot_u4,
            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
            rt.prefill_ack_d[rank][pa][0], rt.prefill_ack_d[rank][pa][1],
            rt.prefill_ack_d[rank][pb][0], rt.prefill_ack_d[rank][pb][1],
            rt.prefill_tt_epoch_d[rank],
            rt.prefill_seq_d[rank], seq_off, n_vec8,
            d_buf, ids, wts, n_used);
    } else {
        sym_tp3_push_bulk_fp16_kernel<false><<<pf_ctas, 256u, 0, st>>>(
            rank, buf, rt.prefill_local_d[rank], local_slot_u4,
            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
            rt.prefill_ack_d[rank][pa][0], rt.prefill_ack_d[rank][pa][1],
            rt.prefill_ack_d[rank][pb][0], rt.prefill_ack_d[rank][pb][1],
            rt.prefill_tt_epoch_d[rank],
            rt.prefill_seq_d[rank], seq_off, n_vec8,
            nullptr, nullptr, nullptr, 0);
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_wait_reduce_bulk_fp16(int rank, float* buf, int rows, int dim,
                                   uint32_t seq_off, uint32_t advance_n, void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!buf || !stream || rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim) return false;
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const unsigned pf_ctas = static_cast<unsigned>(sym_tp3_prefill_ctas());
    const int n_vec8 = rows * (dim >> 3);
    const size_t local_slot_u4 = sym_tp3_prefill_slot_u32() / 4u;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (rt.p2p_active) {
        if (sym_tp3_ar_nofence_enabled()) {
            sym_tp3_wait_reduce_bulk_fp16_p2p_kernel<true><<<pf_ctas, 256u, 0, st>>>(
                rank, buf, rt.prefill_local_d[rank], local_slot_u4,
                rt.p2p_prefill_buf_d[rank][pa][0], rt.p2p_prefill_buf_d[rank][pa][1],
                rt.p2p_prefill_buf_d[rank][pb][0], rt.p2p_prefill_buf_d[rank][pb][1],
                rt.p2p_prefill_flag_d[rank][pa][0], rt.p2p_prefill_flag_d[rank][pa][1],
                rt.p2p_prefill_flag_d[rank][pb][0], rt.p2p_prefill_flag_d[rank][pb][1],
                rt.p2p_prefill_ack_d[pa][rank][0], rt.p2p_prefill_ack_d[pa][rank][1],
                rt.p2p_prefill_ack_d[pb][rank][0], rt.p2p_prefill_ack_d[pb][rank][1],
                rt.prefill_tt_epoch_d[rank], rt.prefill_tt_done_d[rank],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], seq_off, advance_n, n_vec8);
        } else {
            sym_tp3_wait_reduce_bulk_fp16_p2p_kernel<false><<<pf_ctas, 256u, 0, st>>>(
                rank, buf, rt.prefill_local_d[rank], local_slot_u4,
                rt.p2p_prefill_buf_d[rank][pa][0], rt.p2p_prefill_buf_d[rank][pa][1],
                rt.p2p_prefill_buf_d[rank][pb][0], rt.p2p_prefill_buf_d[rank][pb][1],
                rt.p2p_prefill_flag_d[rank][pa][0], rt.p2p_prefill_flag_d[rank][pa][1],
                rt.p2p_prefill_flag_d[rank][pb][0], rt.p2p_prefill_flag_d[rank][pb][1],
                rt.p2p_prefill_ack_d[pa][rank][0], rt.p2p_prefill_ack_d[pa][rank][1],
                rt.p2p_prefill_ack_d[pb][rank][0], rt.p2p_prefill_ack_d[pb][rank][1],
                rt.prefill_tt_epoch_d[rank], rt.prefill_tt_done_d[rank],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], seq_off, advance_n, n_vec8);
        }
        return hipGetLastError() == hipSuccess;
    }
    if (sym_tp3_ar_nofence_enabled()) {
        sym_tp3_wait_reduce_bulk_fp16_kernel<true><<<pf_ctas, 256u, 0, st>>>(
            rank, buf, rt.prefill_local_d[rank], local_slot_u4,
            rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
            rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
            rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
            rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
            rt.prefill_ack_d[rank][rank][0], rt.prefill_ack_d[rank][rank][1],
            rt.prefill_tt_epoch_d[rank], rt.prefill_tt_done_d[rank],
            rt.prefill_seq_d[rank], rt.prefill_done_d[rank], seq_off, advance_n, n_vec8);
    } else {
        sym_tp3_wait_reduce_bulk_fp16_kernel<false><<<pf_ctas, 256u, 0, st>>>(
            rank, buf, rt.prefill_local_d[rank], local_slot_u4,
            rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
            rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
            rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
            rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
            rt.prefill_ack_d[rank][rank][0], rt.prefill_ack_d[rank][rank][1],
            rt.prefill_tt_epoch_d[rank], rt.prefill_tt_done_d[rank],
            rt.prefill_seq_d[rank], rt.prefill_done_d[rank], seq_off, advance_n, n_vec8);
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_allreduce_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept {
    return sym_tp3_allreduce_inplace_impl(rank, buf, rows, dim, stream, 1);
}

bool sym_tp3_gr_norm_quant_xn_enabled() noexcept {
    static const bool kOn = []() {
        const char* v = std::getenv("HERD_ROCM_SYM_TP3_GR_NORM_QUANT_XN");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_SYM_TP3_GR_NORM_QUANT_XN='%s' (expected unset, empty, '0', or '1')\n", v);
        std::abort();
    }();
    return kOn;
}

bool sym_tp3_pf_ar_gr_norm_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_PF_AR_GR_NORM", std::getenv("HERD_ROCM_SYM_TP3_PF_AR_GR_NORM"), true);
    return kOn;
}

bool sym_tp3_allreduce_bulk_fp16_gr_norm(int rank,
                                         float* r_io,
                                         const float* block_out,
                                         const float* prev_inject,
                                         const float* w_norm,
                                         float* gr_xn,
                                         int rows, int dim, int hc,
                                         float eps, void* stream,
                                         uint32_t* x_u32_out,
                                         float* x_scales,
                                         uint32_t* x_sums) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (sym_tp3_pf_tiktok_enabled()) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!r_io || !block_out || !prev_inject || !w_norm || !gr_xn || !stream) return false;
    if (rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim || hc != 4) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(block_out) |
          reinterpret_cast<uintptr_t>(w_norm) | reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;
    const bool want_qxn = (x_u32_out != nullptr && x_scales != nullptr && x_sums != nullptr);
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const unsigned pf_ctas = static_cast<unsigned>(sym_tp3_prefill_ctas());
    hipStream_t st = static_cast<hipStream_t>(stream);
    const bool no_local = sym_tp3_gr_norm_no_local_enabled();
    const bool nofence = sym_tp3_ar_nofence_enabled();
    const bool ring_stagger = sym_tp3_ar_ring_stagger_enabled();
    if (rt.p2p_active) {
        auto call_p2p = [&](auto nf_tag, auto nl_tag, auto qx_tag) {
            constexpr bool NF = decltype(nf_tag)::value;
            constexpr bool NL = decltype(nl_tag)::value;
            constexpr bool QX = decltype(qx_tag)::value;
            sym_tp3_allreduce_bulk_fp16_gr_norm_p2p_kernel<NF, NL, QX><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, block_out, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.p2p_prefill_buf_d[pa][rank][0], rt.p2p_prefill_buf_d[pa][rank][1],
                rt.p2p_prefill_buf_d[pb][rank][0], rt.p2p_prefill_buf_d[pb][rank][1],
                rt.p2p_prefill_buf_d[rank][pa][0], rt.p2p_prefill_buf_d[rank][pa][1],
                rt.p2p_prefill_buf_d[rank][pb][0], rt.p2p_prefill_buf_d[rank][pb][1],
                rt.p2p_prefill_flag_d[pa][rank][0], rt.p2p_prefill_flag_d[pa][rank][1],
                rt.p2p_prefill_flag_d[pb][rank][0], rt.p2p_prefill_flag_d[pb][rank][1],
                rt.p2p_prefill_flag_d[rank][pa][0], rt.p2p_prefill_flag_d[rank][pa][1],
                rt.p2p_prefill_flag_d[rank][pb][0], rt.p2p_prefill_flag_d[rank][pb][1],
                rt.p2p_prefill_ack_d[rank][pa][0], rt.p2p_prefill_ack_d[rank][pa][1],
                rt.p2p_prefill_ack_d[rank][pb][0], rt.p2p_prefill_ack_d[rank][pb][1],
                rt.p2p_prefill_ack_d[pa][rank][0], rt.p2p_prefill_ack_d[pa][rank][1],
                rt.p2p_prefill_ack_d[pb][rank][0], rt.p2p_prefill_ack_d[pb][rank][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        };
        auto disp_qx = [&](auto nf_tag, auto nl_tag) {
            if (want_qxn) call_p2p(nf_tag, nl_tag, std::true_type{});
            else          call_p2p(nf_tag, nl_tag, std::false_type{});
        };
        if (nofence) {
            if (no_local) disp_qx(std::true_type{}, std::true_type{});
            else          disp_qx(std::true_type{}, std::false_type{});
        } else {
            if (no_local) disp_qx(std::false_type{}, std::true_type{});
            else          disp_qx(std::false_type{}, std::false_type{});
        }
        return hipGetLastError() == hipSuccess;
    }
    auto call_k = [&](auto nf_tag, auto nl_tag, auto qx_tag, auto rs_tag) {
        constexpr bool NF = decltype(nf_tag)::value;
        constexpr bool NL = decltype(nl_tag)::value;
        constexpr bool QX = decltype(qx_tag)::value;
        constexpr bool RS = decltype(rs_tag)::value;
        if (sym_tp3_ar_fp32_causal_enabled() && !RS) {
            sym_tp3_allreduce_bulk_fp16_gr_norm_kernel<NF, NL, QX, false, false, true><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, block_out, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        } else if (sym_tp3_ar_gr_norm_batch4_rms_enabled()) {
            sym_tp3_allreduce_bulk_fp16_gr_norm_kernel<NF, NL, QX, RS, true><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, block_out, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        } else {
            sym_tp3_allreduce_bulk_fp16_gr_norm_kernel<NF, NL, QX, RS, false><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, block_out, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        }
    };
    auto dispatch_qx = [&](auto nf_tag, auto nl_tag) {
        if (ring_stagger) {
            if (want_qxn) call_k(nf_tag, nl_tag, std::true_type{}, std::true_type{});
            else          call_k(nf_tag, nl_tag, std::false_type{}, std::true_type{});
        } else {
            if (want_qxn) call_k(nf_tag, nl_tag, std::true_type{}, std::false_type{});
            else          call_k(nf_tag, nl_tag, std::false_type{}, std::false_type{});
        }
    };
    if (nofence) {
        if (no_local) dispatch_qx(std::true_type{}, std::true_type{});
        else          dispatch_qx(std::true_type{}, std::false_type{});
    } else {
        if (no_local) dispatch_qx(std::false_type{}, std::true_type{});
        else          dispatch_qx(std::false_type{}, std::false_type{});
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_pf_moe_ar_gr_norm_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_PF_MOE_AR_GR_NORM", std::getenv("HERD_ROCM_SYM_TP3_PF_MOE_AR_GR_NORM"), true);
    return kOn;
}

static bool sym_tp3_moe_gr_norm_no_local_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_MOE_GR_NORM_NO_LOCAL", std::getenv("HERD_ROCM_SYM_TP3_MOE_GR_NORM_NO_LOCAL"));
    return kOn;
}

static bool sym_tp3_moe_gr_norm_shfl_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_MOE_GR_NORM_SHFL", std::getenv("HERD_ROCM_SYM_TP3_MOE_GR_NORM_SHFL"));
    return kOn;
}


static bool sym_tp3_kl_causal_probe_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_TP3_KL_CAUSAL_PROBE", std::getenv("HERD_ROCM_TP3_KL_CAUSAL_PROBE"));
    return kOn;
}

static bool sym_tp3_kl_causal_capture(hipStream_t st) noexcept {
    if (!st) return false;
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    const hipError_t err = hipStreamIsCapturing(st, &status);
    return err == hipSuccess && status != hipStreamCaptureStatusNone;
}

static uint64_t sym_tp3_kl_hash_float_row(const float* v, int dim, double& sum, double& l2, double& mx) noexcept {
    uint64_t h = 14695981039346656037ULL;
    sum = 0.0;
    l2 = 0.0;
    mx = 0.0;
    for (int i = 0; i < dim; ++i) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(v + i);
        for (size_t b = 0; b < sizeof(float); ++b) {
            h ^= uint64_t(p[b]);
            h *= 1099511628211ULL;
        }
        const double d = double(v[i]);
        sum += d;
        l2 += d * d;
        if (std::fabs(d) > mx) mx = std::fabs(d);
    }
    return h;
}

static std::atomic<unsigned long long>& sym_tp3_kl_ar_seq(int rank) noexcept {
    static std::atomic<unsigned long long> seq[3] = {{0}, {0}, {0}};
    return seq[(rank >= 0 && rank < 3) ? rank : 0];
}

static void sym_tp3_kl_ar_local_probe(int rank, int layer, const char* path,
                                        const float* fo_inout, const float* d_buf,
                                        const int32_t* ids, const float* wts,
                                        int n_used, int rows, int dim,
                                        hipStream_t st) noexcept {
    if (!sym_tp3_kl_causal_probe_enabled() || !fo_inout || !d_buf || !ids || !wts || !st ||
        rank < 0 || rank >= 3 || rows < 1 || dim < 1 || dim > 4096 || n_used < 1 || n_used > 64) return;
    if (sym_tp3_kl_causal_capture(st)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "[kl-causal] skipped during graph capture\n");
            std::fflush(stderr);
        }
        return;
    }
    const int row_candidates[3] = {0, rows / 2, rows - 1};
    int chosen[3] = {-1, -1, -1};
    int nchosen = 0;
    for (int r : row_candidates) {
        bool seen = false;
        for (int i = 0; i < nchosen; ++i) if (chosen[i] == r) seen = true;
        if (!seen) chosen[nchosen++] = r;
    }
    thread_local static float h_fo[4096];
    thread_local static float h_d[64 * 4096];
    thread_local static int32_t h_ids[64];
    thread_local static float h_wts[64];
    static std::mutex mu;
    for (int ci = 0; ci < nchosen; ++ci) {
        const int row = chosen[ci];
        if (hipMemcpyAsync(h_fo, fo_inout + size_t(row) * size_t(dim), size_t(dim) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) continue;
        if (hipMemcpyAsync(h_ids, ids + size_t(row) * size_t(n_used), size_t(n_used) * sizeof(int32_t), hipMemcpyDeviceToHost, st) != hipSuccess) continue;
        if (hipMemcpyAsync(h_wts, wts + size_t(row) * size_t(n_used), size_t(n_used) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) continue;
        if (hipMemcpyAsync(h_d, d_buf + size_t(row) * size_t(n_used) * size_t(dim), size_t(n_used) * size_t(dim) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) continue;
        if (hipStreamSynchronize(st) != hipSuccess) continue;
        double fo_sum, fo_l2sq, fo_mx;
        const uint64_t fo_hash = sym_tp3_kl_hash_float_row(h_fo, dim, fo_sum, fo_l2sq, fo_mx);
        double all_sum = 0.0, all_l2sq = 0.0, all_mx = 0.0;
        uint64_t routed_hash = 14695981039346656037ULL;
        uint64_t local_hash = 14695981039346656037ULL;
        uint64_t packed_hash = 14695981039346656037ULL;
        for (int k = 0; k < n_used; ++k) {
            if (h_ids[k] < 0) continue;
            const unsigned char* rp = reinterpret_cast<const unsigned char*>(h_d + size_t(k) * size_t(dim));
            for (size_t b = 0; b < size_t(dim) * sizeof(float); ++b) {
                routed_hash ^= uint64_t(rp[b]);
                routed_hash *= 1099511628211ULL;
            }
        }
        for (int j = 0; j < dim; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                if (h_ids[k] >= 0) acc = fmaf(h_wts[k], h_d[size_t(k) * size_t(dim) + size_t(j)], acc);
            }
            const float local = h_fo[j] + acc;
            const unsigned char* lb = reinterpret_cast<const unsigned char*>(&local);
            for (size_t b = 0; b < sizeof(float); ++b) {
                local_hash ^= uint64_t(lb[b]);
                local_hash *= 1099511628211ULL;
            }
            const float packed = __half2float(__float2half_rn(local));
            const unsigned char* pb = reinterpret_cast<const unsigned char*>(&packed);
            for (size_t b = 0; b < sizeof(float); ++b) {
                packed_hash ^= uint64_t(pb[b]);
                packed_hash *= 1099511628211ULL;
            }
            all_sum += double(local);
            all_l2sq += double(local) * double(local);
            if (std::fabs(double(local)) > all_mx) all_mx = std::fabs(double(local));
        }
        char slotbuf[2048]{};
        size_t used = 0;
        for (int k = 0; k < n_used; ++k) {
            double ss, ll, mm;
            uint64_t hh = 14695981039346656037ULL;
            if (h_ids[k] >= 0) hh = sym_tp3_kl_hash_float_row(h_d + size_t(k) * size_t(dim), dim, ss, ll, mm);
            if (used < sizeof(slotbuf)) {
                const int w = std::snprintf(slotbuf + used, sizeof(slotbuf) - used,
                                             "%s%d:0x%016llx", k ? "," : "", int(h_ids[k]),
                                             (unsigned long long)hh);
                if (w > 0) used += size_t(w);
            }
        }
        const unsigned long long seq = sym_tp3_kl_ar_seq(rank).fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu);
        std::fprintf(stderr,
            "[kl-causal] v=1 rank=%d layer=%d call_seq=%llu phase=ar_local_pre path=%s rows=%d row=%d fo_hash=0x%016llx fo_sum=%.9g routed_hash=0x%016llx local_pre_hash=0x%016llx local_pre_sum=%.9g local_pre_l2=%.9g packed16_hash=0x%016llx slots=[%s]\n",
            rank, layer, seq, path, rows, row, (unsigned long long)fo_hash, fo_sum,
            (unsigned long long)routed_hash, (unsigned long long)local_hash, all_sum, std::sqrt(all_l2sq),
            (unsigned long long)packed_hash, slotbuf);
        std::fflush(stderr);
    }
}

static void sym_tp3_kl_ar_post_probe(int rank, int layer, const char* path,
                                       const float* post, const float* gr_xn,
                                       int rows, int dim, hipStream_t st) noexcept {
    if (!sym_tp3_kl_causal_probe_enabled() || !post || !st || rank < 0 || rank >= 3 || rows < 1 || dim < 1 || dim > 4096) return;
    if (sym_tp3_kl_causal_capture(st)) return;
    const int row_candidates[3] = {0, rows / 2, rows - 1};
    int chosen[3] = {-1, -1, -1};
    int nchosen = 0;
    for (int r : row_candidates) {
        bool seen = false;
        for (int i = 0; i < nchosen; ++i) if (chosen[i] == r) seen = true;
        if (!seen) chosen[nchosen++] = r;
    }
    thread_local static float h[4096];
    thread_local static float hg[4096];
    static std::mutex mu;
    for (int ci = 0; ci < nchosen; ++ci) {
        const int row = chosen[ci];
        if (hipMemcpyAsync(h, post + size_t(row) * size_t(dim), size_t(dim) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) continue;
        const bool has_gr = gr_xn && hipMemcpyAsync(hg, gr_xn + size_t(row) * size_t(dim), size_t(dim) * sizeof(float), hipMemcpyDeviceToHost, st) == hipSuccess;
        if (hipStreamSynchronize(st) != hipSuccess) continue;
        double ps, pl, pm, gs = 0.0, gl = 0.0, gm = 0.0;
        const uint64_t ph = sym_tp3_kl_hash_float_row(h, dim, ps, pl, pm);
        const uint64_t gh = has_gr ? sym_tp3_kl_hash_float_row(hg, dim, gs, gl, gm) : 0ULL;
        const unsigned long long seq = sym_tp3_kl_ar_seq(rank).fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu);
        std::fprintf(stderr,
            "[kl-causal] v=1 rank=%d layer=%d call_seq=%llu phase=ar_post path=%s rows=%d row=%d post_hash=0x%016llx post_sum=%.9g post_l2=%.9g post_max=%.9g gr_xn_hash=0x%016llx\n",
            rank, layer, seq, path, rows, row, (unsigned long long)ph, ps, std::sqrt(pl), pm,
            (unsigned long long)gh);
        std::fflush(stderr);
    }
}

static bool sym_tp3_log_layer_hash_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_TP3_LOG_LAYER_HASH", std::getenv("HERD_ROCM_TP3_LOG_LAYER_HASH"));
    return kOn;
}
static void sym_tp3_log_layer_vec(int rank, const float* buf, int rows, int dim, hipStream_t st) noexcept {
    if (rank != 0 || !buf || rows < 1 || dim < 1 || dim > 4096) return;
    static std::atomic<int> cnt{0};
    const int idx = cnt.fetch_add(1, std::memory_order_relaxed);
    if (idx >= 120) return;
    float h[4096];
    if (hipMemcpyAsync(h, buf + size_t(rows - 1) * size_t(dim), size_t(dim) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) return;
    (void)hipStreamSynchronize(st);
    double sum = 0.0, l2 = 0.0, mx = 0.0;
    for (int i = 0; i < dim; ++i) { double v = h[i]; sum += v; l2 += v * v; if (std::fabs(v) > mx) mx = std::fabs(v); }
    std::fprintf(stderr, "[kl-probe] idx=%d layer=%d rows=%d sum=%.6f l2=%.6f max=%.6f\n", idx, idx % 40, rows, sum, std::sqrt(l2), mx);
}

static bool sym_tp3_debug_ar_fp32_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_TP3_DEBUG_AR_FP32", std::getenv("HERD_ROCM_TP3_DEBUG_AR_FP32"));
    return kOn;
}

static void sym_tp3_debug_ar_fp32_probe(int rank,
                                        const float* fo_inout,
                                        const float* d_buf,
                                        const int32_t* ids,
                                        const float* wts,
                                        int n_used,
                                        int rows,
                                        int dim,
                                        hipStream_t st) noexcept {
    if (rank < 0 || rank >= 3 || !fo_inout || !d_buf || !ids || !wts || rows < 1 || dim != 2048 || n_used < 1 || n_used > 64) return;
    static std::atomic<int> cnt[3] = {{0}, {0}, {0}};
    const int idx = cnt[rank].fetch_add(1, std::memory_order_relaxed);
    if (idx >= 40) return;
    const int row = rows - 1;
    float h_fo[2048];
    int32_t h_ids[64];
    float h_wts[64];
    float h_d[64 * 2048];
    if (hipMemcpyAsync(h_fo, fo_inout + size_t(row) * 2048u, 2048u * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) return;
    if (hipMemcpyAsync(h_ids, ids + size_t(row) * size_t(n_used), size_t(n_used) * sizeof(int32_t), hipMemcpyDeviceToHost, st) != hipSuccess) return;
    if (hipMemcpyAsync(h_wts, wts + size_t(row) * size_t(n_used), size_t(n_used) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) return;
    if (hipMemcpyAsync(h_d, d_buf + size_t(row) * size_t(n_used) * 2048u, size_t(n_used) * 2048u * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) return;
    (void)hipStreamSynchronize(st);
    double l2_fp32 = 0.0, l2_diff = 0.0, max_abs = 0.0;
    double sum_fp32 = 0.0, sum_fp16 = 0.0;
    double fo_sum32 = 0.0, fo_l2 = 0.0, rt_sum32 = 0.0, rt_l2 = 0.0;
    for (int j = 0; j < 2048; ++j) {
        float r_acc = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            if (h_ids[k] >= 0) {
                r_acc += h_wts[k] * h_d[size_t(k) * 2048u + size_t(j)];
            }
        }
        float a = h_fo[j] + r_acc;
        fo_sum32 += double(h_fo[j]); fo_l2 += double(h_fo[j]) * double(h_fo[j]);
        rt_sum32 += double(r_acc); rt_l2 += double(r_acc) * double(r_acc);
        float ah = __half2float(__float2half(a));
        double df = double(a) - double(ah);
        l2_fp32 += double(a) * double(a);
        l2_diff += df * df;
        sum_fp32 += double(a);
        sum_fp16 += double(ah);
        if (std::fabs(df) > max_abs) max_abs = std::fabs(df);
    }
    l2_fp32 = std::sqrt(l2_fp32);
    l2_diff = std::sqrt(l2_diff);
    double rel_l2 = l2_fp32 > 0.0 ? l2_diff / l2_fp32 : 0.0;
    char idbuf[512];
    int pos = 0;
    for (int k = 0; k < n_used && pos < 480; ++k) {
        pos += std::snprintf(idbuf + pos, sizeof(idbuf) - size_t(pos), "%s%d", k ? "," : "", h_ids[k]);
    }
    std::fprintf(stderr, "[ar-fp32-dbg] rank=%d idx=%d layer=%d rows=%d n_used=%d sum32=%.6f sum16=%.6f l2_32=%.6f l2_diff=%.6e max_abs=%.6e rel_l2=%.6e ids=[%s]\n",
                 rank, idx, idx % 40, rows, n_used, sum_fp32, sum_fp16, l2_fp32, l2_diff, max_abs, rel_l2, idbuf);
    if (idx == 0) {
        char wtbuf[256]; int wp = 0;
        for (int k = 0; k < n_used && k < 8 && wp < 220; ++k) {
            wp += std::snprintf(wtbuf + wp, sizeof(wtbuf) - size_t(wp), "%s%.6f", k ? "," : "", h_wts[k]);
        }
        std::fprintf(stderr, "[ar-fp32-l0] rank=%d rows=%d fo_sum32=%.6f fo_l2=%.6f rt_sum32=%.6f rt_l2=%.6f wts=[%s]\n",
                     rank, rows, fo_sum32, std::sqrt(fo_l2), rt_sum32, std::sqrt(rt_l2), wtbuf);
    }
    std::fflush(stderr);
}

static bool sym_tp3_verify_prof_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_TP3_VERIFY_PROF", std::getenv("HERD_ROCM_TP3_VERIFY_PROF"));
    return kOn;
}

struct SymTp3VerifyProf {
    static constexpr int kLayers = 40;
    static constexpr int kSlots = 2 * kLayers;
    bool inited = false;
    int beat = 0;
    int cur_slot = 0;
    int cur_rows = 0;
    int kind[kSlots];
    hipEvent_t ev_s[kSlots];
    hipEvent_t ev_e[kSlots];
    void ensure_init() noexcept {
        if (inited) return;
        for (int i = 0; i < kSlots; ++i) {
            (void)hipEventCreate(&ev_s[i]);
            (void)hipEventCreate(&ev_e[i]);
            kind[i] = 0;
        }
        inited = true;
    }
    int pend_n = 0;
    int pend_rows = 0;
    int pend_kind[kSlots];
    hipEvent_t pev_s[kSlots];
    hipEvent_t pev_e[kSlots];
    bool p_inited = false;
    void ensure_pinit() noexcept {
        if (p_inited) return;
        for (int i = 0; i < kSlots; ++i) {
            (void)hipEventCreate(&pev_s[i]);
            (void)hipEventCreate(&pev_e[i]);
            pend_kind[i] = 0;
        }
        p_inited = true;
    }
    void try_drain_pending() noexcept {
        if (pend_n <= 0) return;
        hipError_t qe = hipEventQuery(pev_e[pend_n - 1]); (void)hipGetLastError(); if (qe != hipSuccess) return;
        double attn_ms = 0.0, moe_ms = 0.0, gap_attn_ms = 0.0, gap_moe_ms = 0.0;
        int n_attn = 0, n_moe = 0;
        for (int i = 0; i < pend_n; ++i) {
            float dt = 0.0f;
            if (hipEventElapsedTime(&dt, pev_s[i], pev_e[i]) == hipSuccess) {
                if (pend_kind[i] == 1) { attn_ms += dt; ++n_attn; }
                else if (pend_kind[i] == 2) { moe_ms += dt; ++n_moe; }
            }
            if (i > 0) {
                float g = 0.0f;
                if (hipEventElapsedTime(&g, pev_e[i - 1], pev_s[i]) == hipSuccess && g > 0.0f) {
                    if (pend_kind[i] == 1) gap_attn_ms += g;
                    else if (pend_kind[i] == 2) gap_moe_ms += g;
                }
            }
        }
        float total_ms = 0.0f;
        (void)hipEventElapsedTime(&total_ms, pev_s[0], pev_e[pend_n - 1]);
        std::fprintf(stderr, "[verify-prof] beat=%d rows=%d n_attn=%d n_moe=%d attn_ar_ms=%.3f moe_ar_ms=%.3f gap_attn_ms=%.3f gap_moe_ms=%.3f total_ms=%.3f\n",
                     beat, pend_rows, n_attn, n_moe, attn_ms, moe_ms, gap_attn_ms, gap_moe_ms, total_ms);
        std::fflush(stderr);
        ++beat;
        pend_n = 0; (void)hipGetLastError();
    }
    void commit_cur_if_ready() noexcept {
        if (cur_slot < 10) { cur_slot = 0; return; }
        if (pend_n > 0) { try_drain_pending(); }
        if (pend_n > 0) { cur_slot = 0; return; }
        for (int i = 0; i < cur_slot; ++i) {
            std::swap(ev_s[i], pev_s[i]);
            std::swap(ev_e[i], pev_e[i]);
            pend_kind[i] = kind[i];
        }
        pend_n = cur_slot;
        pend_rows = cur_rows;
        cur_slot = 0;
        try_drain_pending();
    }
    void flush_if_full() noexcept {
        if (cur_slot < kSlots) return;
        commit_cur_if_ready();
    }
    int begin(int rank, int rows, int k, hipStream_t st) noexcept {
        if (!sym_tp3_verify_prof_enabled() || rank != 0 || rows < 1 || rows > kSymTp3MaxRows) return -1;
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(st, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) { (void)hipGetLastError(); return -1; }
        ensure_init();
        ensure_pinit();
        try_drain_pending();
        if (cur_slot > 0 && cur_rows != rows) {
            commit_cur_if_ready();
        }
        cur_rows = rows;
        int idx = cur_slot;
        kind[idx] = k;
        (void)hipEventRecord(ev_s[idx], st);
        return idx;
    }
    void end(int idx, hipStream_t st) noexcept {
        if (idx < 0) return;
        (void)hipEventRecord(ev_e[idx], st);
        cur_slot = idx + 1;
        if (cur_slot >= kSlots) flush_if_full();
    }
};
static SymTp3VerifyProf& sym_tp3_vprof() noexcept {
    static SymTp3VerifyProf g;
    return g;
}
static int sym_tp3_vprof_begin(int rank, int rows, int k, hipStream_t st) noexcept {
    return sym_tp3_vprof().begin(rank, rows, k, st);
}
static void sym_tp3_vprof_end(int idx, hipStream_t st) noexcept {
    sym_tp3_vprof().end(idx, st);
}


bool sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm(int rank,
                                                 float* r_io,
                                                 const float* fo_inout,
                                                 const float* d_buf,
                                                 const int32_t* ids,
                                                 const float* wts,
                                                 int n_used,
                                                 const float* prev_inject,
                                                 const float* w_norm,
                                                 float* gr_xn,
                                                 int rows, int dim, int hc,
                                                 float eps, void* stream,
                                                 uint32_t* x_u32_out,
                                                 float* x_scales,
                                                 uint32_t* x_sums, int layer) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (sym_tp3_pf_tiktok_enabled()) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!r_io || !fo_inout || !d_buf || !ids || !wts || !prev_inject || !w_norm || !gr_xn || !stream) return false;
    if (rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim || hc != 4 || n_used < 1) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(fo_inout) |
          reinterpret_cast<uintptr_t>(d_buf) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;
    const bool want_qxn = (x_u32_out != nullptr && x_scales != nullptr && x_sums != nullptr);
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const unsigned pf_ctas = static_cast<unsigned>(sym_tp3_prefill_ctas());
    hipStream_t st = static_cast<hipStream_t>(stream);
    const bool nofence = sym_tp3_ar_nofence_enabled();
    const bool no_local = sym_tp3_moe_gr_norm_no_local_enabled();
    const bool shfl_rms = sym_tp3_moe_gr_norm_shfl_enabled();
    if (sym_tp3_kl_causal_probe_enabled()) {
        sym_tp3_kl_ar_local_probe(rank, layer, rt.p2p_active ? "bulk_gr_norm_p2p" : "bulk_gr_norm", fo_inout, d_buf, ids, wts, n_used, rows, dim, st);
    }
    if (!rt.p2p_active && sym_tp3_debug_ar_fp32_enabled()) {
        sym_tp3_debug_ar_fp32_probe(rank, fo_inout, d_buf, ids, wts, n_used, rows, dim, st);
    }
    if (rt.p2p_active) {
        auto call_p2p = [&](auto nf_tag, auto qx_tag, auto sr_tag) {
            constexpr bool NF = decltype(nf_tag)::value;
            constexpr bool QX = decltype(qx_tag)::value;
            constexpr bool SR = decltype(sr_tag)::value;
            sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_p2p_kernel<NF, QX, SR><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, fo_inout, d_buf, ids, wts, n_used, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.p2p_prefill_buf_d[pa][rank][0], rt.p2p_prefill_buf_d[pa][rank][1],
                rt.p2p_prefill_buf_d[pb][rank][0], rt.p2p_prefill_buf_d[pb][rank][1],
                rt.p2p_prefill_buf_d[rank][pa][0], rt.p2p_prefill_buf_d[rank][pa][1],
                rt.p2p_prefill_buf_d[rank][pb][0], rt.p2p_prefill_buf_d[rank][pb][1],
                rt.p2p_prefill_flag_d[pa][rank][0], rt.p2p_prefill_flag_d[pa][rank][1],
                rt.p2p_prefill_flag_d[pb][rank][0], rt.p2p_prefill_flag_d[pb][rank][1],
                rt.p2p_prefill_flag_d[rank][pa][0], rt.p2p_prefill_flag_d[rank][pa][1],
                rt.p2p_prefill_flag_d[rank][pb][0], rt.p2p_prefill_flag_d[rank][pb][1],
                rt.p2p_prefill_ack_d[rank][pa][0], rt.p2p_prefill_ack_d[rank][pa][1],
                rt.p2p_prefill_ack_d[rank][pb][0], rt.p2p_prefill_ack_d[rank][pb][1],
                rt.p2p_prefill_ack_d[pa][rank][0], rt.p2p_prefill_ack_d[pa][rank][1],
                rt.p2p_prefill_ack_d[pb][rank][0], rt.p2p_prefill_ack_d[pb][rank][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        };
        auto disp_sr = [&](auto nf_tag, auto qx_tag) {
            if (shfl_rms) call_p2p(nf_tag, qx_tag, std::true_type{});
            else          call_p2p(nf_tag, qx_tag, std::false_type{});
        };
        if (nofence) {
            if (want_qxn) disp_sr(std::true_type{}, std::true_type{});
            else          disp_sr(std::true_type{}, std::false_type{});
        } else {
            if (want_qxn) disp_sr(std::false_type{}, std::true_type{});
            else          disp_sr(std::false_type{}, std::false_type{});
        }
        const hipError_t _kl_p2p_err = hipGetLastError();
        if (_kl_p2p_err == hipSuccess) sym_tp3_kl_ar_post_probe(rank, layer, "bulk_gr_norm_p2p", r_io, gr_xn, rows, dim, st);
        return _kl_p2p_err == hipSuccess;
    }
    auto call_k = [&](auto nf_tag, auto qx_tag, auto nl_tag, auto sr_tag) {
        constexpr bool NF = decltype(nf_tag)::value;
        constexpr bool QX = decltype(qx_tag)::value;
        constexpr bool NL = decltype(nl_tag)::value;
        constexpr bool SR = decltype(sr_tag)::value;
        if (sym_tp3_ar_fp32_causal_enabled()) {
            sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_kernel<NF, QX, NL, SR, false, true><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, fo_inout, d_buf, ids, wts, n_used, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        } else if (sym_tp3_ar_gr_norm_batch4_rms_enabled()) {
            sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_kernel<NF, QX, NL, SR, true><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, fo_inout, d_buf, ids, wts, n_used, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        } else {
            sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_kernel<NF, QX, NL, SR, false><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, fo_inout, d_buf, ids, wts, n_used, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        }
    };
    auto dispatch_nl_sr = [&](auto nf_tag, auto qx_tag) {
        if (no_local) {
            if (shfl_rms) call_k(nf_tag, qx_tag, std::true_type{}, std::true_type{});
            else          call_k(nf_tag, qx_tag, std::true_type{}, std::false_type{});
        } else {
            if (shfl_rms) call_k(nf_tag, qx_tag, std::false_type{}, std::true_type{});
            else          call_k(nf_tag, qx_tag, std::false_type{}, std::false_type{});
        }
    };
    if (nofence) {
        if (want_qxn) dispatch_nl_sr(std::true_type{}, std::true_type{});
        else          dispatch_nl_sr(std::true_type{}, std::false_type{});
    } else {
        if (want_qxn) dispatch_nl_sr(std::false_type{}, std::true_type{});
        else          dispatch_nl_sr(std::false_type{}, std::false_type{});
    }
    const hipError_t _kl_err = hipGetLastError();
    if (_kl_err == hipSuccess && sym_tp3_log_layer_hash_enabled()) sym_tp3_log_layer_vec(rank, gr_xn, rows, dim, st);
    if (_kl_err == hipSuccess) sym_tp3_kl_ar_post_probe(rank, layer, "bulk_gr_norm", r_io, gr_xn, rows, dim, st);
    return _kl_err == hipSuccess;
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
    const int _vp_idx = sym_tp3_vprof().begin(rank, rows, 1, st);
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
    sym_tp3_vprof().end(_vp_idx, st);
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
    const int _vp_idx = sym_tp3_vprof().begin(rank, rows, 2, st);
    sym_tp3_moe_combine_ar_gr_write_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
        rank, run_shared ? 1 : 0, r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
        rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
        rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
        rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
        rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
        rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
        rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
        rt.sync_seq_d[rank], rt.sync_done_d[rank], n_used, hc, rows);
    sym_tp3_vprof().end(_vp_idx, st);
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
    const int _vp_idx = sym_tp3_vprof().begin(rank, rows, 2, st);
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
    sym_tp3_vprof().end(_vp_idx, st);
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
    sym_tp3_push_attn_ar_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
        block_out,
        rt.tx_buf_d[rank][rank][bank][0], rt.tx_buf_d[rank][rank][bank][1],
        rt.local_buf_d[rank][bank][0], rt.local_buf_d[rank][bank][1],
        rt.tx_flag_d[rank][rank][bank][0], rt.tx_flag_d[rank][rank][bank][1],
        rt.push_seq_d[rank][bank], rt.push_done_d[rank][bank], rows);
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
    sym_tp3_wait_reduce_inplace_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
        buf, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
        rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
        rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
        rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], rows);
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
    sym_tp3_push_moe_combine_ar_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
        run_shared ? 1 : 0, fo_partial, sg, d_buf, wts, ids,
        rt.tx_buf_d[rank][rank][bank][0], rt.tx_buf_d[rank][rank][bank][1],
        rt.local_buf_d[rank][bank][0], rt.local_buf_d[rank][bank][1],
        rt.tx_flag_d[rank][rank][bank][0], rt.tx_flag_d[rank][rank][bank][1],
        rt.push_seq_d[rank][bank], rt.push_done_d[rank][bank], n_used, rows);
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
    sym_tp3_wait_reduce_gr_write_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
        r_io, inject, tap_out, tap_stride, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
        rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
        rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
        rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], hc, rows);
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

__global__ void __launch_bounds__(256, 4)
sym_tp3_moe_sum_local_skip_neg_kernel(const float* __restrict__ d_buf,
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

// Full-CU pre-reduction kernel for n_embd == kSymTp3MaxDim (2048 = 512 float4/row).
// 1 block per row, 256 threads, 2 float4/thread; uses size_t indexing and skips eid < 0.
__global__ void __launch_bounds__(256)
sym_tp3_moe_sum_local_skip_neg_f4_kernel(const float* __restrict__ d_buf,
                                         const int32_t* __restrict__ ids,
                                         const float* __restrict__ wts,
                                         float* __restrict__ fo_inout,
                                         int n_used, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const int j4_0 = tid * 2;
    const int j4_1 = j4_0 + 1;
    const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
    const float* row_wts = wts + size_t(row) * size_t(n_used);
    const float4* d4 = reinterpret_cast<const float4*>(d_buf);
    float4* fo4 = reinterpret_cast<float4*>(fo_inout);
    const size_t fo_row_off = size_t(row) * 512u;
    float4 acc0 = fo4[fo_row_off + size_t(j4_0)];
    float4 acc1 = fo4[fo_row_off + size_t(j4_1)];
    for (int k = 0; k < n_used; ++k) {
        if (row_ids[k] >= 0) {
            const float w = row_wts[k];
            const size_t d_base = (size_t(row) * size_t(n_used) + size_t(k)) * 512u;
            const float4 v0 = d4[d_base + size_t(j4_0)];
            const float4 v1 = d4[d_base + size_t(j4_1)];
            acc0.x += w * v0.x;
            acc0.y += w * v0.y;
            acc0.z += w * v0.z;
            acc0.w += w * v0.w;
            acc1.x += w * v1.x;
            acc1.y += w * v1.y;
            acc1.z += w * v1.z;
            acc1.w += w * v1.w;
        }
    }
    fo4[fo_row_off + size_t(j4_0)] = acc0;
    fo4[fo_row_off + size_t(j4_1)] = acc1;
}

bool sym_tp3_moe_sum_allreduce_f32(int rank,
                                   const float* d_buf, const int32_t* ids, const float* wts,
                                   float* fo_inout, int n_embd, int n_used, int rows,
                                   void* stream, int layer) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        !d_buf || !ids || !wts || !fo_inout || !stream) return false;
    if (n_embd != kSymTp3MaxDim || n_used < 1 || rows < 1) return false;
    if (!rt.p2p_active && fo_inout && d_buf && ids && wts && stream) {
        sym_tp3_kl_ar_local_probe(rank, layer, "plain_f32", fo_inout, d_buf, ids, wts, n_used, rows, n_embd, static_cast<hipStream_t>(stream));
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    const bool use_pf_tiktok = (sym_tp3_pf_tiktok_enabled() || rt.p2p_active);
    for (int at = 0; at < rows; at += pf_max_rows) {
        if (use_pf_tiktok && (rows - at > pf_max_rows)) {
            const int m0 = pf_max_rows;
            const int rem1 = rows - (at + pf_max_rows);
            const int m1 = (rem1 < pf_max_rows) ? rem1 : pf_max_rows;
            if (m1 > kSymTp3MaxRows) {
                const float* d0 = d_buf + size_t(at) * size_t(n_used) * size_t(n_embd);
                const int32_t* id0 = ids + size_t(at) * size_t(n_used);
                const float* wt0 = wts + size_t(at) * size_t(n_used);
                float* fo0 = fo_inout + size_t(at) * size_t(n_embd);
                const int at1 = at + m0;
                const float* d1 = d_buf + size_t(at1) * size_t(n_used) * size_t(n_embd);
                const int32_t* id1 = ids + size_t(at1) * size_t(n_used);
                const float* wt1 = wts + size_t(at1) * size_t(n_used);
                float* fo1 = fo_inout + size_t(at1) * size_t(n_embd);
                if (!sym_tp3_push_bulk_fp16(rank, fo0, m0, n_embd, 0u, stream, d0, id0, wt0, n_used)) return false;
                if (!sym_tp3_push_bulk_fp16(rank, fo1, m1, n_embd, 1u, stream, d1, id1, wt1, n_used)) return false;
                if (!sym_tp3_wait_reduce_bulk_fp16(rank, fo0, m0, n_embd, 0u, 0u, stream)) return false;
                if (!sym_tp3_wait_reduce_bulk_fp16(rank, fo1, m1, n_embd, 1u, 2u, stream)) return false;
                at += pf_max_rows;
                continue;
            }
        }
        const int m = (rows - at < pf_max_rows) ? (rows - at) : pf_max_rows;
        const float* d_chunk = d_buf + size_t(at) * size_t(n_used) * size_t(n_embd);
        const int32_t* ids_chunk = ids + size_t(at) * size_t(n_used);
        const float* wts_chunk = wts + size_t(at) * size_t(n_used);
        float* fo_chunk = fo_inout + size_t(at) * size_t(n_embd);
        if (m > kSymTp3MaxRows) {
            if (use_pf_tiktok && m >= 256) {
                const int m0 = m / 2;
                const int m1 = m - m0;
                const float* d1 = d_chunk + size_t(m0) * size_t(n_used) * size_t(n_embd);
                const int32_t* id1 = ids_chunk + size_t(m0) * size_t(n_used);
                const float* wt1 = wts_chunk + size_t(m0) * size_t(n_used);
                float* fo1 = fo_chunk + size_t(m0) * size_t(n_embd);
                if (!sym_tp3_push_bulk_fp16(rank, fo_chunk, m0, n_embd, 0u, stream, d_chunk, ids_chunk, wts_chunk, n_used)) return false;
                if (!sym_tp3_push_bulk_fp16(rank, fo1, m1, n_embd, 1u, stream, d1, id1, wt1, n_used)) return false;
                if (!sym_tp3_wait_reduce_bulk_fp16(rank, fo_chunk, m0, n_embd, 0u, 0u, stream)) return false;
                if (!sym_tp3_wait_reduce_bulk_fp16(rank, fo1, m1, n_embd, 1u, 2u, stream)) return false;
                continue;
            }
            const unsigned pf_ctas = static_cast<unsigned>(sym_tp3_prefill_ctas());
                const int n_vec8 = m * (n_embd >> 3);
                const bool use_presum = sym_tp3_moe_presum_fullcu_enabled() && (n_embd == kSymTp3MaxDim);
                if (use_presum) {
                    sym_tp3_moe_sum_local_skip_neg_f4_kernel<<<unsigned(m), 256u, 0, st>>>(
                        d_chunk, ids_chunk, wts_chunk, fo_chunk, n_used, m);
                    if (hipGetLastError() != hipSuccess) return false;
                    if (sym_tp3_ar_nofence_enabled()) {
                        launch_sym_tp3_bulk_fp16<false, true>(pf_ctas, st, 
                            rank, fo_chunk, rt.prefill_local_d[rank],
                            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                            rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                            rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                            rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                            rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                            rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
                            nullptr, nullptr, nullptr, 0);
                    } else {
                        launch_sym_tp3_bulk_fp16<false, false>(pf_ctas, st, 
                            rank, fo_chunk, rt.prefill_local_d[rank],
                            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                            rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                            rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                            rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                            rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                            rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
                            nullptr, nullptr, nullptr, 0);
                    }
                } else if (sym_tp3_ar_nofence_enabled()) {
                    launch_sym_tp3_bulk_fp16<true, true>(pf_ctas, st, 
                        rank, fo_chunk, rt.prefill_local_d[rank],
                        rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                        rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                        rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                        rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                        rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                        rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                        rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
                        d_chunk, ids_chunk, wts_chunk, n_used);
                } else {
                    launch_sym_tp3_bulk_fp16<true, false>(pf_ctas, st, 
                        rank, fo_chunk, rt.prefill_local_d[rank],
                        rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                        rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                        rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                        rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                        rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                        rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                        rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
                        d_chunk, ids_chunk, wts_chunk, n_used);
                }
            if (hipGetLastError() != hipSuccess) return false;
        } else {
            const dim3 g(unsigned((n_embd + 255) / 256), unsigned(m));
            sym_tp3_moe_sum_local_skip_neg_kernel<<<g, 256u, 0, st>>>(
                d_chunk, ids_chunk, wts_chunk, fo_chunk, n_embd, n_used, m);
            if (hipGetLastError() != hipSuccess) return false;
            if (!sym_tp3_allreduce_inplace_impl(rank, fo_chunk, m, n_embd, stream, 2)) return false;
        }
    }
    return true;
}

bool sym_tp3_filter_experts_mod3(int32_t* ids, float* wts, int total, int target_rem, void* stream) noexcept {
    if (!ids || !wts || !stream || total <= 0 || target_rem < 0 || target_rem >= kSymTp3World) return false;
    const unsigned blocks = unsigned((total + 255) / 256);
    sym_tp3_filter_experts_mod3_kernel<<<blocks, 256u, 0, static_cast<hipStream_t>(stream)>>>(
        ids, wts, total, target_rem);
    return hipGetLastError() == hipSuccess;
}


// ============================================================================
// Wave A: 0-ULP Split-Column GDN Step Sigmoid for Prefill (HERD_ROCM_GDN_PF_COLS={4,8,16})
// Replicated verbatim from third_party/upstream/engine/src/poly/kernels.cu:
//   :33, :48-64, :83, :2940-2942, :3105-3127, :3195-3261, :3284-3294, :5517-5555
// Only changes the number of warp-columns per CTA (COLS in {4, 8, 16}) so every
// (h, j, lane) executes the exact same IEEE FP32 __fmaf_rn/__fmul_rn/__fsub_rn order.
// ============================================================================

namespace {

constexpr int kGdnWarp = 32;

int gdn_pf_cols_env() noexcept {
    static const int cols = []() -> int {
        const char* v = std::getenv("HERD_ROCM_GDN_PF_COLS");
        if (!v || v[0] == '\0') return 8;
        if (std::strcmp(v, "0") == 0) return 0;
        if (std::strcmp(v, "4") == 0) return 4;
        if (std::strcmp(v, "8") == 0) return 8;
        if (std::strcmp(v, "16") == 0) return 16;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_GDN_PF_COLS='%s' (expected unset, empty, 0, 4, 8, or 16)\n", v);
        std::abort();
    }();
    return cols;
}

__device__ __forceinline__ float gdn_warp_sum(float x) {
#pragma unroll
    for (int o = kGdnWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, kGdnWarp);
    return x;
}

__device__ __forceinline__ float gdn_block_sum(float x, float* part) {
    x = gdn_warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / kGdnWarp; ++k) s += part[k];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float* gdn_snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    return row < 32 && (snaps >> row & 1u) ? snap + size_t(__popc(snaps & ((1u << row) - 1u))) * stride : nullptr;
}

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

__global__ void gdn_norm_split_opt_kernel(float* __restrict__ qkv, int dim, int k_heads, size_t row_n, float norm_eps) {
    __shared__ float part_q[8];
    __shared__ float part_k[8];
    const int hk = blockIdx.x % k_heads, j = threadIdx.x;
    float* x = qkv + size_t(blockIdx.x / k_heads) * row_n;
    float* qp = x + size_t(hk) * dim + j;
    float* kp = x + size_t(dim) * k_heads + size_t(hk) * dim + j;
    const float q = *qp, k = *kp;
    const float wq = gdn_warp_sum(q * q);
    const float wk = gdn_warp_sum(k * k);
    if ((j & 31) == 0) {
        const int wid = j >> 5;
        part_q[wid] = wq;
        part_k[wid] = wk;
    }
    __syncthreads();
    float qs = 0.0f, ks = 0.0f;
    const int nw = int(blockDim.x) / kGdnWarp;
    for (int idx = 0; idx < nw; ++idx) {
        qs += part_q[idx];
        ks += part_k[idx];
    }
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

template <bool SIGMOID = true>
__global__ void gdn_out_split_opt_kernel(float* __restrict__ out, const float* __restrict__ z,
                                         const float* __restrict__ o_norm, int dim, float norm_eps) {
    __shared__ float part[8];
    const size_t at = size_t(blockIdx.x) * dim + threadIdx.x;
    const float o = out[at];
    const float wo = gdn_warp_sum(o * o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = wo;
    __syncthreads();
    float os = 0.0f;
    const int nw = int(blockDim.x) / kGdnWarp;
    for (int idx = 0; idx < nw; ++idx) os += part[idx];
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

struct GdnSeqStates32 {
    int n = 0;
    int first[32] = {};
    int rows[32] = {};
    float* state[32] = {};
    float* snap[32] = {};
};

template <int PER, int COLS>
__global__ void __launch_bounds__(COLS * 32)
gdn_state_seqs_split_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                            const float* __restrict__ share, const GdnSeqStates32 seqs,
                            float* __restrict__ out, int dim, int n_head, int k_heads) {
    const int k = blockIdx.y;
    if (k >= seqs.n) return;
    const size_t row0 = size_t(seqs.first[k]);
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    const size_t d_inner = size_t(dim) * n_head;
    const float* q = qkv + row0 * row_n;
    const float* dc = decay + row0 * n_head;
    const float* sh = share + row0 * n_head;
    float* o = out + row0 * d_inner;
    const unsigned sn = seqs.snap[k] ? 1u : 0u;
    gdn_state_reg_split_body<PER>(q, dc, sh, seqs.state[k], o, dim, n_head, k_heads, seqs.rows[k], seqs.snap[k], 0, sn);
}

static int gdn_seqs_split_cols_env() noexcept {
    static const int v = []() noexcept -> int {
        const char* s = std::getenv("HERD_ROCM_GDN_SEQS_SPLIT_COLS");
        if (!s || s[0] == 0) return 0;
        if (std::strcmp(s, "0") == 0) return 0;
        if (std::strcmp(s, "4") == 0) return 4;
        if (std::strcmp(s, "8") == 0) return 8;
        if (std::strcmp(s, "16") == 0) return 16;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_GDN_SEQS_SPLIT_COLS=%s (expected 0, 4, 8, or 16)\n", s);
        std::abort();
    }();
    return v;
}

template <int COLS>
static void launch_gdn_state_seqs_split_cols(dim3 blocks, hipStream_t st,
                                             const float* qkv, const float* alpha, const float* beta,
                                             const GdnSeqStates32& seqs, float* out,
                                             int dim, int n_head, int k_heads) {
    constexpr int threads = COLS * kGdnWarp;
    switch (dim / kGdnWarp) {
    case 1:
        gdn_state_seqs_split_kernel<1, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, seqs, out, dim, n_head, k_heads);
        break;
    case 2:
        gdn_state_seqs_split_kernel<2, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, seqs, out, dim, n_head, k_heads);
        break;
    case 4:
        gdn_state_seqs_split_kernel<4, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, seqs, out, dim, n_head, k_heads);
        break;
    case 8:
        gdn_state_seqs_split_kernel<8, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, seqs, out, dim, n_head, k_heads);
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
    const int cols = gdn_pf_cols_env();
    if (cols <= 0 || rows <= kSymTp3MaxRows || dim <= 0 || (dim % kGdnWarp) != 0 || dim > 256 ||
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
    if (gdn_pf_norm_out_sync_opt_enabled()) gdn_norm_split_opt_kernel<<<rows * k_heads, dim, 0, st>>>(qkv, dim, k_heads, row_n, norm_eps);
    else gdn_norm_split_kernel<<<rows * k_heads, dim, 0, st>>>(qkv, dim, k_heads, row_n, norm_eps);
    gdn_gates_split_kernel<<<(gates + 255) / 256, 256, 0, st>>>(alpha, beta, dt, a, n_head, gates);
    if (cols == 4) {
        launch_gdn_state_split_cols<4>(blocks, st, qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
    } else if (cols == 8) {
        launch_gdn_state_split_cols<8>(blocks, st, qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
    } else if (cols == 16) {
        launch_gdn_state_split_cols<16>(blocks, st, qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
    } else {
        return false;
    }
    if (gdn_pf_norm_out_sync_opt_enabled()) gdn_out_split_opt_kernel<true><<<rows * n_head, dim, 0, st>>>(out, z, o_norm, dim, norm_eps);
    else gdn_out_split_kernel<true><<<rows * n_head, dim, 0, st>>>(out, z, o_norm, dim, norm_eps);
    return hipGetLastError() == hipSuccess;
}

bool rocm_gdn_step_seqs_sigmoid_split(float* qkv, float* alpha, float* beta,
                                      const float* dt, const float* a,
                                      int n_seqs, const int* first, const int* seq_rows,
                                      float* const* states, float* const* snaps,
                                      const float* z, const float* o_norm, float* out,
                                      int dim, int n_head, int k_heads, int rows,
                                      float norm_eps, void* stream) noexcept {
    const int cols = gdn_seqs_split_cols_env();
    if (cols <= 0 || n_seqs < 1 || n_seqs > 32 || dim <= 0 || (dim % kGdnWarp) != 0 || dim > 256 ||
        (dim % cols) != 0 || n_head <= 0 || k_heads <= 0) {
        return false;
    }
    const int per_w = dim / kGdnWarp;
    if (per_w != 1 && per_w != 2 && per_w != 4 && per_w != 8) return false;
    GdnSeqStates32 ss;
    ss.n = n_seqs;
    for (int i = 0; i < n_seqs; ++i) {
        ss.first[i] = first[i];
        ss.rows[i] = seq_rows[i];
        ss.state[i] = states[i];
        ss.snap[i] = snaps[i];
    }
    hipStream_t st = static_cast<hipStream_t>(stream);
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    const int gates = rows * n_head;
    const dim3 blocks(unsigned(n_head * (dim / cols)), unsigned(n_seqs));
    if (gdn_pf_norm_out_sync_opt_enabled()) gdn_norm_split_opt_kernel<<<rows * k_heads, dim, 0, st>>>(qkv, dim, k_heads, row_n, norm_eps);
    else gdn_norm_split_kernel<<<rows * k_heads, dim, 0, st>>>(qkv, dim, k_heads, row_n, norm_eps);
    gdn_gates_split_kernel<<<(gates + 255) / 256, 256, 0, st>>>(alpha, beta, dt, a, n_head, gates);
    if (cols == 4) {
        launch_gdn_state_seqs_split_cols<4>(blocks, st, qkv, alpha, beta, ss, out, dim, n_head, k_heads);
    } else if (cols == 8) {
        launch_gdn_state_seqs_split_cols<8>(blocks, st, qkv, alpha, beta, ss, out, dim, n_head, k_heads);
    } else if (cols == 16) {
        launch_gdn_state_seqs_split_cols<16>(blocks, st, qkv, alpha, beta, ss, out, dim, n_head, k_heads);
    } else {
        return false;
    }
    if (gdn_pf_norm_out_sync_opt_enabled()) gdn_out_split_opt_kernel<true><<<rows * n_head, dim, 0, st>>>(out, z, o_norm, dim, norm_eps);
    else gdn_out_split_kernel<true><<<rows * n_head, dim, 0, st>>>(out, z, o_norm, dim, norm_eps);
    return hipGetLastError() == hipSuccess;
}

} // namespace herd::grouped_moe


namespace herd::grouped_moe {

static constexpr int kAvsDim = 256;
static constexpr int kAvsShares = 8;
static constexpr int kAvsMaxParts = 32;
static constexpr int kAvsMaxRows = 4;
static constexpr int kAvsMaxHeads = 16;
static constexpr int kAvsMaxDevs = 8;

static int avs_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_ROCM_ATTN_VALUE_SPLIT");
        if (!v || v[0] == 0) return 4;
        if (v[0] == 48 && v[1] == 0) return 0;
        if (v[0] == 49 && v[1] == 0) return 1;
        if (v[0] == 50 && v[1] == 0) return 2;
        if (v[0] == 51 && v[1] == 0) return 3;
        if (v[0] == 52 && v[1] == 0) return 4;
        if (v[0] == 53 && v[1] == 0) return 5;
        if (v[0] == 54 && v[1] == 0) return 6;
        if (v[0] == 55 && v[1] == 0) return 7;
        if (v[0] == 56 && v[1] == 0) return 8;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_ATTN_VALUE_SPLIT=%s (expected 0/1/2/3/4/5/6/7/8)\n", v);
        std::abort();
    }();
    return mode;
}
static bool avs_enabled() noexcept { return avs_mode() != 0; }
static int avs_score_split() noexcept {
    static const int v = []() noexcept -> int {
        const char* s = std::getenv("HERD_ROCM_ATTN_SCORE_SPLIT");
        if (!s || s[0] == 0) return 0;
        if (std::strcmp(s, "0") == 0) return 0;
        if (std::strcmp(s, "1") == 0) return 1;
        if (std::strcmp(s, "2") == 0) return 2;
        if (std::strcmp(s, "3") == 0) return 3;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_ATTN_SCORE_SPLIT=%s (expected 0..3)\n", s);
        std::abort();
    }();
    return v;
}

static bool avs_score_sm_opt() noexcept {
    static const bool en = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_ATTN_SCORE_SM_OPT");
        if (!v || v[0] == 0) return true;
        if (v[0] == 48 && v[1] == 0) return false;
        if (v[0] == 49 && v[1] == 0) return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_ATTN_SCORE_SM_OPT=%s (expected 0/1)\n", v);
        std::abort();
    }();
    return en;
}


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

__global__ void __launch_bounds__(256)
herd_attn_score_d256_kernel(const float* __restrict__ q,
                            const half* __restrict__ kcache,
                            float* __restrict__ score,
                            int n_keys, int n_head, int kv_heads, int per,
                            long long pos, int tokens, float scale,
                            const long long* __restrict__ at) {
    const int warp_in_blk = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int unit = int(blockIdx.x) * (int(blockDim.x) >> 5) + warp_in_blk;
    const int key = unit / kv_heads;
    const int g = unit % kv_heads;
    const long long p = at ? *at : pos;
    const int span = int(p + tokens);
    if (key >= span) return;
    const half* k_row = kcache + (size_t(key) * kv_heads + g) * kAvsDim;
    const half2* k2 = reinterpret_cast<const half2*>(k_row) + lane * 4;
    float kv[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(k2[i]);
        kv[i * 2 + 0] = f.x;
        kv[i * 2 + 1] = f.y;
    }
    const float* q_base = q + size_t(g * per) * kAvsDim + lane * 8;
    float* s_base = score + size_t(g * per) * n_keys + key;
    for (int t = 0; t < tokens; ++t, q_base += size_t(n_head) * kAvsDim, s_base += size_t(n_head) * n_keys) {
        for (int h = 0; h < per; ++h) {
            const float4 q0 = *reinterpret_cast<const float4*>(q_base + size_t(h) * kAvsDim);
            const float4 q1 = *reinterpret_cast<const float4*>(q_base + size_t(h) * kAvsDim + 4);
            float acc = q0.x * kv[0] + q0.y * kv[1] + q0.z * kv[2] + q0.w * kv[3]
                      + q1.x * kv[4] + q1.y * kv[5] + q1.z * kv[6] + q1.w * kv[7];
            acc += __shfl_xor_sync(0xffffffffu, acc, 16);
            acc += __shfl_xor_sync(0xffffffffu, acc, 8);
            acc += __shfl_xor_sync(0xffffffffu, acc, 4);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            if (lane == 0) s_base[size_t(h) * n_keys] = acc * scale;
        }
    }
}

__global__ void __launch_bounds__(256)
herd_attn_softmax_d256_kernel(float* __restrict__ score,
                              int n_keys, int n_head,
                              long long pos, int tokens,
                              const long long* __restrict__ at) {
    __shared__ float s_part[8];
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long p = at ? *at : pos;
    const int n = int(p + t + 1);
    const int span = int(p + tokens);
    float* row = score + (size_t(t) * n_head + h) * n_keys;
    float mx = -INFINITY;
    for (int j = tid; j < n; j += 256) mx = fmaxf(mx, row[j]);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    if (lane == 0) s_part[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_part[lane] : -INFINITY;
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        if (lane == 0) s_part[0] = v;
    }
    __syncthreads();
    mx = s_part[0];
    float sum = 0.0f;
    for (int j = tid; j < n; j += 256) {
        const float e = (mx == -INFINITY) ? 0.0f : expf(row[j] - mx);
        row[j] = e;
        sum += e;
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    if (lane == 0) s_part[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_part[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) s_part[0] = v;
    }
    __syncthreads();
    const float inv = (s_part[0] > 0.0f) ? (1.0f / s_part[0]) : 0.0f;
    for (int j = tid; j < n; j += 256) row[j] *= inv;
    for (int j = n + tid; j < span; j += 256) row[j] = 0.0f;
}

template <int PER>
__global__ void __launch_bounds__(256)
herd_attn_value_split_d256_kernel(const float* __restrict__ score,
                                  const half* __restrict__ vcache,
                                  float* __restrict__ partial,
                                  int n_keys, int n_head, int kv_heads,
                                  long long pos, int rows, int parts, int chunk_k,
                                  const long long* __restrict__ at) {
    (void)rows;
    (void)rows;
    __shared__ float sums[PER][kAvsShares][32];
    const int lane = int(threadIdx.x) & 31;
    const int share = int(threadIdx.x) >> 5;
    const int group = int(blockIdx.x) >> 3;
    const int dim = (int(blockIdx.x) & 7) * 32 + lane;
    const int part = int(blockIdx.y);
    const int tok = int(blockIdx.z);
    const long long end = (at ? *at : pos) + tok + 1;
    const long long r0 = (long long)part * chunk_k;
    const long long r1 = r0 + chunk_k;
    const long long last = (end < r1) ? end : r1;
    float acc[PER];
#pragma unroll
    for (int h = 0; h < PER; ++h) acc[h] = 0.0f;
    const float* s_base = score + (size_t(tok) * n_head + group * PER) * n_keys;
    for (long long r = r0 + share; r < last; r += kAvsShares) {
        const float v = __half2float(vcache[(size_t(r) * kv_heads + group) * kAvsDim + dim]);
#pragma unroll
        for (int h = 0; h < PER; ++h) {
            acc[h] = fmaf(s_base[size_t(h) * n_keys + size_t(r)], v, acc[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < PER; ++h) sums[h][share][lane] = acc[h];
    __syncthreads();
    if (share == 0) {
#pragma unroll
        for (int h = 0; h < PER; ++h) {
            float total = sums[h][0][lane];
#pragma unroll
            for (int s = 1; s < kAvsShares; ++s) total += sums[h][s][lane];
            partial[((size_t(tok) * n_head + group * PER + h) * parts + part) * kAvsDim + dim] = total;
        }
    }
}

template <int PER, int BLOCK_T>
__global__ void __launch_bounds__(BLOCK_T)
herd_attn_score_d256_k2_0ulp_kernel(const float* __restrict__ q,
                                    const half* __restrict__ kcache,
                                    float* __restrict__ score,
                                    int n_keys, int n_head, int kv_heads,
                                    long long pos, int tokens, float scale,
                                    const long long* __restrict__ at) {
    const int warp_in_blk = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int unit = int(blockIdx.x) * (BLOCK_T >> 5) + warp_in_blk;
    const int k_groups = (n_keys + 1) >> 1;
    const int k_grp = unit % k_groups;
    const int g = unit / k_groups;
    if (g >= kv_heads) return;
    const int key0 = k_grp << 1;
    const long long p = at ? *at : pos;
    const int span = int(p + tokens);
    if (key0 >= span) return;
    const size_t k_stride = size_t(kv_heads) * kAvsDim;
    const half* k_base = kcache + (size_t(key0) * kv_heads + g) * kAvsDim + 4 * lane;
    const bool v1 = (key0 + 1) < span;
    const unsigned long long b0_0 = *reinterpret_cast<const unsigned long long*>(k_base);
    const unsigned long long b1_0 = *reinterpret_cast<const unsigned long long*>(k_base + 128);
    const unsigned long long b0_1 = v1 ? *reinterpret_cast<const unsigned long long*>(k_base + k_stride) : 0ull;
    const unsigned long long b1_1 = v1 ? *reinterpret_cast<const unsigned long long*>(k_base + k_stride + 128) : 0ull;
    float x0[2][4], x1[2][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x0[0][j] = __half2float(__ushort_as_half((unsigned short)(b0_0 >> (16 * j))));
        x1[0][j] = __half2float(__ushort_as_half((unsigned short)(b1_0 >> (16 * j))));
        x0[1][j] = __half2float(__ushort_as_half((unsigned short)(b0_1 >> (16 * j))));
        x1[1][j] = __half2float(__ushort_as_half((unsigned short)(b1_1 >> (16 * j))));
    }
    const float* q_base = q + size_t(g * PER) * kAvsDim + 4 * lane;
    float* s_base = score + size_t(g * PER) * n_keys + key0;
    for (int t = 0; t < tokens; ++t, q_base += size_t(n_head) * kAvsDim, s_base += size_t(n_head) * n_keys) {
#pragma unroll
        for (int h = 0; h < PER; ++h) {
            const float* qh = q_base + size_t(h) * kAvsDim;
            const float4 y0 = *reinterpret_cast<const float4*>(qh);
            const float4 y1 = *reinterpret_cast<const float4*>(qh + 128);
            float a0 = 0.0f, a1 = 0.0f;
            a0 += y0.x * x0[0][0]; a0 += y0.y * x0[0][1]; a0 += y0.z * x0[0][2]; a0 += y0.w * x0[0][3];
            a0 += y1.x * x1[0][0]; a0 += y1.y * x1[0][1]; a0 += y1.z * x1[0][2]; a0 += y1.w * x1[0][3];
            a1 += y0.x * x0[1][0]; a1 += y0.y * x0[1][1]; a1 += y0.z * x0[1][2]; a1 += y0.w * x0[1][3];
            a1 += y1.x * x1[1][0]; a1 += y1.y * x1[1][1]; a1 += y1.z * x1[1][2]; a1 += y1.w * x1[1][3];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, off);
                a1 += __shfl_down_sync(0xffffffffu, a1, off);
            }
            if (lane == 0) {
                float* sh = s_base + size_t(h) * n_keys;
                sh[0] = a0 * scale;
                if (v1) sh[1] = a1 * scale;
            }
        }
    }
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

__global__ void __launch_bounds__(256)
herd_attn_score_d256_0ulp_kernel(const float* __restrict__ q,
                                 const half* __restrict__ kcache,
                                 float* __restrict__ score,
                                 int n_keys, int n_head, int kv_heads, int per,
                                 long long pos, int tokens, float scale,
                                 const long long* __restrict__ at) {
    const int warp_in_blk = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int unit = int(blockIdx.x) * (int(blockDim.x) >> 5) + warp_in_blk;
    const int key = unit / kv_heads;
    const int g = unit % kv_heads;
    const long long p = at ? *at : pos;
    const int span = int(p + tokens);
    if (key >= span) return;
    const half* k_row = kcache + (size_t(key) * kv_heads + g) * kAvsDim;
    const unsigned long long b0 = *reinterpret_cast<const unsigned long long*>(k_row + 4 * lane);
    const unsigned long long b1 = *reinterpret_cast<const unsigned long long*>(k_row + 128 + 4 * lane);
    float x0[4], x1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x0[j] = __half2float(__ushort_as_half((unsigned short)(b0 >> (16 * j))));
        x1[j] = __half2float(__ushort_as_half((unsigned short)(b1 >> (16 * j))));
    }
    const float* q_base = q + size_t(g * per) * kAvsDim + 4 * lane;
    float* s_base = score + size_t(g * per) * n_keys + key;
    for (int t = 0; t < tokens; ++t, q_base += size_t(n_head) * kAvsDim, s_base += size_t(n_head) * n_keys) {
        for (int h = 0; h < per; ++h) {
            const float* qh = q_base + size_t(h) * kAvsDim;
            const float4 y0 = *reinterpret_cast<const float4*>(qh);
            const float4 y1 = *reinterpret_cast<const float4*>(qh + 128);
            float acc = 0.0f;
            acc += y0.x * x0[0];
            acc += y0.y * x0[1];
            acc += y0.z * x0[2];
            acc += y0.w * x0[3];
            acc += y1.x * x1[0];
            acc += y1.y * x1[1];
            acc += y1.z * x1[2];
            acc += y1.w * x1[3];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) s_base[size_t(h) * n_keys] = acc * scale;
        }
    }
}

__global__ void __launch_bounds__(256)
herd_attn_softmax_d256_0ulp_kernel(float* __restrict__ score,
                                   int n_keys, int n_head,
                                   long long pos, int tokens,
                                   const long long* __restrict__ at) {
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
}

template <int PER>
__global__ void __launch_bounds__(128)
herd_attn_value_s32_split_0ulp_kernel(const float* __restrict__ score,
                                      const half* __restrict__ vcache,
                                      float* __restrict__ partial,
                                      int n_keys, int n_head, int kv_heads,
                                      long long pos,
                                      const long long* __restrict__ at) {
    // 128 threads = 4 shares x 32 dims; grid=(kv_heads*8, 8, rows) -> all 32 shares covered!
    // ZERO SMEM, ZERO __syncthreads(), EXACT j = s, s+32, s+64... order!
    const int lane = int(threadIdx.x) & 31;
    const int s = (int(blockIdx.y) << 2) + (int(threadIdx.x) >> 5);
    const int g = int(blockIdx.x) >> 3;
    const int d = (int(blockIdx.x) & 7) * 32 + lane;
    const int tok = int(blockIdx.z);
    const long long p = at ? *at : pos;
    const int span = int(p + tok + 1);
    const size_t v_stride = size_t(kv_heads) * kAvsDim;
    const half* vp = vcache + size_t(g) * kAvsDim + d;
    const float* s_base = score + (size_t(tok) * n_head + g * PER) * n_keys;
    float acc[PER];
#pragma unroll
    for (int h = 0; h < PER; ++h) acc[h] = 0.0f;
    for (int j = s; j < span; j += 32) {
        const float v = __half2float(vp[size_t(j) * v_stride]);
#pragma unroll
        for (int h = 0; h < PER; ++h) acc[h] += s_base[size_t(h) * n_keys + size_t(j)] * v;
    }
#pragma unroll
    for (int h = 0; h < PER; ++h) {
        partial[((size_t(tok) * n_head + g * PER + h) * 32u + size_t(s)) * kAvsDim + d] = acc[h];
    }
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

__global__ void __launch_bounds__(128)
herd_attn_value_s32_h1_u8_0ulp_kernel(const float* __restrict__ score,
                                      const half* __restrict__ vcache,
                                      float* __restrict__ partial,
                                      int n_keys, int n_head, int kv_heads, int per,
                                      long long pos,
                                      const long long* __restrict__ at) {
    // 128 threads = 4 shares x 32 dims, HP=1, 8-deep unroll MLP, strict 0-ULP!
    const int lane = int(threadIdx.x) & 31;
    const int s = (int(blockIdx.y) << 2) + (int(threadIdx.x) >> 5);
    const int bx = int(blockIdx.x);
    const int d_tile = bx & 7;
    const int gh = bx >> 3;
    const int g = gh / per;
    const int h0 = gh % per;
    const int d = d_tile * 32 + lane;
    const int tok = int(blockIdx.z);
    const long long p = at ? *at : pos;
    const int span = int(p + tok + 1);
    const size_t v_stride = size_t(kv_heads) * kAvsDim;
    const half* vp = vcache + size_t(g) * kAvsDim + d;
    const float* s_base = score + (size_t(tok) * n_head + g * per + h0) * n_keys;
    float acc = 0.0f;
    int j = s;
    for (; j + 224 < span; j += 256) {
        const float v0 = __half2float(vp[size_t(j + 0) * v_stride]);
        const float v1 = __half2float(vp[size_t(j + 32) * v_stride]);
        const float v2 = __half2float(vp[size_t(j + 64) * v_stride]);
        const float v3 = __half2float(vp[size_t(j + 96) * v_stride]);
        const float v4 = __half2float(vp[size_t(j + 128) * v_stride]);
        const float v5 = __half2float(vp[size_t(j + 160) * v_stride]);
        const float v6 = __half2float(vp[size_t(j + 192) * v_stride]);
        const float v7 = __half2float(vp[size_t(j + 224) * v_stride]);
        const float* sh = s_base + size_t(j);
        const float s0 = sh[0];
        const float s1 = sh[32];
        const float s2 = sh[64];
        const float s3 = sh[96];
        const float s4 = sh[128];
        const float s5 = sh[160];
        const float s6 = sh[192];
        const float s7 = sh[224];
        acc += s0 * v0;
        acc += s1 * v1;
        acc += s2 * v2;
        acc += s3 * v3;
        acc += s4 * v4;
        acc += s5 * v5;
        acc += s6 * v6;
        acc += s7 * v7;
    }
    for (; j + 96 < span; j += 128) {
        const float v0 = __half2float(vp[size_t(j + 0) * v_stride]);
        const float v1 = __half2float(vp[size_t(j + 32) * v_stride]);
        const float v2 = __half2float(vp[size_t(j + 64) * v_stride]);
        const float v3 = __half2float(vp[size_t(j + 96) * v_stride]);
        const float* sh = s_base + size_t(j);
        const float s0 = sh[0];
        const float s1 = sh[32];
        const float s2 = sh[64];
        const float s3 = sh[96];
        acc += s0 * v0;
        acc += s1 * v1;
        acc += s2 * v2;
        acc += s3 * v3;
    }
    for (; j < span; j += 32) {
        acc += s_base[size_t(j)] * __half2float(vp[size_t(j) * v_stride]);
    }
    partial[((size_t(tok) * n_head + g * per + h0) * 32u + size_t(s)) * kAvsDim + d] = acc;
}

template <int PER, int SHARES_PER_CTA>
__global__ void __launch_bounds__(SHARES_PER_CTA * 32)
herd_attn_value_s32_splitx_u4_0ulp_kernel(const float* __restrict__ score,
                                          const half* __restrict__ vcache,
                                          float* __restrict__ partial,
                                          int n_keys, int n_head, int kv_heads,
                                          long long pos,
                                          const long long* __restrict__ at) {
    // Full PER-head vcache reuse + split 32 shares across 32/SHARES_PER_CTA CTAs.
    // Strict j = s, s+32, s+64, s+96 order with 4-deep unroll MLP -> 0-ULP!
    const int lane = int(threadIdx.x) & 31;
    const int s = int(blockIdx.y) * SHARES_PER_CTA + (int(threadIdx.x) >> 5);
    const int d_tile = int(blockIdx.x) & 7;
    const int g = int(blockIdx.x) >> 3;
    const int d = d_tile * 32 + lane;
    const int tok = int(blockIdx.z);
    const long long p = at ? *at : pos;
    const int span = int(p + tok + 1);
    const size_t v_stride = size_t(kv_heads) * kAvsDim;
    const half* vp = vcache + size_t(g) * kAvsDim + d;
    const float* s_base = score + (size_t(tok) * n_head + g * PER) * n_keys;
    float acc[PER];
#pragma unroll
    for (int h = 0; h < PER; ++h) acc[h] = 0.0f;
    int j = s;
    for (; j + 96 < span; j += 128) {
        const float v0 = __half2float(vp[size_t(j + 0) * v_stride]);
        const float v1 = __half2float(vp[size_t(j + 32) * v_stride]);
        const float v2 = __half2float(vp[size_t(j + 64) * v_stride]);
        const float v3 = __half2float(vp[size_t(j + 96) * v_stride]);
#pragma unroll
        for (int h = 0; h < PER; ++h) {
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
        for (int h = 0; h < PER; ++h) acc[h] += s_base[size_t(h) * n_keys + size_t(j)] * v;
    }
#pragma unroll
    for (int h = 0; h < PER; ++h) {
        partial[((size_t(tok) * n_head + g * PER + h) * 32u + size_t(s)) * kAvsDim + d] = acc[h];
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

__global__ void __launch_bounds__(256)
herd_attn_value_join_d256_kernel(const float* __restrict__ partial,
                                 float* __restrict__ out,
                                 int n_head, int parts) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int d = int(threadIdx.x);
    const float* base = partial + (size_t(t) * n_head + h) * parts * kAvsDim + d;
    float sum = 0.0f;
    for (int p = 0; p < parts; ++p) sum += base[size_t(p) * kAvsDim];
    out[(size_t(t) * n_head + h) * kAvsDim + d] = sum;
}

bool herd_rocm_try_attn_value_split(const float* q, const uint16_t* kcache, const uint16_t* vcache,
                                    int64_t pos, int rows, float* score, int chunk, float* out,
                                    int dim, int n_head, int kv_heads, float scale, void* stream,
                                    int window, int ring, bool whole, const long long* at, int room,
                                    size_t score_floats, const float* sinks, float* ml_out) {
    if (!avs_enabled()) return false;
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
    const int parts = (keys >= 1024) ? 8 : ((keys >= 512) ? 4 : 2);
    static bool logged[kAvsMaxDevs]{};
    if (dev >= 0 && dev < kAvsMaxDevs && !logged[dev]) {
        logged[dev] = true;
        std::fprintf(stderr, "[avs] ACTIVE dev=%d keys=%d parts=%d kv_heads=%d per=%d rows=%d\n",
                     dev, keys, parts, kv_heads, per, rows);
    }
    const int chunk_k = (keys + parts - 1) / parts;
    const int sc_units = keys * kv_heads;
    const int sc_blocks = (sc_units + 7) / 8;
    if (avs_mode() == 7 || avs_mode() == 8) {
        herd_attn_score_d256_0ulp_kernel<<<sc_blocks, 256, 0, st>>>(
            q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, per, (long long)pos, rows, scale, at);
        herd_attn_softmax_d256_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
            score, keys, n_head, (long long)pos, rows, at);
        if (avs_mode() == 7) {
            const dim3 vg7(kv_heads * 8, 16, rows);
            if (per == 2) herd_attn_value_s32_splitx_u4_0ulp_kernel<2, 2><<<vg7, 64, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else if (per == 4) herd_attn_value_s32_splitx_u4_0ulp_kernel<4, 2><<<vg7, 64, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else if (per == 6) herd_attn_value_s32_splitx_u4_0ulp_kernel<6, 2><<<vg7, 64, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else herd_attn_value_s32_splitx_u4_0ulp_kernel<8, 2><<<vg7, 64, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        } else {
            const dim3 vg8(kv_heads * 8, 32, rows);
            if (per == 2) herd_attn_value_s32_splitx_u4_0ulp_kernel<2, 1><<<vg8, 32, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else if (per == 4) herd_attn_value_s32_splitx_u4_0ulp_kernel<4, 1><<<vg8, 32, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else if (per == 6) herd_attn_value_s32_splitx_u4_0ulp_kernel<6, 1><<<vg8, 32, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else herd_attn_value_s32_splitx_u4_0ulp_kernel<8, 1><<<vg8, 32, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        }
        herd_attn_value_join32_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(partial, out, n_head);
        return true;
    }
    if (avs_mode() == 5 || avs_mode() == 6) {
        herd_attn_score_d256_0ulp_kernel<<<sc_blocks, 256, 0, st>>>(
            q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, per, (long long)pos, rows, scale, at);
        herd_attn_softmax_d256_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
            score, keys, n_head, (long long)pos, rows, at);
        const dim3 vg5(kv_heads * 8 * per, 8, rows);
        if (avs_mode() == 5) {
            herd_attn_value_s32_hsplit_u4_0ulp_kernel<1><<<vg5, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, per, (long long)pos, at);
        } else {
            herd_attn_value_s32_h1_u8_0ulp_kernel<<<vg5, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, per, (long long)pos, at);
        }
        herd_attn_value_join32_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(partial, out, n_head);
        return true;
    }
    if (avs_mode() == 4) {
        if (avs_score_sm_opt()) {
            const int smode = avs_score_split();
            if (smode == 1) {
                const int k_groups = (keys + 3) >> 2;
                const int sc4_blocks = (k_groups * kv_heads + 3) / 4;
                if (per == 2) herd_attn_score_d256_k4_0ulp_kernel<2><<<sc4_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 4) herd_attn_score_d256_k4_0ulp_kernel<4><<<sc4_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 6) herd_attn_score_d256_k4_0ulp_kernel<6><<<sc4_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else herd_attn_score_d256_k4_0ulp_kernel<8><<<sc4_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
            } else if (smode == 2) {
                const int k_groups = (keys + 1) >> 1;
                const int sc2_blocks = (k_groups * kv_heads + 3) / 4;
                if (per == 2) herd_attn_score_d256_k2_0ulp_kernel<2, 128><<<sc2_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 4) herd_attn_score_d256_k2_0ulp_kernel<4, 128><<<sc2_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 6) herd_attn_score_d256_k2_0ulp_kernel<6, 128><<<sc2_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else herd_attn_score_d256_k2_0ulp_kernel<8, 128><<<sc2_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
            } else if (smode == 3) {
                const int k_groups = (keys + 1) >> 1;
                const int sc2_blocks = (k_groups * kv_heads + 7) / 8;
                if (per == 2) herd_attn_score_d256_k2_0ulp_kernel<2, 256><<<sc2_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 4) herd_attn_score_d256_k2_0ulp_kernel<4, 256><<<sc2_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 6) herd_attn_score_d256_k2_0ulp_kernel<6, 256><<<sc2_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else herd_attn_score_d256_k2_0ulp_kernel<8, 256><<<sc2_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
            } else {
                const int k_groups = (keys + 3) >> 2;
                const int sc4_blocks = (k_groups * kv_heads + 7) / 8;
                if (per == 2) herd_attn_score_d256_k4_0ulp_kernel<2><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 4) herd_attn_score_d256_k4_0ulp_kernel<4><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 6) herd_attn_score_d256_k4_0ulp_kernel<6><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else herd_attn_score_d256_k4_0ulp_kernel<8><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
            }
            herd_attn_softmax_d256_reg8_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
                score, keys, n_head, (long long)pos, rows, at);
        } else {
            herd_attn_score_d256_0ulp_kernel<<<sc_blocks, 256, 0, st>>>(
                q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, per, (long long)pos, rows, scale, at);
            herd_attn_softmax_d256_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
                score, keys, n_head, (long long)pos, rows, at);
        }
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
    if (avs_mode() == 3) {
        herd_attn_score_d256_0ulp_kernel<<<sc_blocks, 256, 0, st>>>(
            q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, per, (long long)pos, rows, scale, at);
        herd_attn_softmax_d256_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
            score, keys, n_head, (long long)pos, rows, at);
        const dim3 vg3(kv_heads * 8, 8, rows);
        if (per == 2) {
            herd_attn_value_s32_split_0ulp_kernel<2><<<vg3, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        } else if (per == 4) {
            herd_attn_value_s32_split_0ulp_kernel<4><<<vg3, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        } else if (per == 6) {
            herd_attn_value_s32_split_0ulp_kernel<6><<<vg3, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        } else {
            herd_attn_value_s32_split_0ulp_kernel<8><<<vg3, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        }
        herd_attn_value_join32_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(partial, out, n_head);
        return true;
    }
    herd_attn_score_d256_kernel<<<sc_blocks, 256, 0, st>>>(
        q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, per, (long long)pos, rows, scale, at);
    herd_attn_softmax_d256_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
        score, keys, n_head, (long long)pos, rows, at);
    const dim3 vg(kv_heads * 8, parts, rows);
    if (per == 2) {
        herd_attn_value_split_d256_kernel<2><<<vg, 256, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, rows, parts, chunk_k, at);
    } else if (per == 4) {
        herd_attn_value_split_d256_kernel<4><<<vg, 256, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, rows, parts, chunk_k, at);
    } else if (per == 6) {
        herd_attn_value_split_d256_kernel<6><<<vg, 256, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, rows, parts, chunk_k, at);
    } else {
        herd_attn_value_split_d256_kernel<8><<<vg, 256, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, rows, parts, chunk_k, at);
    }
    herd_attn_value_join_d256_kernel<<<dim3(n_head, rows), 256, 0, st>>>(partial, out, n_head, parts);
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
