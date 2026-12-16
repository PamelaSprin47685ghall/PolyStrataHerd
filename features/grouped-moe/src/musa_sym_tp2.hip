// Wave CDM-10B / Wave R3-A: Symmetric Zero-Host BAR2-Spin TP+EP=2 Runtime & Kernels
// for Dual MTT S80 (mp_21) and Dual ROCm HIP GPUs (gfx1030).
// Included by features/grouped-moe/src/decode.cu under #if defined(__MUSA_BUILD__),
// and compiled as an independent HIP translation unit under STRATA_USE_HIP / __HIP_PLATFORM_AMD__.

#include "musa_sym_tp2.hpp"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include "imma_u4_experts.hpp"
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include <cuda_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "herd_rocm_compat.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <csignal>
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

__device__ __forceinline__ uint32_t sym_tp2_load_flag_rlx(volatile uint32_t* flag_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(const_cast<uint32_t*>(flag_ptr),
                             __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *flag_ptr;
#endif
}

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

// Tri-state 1-CTA mode: -1 = unset (HIP FP16 default rows<=4), 0 = explicit OFF (rows==1), 1 = explicit ON (rows<=8).
static inline int sym_tp2_ar_1cta_mode() noexcept {
    static const int mode = []() noexcept -> int {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (const char* rv = std::getenv("HERD_ROCM_SYM_TP2_AR_1CTA"); rv && rv[0] != '\0') {
            if (rv[0] == '1') return 1;
            if (rv[0] == '0') return 0;
        }
#endif
        if (const char* v = std::getenv("HERD_MUSA_SYM_TP2_AR_1CTA"); v && v[0] != '\0') {
            if (v[0] == '1') return 1;
            if (v[0] == '0') return 0;
        }
        return -1;
    }();
    return mode;
}

static inline bool sym_tp2_ar_force_1cta() noexcept {
    return sym_tp2_ar_1cta_mode() == 1;
}

static inline bool sym_tp2_ar_fast_ld() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // RDNA2 Coherent-Host safety: always force volatile/coherent peer reads to prevent stale L0/L1 cache lines.
    return false;
#else
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_SYM_TP2_AR_FAST_LD");
        return v && v[0] == '1';
    }();
    return on;
#endif
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static inline bool sym_tp2_rocm_ar_fp16_enabled() noexcept {
    static const bool on =
        sym_tp2_parse_rocm_ar_fp16_env_value(std::getenv("HERD_ROCM_SYM_TP2_AR_FP16"));
    return on;
}

// Wave R6/R9 RX 6800 (gfx1030) hardware A/B calibration (with 128-bit load_dwordx4 glc dlc):
//   rows <= 3 (<= 12 KiB, g1 / w2 / w3 MTP): 1-CTA saves ~0.50 ms/beat by cutting 160 graph nodes.
//   rows >= 4 (>= 16 KiB, b2 / b4 / b8): 16-CTA 128-bit parallel PCIe reads beat 1-CTA by 0.20..0.89 ms/beat.
static inline int sym_tp2_rocm_ar_fp16_1cta_max_rows() noexcept {
    const int ar_mode = sym_tp2_ar_1cta_mode();
    return (ar_mode == 1) ? 8 : (ar_mode == 0 ? 1 : 3);
}

// Wave R11-A: Fail-closed toggle for Per-Row Multi-CTA 1-Launch Fused FP16 AllReduce.
//   unset / ""  -> 16 (default: rows in [1..16] use 1-launch grid=rows x 256T, 0 local_tmp, 64B/row flags)
//   "0"         -> 0  (opt-out: falls back to legacy 1cta + 3-launch path)
//   "1".."16"   -> N  (explicit upper bound; no leading zeros, no trailing junk)
//   anything else -> stderr + std::abort()
static inline int sym_tp2_parse_rocm_ar_perrow_max_rows_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0') return kSymTp2PerRowMaxRows;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] >= '1' && v[0] <= '9') {
        int val = 0;
        for (const char* p = v; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') {
                val = -1;
                break;
            }
            val = val * 10 + int(*p - '0');
            if (val > kSymTp2PerRowMaxRows) {
                val = -1;
                break;
            }
        }
        if (val >= 1 && val <= kSymTp2PerRowMaxRows) return val;
    }
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_AR_PERROW_MAX_ROWS='%s' "
                 "(expected unset, \"\", or integer in 0..%d without leading zeros)\n",
                 v, kSymTp2PerRowMaxRows);
    std::abort();
}

static inline int sym_tp2_rocm_ar_perrow_max_rows() noexcept {
    static const int max_rows =
        sym_tp2_parse_rocm_ar_perrow_max_rows_env_value(
            std::getenv("HERD_ROCM_SYM_TP2_AR_PERROW_MAX_ROWS"));
    return max_rows;
}

// Wave R12-A1: Fail-closed toggle for Per-Row Multi-CTA 1-Launch LM Head BAR2 Merge (grid=rows x 256T).
//   unset / "" / "1" -> true  (default: parallel per-row reduction + 64B cacheline per-row flags)
//   "0"              -> false (opt-out: legacy 1-CTA sequential row-loop merge kernel)
//   anything else    -> stderr + std::abort()
static inline bool sym_tp2_parse_rocm_lmhead_perrow_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_LMHEAD_PERROW='%s' "
                 "(expected unset, \"\", \"1\", or \"0\")\n",
                 v);
    std::abort();
}

static inline bool sym_tp2_rocm_lmhead_perrow_enabled() noexcept {
    static const bool on =
        sym_tp2_parse_rocm_lmhead_perrow_env_value(
            std::getenv("HERD_ROCM_SYM_TP2_LMHEAD_PERROW"));
    return on;
}

// Wave R13-A3: Fail-closed toggle for Per-Row AR / MoE-Combine row-group batching (1, 2, or 4 rows/CTA).
//   unset / "" / "1" -> 1 (1 row/CTA, default per-row kernel)
//   "2"              -> 2 (2 rows/CTA, halves PCIe flag handshakes & CTAs)
//   "4"              -> 4 (4 rows/CTA, quarters PCIe flag handshakes & CTAs)
//   anything else    -> stderr + std::abort()
static inline int sym_tp2_parse_rocm_ar_rowgroup_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return 1;
    if (v[0] == '2' && v[1] == '\0') return 2;
    if (v[0] == '4' && v[1] == '\0') return 4;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_AR_ROWGROUP='%s' "
                 "(expected unset, \"\", \"1\", \"2\", or \"4\")\n",
                 v);
    std::abort();
}

static inline int sym_tp2_rocm_ar_rowgroup() noexcept {
    static const int rg =
        sym_tp2_parse_rocm_ar_rowgroup_env_value(
            std::getenv("HERD_ROCM_SYM_TP2_AR_ROWGROUP"));
    return rg;
}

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

// Wave R19-B2c: RDNA2 coherent 64-bit / 32-bit global loads (address_space(1) + volatile ->
// global_load_dwordx2/dword glc dlc, 0 flat_load) & Wave32 0-barrier symmetric INT8 wire helpers.
// Per-row 64B-aligned wire stride: 512 u32 (2048 B int8 body) + 16 u32 (64 B scale slot) = 2112 B.
constexpr size_t kSymTp2I8RowStrideU32 = 528u;

#if defined(__HIP_DEVICE_COMPILE__)
typedef uint32_t sym_tp2_u32x2 __attribute__((ext_vector_type(2)));
typedef sym_tp2_u32x2 __attribute__((address_space(1))) sym_tp2_u32x2_global;
typedef uint32_t __attribute__((address_space(1))) sym_tp2_u32_global;
#endif

__device__ __forceinline__ uint2 sym_tp2_ld_vol_u2(const void* raw_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint2 __attribute__((address_space(1)))* ptr =
        (const uint2 __attribute__((address_space(1)))*)(raw_ptr);
    const sym_tp2_u32x2 v = *reinterpret_cast<const volatile sym_tp2_u32x2_global*>(ptr);
    return make_uint2(v[0], v[1]);
#else
    const volatile uint32_t* vp = reinterpret_cast<const volatile uint32_t*>(raw_ptr);
    return make_uint2(vp[0], vp[1]);
#endif
}

__device__ __forceinline__ uint32_t sym_tp2_ld_vol_u32(const void* raw_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t __attribute__((address_space(1)))* ptr =
        (const uint32_t __attribute__((address_space(1)))*)(raw_ptr);
    return *reinterpret_cast<const volatile sym_tp2_u32_global*>(ptr);
#else
    return *reinterpret_cast<const volatile uint32_t*>(raw_ptr);
#endif
}

template <int GROUP_SZ>
__device__ __forceinline__ void sym_tp2_i8_pack_write(
    float4 a0, float4 a1, uint32_t* __restrict__ row_dst_u32, int tid,
    uint2& my_packed, float& my_sc) {
    static_assert(GROUP_SZ == 64 || GROUP_SZ == 256);
    float am = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))),
                     fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    if constexpr (GROUP_SZ == 256) {
        am = fmaxf(am, __shfl_xor(am, 8, 32));
        am = fmaxf(am, __shfl_xor(am, 16, 32));
    }
    float eff_am = am;
    uint16_t hbits = 0u;
    if constexpr (GROUP_SZ == 64) {
        // Wave R20-2A: Store FP16 amax (not amax/127) on wire to preserve 10-bit normal mantissa
        // down to amax >= 6.1e-5 (128x wider dynamic range, 0 extra wire bytes, 0-ULP symmetric).
        const __half ham = (am > 0.0f) ? __float2half_rn(sym_tp2_clamp_f16(am)) : __float2half_rn(0.0f);
        eff_am = __half2float(ham);
        hbits = (eff_am > 0.0f) ? __half_as_ushort(ham) : uint16_t(0u);
    }
    const bool pos = (eff_am > 0.0f);
    const float sc = pos ? (eff_am * (1.0f / 127.0f)) : 0.0f;
    const float inv = pos ? (127.0f / eff_am) : 0.0f;
    auto q1 = [&](float v) -> uint32_t {
        const float sv = fminf(fmaxf(v * inv, -127.0f), 127.0f);
        const int qi = max(-127, min(127, __float2int_rn(sv)));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    uint2 pk = make_uint2(0u, 0u);
    if (pos) {
        pk.x = q1(a0.x) | (q1(a0.y) << 8) | (q1(a0.z) << 16) | (q1(a0.w) << 24);
        pk.y = q1(a1.x) | (q1(a1.y) << 8) | (q1(a1.z) << 16) | (q1(a1.w) << 24);
    }
    reinterpret_cast<uint2*>(row_dst_u32)[tid] = pk;
    my_packed = pk;
    my_sc = sc;
    if constexpr (GROUP_SZ == 256) {
        if ((tid & 31) == 0) {
            uint32_t bits = 0u;
            __builtin_memcpy(&bits, &sc, sizeof(bits));
            row_dst_u32[512u + size_t(tid >> 5)] = bits;
        }
    } else {
        const uint16_t partner = static_cast<uint16_t>(__shfl_xor(static_cast<uint32_t>(hbits), 8, 32));
        if ((tid & 15) == 0) {
            const uint32_t pair_u32 = uint32_t(hbits) | (uint32_t(partner) << 16);
            row_dst_u32[512u + size_t(tid >> 4)] = pair_u32;
        }
    }
}

template <int GROUP_SZ>
__device__ __forceinline__ void sym_tp2_i8_read_and_sum(
    uint2 my_pk, float my_sc, const uint32_t* __restrict__ row_src_u32, int tid,
    float4& tot0, float4& tot1) {
    static_assert(GROUP_SZ == 64 || GROUP_SZ == 256);
    const uint2 peer_pk = sym_tp2_ld_vol_u2(row_src_u32 + size_t(tid) * 2u);
    float peer_sc = 0.0f;
    if constexpr (GROUP_SZ == 256) {
        uint32_t bits = 0u;
        if ((tid & 31) == 0) {
            bits = sym_tp2_ld_vol_u32(row_src_u32 + 512u + size_t(tid >> 5));
        }
        bits = __shfl(bits, 0, 32);
        __builtin_memcpy(&peer_sc, &bits, sizeof(peer_sc));
    } else {
        uint32_t pair_u32 = 0u;
        if ((tid & 15) == 0) {
            pair_u32 = sym_tp2_ld_vol_u32(row_src_u32 + 512u + size_t(tid >> 4));
        }
        pair_u32 = __shfl(pair_u32, tid & 16, 32);
        const uint16_t hb = ((tid & 8) == 0) ? uint16_t(pair_u32 & 0xFFFFu) : uint16_t(pair_u32 >> 16);
        peer_sc = __half2float(__ushort_as_half(hb)) * (1.0f / 127.0f);
    }
    // Symmetric dequantize + add: both ranks compute rn(fa*my_sc) + rn(fb*peer_sc) with zero
    // FMA contraction (empty SSA barrier blocks v_fma_mix_f32/v_fma_f32 at 0 instruction cost),
    // guaranteeing exact 0-ULP Rank 0 == Rank 1 bit equality on real gfx1030 hardware.
    auto sym_add = [my_sc, peer_sc](uint32_t wa, uint32_t wb, int shift) -> float {
        const float fa = float(static_cast<int8_t>((wa >> shift) & 0xFFu));
        const float fb = float(static_cast<int8_t>((wb >> shift) & 0xFFu));
        float pa = fa * my_sc;
        float pb = fb * peer_sc;
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
        asm("" : "+v"(pa));
        asm("" : "+v"(pb));
#endif
        return pa + pb;
    };
    tot0 = make_float4(
        sym_add(my_pk.x, peer_pk.x, 0),
        sym_add(my_pk.x, peer_pk.x, 8),
        sym_add(my_pk.x, peer_pk.x, 16),
        sym_add(my_pk.x, peer_pk.x, 24));
    tot1 = make_float4(
        sym_add(my_pk.y, peer_pk.y, 0),
        sym_add(my_pk.y, peer_pk.y, 8),
        sym_add(my_pk.y, peer_pk.y, 16),
        sym_add(my_pk.y, peer_pk.y, 24));
}

__device__ __forceinline__ void sym_tp2_moe_combine_local_row_2048(
    const float* __restrict__ fo_partial,
    const float* __restrict__ sg,
    const float* __restrict__ d_buf,
    const float* __restrict__ wts,
    const int32_t* __restrict__ ids,
    int row, int tid, int n_used,
    float4& out0, float4& out1) {
    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
    const float gate = 1.0f / (1.0f + __expf(-sg[row]));
    const size_t row_off4 = size_t(row) * 512u;
    const size_t j4_0 = size_t(tid) * 2u;
    const size_t j4_1 = j4_0 + 1u;
    const float4 fp0 = fo4[row_off4 + j4_0];
    const float4 fp1 = fo4[row_off4 + j4_1];
    float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
    float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;

    const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
    const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            const float w = row_wts[k];
            const size_t base4 = size_t(row * n_used + k) * 512u;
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

// Wave R13-A3 (1C-FP16 RowGroup): Multi-Row-per-CTA (row_group in {1,2,4}) 1-Launch FP16 AllReduce.
//   - Cuts PCIe coherent flag handshakes by 2x (rg=2) or 4x (rg=4) with zero local-memory spill.
//   - Last-CTA compares atomicAdd(local_done_cnt, 1u) == gridDim.x - 1u (100% Graph replayable).
__global__ void __launch_bounds__(256, 4)
sym_tp2_allreduce_rowgroup_perrow_fp16_kernel(float* __restrict__ buf,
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
                                              int n_vec8, int rows, int row_group) {
    const int grp = int(blockIdx.x);
    const int row0 = grp * row_group;
    if (row0 >= rows) return;
    const int tid = int(threadIdx.x);
    const int rc = (row0 + row_group <= rows) ? row_group : (rows - row0);
    const uint32_t n_ctas = uint32_t(gridDim.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    if (tid < n_vec8) {
        for (int dr = 0; dr < rc; ++dr) {
            const size_t idx8 = size_t(row0 + dr) * size_t(n_vec8) + size_t(tid);
            const float4 a0 = io[idx8 * 2u];
            const float4 a1 = io[idx8 * 2u + 1u];
            dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(a0, a1);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(grp) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

    if (tid < n_vec8) {
        for (int dr = 0; dr < rc; ++dr) {
            const size_t idx8 = size_t(row0 + dr) * size_t(n_vec8) + size_t(tid);
            const float4 a0 = io[idx8 * 2u];
            const float4 a1 = io[idx8 * 2u + 1u];
            float4 b0, b1;
            sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + idx8), b0, b1);
            io[idx8 * 2u]      = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
            io[idx8 * 2u + 1u] = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (n_ctas == 1u) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == n_ctas - 1u) {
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

// Wave R13-A3 (2B-FP16 RowGroup): Multi-Row-per-CTA (row_group in {1,2,4}) MoE Combine + FP16 AR + GR Write.
//   - Cuts PCIe flag handshakes by 2x/4x while keeping 0 B LDS, 0 spill, and VGPR <= 48.
__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_ar_gr_write_rowgroup_perrow_fp16_kernel(float* __restrict__ r_io,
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
                                                            int n_embd, int n_used, int hc, int rows,
                                                            int row_group) {
    const int grp = int(blockIdx.x);
    const int row0 = grp * row_group;
    if (row0 >= rows) return;
    const int tid = int(threadIdx.x);
    const int rc = (row0 + row_group <= rows) ? row_group : (rows - row0);
    const int n_vec4 = n_embd >> 2;
    const int n_vec8 = n_embd >> 3;
    const uint32_t n_ctas = uint32_t(gridDim.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);

    auto combine_row = [&](int row, float4& o0, float4& o1) {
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
        o0 = make_float4(a0x, a0y, a0z, a0w);
        o1 = make_float4(a1x, a1y, a1z, a1w);
    };

    // Stream rows without cross-barrier register arrays so VGPR stays <= 48, 0 B LDS, 0 spill.
    if (tid < n_vec8) {
        for (int dr = 0; dr < rc; ++dr) {
            const int row = row0 + dr;
            float4 cur0, cur1;
            combine_row(row, cur0, cur1);
            dst_peer[size_t(row) * size_t(n_vec8) + size_t(tid)] = sym_tp2_pack_f4x2_to_h8(cur0, cur1);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(grp) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

    if (tid < n_vec8) {
        const float inv_hc = 1.0f / float(hc);
        const size_t j4_0 = size_t(tid) * 2u;
        const size_t j4_1 = j4_0 + 1u;
        for (int dr = 0; dr < rc; ++dr) {
            const int row = row0 + dr;
            float4 cur0, cur1;
            combine_row(row, cur0, cur1);

            float4 b0, b1;
            sym_tp2_unpack_h8_to_f4x2(
                sym_tp2_ld_vol_u4(src_local + size_t(row) * size_t(n_vec8) + size_t(tid)), b0, b1);
            const float4 tot0 = make_float4(cur0.x + b0.x, cur0.y + b0.y, cur0.z + b0.z, cur0.w + b0.w);
            const float4 tot1 = make_float4(cur1.x + b1.x, cur1.y + b1.y, cur1.z + b1.z, cur1.w + b1.w);

            const float* inj = inject + size_t(row) * size_t(hc);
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
    }
    __syncthreads();
    if (tid == 0) {
        if (n_ctas == 1u) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == n_ctas - 1u) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

// Wave R19-B2c (1D-I8): Per-Row Multi-CTA 1-Launch Symmetric Wave32 Group-Quantized INT8 AllReduce.
//   - Cuts coherent PCIe payload ~2x vs FP16 (2,112 B/row = 33 cachelines) with 0 extra CTA barriers.
//   - Both ranks compute deq(q(a)) + deq(q(b)) -> exact 0-ULP Rank 0 == Rank 1 bit equality.
template <int GROUP_SZ>
__global__ void __launch_bounds__(256, 4)
sym_tp2_allreduce_i8_perrow_kernel(float* __restrict__ buf,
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
    static_assert(GROUP_SZ == 64 || GROUP_SZ == 256);
    const int row = int(blockIdx.x);
    if (row >= rows || n_vec8 != 256) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint32_t* __restrict__ dst_row =
        reinterpret_cast<uint32_t*>(slot ? peer_inbox1 : peer_inbox0) +
        size_t(row) * kSymTp2I8RowStrideU32;
    const uint32_t* __restrict__ src_row =
        reinterpret_cast<const uint32_t*>(slot ? local_inbox1 : local_inbox0) +
        size_t(row) * kSymTp2I8RowStrideU32;
    float4* __restrict__ io = reinterpret_cast<float4*>(buf) + size_t(row) * 512u;

    const float4 a0 = io[tid * 2];
    const float4 a1 = io[tid * 2 + 1];
    uint2 my_pk;
    float my_sc;
    sym_tp2_i8_pack_write<GROUP_SZ>(a0, a1, dst_row, tid, my_pk, my_sc);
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

    float4 tot0, tot1;
    sym_tp2_i8_read_and_sum<GROUP_SZ>(my_pk, my_sc, src_row, tid, tot0, tot1);
    io[tid * 2] = tot0;
    io[tid * 2 + 1] = tot1;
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

// Wave R19-B2c (2C-I8): Per-Row Multi-CTA 1-Launch MoE Combine (skips eid<0) + Symmetric INT8 AR + GR Write.
template <int GROUP_SZ>
__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_ar_gr_write_i8_perrow_kernel(float* __restrict__ r_io,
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
    static_assert(GROUP_SZ == 64 || GROUP_SZ == 256);
    const int row = int(blockIdx.x);
    if (row >= rows || n_embd != 2048) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint32_t* __restrict__ dst_row =
        reinterpret_cast<uint32_t*>(slot ? peer_inbox1 : peer_inbox0) +
        size_t(row) * kSymTp2I8RowStrideU32;
    const uint32_t* __restrict__ src_row =
        reinterpret_cast<const uint32_t*>(slot ? local_inbox1 : local_inbox0) +
        size_t(row) * kSymTp2I8RowStrideU32;

    float4 out0, out1;
    sym_tp2_moe_combine_local_row_2048(fo_partial, sg, d_buf, wts, ids, row, tid, n_used, out0, out1);
    uint2 my_pk;
    float my_sc;
    sym_tp2_i8_pack_write<GROUP_SZ>(out0, out1, dst_row, tid, my_pk, my_sc);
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

    float4 tot0, tot1;
    sym_tp2_i8_read_and_sum<GROUP_SZ>(my_pk, my_sc, src_row, tid, tot0, tot1);

    const float* __restrict__ inj = inject + size_t(row) * size_t(hc);
    const float inv_hc = 1.0f / float(hc);
    const size_t j4_0 = size_t(tid) * 2u;
    const size_t j4_1 = j4_0 + 1u;
    float4* __restrict__ r_row4 =
        reinterpret_cast<float4*>(r_io + size_t(row) * size_t(hc) * 2048u);
    float m0x = 0.0f, m0y = 0.0f, m0z = 0.0f, m0w = 0.0f;
    float m1x = 0.0f, m1y = 0.0f, m1z = 0.0f, m1w = 0.0f;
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

bool sym_tp2_enabled_by_env() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    static const bool enabled = sym_tp2_parse_rocm_env_value(std::getenv("HERD_ROCM_SYM_TP2"));
    return enabled;
#else
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("HERD_MUSA_SYM_TP2");
        if (!v || v[0] == '\0') return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-sym-tp2] FATAL: invalid HERD_MUSA_SYM_TP2='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
#endif
}

bool sym_tp2_is_ready() noexcept {
    return sym_tp2_rt().ready.load(std::memory_order_acquire);
}

void sym_tp2_cleanup_all() noexcept {
    sym_tp2_cleanup_impl();
}

bool sym_tp2_init_runtime() noexcept {
    auto& rt = sym_tp2_rt();
    if (rt.ready.load(std::memory_order_acquire)) return true;
    if (!sym_tp2_enabled_by_env()) return false;
    if (rt.init_attempted.exchange(true, std::memory_order_acq_rel)) {
        return rt.ready.load(std::memory_order_acquire);
    }

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        std::fprintf(stderr, "[herd-sym-tp2] disabled: need >= 2 ROCm HIP GPUs (found %d)\n", ndev);
#else
        std::fprintf(stderr, "[herd-sym-tp2] disabled: need >= 2 MUSA GPUs (found %d)\n", ndev);
#endif
        (void)cudaSetDevice(prev_dev);
        return false;
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
    int can01 = 0, can10 = 0;
    (void)cudaDeviceCanAccessPeer(&can01, 0, 1);
    (void)cudaDeviceCanAccessPeer(&can10, 1, 0);
    if (!can01 || !can10) {
        std::fprintf(stderr, "[herd-sym-tp2] disabled: BAR2 P2P unavailable (0->1=%d, 1->0=%d)\n", can01, can10);
        (void)cudaSetDevice(prev_dev);
        return false;
    }
#endif

    auto rollback = [&]() noexcept {
        rt.ready.store(true, std::memory_order_release);
        sym_tp2_cleanup_impl();
        (void)cudaSetDevice(prev_dev);
        return false;
    };

    for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) return rollback();
        (void)cudaFree(nullptr);
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
        cudaError_t pe = cudaDeviceEnablePeerAccess(1 - d, 0);
        if (pe == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            pe = cudaSuccess;
        }
        if (pe != cudaSuccess) {
            std::fprintf(stderr, "[herd-sym-tp2] EnablePeerAccess(%d->%d) failed: %s\n",
                         d, 1 - d, cudaGetErrorString(pe));
            return rollback();
        }
        rt.peer_enabled[d] = true;
#endif

        for (int s = 0; s < kSymTp2Slots; ++s) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if (sym_tp2_alloc_coherent_host(&rt.ar_inbox_host[d][s], &rt.ar_inbox[d][s],
                                            kSymTp2ArElems * sizeof(float)) != cudaSuccess) {
                return rollback();
            }
            if (cudaMalloc(&rt.ar_local[d][s], size_t(kSymTp2CombMaxRows) * size_t(kSymTp2ArMaxDim) * sizeof(float)) !=
                cudaSuccess) {
                return rollback();
            }
            uint32_t* f = nullptr;
            const size_t ar_flag_bytes =
                size_t(kSymTp2PerRowMaxRows) * size_t(kSymTp2PerRowFlagStride) * sizeof(uint32_t);
            if (sym_tp2_alloc_coherent_host(&rt.ar_flag_host[d][s], &f, ar_flag_bytes) != cudaSuccess) {
                return rollback();
            }
            rt.ar_flag[d][s] = f;

            if (sym_tp2_alloc_coherent_host(&rt.lm_inbox_host[d][s], &rt.lm_inbox[d][s],
                                            size_t(kSymTp2LmMaxRows) * sizeof(SymTp2LmPartial)) != cudaSuccess) {
                return rollback();
            }
            uint32_t* lf = nullptr;
            const size_t lm_flag_bytes =
                size_t(kSymTp2PerRowMaxRows) * size_t(kSymTp2PerRowFlagStride) * sizeof(uint32_t);
            if (sym_tp2_alloc_coherent_host(&rt.lm_flag_host[d][s], &lf, lm_flag_bytes) != cudaSuccess) {
                return rollback();
            }
            rt.lm_flag[d][s] = lf;
#else
            if (cudaMalloc(&rt.ar_inbox[d][s], kSymTp2ArElems * sizeof(float)) != cudaSuccess) {
                return rollback();
            }
            if (cudaMalloc(&rt.ar_local[d][s], size_t(kSymTp2CombMaxRows) * size_t(kSymTp2ArMaxDim) * sizeof(float)) !=
                cudaSuccess) {
                return rollback();
            }
            uint32_t* f = nullptr;
            if (cudaMalloc(&f, sizeof(uint32_t)) != cudaSuccess) return rollback();
            (void)cudaMemset(f, 0, sizeof(uint32_t));
            rt.ar_flag[d][s] = f;

            if (cudaMalloc(&rt.lm_inbox[d][s], size_t(kSymTp2LmMaxRows) * sizeof(SymTp2LmPartial)) != cudaSuccess) {
                return rollback();
            }
            uint32_t* lf = nullptr;
            if (cudaMalloc(&lf, sizeof(uint32_t)) != cudaSuccess) return rollback();
            (void)cudaMemset(lf, 0, sizeof(uint32_t));
            rt.lm_flag[d][s] = lf;
#endif
        }
        if (cudaMalloc(&rt.ar_seq[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        if (cudaMalloc(&rt.ar_done_cnt[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        if (cudaMalloc(&rt.lm_seq[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        if (cudaMalloc(&rt.lm_done_cnt[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        (void)cudaMemset(rt.ar_seq[d], 0, sizeof(uint32_t));
        (void)cudaMemset(rt.ar_done_cnt[d], 0, sizeof(uint32_t));
        (void)cudaMemset(rt.lm_seq[d], 0, sizeof(uint32_t));
        (void)cudaMemset(rt.lm_done_cnt[d], 0, sizeof(uint32_t));
    }

    (void)cudaSetDevice(prev_dev);

    static bool cleanup_hooks_installed = false;
    if (!cleanup_hooks_installed) {
        cleanup_hooks_installed = true;
        std::atexit([]() noexcept { sym_tp2_cleanup_impl(); });
        static std::terminate_handler prev_term = std::set_terminate([]() noexcept {
            sym_tp2_cleanup_impl();
            if (prev_term) prev_term();
            std::abort();
        });
        (void)prev_term;
        auto sig_cleanup = [](int sig) {
            sym_tp2_cleanup_impl();
            std::signal(sig, SIG_DFL);
            std::raise(sig);
        };
        if (auto prev = std::signal(SIGTERM, sig_cleanup); prev != SIG_DFL && prev != SIG_ERR) {
            std::signal(SIGTERM, prev);
        }
        if (auto prev = std::signal(SIGINT, sig_cleanup); prev != SIG_DFL && prev != SIG_ERR) {
            std::signal(SIGINT, prev);
        }
    }

    rt.ready.store(true, std::memory_order_release);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    std::fprintf(stderr,
                 "[herd-sym-tp2] ACTIVE on 2x ROCm HIP GPUs: Symmetric Dual-Engine TP+EP=2 + "
                 "Double-Buffered Ping-Pong BAR2 AllReduce + Segmented-Balanced lm_head\n");
#else
    std::fprintf(stderr,
                 "[herd-sym-tp2] ACTIVE on 2x MTT S80: Symmetric Dual-Engine TP+EP=2 + "
                 "Double-Buffered Ping-Pong BAR2 AllReduce + Segmented-Balanced lm_head\n");
#endif
    return true;
}

bool sym_tp2_register_engine(const SymTp2EngineInfo& info) noexcept {
    if (!info.engine || (info.rank != 0 && info.rank != 1)) return false;
    auto& r = sym_tp2_reg();
    r.acq();
    const int n = r.count.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        if (r.entries[i].engine == info.engine) {
            r.entries[i] = info;
            r.rel();
            return true;
        }
    }
    if (n >= SymTp2EngineRegistry::kMax) {
        r.rel();
        return false;
    }
    r.entries[n] = info;
    r.count.store(n + 1, std::memory_order_release);
    r.rel();
    return true;
}

void sym_tp2_update_engine_stream(const void* engine, void* stream) noexcept {
    if (!engine) return;
    auto& r = sym_tp2_reg();
    r.acq();
    const int n = r.count.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        if (r.entries[i].engine == engine) {
            r.entries[i].stream = stream;
            break;
        }
    }
    r.rel();
}

void sym_tp2_unregister_engine(const void* engine) noexcept {
    if (!engine) return;
    auto& r = sym_tp2_reg();
    r.acq();
    const int n = r.count.load(std::memory_order_relaxed);
    int dst = 0;
    for (int i = 0; i < n; ++i) {
        if (r.entries[i].engine != engine) {
            if (dst != i) r.entries[dst] = r.entries[i];
            ++dst;
        }
    }
    r.count.store(dst, std::memory_order_release);
    r.rel();
}

const SymTp2EngineInfo* sym_tp2_lookup_engine(const void* engine) noexcept {
    if (!engine) return nullptr;
    auto& r = sym_tp2_reg();
    const int n = r.count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        if (r.entries[i].engine == engine) return &r.entries[i];
    }
    return nullptr;
}

const SymTp2EngineInfo* sym_tp2_lookup_stream(const void* stream) noexcept {
    if (!stream) return nullptr;
    auto& r = sym_tp2_reg();
    const int n = r.count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        if (r.entries[i].stream == stream) return &r.entries[i];
    }
    return nullptr;
}

void sym_tp2_run_parallel_with_gpu1(std::function<void()> fn0, std::function<void()> fn1) {
    sym_tp2_rt().worker.run_parallel(std::move(fn0), std::move(fn1));
}

bool sym_tp2_allreduce_f32_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        !buf || !stream || rows < 1 || dim <= 0 || (dim & 3) != 0) {
        return false;
    }
    const int peer = 1 - rank;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool force_1cta = sym_tp2_ar_force_1cta();
    const bool fast_ld = sym_tp2_ar_fast_ld();

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const SymTp2ArFmt ar_fmt = sym_tp2_rocm_ar_fmt();
    if (ar_fmt != SymTp2ArFmt::kFp16 && dim == 2048) {
        const int perrow_max = sym_tp2_rocm_ar_perrow_max_rows();
        const int row_vec8 = dim >> 3;
        if (perrow_max > 0 && rows <= perrow_max && rt.ar_done_cnt[rank] != nullptr &&
            size_t(rows) * size_t(dim) <= kSymTp2ArElems) {
            if (ar_fmt == SymTp2ArFmt::kI8G64) {
                sym_tp2_allreduce_i8_perrow_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
                    buf,
                    rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                    rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                    rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                    rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                    rt.ar_seq[rank], rt.ar_done_cnt[rank], row_vec8, rows);
                return true;
            }
            if (ar_fmt == SymTp2ArFmt::kI8G256) {
                sym_tp2_allreduce_i8_perrow_kernel<256><<<unsigned(rows), 256u, 0, st>>>(
                    buf,
                    rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                    rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                    rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                    rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                    rt.ar_seq[rank], rt.ar_done_cnt[rank], row_vec8, rows);
                return true;
            }
        }
    }
    if (sym_tp2_rocm_ar_fp16_enabled() && (dim & 7) == 0) {
        const int perrow_max = sym_tp2_rocm_ar_perrow_max_rows();
        const int row_vec8 = dim >> 3;
        if (perrow_max > 0 && rows <= perrow_max && row_vec8 <= 256 &&
            rt.ar_done_cnt[rank] != nullptr && size_t(rows) * size_t(dim) <= kSymTp2ArElems) {
            const int rg = sym_tp2_rocm_ar_rowgroup();
            if (rg > 1 && rows > 1) {
                const unsigned n_ctas = unsigned((rows + rg - 1) / rg);
                sym_tp2_allreduce_rowgroup_perrow_fp16_kernel<<<n_ctas, 256u, 0, st>>>(
                    buf,
                    rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                    rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                    rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                    rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                    rt.ar_seq[rank], rt.ar_done_cnt[rank], row_vec8, rows, rg);
            } else {
                sym_tp2_allreduce_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
                    buf,
                    rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                    rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                    rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                    rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                    rt.ar_seq[rank], rt.ar_done_cnt[rank], row_vec8, rows);
            }
            return true;
        }
        const int ar_1cta_max_rows = sym_tp2_rocm_ar_fp16_1cta_max_rows();
        if (rows <= ar_1cta_max_rows && size_t(rows) * size_t(dim) <= kSymTp2ArElems) {
            const int n_vec8 = (rows * dim) >> 3;
            sym_tp2_allreduce_1cta_fp16_kernel<<<1u, 256u, 0, st>>>(
                buf,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], n_vec8);
            return true;
        }
        const int max_chunk_rows = std::max(1, int(kSymTp2ArElems / size_t(dim)));
        const unsigned bdim = (rows <= 8) ? 128u : 256u;
        for (int r0 = 0; r0 < rows; r0 += max_chunk_rows) {
            const int rc = std::min(max_chunk_rows, rows - r0);
            const int n_vec8 = (rc * dim) >> 3;
            float* ptr = buf + size_t(r0) * size_t(dim);
            const unsigned grid = std::min<unsigned>(128u, unsigned((n_vec8 + int(bdim) - 1) / int(bdim)));
            sym_tp2_ar_push_fp16_kernel<<<grid, bdim, 0, st>>>(
                ptr, rt.ar_inbox[peer][0], rt.ar_inbox[peer][1], rt.ar_seq[rank], n_vec8);
            sym_tp2_ar_signal_wait_kernel<<<1u, 32u, 0, st>>>(
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank]);
            sym_tp2_ar_add_fp16_kernel<<<grid, bdim, 0, st>>>(
                ptr, rt.ar_inbox[rank][0], rt.ar_inbox[rank][1], rt.ar_seq[rank], n_vec8);
        }
        return true;
    }
#endif

    // Fast 1-CTA zero-atomic path for single-row Decode (8 KiB) or explicit 1CTA override.
    if ((rows == 1 || (force_1cta && rows <= 8)) && size_t(rows) * size_t(dim) <= kSymTp2ArElems) {
        const int n_vec4 = (rows * dim) >> 2;
        sym_tp2_allreduce_1cta_f32_kernel<<<1u, 256u, 0, st>>>(
            buf,
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank], n_vec4);
        return true;
    }

    // Multi-CTA 128T/256T float4 zero-atomic path for Decode rows >= 2 (16 CTAs @ rows=4) & Prefill.
    const int max_chunk_rows = std::max(1, int(kSymTp2ArElems / size_t(dim)));
    const unsigned bdim = (rows <= 8) ? 128u : 256u;
    for (int r0 = 0; r0 < rows; r0 += max_chunk_rows) {
        const int rc = std::min(max_chunk_rows, rows - r0);
        const int n_vec4 = (rc * dim) >> 2;
        float* ptr = buf + size_t(r0) * size_t(dim);
        const unsigned grid = std::min<unsigned>(128u, unsigned((n_vec4 + int(bdim) - 1) / int(bdim)));
        sym_tp2_ar_push_vec4_kernel<<<grid, bdim, 0, st>>>(
            ptr, rt.ar_inbox[peer][0], rt.ar_inbox[peer][1], rt.ar_seq[rank], n_vec4);
        sym_tp2_ar_signal_wait_kernel<<<1u, 32u, 0, st>>>(
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank]);
        if (fast_ld) {
            sym_tp2_ar_add_vec4_kernel<true><<<grid, bdim, 0, st>>>(
                ptr, rt.ar_inbox[rank][0], rt.ar_inbox[rank][1], rt.ar_seq[rank], n_vec4);
        } else {
            sym_tp2_ar_add_vec4_kernel<false><<<grid, bdim, 0, st>>>(
                ptr, rt.ar_inbox[rank][0], rt.ar_inbox[rank][1], rt.ar_seq[rank], n_vec4);
        }
    }
    return true;
}

bool sym_tp2_moe_combine_allreduce_gr_write(int rank,
                                            float* r_io, const float* fo_partial, const float* sg,
                                            const float* d_buf, const float* wts, const int32_t* ids,
                                            const float* inject, float* tap_out, int64_t tap_stride,
                                            int n_embd, int n_used, int hc, int rows,
                                            void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        !r_io || !fo_partial || !sg || !d_buf || !wts || !ids || !inject || !stream ||
        rows < 1 || rows > kSymTp2CombMaxRows || n_embd <= 0 || n_embd > kSymTp2ArMaxDim ||
        (n_embd & 3) != 0 || n_used < 1 || hc < 1) {
        return false;
    }
    const int peer = 1 - rank;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(fo_partial) |
           reinterpret_cast<uintptr_t>(d_buf)) & 15u) == 0u);

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const SymTp2ArFmt ar_fmt = sym_tp2_rocm_ar_fmt();
    if (ar_fmt != SymTp2ArFmt::kFp16 && aligned16 && n_embd == 2048) {
        const int perrow_max = sym_tp2_rocm_ar_perrow_max_rows();
        if (perrow_max > 0 && rows <= perrow_max && rt.ar_done_cnt[rank] != nullptr) {
            if (ar_fmt == SymTp2ArFmt::kI8G64) {
                sym_tp2_moe_combine_ar_gr_write_i8_perrow_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
                    r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
                    rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                    rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                    rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                    rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                    rt.ar_seq[rank], rt.ar_done_cnt[rank], n_embd, n_used, hc, rows);
                return true;
            }
            if (ar_fmt == SymTp2ArFmt::kI8G256) {
                sym_tp2_moe_combine_ar_gr_write_i8_perrow_kernel<256><<<unsigned(rows), 256u, 0, st>>>(
                    r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
                    rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                    rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                    rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                    rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                    rt.ar_seq[rank], rt.ar_done_cnt[rank], n_embd, n_used, hc, rows);
                return true;
            }
        }
    }
    if (sym_tp2_rocm_ar_fp16_enabled() && aligned16 && (n_embd & 7) == 0) {
        const int perrow_max = sym_tp2_rocm_ar_perrow_max_rows();
        if (perrow_max > 0 && rows <= perrow_max && (n_embd >> 3) <= 256 &&
            rt.ar_done_cnt[rank] != nullptr) {
            const int rg = sym_tp2_rocm_ar_rowgroup();
            if (rg > 1 && rows > 1) {
                const unsigned n_ctas = unsigned((rows + rg - 1) / rg);
                sym_tp2_moe_combine_ar_gr_write_rowgroup_perrow_fp16_kernel<<<n_ctas, 256u, 0, st>>>(
                    r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
                    rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                    rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                    rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                    rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                    rt.ar_seq[rank], rt.ar_done_cnt[rank], n_embd, n_used, hc, rows, rg);
            } else {
                sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
                    r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
                    rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                    rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                    rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                    rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                    rt.ar_seq[rank], rt.ar_done_cnt[rank], n_embd, n_used, hc, rows);
            }
            return true;
        }
        const int ar_1cta_max_rows = sym_tp2_rocm_ar_fp16_1cta_max_rows();
        if (rows <= ar_1cta_max_rows) {
            sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel<<<1u, 256u, 0, st>>>(
                r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
                rt.ar_local[rank][0], rt.ar_local[rank][1],
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], n_embd, n_used, hc, rows);
            return true;
        }
        const int n_vec8 = n_embd >> 3;
        const dim3 g(unsigned((n_vec8 + 127) / 128), unsigned(rows));
        sym_tp2_moe_combine_push_fp16_kernel<<<g, 128u, 0, st>>>(
            fo_partial, sg, d_buf, wts, ids,
            rt.ar_local[rank][0], rt.ar_local[rank][1],
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_seq[rank], n_embd, n_used, rows);
        sym_tp2_ar_signal_wait_kernel<<<1u, 32u, 0, st>>>(
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank]);
        sym_tp2_ar_gr_write_fp16_kernel<<<g, 128u, 0, st>>>(
            r_io, inject, tap_out, tap_stride,
            rt.ar_local[rank][0], rt.ar_local[rank][1],
            rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
            rt.ar_seq[rank], n_embd, hc, rows);
        return true;
    }
#endif

    // Multi-CTA 128T float4 Combine+Push -> 1-CTA Signal/Wait -> Multi-CTA 128T float4 Add+GR-Write!
    if (!sym_tp2_ar_force_1cta() && aligned16) {
        const int n_vec4 = n_embd >> 2;
        const dim3 g(unsigned((n_vec4 + 127) / 128), unsigned(rows));
        sym_tp2_moe_combine_push_vec4_kernel<<<g, 128u, 0, st>>>(
            fo_partial, sg, d_buf, wts, ids,
            rt.ar_local[rank][0], rt.ar_local[rank][1],
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_seq[rank], n_embd, n_used, rows);
        sym_tp2_ar_signal_wait_kernel<<<1u, 32u, 0, st>>>(
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank]);
        if (sym_tp2_ar_fast_ld()) {
            sym_tp2_ar_gr_write_vec4_kernel<true><<<g, 128u, 0, st>>>(
                r_io, inject, tap_out, tap_stride,
                rt.ar_local[rank][0], rt.ar_local[rank][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_seq[rank], n_embd, hc, rows);
        } else {
            sym_tp2_ar_gr_write_vec4_kernel<false><<<g, 128u, 0, st>>>(
                r_io, inject, tap_out, tap_stride,
                rt.ar_local[rank][0], rt.ar_local[rank][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_seq[rank], n_embd, hc, rows);
        }
        return true;
    }

    if (rows <= 8) {
        sym_tp2_moe_combine_ar_gr_write_1cta_kernel<<<1u, 256u, 0, st>>>(
            r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
            rt.ar_local[rank][0], rt.ar_local[rank][1],
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank], n_embd, n_used, hc, rows);
        return true;
    }

    // rows in [9..32] fallback when unaligned: multi-CTA local combine -> BAR2 AllReduce -> multi-CTA GR write.
    float* tmp = rt.ar_local[rank][0];
    const dim3 g(unsigned((n_embd + 255) / 256), unsigned(rows));
    sym_tp2_moe_combine_local_kernel<<<g, 256u, 0, st>>>(
        tmp, fo_partial, sg, d_buf, wts, ids, n_embd, n_used, rows);
    if (!sym_tp2_allreduce_f32_inplace(rank, tmp, rows, n_embd, stream)) return false;
    sym_tp2_gr_write_from_buf_kernel<<<g, 256u, 0, st>>>(
        r_io, tmp, inject, tap_out, tap_stride, n_embd, hc, rows);
    return true;
}

bool sym_tp2_moe_sum_allreduce_f32(int rank,
                                   const float* d_buf, const int32_t* ids, const float* wts,
                                   float* fo_inout, int n_embd, int n_used, int rows,
                                   void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        !d_buf || !ids || !wts || !fo_inout || !stream || rows < 1 || n_embd <= 0 || n_used < 1) {
        return false;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 g(unsigned((n_embd + 255) / 256), unsigned(rows));
    sym_tp2_moe_sum_local_skip_neg_kernel<<<g, 256u, 0, st>>>(
        d_buf, ids, wts, fo_inout, n_embd, n_used, rows);
    return sym_tp2_allreduce_f32_inplace(rank, fo_inout, rows, n_embd, stream);
}

bool sym_tp2_filter_parity_ids(int32_t* ids, float* wts, int total_slots, int rank,
                               void* stream) noexcept {
    if (!ids || !stream || total_slots < 1 || (rank != 0 && rank != 1)) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned grid = unsigned((total_slots + 255) / 256);
    sym_tp2_filter_parity_ids_kernel<<<grid, 256u, 0, st>>>(ids, wts, total_slots, rank);
    return true;
}

bool sym_tp2_lmhead_argmax_segmented(int rank, const SymTp2VocabLayout& vocab,
                                     const ImmaU4DenseMeta& w_local, const float* x_local,
                                     int rows, int eff_vocab, float out_scale,
                                     void* out_likeliest, void* scratch, size_t scratch_bytes,
                                     void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        !w_local.base || !w_local.is_u3 || !x_local || !scratch || !stream) {
        return false;
    }
    if (rows < 1 || rows > 16 || w_local.n_in != 2048) return false;

    const int local_eff = vocab.active_rows_for(rank, eff_vocab);
    if (local_eff < 1 || local_eff > w_local.n_out) return false;

    float* d_bmax = nullptr;
    int32_t* d_bidx = nullptr;
    float* d_bsum = nullptr;
    int blocks = 0;
    if (!imma_u3_lmhead_block_reduce_launch(w_local, x_local, rows, local_eff, out_scale,
                                            scratch, scratch_bytes, stream,
                                            &d_bmax, &d_bidx, &d_bsum, &blocks)) {
        return false;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int peer = 1 - rank;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (sym_tp2_rocm_lmhead_perrow_enabled() &&
        rows >= 1 && rows <= kSymTp2PerRowMaxRows && rt.lm_done_cnt[rank] != nullptr) {
        sym_tp2_lmhead_reduce_bar2_merge_perrow_kernel<<<unsigned(rows), 256u, 0, st>>>(
            d_bmax, d_bidx, d_bsum, blocks, rows, rank,
            vocab.half_draft, vocab.seg_b_start0, vocab.seg_b_start1,
            rt.lm_inbox[peer][0], rt.lm_inbox[peer][1],
            rt.lm_inbox[rank][0], rt.lm_inbox[rank][1],
            rt.lm_flag[peer][0], rt.lm_flag[peer][1],
            rt.lm_flag[rank][0], rt.lm_flag[rank][1],
            rt.lm_seq[rank], rt.lm_done_cnt[rank], static_cast<U3LikeliestOut*>(out_likeliest));
        return true;
    }
#endif
    sym_tp2_lmhead_reduce_bar2_merge_kernel<<<1u, 256u, 0, st>>>(
        d_bmax, d_bidx, d_bsum, blocks, rows, rank,
        vocab.half_draft, vocab.seg_b_start0, vocab.seg_b_start1,
        rt.lm_inbox[peer][0], rt.lm_inbox[peer][1],
        rt.lm_inbox[rank][0], rt.lm_inbox[rank][1],
        rt.lm_flag[peer][0], rt.lm_flag[peer][1],
        rt.lm_flag[rank][0], rt.lm_flag[rank][1],
        rt.lm_seq[rank], static_cast<U3LikeliestOut*>(out_likeliest));
    return true;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

namespace {

__global__ void __launch_bounds__(256, 4)
sym_tp2_broadcast_hc_rows_kernel(const float4* __restrict__ cur_in,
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

__device__ __forceinline__ float sym_tp2_block_sum_256(float v, float* part) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = 0.0f;
    if (warp == 0) {
        s = (lane < 8) ? part[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    return part[0];
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_mtp_eh_concat_ptrs_kernel(const float* __restrict__ e, SymMtpHPtrs h_ptrs,
                                  const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                                  float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const float* er = e + size_t(t) * size_t(n_embd);
    const float* hr = h_ptrs.p[t] + size_t(c) * size_t(n_embd);
    const float* wh = w_hnorm + size_t(c) * size_t(n_embd);
    float* dst = eh_in + (size_t(t) * size_t(hc) + size_t(c)) * size_t(2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    const float sum_e = sym_tp2_block_sum_256(sse, part);
    __syncthreads(); // WAR barrier before reusing part[8] for ssh!
    const float sum_h = sym_tp2_block_sum_256(ssh, part);
    const float inv_e = rsqrtf(sum_e / float(n_embd) + eps);
    const float inv_h = rsqrtf(sum_h / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

// Wave R14-A: 2D grid (ctas_per_op, count) batched D2D raw float copy (0 B LDS, 0 flat ops).
// Uses 128-bit float4 vectorization when both dst/src are 16B-aligned, exact scalar tail for
// (n_floats & 3), and safe scalar fallback when either pointer is unaligned.
__global__ void __launch_bounds__(256, 4)
sym_tp2_batched_copy_f32_ptrs_kernel(SymTp2CopyDsts8 dsts, SymTp2CopySrcs8 srcs,
                                     size_t n_floats) {
    const int op = int(blockIdx.y);
    const size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    const size_t stride = size_t(gridDim.x) * size_t(blockDim.x);
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
    using GFloat = float __attribute__((address_space(1)));
    using GCFloat = const float __attribute__((address_space(1)));
    using GFloat4 = float4 __attribute__((address_space(1)));
    using GCFloat4 = const float4 __attribute__((address_space(1)));
    GFloat* __restrict__ dst = (GFloat*)(dsts.p[op]);
    GCFloat* __restrict__ src = (GCFloat*)(srcs.p[op]);
#else
    float* __restrict__ dst = dsts.p[op];
    const float* __restrict__ src = srcs.p[op];
#endif
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(dsts.p[op]) | reinterpret_cast<uintptr_t>(srcs.p[op])) & 15u) == 0u);
    if (aligned16) {
        const size_t n_vec4 = n_floats >> 2;
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
        GFloat4* __restrict__ dst4 = reinterpret_cast<GFloat4*>(dst);
        GCFloat4* __restrict__ src4 = reinterpret_cast<GCFloat4*>(src);
#else
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
#endif
        for (size_t i = tid; i < n_vec4; i += stride) {
            dst4[i] = src4[i];
        }
        const size_t tail_base = n_vec4 << 2;
        for (size_t i = tail_base + tid; i < n_floats; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (size_t i = tid; i < n_floats; i += stride) {
            dst[i] = src[i];
        }
    }
}

// Wave R15-A: Shared DRY 0-ULP device helper fusing 2048-dim RMSNorm + unsigned-offset grouped
// S8 quant directly onto register-resident contiguous 8-col/thread stream values (f0=2*tid, f1=2*tid+1).
// Total LDS: 512*4 + 16*4 + 8*4 + 8*4 = 2,176 B (<= 2,560 B, 4 CTA/CU on gfx1030).
template <int G>
__device__ __forceinline__ void sym_tp2_gr_prep_stream_s8(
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

// Wave R15-A Kernel A: Per-Row FP16 Attn AllReduce + Inplace Residual Update + 4-Stream GR-Prep.
// Grid: (rows, 1), Block: 256 (n_embd == 2048, hc == 4). Eliminates 40x gr_prep + 5 MiB ao_ writeback.
template <int G>
__global__ void __launch_bounds__(256, 2)
sym_tp2_allreduce_perrow_fp16_gr_prep_kernel(float* __restrict__ r_io,
                                             const float* __restrict__ block_out,
                                             const float* __restrict__ prev_inj,
                                             const float* __restrict__ w_norm,
                                             float* __restrict__ gr_xn,
                                             uint32_t* __restrict__ seg_u32,
                                             float* __restrict__ seg_sc,
                                             float* __restrict__ seg_gsum,
                                             int32_t* __restrict__ seg_xsum,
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
                                             int rows, float eps) {
    static_assert(G == 64 || G == 128);
    constexpr int kSegGroups = 2048 / G;
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);

    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const float4 a0 = bo4[idx8 * 2u];
    const float4 a1 = bo4[idx8 * 2u + 1u];
    dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(a0, a1);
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

    float4 b0, b1;
    sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + idx8), b0, b1);
    const float4 tot0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
    const float4 tot1 = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);

    const float* __restrict__ inj_row = prev_inj + size_t(row) * 4u;
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        const float gw = 2.0f / (1.0f + __expf(-inj_row[ks] * 0.25f));
        const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
        float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid * 2];
        const float4 r1 = r4[tid * 2 + 1];
        const float4 f0 = make_float4(fmaf(tot0.x, gw, r0.x), fmaf(tot0.y, gw, r0.y),
                                      fmaf(tot0.z, gw, r0.z), fmaf(tot0.w, gw, r0.w));
        const float4 f1 = make_float4(fmaf(tot1.x, gw, r1.x), fmaf(tot1.y, gw, r1.y),
                                      fmaf(tot1.z, gw, r1.z), fmaf(tot1.w, gw, r1.w));
        r4[tid * 2] = f0;
        r4[tid * 2 + 1] = f1;

        const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
        sym_tp2_gr_prep_stream_s8<G>(
            f0, f1,
            w_norm + size_t(ks) * 2048u,
            gr_xn + stream_off,
            seg_u32 + seg_idx * 512u,
            seg_sc + seg_idx,
            seg_gsum + seg_idx * size_t(kSegGroups),
            seg_xsum + seg_idx,
            s_red_f, s_wrms, s_wmax, s_wsum, tid, eps);
    }

    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

// Wave R15-A Kernel B: Per-Row MoE Combine (skips eid<0) + FP16 AR + GR Write + Next-Layer 4-Stream GR-Prep.
// Grid: (rows, 1), Block: 256 (n_embd == 2048, hc == 4). Eliminates 40x gr_prep + 20 MiB r_io re-read.
template <int G>
__global__ void __launch_bounds__(256, 2)
sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel(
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
    int n_used, int rows, float eps) {
    static_assert(G == 64 || G == 128);
    constexpr int kSegGroups = 2048 / G;
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);

    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
    const float gate = 1.0f / (1.0f + __expf(-sg[row]));
    const size_t row_off4 = size_t(row) * 512u;
    const size_t j4_0 = size_t(tid) * 2u;
    const size_t j4_1 = j4_0 + 1u;
    const float4 fp0 = fo4[row_off4 + j4_0];
    const float4 fp1 = fo4[row_off4 + j4_1];
    float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
    float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;

    const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
    const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            const float w = row_wts[k];
            const size_t base4 = size_t(row * n_used + k) * 512u;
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
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(out0, out1);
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

    float4 b0, b1;
    sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + idx8), b0, b1);
    const float4 tot0 = make_float4(out0.x + b0.x, out0.y + b0.y, out0.z + b0.z, out0.w + b0.w);
    const float4 tot1 = make_float4(out1.x + b1.x, out1.y + b1.y, out1.z + b1.z, out1.w + b1.w);

    const float* __restrict__ inj_row = inject + size_t(row) * 4u;
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        const float g = 2.0f / (1.0f + __expf(-inj_row[ks] * 0.25f));
        const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
        float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 c0 = r4[tid * 2];
        const float4 c1 = r4[tid * 2 + 1];
        const float4 nv0 = make_float4(fmaf(tot0.x, g, c0.x), fmaf(tot0.y, g, c0.y),
                                       fmaf(tot0.z, g, c0.z), fmaf(tot0.w, g, c0.w));
        const float4 nv1 = make_float4(fmaf(tot1.x, g, c1.x), fmaf(tot1.y, g, c1.y),
                                       fmaf(tot1.z, g, c1.z), fmaf(tot1.w, g, c1.w));
        r4[tid * 2] = nv0;
        r4[tid * 2 + 1] = nv1;

        const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
        sym_tp2_gr_prep_stream_s8<G>(
            nv0, nv1,
            w_norm + size_t(ks) * 2048u,
            gr_xn + stream_off,
            seg_u32 + seg_idx * 512u,
            seg_sc + seg_idx,
            seg_gsum + seg_idx * size_t(kSegGroups),
            seg_xsum + seg_idx,
            s_red_f, s_wrms, s_wmax, s_wsum, tid, eps);
    }

    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

// Wave R19-B2c Kernel A: Per-Row Symmetric INT8 Attn AllReduce + Residual Update + 4-Stream GR-Prep.
// Grid: (rows, 1), Block: 256 (n_embd == 2048, hc == 4). 0 extra barrier, 2,176 B LDS, 0-ULP rank symmetry.
template <int G, int GROUP_SZ>
__global__ void __launch_bounds__(256, 2)
sym_tp2_allreduce_i8_gr_prep_perrow_kernel(float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inj,
                                           const float* __restrict__ w_norm,
                                           float* __restrict__ gr_xn,
                                           uint32_t* __restrict__ seg_u32,
                                           float* __restrict__ seg_sc,
                                           float* __restrict__ seg_gsum,
                                           int32_t* __restrict__ seg_xsum,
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
                                           int rows, float eps) {
    static_assert(G == 64 || G == 128);
    static_assert(GROUP_SZ == 64 || GROUP_SZ == 256);
    constexpr int kSegGroups = 2048 / G;
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint32_t* __restrict__ dst_row =
        reinterpret_cast<uint32_t*>(slot ? peer_inbox1 : peer_inbox0) +
        size_t(row) * kSymTp2I8RowStrideU32;
    const uint32_t* __restrict__ src_row =
        reinterpret_cast<const uint32_t*>(slot ? local_inbox1 : local_inbox0) +
        size_t(row) * kSymTp2I8RowStrideU32;
    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out) + size_t(row) * 512u;

    uint2 my_pk;
    float my_sc;
    sym_tp2_i8_pack_write<GROUP_SZ>(bo4[tid * 2], bo4[tid * 2 + 1], dst_row, tid, my_pk, my_sc);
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

    float4 tot0, tot1;
    sym_tp2_i8_read_and_sum<GROUP_SZ>(my_pk, my_sc, src_row, tid, tot0, tot1);

    const float* __restrict__ inj_row = prev_inj + size_t(row) * 4u;
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        const float gw = 2.0f / (1.0f + __expf(-inj_row[ks] * 0.25f));
        const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
        float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid * 2];
        const float4 r1 = r4[tid * 2 + 1];
        const float4 f0 = make_float4(fmaf(tot0.x, gw, r0.x), fmaf(tot0.y, gw, r0.y),
                                      fmaf(tot0.z, gw, r0.z), fmaf(tot0.w, gw, r0.w));
        const float4 f1 = make_float4(fmaf(tot1.x, gw, r1.x), fmaf(tot1.y, gw, r1.y),
                                      fmaf(tot1.z, gw, r1.z), fmaf(tot1.w, gw, r1.w));
        r4[tid * 2] = f0;
        r4[tid * 2 + 1] = f1;

        const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
        sym_tp2_gr_prep_stream_s8<G>(
            f0, f1,
            w_norm + size_t(ks) * 2048u,
            gr_xn + stream_off,
            seg_u32 + seg_idx * 512u,
            seg_sc + seg_idx,
            seg_gsum + seg_idx * size_t(kSegGroups),
            seg_xsum + seg_idx,
            s_red_f, s_wrms, s_wmax, s_wsum, tid, eps);
    }

    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

// Wave R19-B2c Kernel B: Per-Row MoE Combine (skips eid<0) + Symmetric INT8 AR + GR Write + 4-Stream GR-Prep.
// Grid: (rows, 1), Block: 256 (n_embd == 2048, hc == 4). 0 extra barrier, 2,176 B LDS, 0-ULP rank symmetry.
template <int G, int GROUP_SZ>
__global__ void __launch_bounds__(256, 2)
sym_tp2_moe_combine_ar_gr_write_i8_gr_prep_perrow_kernel(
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
    int n_used, int rows, float eps) {
    static_assert(G == 64 || G == 128);
    static_assert(GROUP_SZ == 64 || GROUP_SZ == 256);
    constexpr int kSegGroups = 2048 / G;
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint32_t* __restrict__ dst_row =
        reinterpret_cast<uint32_t*>(slot ? peer_inbox1 : peer_inbox0) +
        size_t(row) * kSymTp2I8RowStrideU32;
    const uint32_t* __restrict__ src_row =
        reinterpret_cast<const uint32_t*>(slot ? local_inbox1 : local_inbox0) +
        size_t(row) * kSymTp2I8RowStrideU32;

    float4 out0, out1;
    sym_tp2_moe_combine_local_row_2048(fo_partial, sg, d_buf, wts, ids, row, tid, n_used, out0, out1);
    uint2 my_pk;
    float my_sc;
    sym_tp2_i8_pack_write<GROUP_SZ>(out0, out1, dst_row, tid, my_pk, my_sc);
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

    float4 tot0, tot1;
    sym_tp2_i8_read_and_sum<GROUP_SZ>(my_pk, my_sc, src_row, tid, tot0, tot1);

    const float* __restrict__ inj_row = inject + size_t(row) * 4u;
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        const float g = 2.0f / (1.0f + __expf(-inj_row[ks] * 0.25f));
        const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
        float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 c0 = r4[tid * 2];
        const float4 c1 = r4[tid * 2 + 1];
        const float4 nv0 = make_float4(fmaf(tot0.x, g, c0.x), fmaf(tot0.y, g, c0.y),
                                       fmaf(tot0.z, g, c0.z), fmaf(tot0.w, g, c0.w));
        const float4 nv1 = make_float4(fmaf(tot1.x, g, c1.x), fmaf(tot1.y, g, c1.y),
                                       fmaf(tot1.z, g, c1.z), fmaf(tot1.w, g, c1.w));
        r4[tid * 2] = nv0;
        r4[tid * 2 + 1] = nv1;

        const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
        sym_tp2_gr_prep_stream_s8<G>(
            nv0, nv1,
            w_norm + size_t(ks) * 2048u,
            gr_xn + stream_off,
            seg_u32 + seg_idx * 512u,
            seg_sc + seg_idx,
            seg_gsum + seg_idx * size_t(kSegGroups),
            seg_xsum + seg_idx,
            s_red_f, s_wrms, s_wmax, s_wsum, tid, eps);
    }

    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

} // namespace

SymTp2ArFmt sym_tp2_parse_rocm_ar_fmt_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || std::strcmp(v, "fp16") == 0) return SymTp2ArFmt::kFp16;
    if (std::strcmp(v, "i8g64") == 0) return SymTp2ArFmt::kI8G64;
    if (std::strcmp(v, "i8g256") == 0) return SymTp2ArFmt::kI8G256;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_AR_FMT='%s' "
                 "(expected unset, \"\", \"fp16\", \"i8g64\", or \"i8g256\")\n",
                 v);
    std::abort();
}

SymTp2ArFmt sym_tp2_rocm_ar_fmt() noexcept {
    static const SymTp2ArFmt fmt =
        sym_tp2_parse_rocm_ar_fmt_env_value(std::getenv("HERD_ROCM_SYM_TP2_AR_FMT"));
    return fmt;
}

bool sym_tp2_broadcast_hc_rows(const float* cur_in, float* r_out,
                               int tot_rows, int streams, int n_embd,
                               void* stream) noexcept {
    if (!cur_in || !r_out || !stream || tot_rows <= 0 || streams <= 0 || n_embd <= 0 || (n_embd & 3) != 0) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(cur_in) | reinterpret_cast<uintptr_t>(r_out)) & 15u) != 0u) {
        return false;
    }
    sym_tp2_broadcast_hc_rows_kernel<<<dim3(unsigned(tot_rows), unsigned(streams)), 256u, 0,
                                       static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(cur_in),
        reinterpret_cast<float4*>(r_out),
        streams, n_embd >> 2);
    return true;
}

bool sym_tp2_mtp_eh_concat_ptrs(const float* e, SymMtpHPtrs h_ptrs,
                                const float* w_enorm, const float* w_hnorm,
                                float* eh_in, int n_embd, int hc, int m, float eps,
                                void* stream) noexcept {
    if (!e || !w_enorm || !w_hnorm || !eh_in || !stream || n_embd <= 0 || hc <= 0 || m < 1 || m > 8) {
        return false;
    }
    for (int k = 0; k < m; ++k) {
        if (!h_ptrs.p[k]) return false;
    }
    sym_tp2_mtp_eh_concat_ptrs_kernel<<<unsigned(m * hc), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        e, h_ptrs, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    return true;
}

bool sym_tp2_batched_copy_f32_ptrs(SymTp2CopyDsts8 dsts, SymTp2CopySrcs8 srcs,
                                   size_t n_floats, int count, void* stream) noexcept {
    if (count < 1 || count > 8 || !stream) return false;
    for (int k = 0; k < count; ++k) {
        if (!dsts.p[k] || !srcs.p[k]) return false;
    }
    if (n_floats == 0u) return true;
    const size_t n_vec4 = (n_floats + 3u) >> 2;
    size_t ctas_per_op = (n_vec4 + 1023u) >> 10;
    if (ctas_per_op < 1u) ctas_per_op = 1u;
    if (ctas_per_op > 64u) ctas_per_op = 64u;
    sym_tp2_batched_copy_f32_ptrs_kernel<<<dim3(unsigned(ctas_per_op), unsigned(count)), 256u, 0,
                                           static_cast<cudaStream_t>(stream)>>>(
        dsts, srcs, n_floats);
    return true;
}

bool sym_tp2_rocm_ar_gr_prep_ready(int rows) noexcept {
    if (!sym_tp2_rocm_ar_fp16_enabled() && sym_tp2_rocm_ar_fmt() == SymTp2ArFmt::kFp16) return false;
    const int perrow_max = sym_tp2_rocm_ar_perrow_max_rows();
    return perrow_max > 0 && rows >= 1 && rows <= perrow_max &&
           rows <= kSymTp2CombMaxRows && size_t(rows) * 2048u <= kSymTp2ArElems;
}

bool sym_tp2_allreduce_gr_prep_f32(int rank, float* r_io, const float* block_out,
                                   const float* prev_inj, const float* w_norm,
                                   float* gr_xn, uint32_t* seg_u32, float* seg_sc,
                                   float* seg_gsum, int32_t* seg_xsum,
                                   int n_embd, int hc, int rows, int group_size,
                                   float eps, void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    const SymTp2ArFmt ar_fmt = sym_tp2_rocm_ar_fmt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        (!sym_tp2_rocm_ar_fp16_enabled() && ar_fmt == SymTp2ArFmt::kFp16) ||
        !r_io || !block_out || !prev_inj || !w_norm || !gr_xn ||
        !seg_u32 || !seg_sc || !seg_gsum || !seg_xsum || !stream ||
        n_embd != 2048 || hc != 4 || (group_size != 64 && group_size != 128)) {
        return false;
    }
    const int perrow_max = sym_tp2_rocm_ar_perrow_max_rows();
    if (perrow_max <= 0 || rows < 1 || rows > perrow_max ||
        !rt.ar_done_cnt[rank] || size_t(rows) * 2048u > kSymTp2ArElems) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(block_out) |
          reinterpret_cast<uintptr_t>(w_norm) | reinterpret_cast<uintptr_t>(gr_xn) |
          reinterpret_cast<uintptr_t>(seg_u32)) & 15u) != 0u) {
        return false;
    }
    const int peer = 1 - rank;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (group_size == 64) {
        if (ar_fmt == SymTp2ArFmt::kI8G64) {
            sym_tp2_allreduce_i8_gr_prep_perrow_kernel<64, 64><<<unsigned(rows), 256u, 0, st>>>(
                r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], rows, eps);
        } else if (ar_fmt == SymTp2ArFmt::kI8G256) {
            sym_tp2_allreduce_i8_gr_prep_perrow_kernel<64, 256><<<unsigned(rows), 256u, 0, st>>>(
                r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], rows, eps);
        } else {
            sym_tp2_allreduce_perrow_fp16_gr_prep_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
                r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], rows, eps);
        }
    } else {
        if (ar_fmt == SymTp2ArFmt::kI8G64) {
            sym_tp2_allreduce_i8_gr_prep_perrow_kernel<128, 64><<<unsigned(rows), 256u, 0, st>>>(
                r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], rows, eps);
        } else if (ar_fmt == SymTp2ArFmt::kI8G256) {
            sym_tp2_allreduce_i8_gr_prep_perrow_kernel<128, 256><<<unsigned(rows), 256u, 0, st>>>(
                r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], rows, eps);
        } else {
            sym_tp2_allreduce_perrow_fp16_gr_prep_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
                r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], rows, eps);
        }
    }
    return true;
}

bool sym_tp2_moe_combine_ar_gr_prep(int rank, float* r_io, const float* fo_partial,
                                    const float* sg, const float* d_buf,
                                    const float* wts, const int32_t* ids,
                                    const float* inject, const float* w_norm,
                                    float* gr_xn, uint32_t* seg_u32, float* seg_sc,
                                    float* seg_gsum, int32_t* seg_xsum,
                                    int n_embd, int n_used, int hc, int rows,
                                    int group_size, float eps, void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    const SymTp2ArFmt ar_fmt = sym_tp2_rocm_ar_fmt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        (!sym_tp2_rocm_ar_fp16_enabled() && ar_fmt == SymTp2ArFmt::kFp16) ||
        !r_io || !fo_partial || !sg || !d_buf || !wts || !ids || !inject ||
        !w_norm || !gr_xn || !seg_u32 || !seg_sc || !seg_gsum || !seg_xsum || !stream ||
        n_embd != 2048 || n_used < 1 || hc != 4 || (group_size != 64 && group_size != 128)) {
        return false;
    }
    const int perrow_max = sym_tp2_rocm_ar_perrow_max_rows();
    if (perrow_max <= 0 || rows < 1 || rows > perrow_max || rows > kSymTp2CombMaxRows ||
        !rt.ar_done_cnt[rank] || size_t(rows) * 2048u > kSymTp2ArElems) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(fo_partial) |
          reinterpret_cast<uintptr_t>(d_buf) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn) | reinterpret_cast<uintptr_t>(seg_u32)) & 15u) != 0u) {
        return false;
    }
    const int peer = 1 - rank;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (group_size == 64) {
        if (ar_fmt == SymTp2ArFmt::kI8G64) {
            sym_tp2_moe_combine_ar_gr_write_i8_gr_prep_perrow_kernel<64, 64><<<unsigned(rows), 256u, 0, st>>>(
                r_io, fo_partial, sg, d_buf, wts, ids, inject, w_norm, gr_xn,
                seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], n_used, rows, eps);
        } else if (ar_fmt == SymTp2ArFmt::kI8G256) {
            sym_tp2_moe_combine_ar_gr_write_i8_gr_prep_perrow_kernel<64, 256><<<unsigned(rows), 256u, 0, st>>>(
                r_io, fo_partial, sg, d_buf, wts, ids, inject, w_norm, gr_xn,
                seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], n_used, rows, eps);
        } else {
            sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
                r_io, fo_partial, sg, d_buf, wts, ids, inject, w_norm, gr_xn,
                seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], n_used, rows, eps);
        }
    } else {
        if (ar_fmt == SymTp2ArFmt::kI8G64) {
            sym_tp2_moe_combine_ar_gr_write_i8_gr_prep_perrow_kernel<128, 64><<<unsigned(rows), 256u, 0, st>>>(
                r_io, fo_partial, sg, d_buf, wts, ids, inject, w_norm, gr_xn,
                seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], n_used, rows, eps);
        } else if (ar_fmt == SymTp2ArFmt::kI8G256) {
            sym_tp2_moe_combine_ar_gr_write_i8_gr_prep_perrow_kernel<128, 256><<<unsigned(rows), 256u, 0, st>>>(
                r_io, fo_partial, sg, d_buf, wts, ids, inject, w_norm, gr_xn,
                seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], n_used, rows, eps);
        } else {
            sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
                r_io, fo_partial, sg, d_buf, wts, ids, inject, w_norm, gr_xn,
                seg_u32, seg_sc, seg_gsum, seg_xsum,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], n_used, rows, eps);
        }
    }
    return true;
}

#endif // defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

} // namespace herd::grouped_moe

#endif // defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
