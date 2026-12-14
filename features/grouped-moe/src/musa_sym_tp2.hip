// Wave CDM-10B: Symmetric Zero-Host BAR2-Spin TP+EP=2 Runtime & Kernels for 2x MTT S80 (mp_21).
// Included by features/grouped-moe/src/decode.cu under #if defined(__MUSA_BUILD__).

#include "musa_sym_tp2.hpp"

#if defined(__MUSA_BUILD__)

#include <atomic>
#include <condition_variable>
#include <csignal>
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

// ~5 seconds at 1.8 GHz: safety fuse (>500x normal prefill skew, avoids external SIGKILL Mystery-2 leaks).
constexpr unsigned long long kSymTp2SpinLimitCycles = 9000000000ULL;

struct SymTp2LmPartial {
    float max_val;
    int32_t global_tok;
    float sum_exp;
    uint32_t pad;
};
static_assert(sizeof(SymTp2LmPartial) == 16, "SymTp2LmPartial must stay 16-byte aligned");

// Persistent single GPU1 worker thread so cold paths / prefill run GPU0 & GPU1 in true lockstep
// (prevents any stream sync inside GPU0 prefill from deadlocking a BAR2 peer wait).
class SymTp2PeerWorker {
  public:
    void ensure_started() {
        std::lock_guard<std::mutex> lk(mu_);
        if (started_) return;
        stop_ = false;
        busy_ = false;
        th_ = std::thread([this]() { run_loop(); });
        started_ = true;
    }

    void stop_and_join() noexcept {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stop_ = true;
            started_ = false;
            cv_.notify_one();
            to_join = std::move(th_);
        }
        if (to_join.joinable()) to_join.join();
    }

    void run_parallel(std::function<void()> fn0, std::function<void()> fn1) {
        ensure_started();
        std::exception_ptr ex1 = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = std::move(fn1);
            job_ex_ = &ex1;
            busy_ = true;
        }
        cv_.notify_one();

        std::exception_ptr ex0 = nullptr;
        try {
            cudaSetDevice(0);
            if (fn0) fn0();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[herd-sym-tp2] rank=0 worker exception: %s\n", e.what());
            ex0 = std::current_exception();
        } catch (...) {
            std::fprintf(stderr, "[herd-sym-tp2] rank=0 worker unknown exception\n");
            ex0 = std::current_exception();
        }

        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return !busy_; });
        }
        cudaSetDevice(0);
        if (ex0) std::rethrow_exception(ex0);
        if (ex1) std::rethrow_exception(ex1);
    }

  private:
    void run_loop() {
        (void)cudaSetDevice(1);
        for (;;) {
            std::function<void()> task;
            std::exception_ptr* out_ex = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || busy_; });
                if (stop_ && !busy_) break;
                task = std::move(job_);
                out_ex = job_ex_;
            }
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
            {
                std::lock_guard<std::mutex> lk(mu_);
                busy_ = false;
                job_ = nullptr;
                job_ex_ = nullptr;
            }
            cv_done_.notify_one();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::thread th_;
    std::function<void()> job_;
    std::exception_ptr* job_ex_ = nullptr;
    bool started_ = false;
    bool stop_ = false;
    bool busy_ = false;
};

struct SymTp2Runtime {
    std::atomic<bool> init_attempted{false};
    std::atomic<bool> ready{false};
    bool peer_enabled[2] = {false, false};

    // Per-card Ping-Pong BAR2 AllReduce mailboxes (2 cards x 2 slots x 4 MiB = 8 MiB/card).
    float* ar_inbox[2][kSymTp2Slots] = {};
    // Per-card local partial scratch for fused combine+AR+gr_write (2 cards x 2 slots x 256 KiB).
    float* ar_local[2][kSymTp2Slots] = {};
    // GPU-resident monotonic flags & per-card sequence counter (100% MUSA Graph replayable!).
    volatile uint32_t* ar_flag[2][kSymTp2Slots] = {};
    uint32_t* ar_seq[2] = {};

    // Per-card Ping-Pong BAR2 lm_head 16B/row partial mailboxes + flags + sequence counter.
    SymTp2LmPartial* lm_inbox[2][kSymTp2Slots] = {};
    volatile uint32_t* lm_flag[2][kSymTp2Slots] = {};
    uint32_t* lm_seq[2] = {};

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

__device__ __forceinline__ void sym_tp2_wait_flag_backoff(volatile uint32_t* flag_ptr,
                                                          uint32_t target_seq) {
    const unsigned long long t0 = clock64();
    while (*flag_ptr < target_seq) {
        const unsigned long long w0 = clock64();
        while (clock64() - w0 < 8ULL) {}
        if (clock64() - t0 > kSymTp2SpinLimitCycles) {
            break;
        }
    }
    __threadfence_system();
}

__device__ __forceinline__ float4 sym_tp2_ld_vol_f4(const float4* ptr) {
    const volatile float* vp = reinterpret_cast<const volatile float*>(ptr);
    return make_float4(vp[0], vp[1], vp[2], vp[3]);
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

static inline bool sym_tp2_ar_force_1cta() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_SYM_TP2_AR_1CTA");
        return v && v[0] == '1';
    }();
    return on;
}

static inline bool sym_tp2_ar_fast_ld() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_SYM_TP2_AR_FAST_LD");
        return v && v[0] == '1';
    }();
    return on;
}

// 1A. Single-CTA (256T) Zero-Atomic Ping-Pong BAR2 AllReduce for Decode/Window (rows <= 8, dim % 4 == 0).
//     - 0 B SMEM, 0 atomics, <= 24 VGPR, 100% MUSA Graph capturable/replayable!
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
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        *local_seq = seq;
        volatile uint32_t* pf = slot ? peer_flag1 : peer_flag0;
        volatile uint32_t* lf = slot ? local_flag1 : local_flag0;
        *pf = seq;
        __threadfence_system();
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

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
        *pf = seq;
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
    __syncthreads();

    // Step 2: Zero-host BAR2 fence + monotonic flag publish + backoff spin-wait.
    if (tid == 0) {
        __threadfence_system();
        *local_seq = seq;
        volatile uint32_t* pf = slot ? peer_flag1 : peer_flag0;
        volatile uint32_t* lf = slot ? local_flag1 : local_flag0;
        *pf = seq;
        __threadfence_system();
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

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
            const float mp = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t ip = __shfl_xor_sync(0xffffffffu, idx, off);
            const float sp = __shfl_xor_sync(0xffffffffu, s, off);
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
        *pf = seq;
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

void sym_tp2_cleanup_impl() noexcept {
    auto& rt = sym_tp2_rt();
    rt.worker.stop_and_join();
    if (!rt.ready.exchange(false, std::memory_order_acq_rel)) return;

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        (void)cudaDeviceSynchronize();
        for (int s = 0; s < kSymTp2Slots; ++s) {
            if (rt.ar_inbox[d][s]) { cudaFree(rt.ar_inbox[d][s]); rt.ar_inbox[d][s] = nullptr; }
            if (rt.ar_local[d][s]) { cudaFree(rt.ar_local[d][s]); rt.ar_local[d][s] = nullptr; }
            if (rt.ar_flag[d][s]) {
                cudaFree(const_cast<uint32_t*>(rt.ar_flag[d][s]));
                rt.ar_flag[d][s] = nullptr;
            }
            if (rt.lm_inbox[d][s]) { cudaFree(rt.lm_inbox[d][s]); rt.lm_inbox[d][s] = nullptr; }
            if (rt.lm_flag[d][s]) {
                cudaFree(const_cast<uint32_t*>(rt.lm_flag[d][s]));
                rt.lm_flag[d][s] = nullptr;
            }
        }
        if (rt.ar_seq[d]) { cudaFree(rt.ar_seq[d]); rt.ar_seq[d] = nullptr; }
        if (rt.lm_seq[d]) { cudaFree(rt.lm_seq[d]); rt.lm_seq[d] = nullptr; }
        if (rt.peer_enabled[d]) {
            (void)cudaDeviceDisablePeerAccess(1 - d);
            (void)cudaGetLastError();
            rt.peer_enabled[d] = false;
        }
    }
    (void)cudaSetDevice(prev_dev);
    (void)cudaGetLastError();
    rt.init_attempted.store(false, std::memory_order_release);
}

} // namespace

// ============================================================================
// Public Host API
// ============================================================================

bool sym_tp2_enabled_by_env() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("HERD_MUSA_SYM_TP2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-sym-tp2] FATAL: invalid HERD_MUSA_SYM_TP2='%s' "
                     "(expected unset, empty, '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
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
        std::fprintf(stderr, "[herd-sym-tp2] disabled: need >= 2 MUSA GPUs (found %d)\n", ndev);
        (void)cudaSetDevice(prev_dev);
        return false;
    }
    int can01 = 0, can10 = 0;
    (void)cudaDeviceCanAccessPeer(&can01, 0, 1);
    (void)cudaDeviceCanAccessPeer(&can10, 1, 0);
    if (!can01 || !can10) {
        std::fprintf(stderr, "[herd-sym-tp2] disabled: BAR2 P2P unavailable (0->1=%d, 1->0=%d)\n", can01, can10);
        (void)cudaSetDevice(prev_dev);
        return false;
    }

    auto rollback = [&]() noexcept {
        rt.ready.store(true, std::memory_order_release);
        sym_tp2_cleanup_impl();
        (void)cudaSetDevice(prev_dev);
        return false;
    };

    for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) return rollback();
        (void)cudaFree(nullptr);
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

        for (int s = 0; s < kSymTp2Slots; ++s) {
            if (cudaMalloc(&rt.ar_inbox[d][s], kSymTp2ArElems * sizeof(float)) != cudaSuccess) return rollback();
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
        }
        if (cudaMalloc(&rt.ar_seq[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        if (cudaMalloc(&rt.lm_seq[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        (void)cudaMemset(rt.ar_seq[d], 0, sizeof(uint32_t));
        (void)cudaMemset(rt.lm_seq[d], 0, sizeof(uint32_t));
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
    std::fprintf(stderr,
                 "[herd-sym-tp2] ACTIVE on 2x MTT S80: Symmetric Dual-Engine TP+EP=2 + "
                 "Double-Buffered Ping-Pong BAR2 AllReduce + Segmented-Balanced lm_head\n");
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
    if (rows < 1 || rows > 8 || w_local.n_in != 2048) return false;

    const int local_eff = vocab.active_rows_for(rank, eff_vocab);
    if (local_eff < 1 || local_eff > w_local.n_out) return false;
    const int n_pad = (w_local.n_out_padded > 0) ? w_local.n_out_padded : w_local.n_out;
    const int blocks = (local_eff + 63) / 64;
    if (blocks < 1 || blocks * 64 > n_pad) return false;

    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));
    const auto* wb = static_cast<const uint8_t*>(w_local.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w_local.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    const bool use_inline_quant =
        imma_musa_u3_lmhead_inline_quant_enabled() && (w_local.n_in <= 4096) && (rows <= 4);

    float* d_bmax = nullptr;
    int32_t* d_bidx = nullptr;
    float* d_bsum = nullptr;

    if (use_inline_quant) {
        if (b_m + b_i + b_s > scratch_bytes) return false;
        auto* base = static_cast<uint8_t*>(scratch);
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        if (rows == 1) {
            imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256u, 0, st>>>(
                w_u4, w_meta, x_local, d_bmax, d_bidx, d_bsum, local_eff, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_argmax_kernel<2, true><<<dim3(unsigned(blocks), 1u), 256u, 0, st>>>(
                w_u4, w_meta, x_local, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
        } else {
            imma_u3_g256_dense_rN_argmax_kernel<4, true><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256u, 0, st>>>(
                w_u4, w_meta, x_local, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
        }
    } else {
        const size_t x_need = imma_compact_x_bytes(w_local.n_in, rows);
        if (x_need == 0 || x_need + b_m + b_i + b_s > scratch_bytes) return false;
        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x_local, nullptr, w_local.n_in, rows, scratch, x_need, stream, &cx)) return false;
        auto* base = static_cast<uint8_t*>(scratch) + x_need;
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        if (rows == 1) {
            imma_u3_g256_dense_r1_argmax_kernel<<<unsigned(blocks), 256u, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, local_eff, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_argmax_kernel<2, false><<<dim3(unsigned(blocks), 1u), 256u, 0, st>>>(
                w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
        } else {
            imma_u3_g256_dense_rN_argmax_kernel<4, false><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256u, 0, st>>>(
                w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
        }
    }

    const int peer = 1 - rank;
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

} // namespace herd::grouped_moe

#endif // defined(__MUSA_BUILD__)
