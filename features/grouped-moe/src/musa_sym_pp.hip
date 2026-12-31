#include "musa_sym_pp.hpp"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include "imma_u4_experts.hpp"
#include <herd/env.hpp>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include "herd_rocm_compat.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__MUSA_BUILD__)
#include <musa_runtime.h>
#include "musa_weight_upload.hpp"
#include <dlfcn.h>
#include <link.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace herd::grouped_moe {
namespace {

// ============================================================================
// 1. Symmetric Dual-GPU PP Runtime State (MUSA BAR2/DMA; HIP canPeer=0 Coherent-Host)
// ============================================================================

constexpr int kSymPpSlots = 2;          // Double-buffered Tik/Tok PP activation mailboxes
constexpr int kSymPpFlagStride = 16;    // 64B cacheline stride per slot (16 x uint32_t) for HIP coherent flags
constexpr unsigned long long kSymPpHipSpinLimitTicks = 500000000ULL; // ~5s fail-safe @ 100 MHz wall_clock64()
constexpr int kSymPpMaxRows = 32;       // Max decode rows per beat (32 * 4 * 2048 * 4B = 1 MiB)
constexpr int kSymEpMaxRows = 1344;     // Max prefill rows per symmetric EP=2 chunk
constexpr int kSymEpMaxUsedHalf = 16;   // Max local experts/token (half of n_used)
constexpr int kSymEpSlots = 2;          // Tik/Tok slots for symmetric EP=2
constexpr int kSymEpCtaFlagWords = kSymEpSlots * kSymEpMaxRows; // per-slot per-CTA arrival flags (atom-free last-CTA)
constexpr int kSymPpHostAtSlots = 8;    // [0..1] stage0/1 & draft_step, [2..3] draft_rows/DRW2, [4..5] DRBT, [6..7] reserved

struct SymPpRuntime {
    std::atomic<bool> init_attempted{false};
    std::atomic<bool> ready{false};
    std::atomic<bool> ep2_ready{false};

    // Per-card dedicated hardware Copy Engine streams & same-device Fork/Join events
    cudaStream_t dma_st[2] = {nullptr, nullptr};
    cudaEvent_t ev_ready[2][kSymPpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t ev_dma_done[2][kSymPpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t ev_h2d_done[2][kSymPpHostAtSlots]{};
    bool dma_armed[2][kSymPpSlots] = {{false, false}, {false, false}};
    bool h2d_armed[2][kSymPpHostAtSlots]{};

    // 2-Slot Double-Buffered PP Activation Mailboxes (MUSA GPU1 VRAM; HIP Coherent-Host device ptr)
    uint8_t* pp_inbox1[kSymPpSlots] = {nullptr, nullptr};
    size_t pp_inbox_bytes = 0;
    // Wave X17-A: 2-Slot Double-Buffered Cross-Card DFlash-2 GPU0 Tap Mailboxes on GPU1 (piggybacked on dma_st[0])
    float* pp_tap_inbox1[kSymPpSlots] = {nullptr, nullptr};
    size_t pp_tap_inbox_bytes = 0;
    uint32_t* pp_seq_tx0 = nullptr; // [kSymPpSlots] on GPU0 (monotonic self-incrementing)
    uint32_t* pp_flag1 = nullptr;   // [kSymPpSlots * stride] flag buffer
    uint32_t* pp_seq_rx1 = nullptr; // [kSymPpSlots] on GPU1 (monotonic expected seq)

    // Wave CDM-11: 2-Slot Double-Buffered Reverse Draft hn_ Mailboxes
    uint8_t* pp_hn_inbox0[kSymPpSlots] = {nullptr, nullptr};
    size_t pp_hn_inbox_bytes = 0;
    uint32_t* pp_hn_seq_tx1 = nullptr; // [kSymPpSlots] on GPU1 (monotonic self-incrementing)
    uint32_t* pp_hn_flag0 = nullptr;   // [kSymPpSlots * stride] flag buffer
    uint32_t* pp_hn_seq_rx0 = nullptr; // [kSymPpSlots] on GPU0 (monotonic expected seq)
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Original coherent-host pointers for strict hipHostFree teardown on canPeer=0 RX 6800.
    void* pp_inbox1_h[kSymPpSlots] = {nullptr, nullptr};
    void* pp_flag1_h = nullptr;
    void* pp_hn_inbox0_h[kSymPpSlots] = {nullptr, nullptr};
    void* pp_hn_flag0_h = nullptr;
    void* pp_direct_stage_h = nullptr;
    size_t pp_direct_stage_bytes = 0;
#endif

    // Double-buffered pinned host staging for zero-stall async H2D (8 slots for h_at)
    float* h_r0[kSymPpSlots] = {nullptr, nullptr};
    size_t h_r0_floats = 0;
    long long* h_at[2][kSymPpHostAtSlots]{};
    size_t h_at_items[2] = {0, 0};

#if defined(__MUSA_BUILD__)
    // Bidirectional Symmetric EP=2 resources (retired legacy path)
    cudaStream_t ep_peer_st[2] = {nullptr, nullptr}; // peer compute stream on dev 0 & dev 1
    cudaEvent_t ep_ev_send[2][kSymEpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    uint8_t* ep_in_buf[2][kSymEpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    size_t ep_mailbox_bytes = 0;
    int32_t* ep_in_ids[2][kSymEpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    float* ep_in_wts[2][kSymEpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    int32_t* ep_loc_ids[2] = {nullptr, nullptr};
    float* ep_loc_wts[2] = {nullptr, nullptr};

    uint32_t* ep_flag[2] = {nullptr, nullptr};    // [kSymEpSlots] on each GPU
    uint32_t* ep_seq_tx[2] = {nullptr, nullptr};  // [kSymEpSlots] on each GPU
    uint32_t* ep_seq_rx[2] = {nullptr, nullptr};  // [kSymEpSlots] on each GPU
    uint32_t* ep_cta_cnt[2] = {nullptr, nullptr}; // [kSymEpCtaFlagWords] per-slot per-CTA arrival flags on each GPU

    // Per-GPU symmetric workspaces when acting as peer in EP=2
    float* ep_x_fp32[2] = {nullptr, nullptr};
    float* ep_y_fp32[2] = {nullptr, nullptr};
    float* ep_h_buf[2] = {nullptr, nullptr};
    float* ep_d_buf[2] = {nullptr, nullptr};
    uint8_t* ep_sc_a[2] = {nullptr, nullptr};
    uint8_t* ep_sc_b[2] = {nullptr, nullptr};
    int32_t* ep_tab[2] = {nullptr, nullptr};
    size_t ep_tab_ints = 0;

    // Wave M1B (O-22): Single-stream dual-S80 split U3 lm_head resources
    // (lazily initialized on first single-stream call; all device BOs freed in sym_cleanup_all!).
    bool lm_ready = false;
    const void* lm_w1_key = nullptr;
    int lm_half_blocks = 0;
    ImmaU4DenseMeta lm_w0_meta{};
    uint8_t* lm_w0_buf = nullptr;          // GPU0: blocks [0, half_blocks) mirror (~94.7 MiB)
    uint32_t* lm_cx_u32_0 = nullptr;       // GPU0: [8 * 512] CompactX inbox written via BAR2 from GPU1
    float* lm_cx_scales_0 = nullptr;       // GPU0: [8] CompactX scales inbox written via BAR2 from GPU1
    uint32_t* lm_flag0 = nullptr;          // GPU0: [1] monotonic completion flag from GPU1
    uint32_t* lm_seq_rx0 = nullptr;        // GPU0: [1] expected seq counter
    uint32_t* lm_seq_tx0 = nullptr;        // GPU0: [1] outgoing seq counter to GPU1
    U3SplitPartial* lm_partial0 = nullptr; // GPU0: [8] local partial argmax results
    uint8_t* lm_scratch0 = nullptr;        // GPU0: [1 MiB] bmax/bidx/bsum scratch
    size_t lm_scratch0_bytes = 0;
    uint32_t* lm_flag1 = nullptr;          // GPU1: [1] monotonic completion flag from GPU0
    uint32_t* lm_seq_rx1 = nullptr;        // GPU1: [1] expected seq counter
    uint32_t* lm_seq_tx1 = nullptr;        // GPU1: [1] outgoing seq counter to GPU0
    U3SplitPartial* lm_partial1 = nullptr; // GPU1: [8] peer partial argmax inbox from GPU0
#endif
    void* dr_picks_d = nullptr;            // GPU1: [8] dedicated Likeliest device picks for batched draft
    void* dr_picks_h = nullptr;            // Pinned host: [8] dedicated Likeliest picks for batched draft
    int dr_picks_cap = 0;
    // Wave N4-A (X-Ray Mine B): 2-slot ping-pong device/pinned 4-pointer table for DRBT zero-copy2 hn_off!
    const float** d_drbt_hptrs[2] = {nullptr, nullptr};
    const float** h_drbt_hptrs[2] = {nullptr, nullptr};
    cudaEvent_t ev_drbt_hptrs[2] = {nullptr, nullptr};
    bool ev_drbt_hptrs_armed[2] = {false, false};
    bool drbt_hptrs_unusable[2] = {false, false};
    // Wave X9-B: 2-slot ping-pong device/pinned 8-pointer table for DRW2B merged DRWB+DRBT graph!
    const float** d_drw2b_hptrs[2] = {nullptr, nullptr};
    const float** h_drw2b_hptrs[2] = {nullptr, nullptr};
    cudaEvent_t ev_drw2b_hptrs[2] = {nullptr, nullptr};
    bool ev_drw2b_hptrs_armed[2] = {false, false};
    bool drw2b_hptrs_unusable[2] = {false, false};
    // Wave X35-B: 2-slot ping-pong contiguous combo H2D (emb 131072B + at 256B + hptrs 128B = 131456B)
    // and independent-stream 64B D2H sync events for DRW2B on GPU1.
    uint8_t* d_drw2b_combo[2] = {nullptr, nullptr};
    uint8_t* h_drw2b_combo[2] = {nullptr, nullptr};
    cudaEvent_t ev_drw2b_combo[2] = {nullptr, nullptr};
    bool ev_drw2b_combo_armed[2] = {false, false};
    bool drw2b_combo_unusable[2] = {false, false};
    cudaEvent_t ev_drw2b_d2h_ready[2] = {nullptr, nullptr};
    cudaEvent_t ev_drw2b_d2h_done[2] = {nullptr, nullptr};
    bool ev_drw2b_d2h_armed[2] = {false, false};
    // Wave X42-A: Per-device [dev][slot] single-GPU/dual-GPU DRW2B & picks staging (no P2P dependency).
    std::atomic<bool> dev_staging_active{false};
    const float** d_drw2b_hptrs_dev[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    const float** h_drw2b_hptrs_dev[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t ev_drw2b_hptrs_dev[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    bool ev_drw2b_hptrs_dev_armed[2][2] = {{false, false}, {false, false}};
    bool drw2b_hptrs_dev_unusable[2][2] = {{false, false}, {false, false}};
    uint8_t* d_drw2b_combo_dev[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    uint8_t* h_drw2b_combo_dev[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t ev_drw2b_combo_dev[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    bool ev_drw2b_combo_dev_armed[2][2] = {{false, false}, {false, false}};
    bool drw2b_combo_dev_unusable[2][2] = {{false, false}, {false, false}};
    void* dr_picks_d_dev[2] = {nullptr, nullptr};
    void* dr_picks_h_dev[2] = {nullptr, nullptr};
    int dr_picks_cap_dev[2] = {0, 0};
    // Wave X11-A: 2-dev x 2-slot fixed device/pinned 4-byte parity table for packed_tiktok zero-copy 2-bank ping-pong.
    uint8_t* d_gdn_parity[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    uint8_t* h_gdn_parity[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};

    // Wave X3-C: Lazy GPU-resident draft tok_embd (first `dr` rows only; freed in sym_cleanup_all & dev_embed_cleanup).
    uint8_t* dev_tok_embd = nullptr;
    const void* dev_tok_key = nullptr;
    uint32_t dev_tok_type = 0u;
    size_t dev_tok_row_bytes = 0;
    int dev_tok_vocab = 0;
    int dev_tok_n_embd = 0;
    int dev_tok_dev = -1;
    bool dev_tok_failed = false;
};

SymPpRuntime& sym_rt() noexcept {
    static SymPpRuntime rt;
    return rt;
}

#if defined(__MUSA_BUILD__)
struct SymEp2Registry {
    static constexpr int kMax = 4;
    std::atomic<bool> lock{false};
    SymEp2Context entries[kMax]{};
    std::atomic<int> count{0};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    const SymEp2Context* find(const void* key, int il, int* out_dev) const noexcept {
        if (!key || il < 0 || il >= 64) return nullptr;
        const int n = count.load(std::memory_order_acquire);
        const uint64_t bit = uint64_t(1) << unsigned(il);
        for (int i = 0; i < n; ++i) {
            const auto& c = entries[i];
            if ((c.layer_mask & bit) == 0) continue;
            if (c.engine0 == key) {
                if (out_dev) *out_dev = 0;
                return &c;
            }
            if (c.engine1 == key) {
                if (out_dev) *out_dev = 1;
                return &c;
            }
        }
        return nullptr;
    }
};

SymEp2Registry& sym_ep2_reg() noexcept {
    static SymEp2Registry reg;
    return reg;
}

// Symmetric Shadow Graph Map (supports either GPU0 or GPU1 as primary recording device!)
struct SymShadowGraphMap {
    static constexpr int kCap = 256;
    std::atomic<bool> lock{false};
    bool capturing = false;
    int primary_dev = -1;
    void* primary_stream = nullptr;

    struct Pair {
        void* key_primary;
        void* val_peer;
        int peer_dev;
    };
    Pair graphs[kCap]{};
    int n_graphs = 0;
    Pair execs[kCap]{};
    int n_execs = 0;

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    static void put(Pair* arr, int& n, void* k, void* v, int peer_dev) noexcept {
        for (int i = 0; i < n; ++i) {
            if (arr[i].key_primary == k) {
                arr[i].val_peer = v;
                arr[i].peer_dev = peer_dev;
                return;
            }
        }
        if (n < kCap) arr[n++] = {k, v, peer_dev};
    }

    static bool get(const Pair* arr, int n, void* k, void** out_v, int* out_peer) noexcept {
        for (int i = 0; i < n; ++i) {
            if (arr[i].key_primary == k) {
                if (out_v) *out_v = arr[i].val_peer;
                if (out_peer) *out_peer = arr[i].peer_dev;
                return true;
            }
        }
        return false;
    }

    static bool pop(Pair* arr, int& n, void* k, void** out_v, int* out_peer) noexcept {
        for (int i = 0; i < n; ++i) {
            if (arr[i].key_primary == k) {
                if (out_v) *out_v = arr[i].val_peer;
                if (out_peer) *out_peer = arr[i].peer_dev;
                arr[i] = arr[--n];
                return true;
            }
        }
        return false;
    }
};

SymShadowGraphMap& sym_shadow_graphs() noexcept {
    static SymShadowGraphMap m;
    return m;
}

// ============================================================================
// 2. Device Kernels: Monotonic Seq Bump, clock64() Backoff Late-WaitFlag,
//    and Bidirectional BAR2 Per64-INT8 Small-Message Posted Write
// ============================================================================

#endif // defined(__MUSA_BUILD__)

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#if defined(__HIP_DEVICE_COMPILE__)
typedef float sym_pp_f32x4 __attribute__((ext_vector_type(4)));
typedef sym_pp_f32x4 __attribute__((address_space(1))) sym_pp_f32x4_global;
#endif

__device__ __forceinline__ uint32_t sym_pp_load_flag_rlx(volatile uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(const_cast<uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t sym_pp_load_flag_acq(volatile uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *p;
#endif
}

__device__ __forceinline__ void sym_pp_store_flag_rel(volatile uint32_t* p, uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    __hip_atomic_store(const_cast<uint32_t*>(p), v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *p = v;
#endif
}

__device__ __forceinline__ float4 sym_pp_ld_vol_f4(const float4* raw_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float4 __attribute__((address_space(1)))* ptr =
        (const float4 __attribute__((address_space(1)))*)(raw_ptr);
    const sym_pp_f32x4 v = *reinterpret_cast<const volatile sym_pp_f32x4_global*>(ptr);
    return make_float4(v[0], v[1], v[2], v[3]);
#else
    return *raw_ptr;
#endif
}

// Wave R20-PP2: Single-CTA 256T Coherent-Host push kernel for canPeer=0 RX 6800 (gfx1030).
// Writes 128-bit float4 payload to PCIe coherent-host inbox, synchronizes CTA, issues system-scope
// fence, and releases 64B-strided monotonic flag (__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM).
__global__ void __launch_bounds__(256)
sym_pp_push_r_coherent_kernel(const float4* __restrict__ src,
                              float4* __restrict__ dst,
                              volatile uint32_t* __restrict__ peer_flag,
                              uint32_t* __restrict__ local_seq_tx,
                              int slot,
                              size_t n_f4) {
    for (size_t i = size_t(threadIdx.x); i < n_f4; i += 256u) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t seq = local_seq_tx[slot] + 1u;
        local_seq_tx[slot] = seq;
        sym_pp_store_flag_rel(peer_flag + slot * kSymPpFlagStride, seq);
    }
}
#endif // STRATA_USE_HIP || __HIP_PLATFORM_AMD__

#if defined(__MUSA_BUILD__)
// Increment GPU-resident monotonic sequence counter (100% MUSA Graph replay safe).
__global__ void __launch_bounds__(32)
sym_bump_seq_kernel(uint32_t* __restrict__ seq_arr, int slot) {
    if (threadIdx.x == 0) {
        seq_arr[slot] = seq_arr[slot] + 1u;
        __threadfence_system();
    }
}
#endif

// 1-thread Late-WaitFlag: MUSA uses clock64() 8-cycle backoff; HIP uses system-scope atomic load +
// s_sleep(1) + wall_clock64() bounded timeout at 64B cacheline flag stride (0 clock64() in HIP).
__global__ void __launch_bounds__(32)
sym_wait_flag_backoff_kernel(volatile uint32_t* __restrict__ my_flag,
                             uint32_t* __restrict__ local_seq_rx,
                             int slot) {
    if (threadIdx.x == 0) {
        const uint32_t want = local_seq_rx[slot] + 1u;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#if defined(__HIP_DEVICE_COMPILE__)
        volatile uint32_t* fptr = my_flag + slot * kSymPpFlagStride;
        const unsigned long long t0 = wall_clock64();
        uint32_t spin = 0u;
        while (sym_pp_load_flag_rlx(fptr) < want) {
            __builtin_amdgcn_s_sleep(1);
            if ((++spin & 15u) == 0u) {
                if (wall_clock64() - t0 > kSymPpHipSpinLimitTicks) break;
            }
        }
        (void)sym_pp_load_flag_acq(fptr);
        __threadfence_system();
#endif
#else
        uint32_t polls = 0u;
        while (my_flag[slot] < want) {
            const long long t0 = clock64();
            while ((clock64() - t0) < 8LL) {}
            if (++polls > 20000000u) break; // ~12 s fail-safe prevents permanent hang
        }
        __threadfence_system();
#endif
        local_seq_rx[slot] = want;
    }
}

// Wave M5-A1 + R20-PP2: Single-CTA 256T fused Late-WaitFlag + float4 copy (pp_inbox -> local dst).
// HIP uses 64B-strided system-scope acquire + s_sleep(1) + wall_clock64() + address_space(1) volatile
// 128-bit coherent loads (global_load_dwordx4 glc, 0 flat, 0 LDS, <= 32 VGPR).
__global__ void __launch_bounds__(256)
sym_wait_flag_and_copy_r_kernel(volatile uint32_t* __restrict__ my_flag,
                                uint32_t* __restrict__ local_seq_rx,
                                int slot,
                                const float4* __restrict__ src,
                                float4* __restrict__ dst,
                                size_t n_f4) {
    if (threadIdx.x == 0) {
        const uint32_t want = local_seq_rx[slot] + 1u;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#if defined(__HIP_DEVICE_COMPILE__)
        volatile uint32_t* fptr = my_flag + slot * kSymPpFlagStride;
        const unsigned long long t0 = wall_clock64();
        uint32_t spin = 0u;
        while (sym_pp_load_flag_rlx(fptr) < want) {
            __builtin_amdgcn_s_sleep(1);
            if ((++spin & 15u) == 0u) {
                if (wall_clock64() - t0 > kSymPpHipSpinLimitTicks) break;
            }
        }
        (void)sym_pp_load_flag_acq(fptr);
        __threadfence_system();
#endif
#else
        uint32_t polls = 0u;
        while (my_flag[slot] < want) {
            const long long t0 = clock64();
            while ((clock64() - t0) < 8LL) {}
            if (++polls > 20000000u) break; // ~12 s fail-safe prevents permanent hang
        }
        __threadfence_system();
#endif
        local_seq_rx[slot] = want;
    }
    __syncthreads();
    for (size_t i = size_t(threadIdx.x); i < n_f4; i += 256u) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        dst[i] = sym_pp_ld_vol_f4(src + i);
#else
        dst[i] = src[i];
#endif
    }
}

#if defined(__MUSA_BUILD__)
// Wave M3 (O-22c): 1-CTA 256T fused FP32[2048] Compact-U8 quantizer + coalesced 16B BAR2 Posted Write -> GPU0!
// Strictly 0 atomicAdd (.global_atomic_count == 0 for both MULTI_ROW=false & true!), 2,080 B SMEM <= 3 KiB, 0 B LMEM!
// Eliminates separate imma_quant_compact_u8 + sym_bar2_push_compact_x_kernel launch + cross-kernel CsFence on GPU1.
template <bool MULTI_ROW>
__global__ void __launch_bounds__(256)
sym_quant_and_bar2_push_compact_x_kernel(const float* __restrict__ x_f32,
                                         uint32_t* __restrict__ local_u32,
                                         float* __restrict__ local_scales,
                                         uint32_t* __restrict__ peer_u32,
                                         float* __restrict__ peer_scales,
                                         uint32_t* __restrict__ local_seq_tx,
                                         volatile uint32_t* __restrict__ peer_flag,
                                         int rows) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ uint32_t s_q[512];
    __shared__ float s_wmax[8];

    auto pack4_u8 = [](float4 v, float inv) -> uint32_t {
        const uint32_t b0 = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
        const uint32_t b1 = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
        const uint32_t b2 = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
        const uint32_t b3 = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };

    const int n_rows = MULTI_ROW ? rows : 1;
    for (int r = 0; r < n_rows; ++r) {
        const float4* x4 = reinterpret_cast<const float4*>(x_f32 + size_t(r) * 2048u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[tid + 256];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads();
        if (tid < 8) {
            float m = s_wmax[tid];
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
            if (tid == 0) s_wmax[0] = m;
        }
        __syncthreads();
        const float row_amax = s_wmax[0];
        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        if (row_amax > 0.0f) {
            s_q[tid] = pack4_u8(v0, inv);
            s_q[tid + 256] = pack4_u8(v1, inv);
        } else {
            s_q[tid] = 0x80808080u;
            s_q[tid + 256] = 0x80808080u;
        }
        __syncthreads();
        if (tid < 128) {
            const uint4 qv = reinterpret_cast<const uint4*>(s_q)[tid];
            reinterpret_cast<uint4*>(local_u32 + size_t(r) * 512u)[tid] = qv;
            reinterpret_cast<uint4*>(peer_u32 + size_t(r) * 512u)[tid] = qv;
        }
        if (tid == 0) {
            local_scales[r] = scale;
            peer_scales[r] = scale;
        }
        if constexpr (MULTI_ROW) {
            if (r + 1 < n_rows) __syncthreads();
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t nxt = local_seq_tx[0] + 1u;
        local_seq_tx[0] = nxt;
        peer_flag[0] = nxt;
    }
}

// Wave M1B (O-22): 1-CTA BAR2 Posted Write of CompactX (2048B + 4B per row) from GPU1 -> GPU0 + monotonic flag.
__global__ void __launch_bounds__(256)
sym_bar2_push_compact_x_kernel(const uint32_t* __restrict__ src_u32,
                               const float* __restrict__ src_scales,
                               uint32_t* __restrict__ peer_u32,
                               float* __restrict__ peer_scales,
                               uint32_t* __restrict__ local_seq_tx,
                               volatile uint32_t* __restrict__ peer_flag,
                               int rows) {
    const int tid = int(threadIdx.x);
    const int n_vec4 = rows * 128; // rows * 512 u32 = rows * 128 uint4
    const uint4* s4 = reinterpret_cast<const uint4*>(src_u32);
    uint4* d4 = reinterpret_cast<uint4*>(peer_u32);
    for (int i = tid; i < n_vec4; i += 256) {
        d4[i] = s4[i];
    }
    if (tid < rows) peer_scales[tid] = src_scales[tid];
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t nxt = local_seq_tx[0] + 1u;
        local_seq_tx[0] = nxt;
        peer_flag[0] = nxt;
    }
}

// Wave M1B (O-22): 1-CTA BAR2 Posted Write of rows x 16B U3SplitPartial from GPU0 -> GPU1 + monotonic flag.
__global__ void __launch_bounds__(32)
sym_bar2_push_u3_partial_kernel(const U3SplitPartial* __restrict__ src_partial,
                                U3SplitPartial* __restrict__ peer_partial,
                                uint32_t* __restrict__ local_seq_tx,
                                volatile uint32_t* __restrict__ peer_flag,
                                int rows) {
    const int tid = int(threadIdx.x);
    if (tid < rows) peer_partial[tid] = src_partial[tid];
    __syncwarp();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t nxt = local_seq_tx[0] + 1u;
        local_seq_tx[0] = nxt;
        peer_flag[0] = nxt;
    }
}

__global__ void __launch_bounds__(32)
sym_bar2_abort_flag_kernel(uint32_t* __restrict__ local_seq_tx,
                           volatile uint32_t* __restrict__ peer_flag) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t nxt = local_seq_tx[0] + 1u;
        local_seq_tx[0] = nxt;
        peer_flag[0] = nxt;
    }
}

inline constexpr size_t sym_int8_wire_row_bytes(int n_dim) noexcept {
    const size_t groups = size_t(n_dim / 64);
    return size_t(n_dim) + ((groups * 2u + 15u) & ~size_t(15u));
}

// Ultra-low-latency BAR2 P2P 1-CTA Per64-INT8 Posted Write (6.1-7.9 us for 2-8 KiB!)
// Used for small single-stream G1 MoE exchanges (2.1 KiB per token) where BAR2 beats DMA's 24.5 us launch overhead.
__global__ void __launch_bounds__(256)
sym_bar2_push_int8_kernel(const float* __restrict__ src_rows,
                          uint8_t* __restrict__ peer_dst,
                          uint32_t* __restrict__ local_cta_cnt,
                          uint32_t* __restrict__ local_seq_tx,
                          volatile uint32_t* __restrict__ peer_flag,
                          int rows, int n_dim, size_t wire_row_bytes, int slot) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    // Entry snapshot of this beat's base seq: every CTA reads it before writing its
    // arrival slot, and any publish requires all slots, so all lasts store the same
    // next_seq (duplicate last-CTA publishes are idempotent, no RMW race).
    const uint32_t base_seq = (tid == 0) ? local_seq_tx[slot] : 0u;
    const int grp32 = tid >> 3;
    const int t8 = tid & 7;
    const int n_groups = n_dim >> 6;

    const float* row_src = src_rows + size_t(r) * size_t(n_dim);
    uint8_t* row_dst = peer_dst + size_t(r) * wire_row_bytes;

    __shared__ float s_amax[32][8];
    int8_t* q_dst = reinterpret_cast<int8_t*>(row_dst);
    uint16_t* sc_dst = reinterpret_cast<uint16_t*>(row_dst + size_t(n_dim));

    for (int g0 = 0; g0 < n_groups; g0 += 32) {
        const int g = g0 + grp32;
        const bool active = (g < n_groups);
        float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float am = 0.0f;
        if (active) {
            const float* gp = row_src + size_t(g) * 64u + size_t(t8) * 8u;
            f0 = *reinterpret_cast<const float4*>(gp + 0);
            f1 = *reinterpret_cast<const float4*>(gp + 4);
            am = fmaxf(
                fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        }
        s_amax[grp32][t8] = am;
        __syncthreads();

        if (active) {
            float gam = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) gam = fmaxf(gam, s_amax[grp32][i]);
            const float sc = (gam > 0.0f) ? (gam * (1.0f / 127.0f)) : 0.0f;
            const float inv = (sc > 0.0f) ? (127.0f / gam) : 0.0f;
            if (t8 == 0) {
                const __half hs = __float2half(sc);
                sc_dst[g] = *reinterpret_cast<const uint16_t*>(&hs);
            }
            const float fv[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q0 = (sc > 0.0f) ? max(-127, min(127, __float2int_rn(fv[i] * inv))) : 0;
                const int q1 = (sc > 0.0f) ? max(-127, min(127, __float2int_rn(fv[i + 4] * inv))) : 0;
                w0 |= uint32_t(static_cast<uint8_t>(static_cast<int8_t>(q0))) << (8 * i);
                w1 |= uint32_t(static_cast<uint8_t>(static_cast<int8_t>(q1))) << (8 * i);
            }
            reinterpret_cast<uint2*>(q_dst + size_t(g) * 64u)[t8] = make_uint2(w0, w1);
        }
        __syncthreads();
    }

    __syncthreads();
    if (tid == 0) {
        // Atom-free last-CTA: this CTA publishes its own arrival slot for this beat
        // (slot < 2, blockIdx.x < 1344; the launcher guarantees rows == CTA count).
        volatile uint32_t* cta_flags = reinterpret_cast<volatile uint32_t*>(local_cta_cnt) +
                                       size_t(slot) * size_t(kSymEpMaxRows);
        __threadfence_system();
        cta_flags[r] = 1u;
        __threadfence_system();
        bool last = true;
        for (int c = 0; c < rows; ++c) {
            if (cta_flags[c] == 0u) { last = false; break; }
        }
        HERD_DEVICE_FENCE_SLC();
        if (last) {
            for (int c = 0; c < rows; ++c) cta_flags[c] = 0u;
            const uint32_t next_seq = base_seq + 1u;
            local_seq_tx[slot] = next_seq;
            peer_flag[slot] = next_seq;
            __threadfence_system();
        }
    }
}

template <bool Accumulate>
__global__ void __launch_bounds__(256)
sym_unpack_int8_kernel(const uint8_t* __restrict__ my_inbox,
                       float* __restrict__ dst,
                       int rows, int n_dim, size_t wire_row_bytes) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int grp32 = tid >> 3;
    const int t8 = tid & 7;
    const int n_groups = n_dim >> 6;

    const uint8_t* row_src = my_inbox + size_t(r) * wire_row_bytes;
    float* row_dst = dst + size_t(r) * size_t(n_dim);
    const int8_t* q_src = reinterpret_cast<const int8_t*>(row_src);
    const uint16_t* sc_src = reinterpret_cast<const uint16_t*>(row_src + size_t(n_dim));

    for (int g = grp32; g < n_groups; g += 32) {
        const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_src[g]));
        const uint2 packed = reinterpret_cast<const uint2*>(q_src + size_t(g) * 64u)[t8];
        const int8_t q0 = static_cast<int8_t>(packed.x & 0xFFu);
        const int8_t q1 = static_cast<int8_t>((packed.x >> 8) & 0xFFu);
        const int8_t q2 = static_cast<int8_t>((packed.x >> 16) & 0xFFu);
        const int8_t q3 = static_cast<int8_t>((packed.x >> 24) & 0xFFu);
        const int8_t q4 = static_cast<int8_t>(packed.y & 0xFFu);
        const int8_t q5 = static_cast<int8_t>((packed.y >> 8) & 0xFFu);
        const int8_t q6 = static_cast<int8_t>((packed.y >> 16) & 0xFFu);
        const int8_t q7 = static_cast<int8_t>((packed.y >> 24) & 0xFFu);
        float4* dp = reinterpret_cast<float4*>(row_dst + size_t(g) * 64u + size_t(t8) * 8u);
        const float4 v0 = make_float4(float(q0) * sc, float(q1) * sc, float(q2) * sc, float(q3) * sc);
        const float4 v1 = make_float4(float(q4) * sc, float(q5) * sc, float(q6) * sc, float(q7) * sc);
        if constexpr (Accumulate) {
            const float4 c0 = dp[0], c1 = dp[1];
            dp[0] = make_float4(c0.x + v0.x, c0.y + v0.y, c0.z + v0.z, c0.w + v0.w);
            dp[1] = make_float4(c1.x + v1.x, c1.y + v1.y, c1.z + v1.z, c1.w + v1.w);
        } else {
            dp[0] = v0;
            dp[1] = v1;
        }
    }
}

// Symmetric 128+128 Split Top-(N/2) + Top-(N/2) Router (works identically whether owner is GPU0 or GPU1!).
// GPU0 owns global experts [0..n_half), GPU1 owns global experts [n_half..n_expert).
__global__ void __launch_bounds__(256)
sym_ep2_route_kernel(const float* __restrict__ rl,
                     int32_t* __restrict__ loc_ids,
                     float* __restrict__ loc_wts,
                     int32_t* __restrict__ peer_ids,
                     float* __restrict__ peer_wts,
                     int rows, int n_expert, int n_half, int owner_dev, int k_half) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;

    __shared__ float s_val[256];
    __shared__ float s_red[256];
    __shared__ int32_t s_ids0[16];
    __shared__ float s_wts0[16];
    __shared__ int32_t s_ids1[16];
    __shared__ float s_wts1[16];

    const float x = (tid < n_expert) ? rl[size_t(r) * size_t(n_expert) + size_t(tid)] : -1e30f;
    s_red[tid] = x;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
        __syncthreads();
    }
    const float max_v = s_red[0];
    const float ex = (tid < n_expert) ? expf(x - max_v) : 0.0f;
    s_red[tid] = ex;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    const float inv_sum = (s_red[0] > 0.0f) ? (1.0f / s_red[0]) : 0.0f;
    s_val[tid] = ex * inv_sum;
    __syncthreads();

    if (tid == 0 || tid == 1) {
        const int lo = (tid == 0) ? 0 : n_half;
        const int hi = (tid == 0) ? n_half : n_expert;
        int32_t* dst_ids = (tid == 0) ? s_ids0 : s_ids1;
        float* dst_wts = (tid == 0) ? s_wts0 : s_wts1;
        for (int k = 0; k < k_half; ++k) {
            int best_e = lo;
            float best_p = -1.0f;
            for (int e = lo; e < hi; ++e) {
                const float p = s_val[e];
                if (p > best_p) {
                    best_p = p;
                    best_e = e;
                }
            }
            dst_ids[k] = best_e - lo;
            dst_wts[k] = (best_p > 0.0f) ? best_p : 0.0f;
            s_val[best_e] = -2.0f;
        }
    }
    __syncthreads();

    if (tid < k_half) {
        float tot = 0.0f;
        for (int k = 0; k < k_half; ++k) tot += s_wts0[k] + s_wts1[k];
        const float norm = (tot > 1e-20f) ? (1.0f / tot) : (1.0f / float(2 * k_half));
        const size_t idx = size_t(r) * size_t(k_half) + size_t(tid);
        if (owner_dev == 0) {
            loc_ids[idx] = s_ids0[tid];
            loc_wts[idx] = s_wts0[tid] * norm;
            peer_ids[idx] = s_ids1[tid];
            peer_wts[idx] = s_wts1[tid] * norm;
        } else {
            loc_ids[idx] = s_ids1[tid];
            loc_wts[idx] = s_wts1[tid] * norm;
            peer_ids[idx] = s_ids0[tid];
            peer_wts[idx] = s_wts0[tid] * norm;
        }
    }
    __syncthreads();
    if (tid == 0) __threadfence_system();
}

template <bool Accumulate>
__global__ void __launch_bounds__(256)
sym_ep2_weighted_sum_kernel(const float* __restrict__ d_buf,
                            const float* __restrict__ wts,
                            float* __restrict__ fo,
                            int n_embd, int k_half, int rows) {
    const int r = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows || col >= n_embd) return;
    float acc = 0.0f;
    const size_t base_a = size_t(r) * size_t(k_half);
    for (int k = 0; k < k_half; ++k) {
        acc = fmaf(d_buf[(base_a + size_t(k)) * size_t(n_embd) + size_t(col)], wts[base_a + size_t(k)], acc);
    }
    const size_t out_idx = size_t(r) * size_t(n_embd) + size_t(col);
    if constexpr (Accumulate) {
        fo[out_idx] += acc;
    } else {
        fo[out_idx] = acc;
    }
}

__global__ void __launch_bounds__(256)
sym_add_fp32_kernel(const float* __restrict__ src, float* __restrict__ dst, size_t n_floats) {
    const size_t n4 = n_floats >> 2;
    const size_t i = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    if (i < n4) {
        const float4 s = reinterpret_cast<const float4*>(src)[i];
        float4 d = reinterpret_cast<const float4*>(dst)[i];
        reinterpret_cast<float4*>(dst)[i] = make_float4(d.x + s.x, d.y + s.y, d.z + s.z, d.w + s.w);
    }
}

// ============================================================================
// 3. Symmetric Shadow Dual-GPU MUSA Graph Hooks (for Plan B EP=2)
//    Automatically mirrors peer_dev = 1 - primary_dev when either GPU0 or GPU1 records!
// ============================================================================

void sym_graph_on_begin_capture(void* primary_st) noexcept {
    if (!sym_ep2_is_ready()) return;
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || (cur_dev != 0 && cur_dev != 1)) return;
    const int peer = 1 - cur_dev;
    auto& rt = sym_rt();
    if (!rt.ep_peer_st[peer]) return;

    auto& sg = sym_shadow_graphs();
    sg.acq();
    if (!sg.capturing) {
        sg.capturing = true;
        sg.primary_dev = cur_dev;
        sg.primary_stream = primary_st;
        sg.rel();
        cudaSetDevice(peer);
        const auto err = musaStreamBeginCapture(static_cast<musaStream_t>(rt.ep_peer_st[peer]),
                                                musaStreamCaptureModeRelaxed);
        if (err != musaSuccess) (void)musaGetLastError();
        cudaSetDevice(cur_dev);
    } else {
        sg.rel();
    }
}

void sym_graph_on_end_capture(void* primary_st, void* graph_primary) noexcept {
    if (!sym_ep2_is_ready()) return;
    auto& sg = sym_shadow_graphs();
    sg.acq();
    const bool mine = sg.capturing && sg.primary_stream == primary_st;
    const int primary_dev = sg.primary_dev;
    if (mine) {
        sg.capturing = false;
        sg.primary_dev = -1;
        sg.primary_stream = nullptr;
    }
    sg.rel();
    if (!mine || (primary_dev != 0 && primary_dev != 1)) return;

    const int peer = 1 - primary_dev;
    int prev_dev = primary_dev;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(peer);
    musaGraph_t g_peer = nullptr;
    const auto err = musaStreamEndCapture(static_cast<musaStream_t>(sym_rt().ep_peer_st[peer]), &g_peer);
    if (err != musaSuccess) (void)musaGetLastError();

    if (err == musaSuccess && g_peer && graph_primary) {
        size_t n_nodes = 0;
        (void)musaGraphGetNodes(g_peer, nullptr, &n_nodes);
        if (n_nodes > 0) {
            sg.acq();
            SymShadowGraphMap::put(sg.graphs, sg.n_graphs, graph_primary, g_peer, peer);
            sg.rel();
        } else {
            (void)musaGraphDestroy(g_peer);
            (void)musaGetLastError();
        }
    } else if (g_peer) {
        (void)musaGraphDestroy(g_peer);
        (void)musaGetLastError();
    }
    cudaSetDevice(prev_dev);
}

void sym_graph_on_instantiate(void* graph_primary, void* exec_primary) noexcept {
    if (!sym_ep2_is_ready() || !graph_primary || !exec_primary) return;
    auto& sg = sym_shadow_graphs();
    void* g_peer = nullptr;
    int peer = -1;
    sg.acq();
    const bool found = SymShadowGraphMap::get(sg.graphs, sg.n_graphs, graph_primary, &g_peer, &peer);
    sg.rel();
    if (!found || !g_peer || (peer != 0 && peer != 1)) return;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(peer);
    musaGraphExec_t ge_peer = nullptr;
    const auto err = musaGraphInstantiateWithFlags(&ge_peer, static_cast<musaGraph_t>(g_peer), 0);
    if (err != musaSuccess) (void)musaGetLastError();
    cudaSetDevice(prev_dev);
    if (err == musaSuccess && ge_peer) {
        sg.acq();
        SymShadowGraphMap::put(sg.execs, sg.n_execs, exec_primary, ge_peer, peer);
        sg.rel();
    }
}

void sym_graph_on_launch(void* exec_primary, void* /*stream*/) noexcept {
    if (!sym_ep2_is_ready() || !exec_primary) return;
    auto& sg = sym_shadow_graphs();
    void* ge_peer = nullptr;
    int peer = -1;
    sg.acq();
    const bool found = SymShadowGraphMap::get(sg.execs, sg.n_execs, exec_primary, &ge_peer, &peer);
    sg.rel();
    if (!found || !ge_peer || (peer != 0 && peer != 1)) return;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(peer);
    const auto err = musaGraphLaunch(static_cast<musaGraphExec_t>(ge_peer),
                                     static_cast<musaStream_t>(sym_rt().ep_peer_st[peer]));
    if (err != musaSuccess) (void)musaGetLastError();
    cudaSetDevice(prev_dev);
}

void sym_graph_on_destroy_graph(void* graph_primary) noexcept {
    if (!graph_primary) return;
    auto& sg = sym_shadow_graphs();
    void* g_peer = nullptr;
    int peer = -1;
    sg.acq();
    const bool found = SymShadowGraphMap::pop(sg.graphs, sg.n_graphs, graph_primary, &g_peer, &peer);
    sg.rel();
    if (found && g_peer && (peer == 0 || peer == 1)) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(peer);
        (void)musaGraphDestroy(static_cast<musaGraph_t>(g_peer));
        (void)musaGetLastError();
        cudaSetDevice(prev_dev);
    }
}

void sym_graph_on_destroy_exec(void* exec_primary) noexcept {
    if (!exec_primary) return;
    auto& sg = sym_shadow_graphs();
    void* ge_peer = nullptr;
    int peer = -1;
    sg.acq();
    const bool found = SymShadowGraphMap::pop(sg.execs, sg.n_execs, exec_primary, &ge_peer, &peer);
    sg.rel();
    if (found && ge_peer && (peer == 0 || peer == 1)) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(peer);
        (void)musaGraphExecDestroy(static_cast<musaGraphExec_t>(ge_peer));
        (void)musaGetLastError();
        cudaSetDevice(prev_dev);
    }
}
#endif // defined(__MUSA_BUILD__)

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static bool sym_pp_alloc_coherent_host(void** host_out, void** dev_out, size_t bytes) noexcept {
    const unsigned kFlags =
        hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
    void* h_ptr = nullptr;
    if (hipHostMalloc(&h_ptr, bytes, kFlags) != hipSuccess || !h_ptr) {
        (void)hipGetLastError();
        return false;
    }
    std::memset(h_ptr, 0, bytes);
    void* d_ptr = nullptr;
    if (hipHostGetDevicePointer(&d_ptr, h_ptr, 0) != hipSuccess || !d_ptr) {
        (void)hipGetLastError();
        (void)hipHostFree(h_ptr);
        return false;
    }
    *host_out = h_ptr;
    *dev_out = d_ptr;
    return true;
}
#endif

void sym_cleanup_all() noexcept {
    auto& rt = sym_rt();
    // Wave X42-A: Always reclaim device-indexed single-GPU/dual-GPU staging even when P2P rt.ready is false.
    // Atexit idempotence guard (pid 3160 exit crash): the first cleanup via
    // herd_musa_pre_engine_destroy consumes both flags below, so the atexit
    // second call must return before any device query -- by then the MUSA
    // context may already be torn down and the device lookup faults.
    const bool had_dev_staging =
        rt.dev_staging_active.exchange(false, std::memory_order_acq_rel);
    bool was_ready = false;
    if (!rt.ready.exchange(false, std::memory_order_acq_rel)) {
        if (!had_dev_staging) return;
    } else {
        was_ready = true;
    }
    if (had_dev_staging) {
        int dev_prev = 0;
        const bool has_dev_prev = (cudaGetDevice(&dev_prev) == cudaSuccess);
        if (!has_dev_prev) (void)cudaGetLastError();
        bool switched_any = false;
        for (int d = 0; d < 2; ++d) {
            bool dirty = (rt.dr_picks_d_dev[d] != nullptr || rt.dr_picks_h_dev[d] != nullptr ||
                          rt.dr_picks_cap_dev[d] != 0);
            for (int s = 0; s < 2 && !dirty; ++s) {
                if (rt.d_drw2b_hptrs_dev[d][s] || rt.h_drw2b_hptrs_dev[d][s] || rt.ev_drw2b_hptrs_dev[d][s] ||
                    rt.ev_drw2b_hptrs_dev_armed[d][s] || rt.drw2b_hptrs_dev_unusable[d][s] ||
                    rt.d_drw2b_combo_dev[d][s] || rt.h_drw2b_combo_dev[d][s] || rt.ev_drw2b_combo_dev[d][s] ||
                    rt.ev_drw2b_combo_dev_armed[d][s] || rt.drw2b_combo_dev_unusable[d][s]) {
                    dirty = true;
                }
            }
            if (!dirty) continue;
            if (cudaSetDevice(d) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            switched_any = true;
            (void)cudaDeviceSynchronize();
            (void)cudaGetLastError();
            if (void* p = rt.dr_picks_d_dev[d]) { rt.dr_picks_d_dev[d] = nullptr; (void)cudaFree(p); }
            if (void* p = rt.dr_picks_h_dev[d]) { rt.dr_picks_h_dev[d] = nullptr; (void)cudaFreeHost(p); }
            rt.dr_picks_cap_dev[d] = 0;
            for (int s = 0; s < 2; ++s) {
                if (void* p = rt.d_drw2b_hptrs_dev[d][s]) { rt.d_drw2b_hptrs_dev[d][s] = nullptr; (void)cudaFree(p); }
                if (void* p = rt.h_drw2b_hptrs_dev[d][s]) { rt.h_drw2b_hptrs_dev[d][s] = nullptr; (void)cudaFreeHost(p); }
                if (cudaEvent_t ev = rt.ev_drw2b_hptrs_dev[d][s]) { rt.ev_drw2b_hptrs_dev[d][s] = nullptr; (void)cudaEventDestroy(ev); }
                rt.ev_drw2b_hptrs_dev_armed[d][s] = false;
                rt.drw2b_hptrs_dev_unusable[d][s] = false;
                if (void* p = rt.d_drw2b_combo_dev[d][s]) { rt.d_drw2b_combo_dev[d][s] = nullptr; (void)cudaFree(p); }
                if (void* p = rt.h_drw2b_combo_dev[d][s]) { rt.h_drw2b_combo_dev[d][s] = nullptr; (void)cudaFreeHost(p); }
                if (cudaEvent_t ev = rt.ev_drw2b_combo_dev[d][s]) { rt.ev_drw2b_combo_dev[d][s] = nullptr; (void)cudaEventDestroy(ev); }
                rt.ev_drw2b_combo_dev_armed[d][s] = false;
                rt.drw2b_combo_dev_unusable[d][s] = false;
            }
            (void)cudaGetLastError();
        }
        if (switched_any && has_dev_prev) {
            (void)cudaSetDevice(dev_prev);
            (void)cudaGetLastError();
        }
    }
    if (!was_ready) return;
    const bool dbg = ::herd::debug_trace_enabled();
    if (dbg) std::fprintf(stderr, "[herd-sym-pp] ENTER sym_cleanup_all\n");
    rt.ep2_ready.store(false, std::memory_order_release);

    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!has_prev) (void)cudaGetLastError();

    for (int d = 0; d < 2; ++d) {
        if (dbg) std::fprintf(stderr, "[herd-sym-pp] cleanup step=sync d=%d\n", d);
        if (cudaSetDevice(d) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        (void)cudaDeviceSynchronize();
        (void)cudaGetLastError();
    }

#if defined(__MUSA_BUILD__)
    auto& ereg = sym_ep2_reg();
    const int ne = ereg.count.exchange(0, std::memory_order_acq_rel);
    for (int i = 0; i < ne; ++i) {
        for (int d = 0; d < 2; ++d) {
            if (cudaSetDevice(d) != cudaSuccess) {
                (void)cudaGetLastError();
                ereg.entries[i].d_slots[d] = nullptr;
                continue;
            }
            if (ereg.entries[i].d_slots[d]) cudaFree(ereg.entries[i].d_slots[d]);
            ereg.entries[i].d_slots[d] = nullptr;
        }
    }
#endif

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    for (int s = 0; s < kSymPpSlots; ++s) {
        if (rt.pp_inbox1_h[s]) { (void)hipHostFree(rt.pp_inbox1_h[s]); rt.pp_inbox1_h[s] = nullptr; }
        rt.pp_inbox1[s] = nullptr;
        if (rt.pp_hn_inbox0_h[s]) { (void)hipHostFree(rt.pp_hn_inbox0_h[s]); rt.pp_hn_inbox0_h[s] = nullptr; }
        rt.pp_hn_inbox0[s] = nullptr;
    }
    if (rt.pp_flag1_h) { (void)hipHostFree(rt.pp_flag1_h); rt.pp_flag1_h = nullptr; }
    rt.pp_flag1 = nullptr;
    if (rt.pp_hn_flag0_h) { (void)hipHostFree(rt.pp_hn_flag0_h); rt.pp_hn_flag0_h = nullptr; }
    rt.pp_hn_flag0 = nullptr;
    if (rt.pp_direct_stage_h) { (void)hipHostFree(rt.pp_direct_stage_h); rt.pp_direct_stage_h = nullptr; }
    rt.pp_direct_stage_bytes = 0;
    rt.pp_inbox_bytes = 0;
    rt.pp_hn_inbox_bytes = 0;
#endif

    for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        for (int s = 0; s < kSymPpSlots; ++s) {
            if (d == 0 && rt.h_r0[s]) { cudaFreeHost(rt.h_r0[s]); rt.h_r0[s] = nullptr; }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if (rt.ev_ready[d][s]) (void)cudaEventDestroy(rt.ev_ready[d][s]);
            if (rt.ev_dma_done[d][s]) (void)cudaEventDestroy(rt.ev_dma_done[d][s]);
#endif
            rt.ev_ready[d][s] = nullptr;
            rt.ev_dma_done[d][s] = nullptr;
            rt.dma_armed[d][s] = false;
        }
        for (int s = 0; s < kSymPpHostAtSlots; ++s) {
            if (rt.h_at[d][s]) { cudaFreeHost(rt.h_at[d][s]); rt.h_at[d][s] = nullptr; }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if (rt.ev_h2d_done[d][s]) (void)cudaEventDestroy(rt.ev_h2d_done[d][s]);
#endif
            rt.ev_h2d_done[d][s] = nullptr;
            rt.h2d_armed[d][s] = false;
        }
        for (int s = 0; s < 2; ++s) {
            if (rt.d_gdn_parity[d][s]) { cudaFree(rt.d_gdn_parity[d][s]); rt.d_gdn_parity[d][s] = nullptr; }
            if (rt.h_gdn_parity[d][s]) { cudaFreeHost(rt.h_gdn_parity[d][s]); rt.h_gdn_parity[d][s] = nullptr; }
        }
        if (d == 0) {
            if (rt.pp_seq_tx0) { cudaFree(rt.pp_seq_tx0); rt.pp_seq_tx0 = nullptr; }
            if (rt.pp_hn_seq_rx0) { cudaFree(rt.pp_hn_seq_rx0); rt.pp_hn_seq_rx0 = nullptr; }
#if defined(__MUSA_BUILD__)
            for (int s = 0; s < kSymPpSlots; ++s) {
                if (rt.pp_hn_inbox0[s]) { cudaFree(rt.pp_hn_inbox0[s]); rt.pp_hn_inbox0[s] = nullptr; }
            }
            rt.pp_hn_inbox_bytes = 0;
            if (rt.pp_hn_flag0) { cudaFree(rt.pp_hn_flag0); rt.pp_hn_flag0 = nullptr; }
            if (rt.lm_w0_buf) { cudaFree(rt.lm_w0_buf); rt.lm_w0_buf = nullptr; }
            if (rt.lm_cx_u32_0) { cudaFree(rt.lm_cx_u32_0); rt.lm_cx_u32_0 = nullptr; }
            if (rt.lm_cx_scales_0) { cudaFree(rt.lm_cx_scales_0); rt.lm_cx_scales_0 = nullptr; }
            if (rt.lm_flag0) { cudaFree(rt.lm_flag0); rt.lm_flag0 = nullptr; }
            if (rt.lm_seq_rx0) { cudaFree(rt.lm_seq_rx0); rt.lm_seq_rx0 = nullptr; }
            if (rt.lm_seq_tx0) { cudaFree(rt.lm_seq_tx0); rt.lm_seq_tx0 = nullptr; }
            if (rt.lm_partial0) { cudaFree(rt.lm_partial0); rt.lm_partial0 = nullptr; }
            if (rt.lm_scratch0) { cudaFree(rt.lm_scratch0); rt.lm_scratch0 = nullptr; }
            rt.lm_scratch0_bytes = 0;
            rt.lm_w0_meta = {};
#endif
        } else {
            if (rt.pp_seq_rx1) { cudaFree(rt.pp_seq_rx1); rt.pp_seq_rx1 = nullptr; }
            if (rt.pp_hn_seq_tx1) { cudaFree(rt.pp_hn_seq_tx1); rt.pp_hn_seq_tx1 = nullptr; }
#if defined(__MUSA_BUILD__)
            for (int s = 0; s < kSymPpSlots; ++s) {
                if (rt.pp_inbox1[s]) { cudaFree(rt.pp_inbox1[s]); rt.pp_inbox1[s] = nullptr; }
                if (rt.pp_tap_inbox1[s]) { cudaFree(rt.pp_tap_inbox1[s]); rt.pp_tap_inbox1[s] = nullptr; }
            }
            rt.pp_tap_inbox_bytes = 0;
            if (rt.pp_flag1) { cudaFree(rt.pp_flag1); rt.pp_flag1 = nullptr; }
            if (rt.lm_flag1) { cudaFree(rt.lm_flag1); rt.lm_flag1 = nullptr; }
            if (rt.lm_seq_rx1) { cudaFree(rt.lm_seq_rx1); rt.lm_seq_rx1 = nullptr; }
            if (rt.lm_seq_tx1) { cudaFree(rt.lm_seq_tx1); rt.lm_seq_tx1 = nullptr; }
            if (rt.lm_partial1) { cudaFree(rt.lm_partial1); rt.lm_partial1 = nullptr; }
#endif
            if (rt.dr_picks_d) { cudaFree(rt.dr_picks_d); rt.dr_picks_d = nullptr; }
            if (rt.dr_picks_h) { cudaFreeHost(rt.dr_picks_h); rt.dr_picks_h = nullptr; }
            rt.dr_picks_cap = 0;
            for (int s = 0; s < 2; ++s) {
                if (rt.d_drbt_hptrs[s]) { cudaFree(rt.d_drbt_hptrs[s]); rt.d_drbt_hptrs[s] = nullptr; }
                if (rt.h_drbt_hptrs[s]) { cudaFreeHost(rt.h_drbt_hptrs[s]); rt.h_drbt_hptrs[s] = nullptr; }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (rt.ev_drbt_hptrs[s]) (void)cudaEventDestroy(rt.ev_drbt_hptrs[s]);
#endif
                rt.ev_drbt_hptrs[s] = nullptr;
                rt.ev_drbt_hptrs_armed[s] = false;
                rt.drbt_hptrs_unusable[s] = false;
                if (rt.d_drw2b_hptrs[s]) { cudaFree(rt.d_drw2b_hptrs[s]); rt.d_drw2b_hptrs[s] = nullptr; }
                if (rt.h_drw2b_hptrs[s]) { cudaFreeHost(rt.h_drw2b_hptrs[s]); rt.h_drw2b_hptrs[s] = nullptr; }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (rt.ev_drw2b_hptrs[s]) (void)cudaEventDestroy(rt.ev_drw2b_hptrs[s]);
#endif
                rt.ev_drw2b_hptrs[s] = nullptr;
                rt.ev_drw2b_hptrs_armed[s] = false;
                rt.drw2b_hptrs_unusable[s] = false;
                if (rt.d_drw2b_combo[s]) { cudaFree(rt.d_drw2b_combo[s]); rt.d_drw2b_combo[s] = nullptr; }
                if (rt.h_drw2b_combo[s]) { cudaFreeHost(rt.h_drw2b_combo[s]); rt.h_drw2b_combo[s] = nullptr; }
                if (rt.ev_drw2b_combo[s]) { cudaEventDestroy(rt.ev_drw2b_combo[s]); rt.ev_drw2b_combo[s] = nullptr; }
                rt.ev_drw2b_combo_armed[s] = false;
                rt.drw2b_combo_unusable[s] = false;
                if (rt.ev_drw2b_d2h_ready[s]) { cudaEventDestroy(rt.ev_drw2b_d2h_ready[s]); rt.ev_drw2b_d2h_ready[s] = nullptr; }
                if (rt.ev_drw2b_d2h_done[s]) { cudaEventDestroy(rt.ev_drw2b_d2h_done[s]); rt.ev_drw2b_d2h_done[s] = nullptr; }
                rt.ev_drw2b_d2h_armed[s] = false;
            }
        }
        if (rt.dev_tok_embd && rt.dev_tok_dev == d) {
            cudaFree(rt.dev_tok_embd);
            rt.dev_tok_embd = nullptr;
            rt.dev_tok_key = nullptr;
            rt.dev_tok_type = 0u;
            rt.dev_tok_row_bytes = 0;
            rt.dev_tok_vocab = 0;
            rt.dev_tok_n_embd = 0;
            rt.dev_tok_dev = -1;
            rt.dev_tok_failed = false;
        }
#if defined(__MUSA_BUILD__)
        rt.lm_ready = false;
        rt.lm_w1_key = nullptr;
        rt.lm_half_blocks = 0;
        for (int s = 0; s < kSymEpSlots; ++s) {
            rt.ep_ev_send[d][s] = nullptr;
            if (rt.ep_in_buf[d][s]) { cudaFree(rt.ep_in_buf[d][s]); rt.ep_in_buf[d][s] = nullptr; }
            if (rt.ep_in_ids[d][s]) { cudaFree(rt.ep_in_ids[d][s]); rt.ep_in_ids[d][s] = nullptr; }
            if (rt.ep_in_wts[d][s]) { cudaFree(rt.ep_in_wts[d][s]); rt.ep_in_wts[d][s] = nullptr; }
        }
        if (rt.ep_loc_ids[d]) { cudaFree(rt.ep_loc_ids[d]); rt.ep_loc_ids[d] = nullptr; }
        if (rt.ep_loc_wts[d]) { cudaFree(rt.ep_loc_wts[d]); rt.ep_loc_wts[d] = nullptr; }
        if (rt.ep_flag[d]) { cudaFree(rt.ep_flag[d]); rt.ep_flag[d] = nullptr; }
        if (rt.ep_seq_tx[d]) { cudaFree(rt.ep_seq_tx[d]); rt.ep_seq_tx[d] = nullptr; }
        if (rt.ep_seq_rx[d]) { cudaFree(rt.ep_seq_rx[d]); rt.ep_seq_rx[d] = nullptr; }
        if (rt.ep_cta_cnt[d]) { cudaFree(rt.ep_cta_cnt[d]); rt.ep_cta_cnt[d] = nullptr; }
        if (rt.ep_x_fp32[d]) { cudaFree(rt.ep_x_fp32[d]); rt.ep_x_fp32[d] = nullptr; }
        if (rt.ep_y_fp32[d]) { cudaFree(rt.ep_y_fp32[d]); rt.ep_y_fp32[d] = nullptr; }
        if (rt.ep_h_buf[d]) { cudaFree(rt.ep_h_buf[d]); rt.ep_h_buf[d] = nullptr; }
        if (rt.ep_d_buf[d]) { cudaFree(rt.ep_d_buf[d]); rt.ep_d_buf[d] = nullptr; }
        if (rt.ep_sc_a[d]) { cudaFree(rt.ep_sc_a[d]); rt.ep_sc_a[d] = nullptr; }
        if (rt.ep_sc_b[d]) { cudaFree(rt.ep_sc_b[d]); rt.ep_sc_b[d] = nullptr; }
        if (rt.ep_tab[d]) { cudaFree(rt.ep_tab[d]); rt.ep_tab[d] = nullptr; }
        rt.ep_peer_st[d] = nullptr;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rt.dma_st[d]) (void)cudaStreamDestroy(rt.dma_st[d]);
#endif
        rt.dma_st[d] = nullptr;
        (void)cudaGetLastError();
    }
    rt.h_r0_floats = 0;
    rt.h_at_items[0] = 0;
    rt.h_at_items[1] = 0;
    rt.init_attempted.store(false, std::memory_order_release);
    if (has_prev) {
        (void)cudaSetDevice(prev_dev);
        (void)cudaGetLastError();
    }
    if (dbg) std::fprintf(stderr, "[herd-sym-pp] EXIT sym_cleanup_all\n");
}

static void sym_ensure_cleanup_registered() noexcept {
    static std::atomic<bool> cleanup_installed{false};
    if (!cleanup_installed.exchange(true, std::memory_order_acq_rel)) {
        std::atexit([]() noexcept { sym_cleanup_all(); });
        static std::terminate_handler prev_term = std::set_terminate([]() noexcept {
            sym_cleanup_all();
            if (prev_term) prev_term();
            std::abort();
        });
        (void)prev_term;
    }
}

#if defined(__MUSA_BUILD__)
bool allocate_ep2_resources(SymPpRuntime& rt) noexcept {
    if (rt.ep2_ready.load(std::memory_order_acquire)) return true;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    rt.ep_mailbox_bytes = size_t(4) << 20;
    const size_t ids_bytes = size_t(kSymEpMaxRows) * size_t(kSymEpMaxUsedHalf) * sizeof(int32_t);
    const size_t wts_bytes = size_t(kSymEpMaxRows) * size_t(kSymEpMaxUsedHalf) * sizeof(float);
    rt.ep_tab_ints = 2u * size_t(kSymEpMaxRows) * 8u + 512u;

    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        if (cudaStreamCreateWithFlags(&rt.ep_peer_st[d], cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError(); cudaSetDevice(prev_dev); return false;
        }
        for (int s = 0; s < kSymEpSlots; ++s) {
            if (cudaEventCreateWithFlags(&rt.ep_ev_send[d][s], cudaEventDisableTiming) != cudaSuccess ||
                cudaMalloc(&rt.ep_in_buf[d][s], rt.ep_mailbox_bytes) != cudaSuccess ||
                cudaMalloc(&rt.ep_in_ids[d][s], ids_bytes) != cudaSuccess ||
                cudaMalloc(&rt.ep_in_wts[d][s], wts_bytes) != cudaSuccess) {
                cudaGetLastError(); cudaSetDevice(prev_dev); return false;
            }
        }
        if (cudaMalloc(&rt.ep_loc_ids[d], ids_bytes) != cudaSuccess ||
            cudaMalloc(&rt.ep_loc_wts[d], wts_bytes) != cudaSuccess ||
            cudaMalloc(&rt.ep_flag[d], kSymEpSlots * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.ep_seq_tx[d], kSymEpSlots * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.ep_seq_rx[d], kSymEpSlots * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.ep_cta_cnt[d], kSymEpCtaFlagWords * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.ep_x_fp32[d], size_t(kSymEpMaxRows) * 2048u * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&rt.ep_y_fp32[d], size_t(kSymEpSlots) * size_t(kSymEpMaxRows) * 2048u * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&rt.ep_h_buf[d], size_t(kSymEpMaxRows) * 4u * 512u * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&rt.ep_d_buf[d], size_t(kSymEpMaxRows) * 4u * 2048u * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&rt.ep_sc_a[d], size_t(12) << 20) != cudaSuccess ||
            cudaMalloc(&rt.ep_sc_b[d], size_t(12) << 20) != cudaSuccess ||
            cudaMalloc(&rt.ep_tab[d], rt.ep_tab_ints * sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError(); cudaSetDevice(prev_dev); return false;
        }
        cudaMemset(rt.ep_flag[d], 0, kSymEpSlots * sizeof(uint32_t));
        cudaMemset(rt.ep_seq_tx[d], 0, kSymEpSlots * sizeof(uint32_t));
        cudaMemset(rt.ep_seq_rx[d], 0, kSymEpSlots * sizeof(uint32_t));
        cudaMemset(rt.ep_cta_cnt[d], 0, kSymEpCtaFlagWords * sizeof(uint32_t));
    }

    auto& gh = herd_musa_tp2_graph_hooks();
    gh.on_begin_capture = &sym_graph_on_begin_capture;
    gh.on_end_capture = &sym_graph_on_end_capture;
    gh.on_instantiate = &sym_graph_on_instantiate;
    gh.on_launch = &sym_graph_on_launch;
    gh.on_destroy_graph = &sym_graph_on_destroy_graph;
    gh.on_destroy_exec = &sym_graph_on_destroy_exec;

    cudaSetDevice(prev_dev);
    rt.ep2_ready.store(true, std::memory_order_release);
    return true;
}

static ImmaU4ExpertLayer make_sym_layer_info(const SymEp2Context& ctx, const void* key) noexcept {
    ImmaU4ExpertLayer info{};
    info.engine_key = key;
    info.n_embd = ctx.n_embd;
    info.n_ff = ctx.n_ff;
    info.n_expert = ctx.n_expert_half;
    info.gate_off = ctx.gate_off;
    info.up_off = ctx.up_off;
    info.down_off = ctx.down_off;
    info.gu_scales_off = ctx.gu_scales_off;
    info.gu_wsums_off = ctx.gu_wsums_off;
    info.d_scales_off = ctx.d_scales_off;
    info.d_wsums_off = ctx.d_wsums_off;
    info.slot_bytes = ctx.slot_bytes;
    info.layer_mask = ctx.layer_mask;
    return info;
}
#endif // defined(__MUSA_BUILD__)

} // namespace

#include "musa_sym_pp_part1.cuh"
#include "musa_sym_pp_part2.cuh"
#include "musa_sym_pp_part3.cuh"
__global__ void __launch_bounds__(32)
sym_pp_graph_ts_kernel(uint64_t* ts_buf, int idx) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        ts_buf[idx] = static_cast<uint64_t>(wall_clock64());
#else
        ts_buf[idx] = static_cast<uint64_t>(clock64());
#endif
    }
#if defined(__MUSA_ARCH__)
    // Wave X83: Keep .has_barrier=true so profiling marks do not inject ~29 us 0->1 barrier-mode flushes.
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

uint64_t* sym_pp_graph_ts_buf(int dev, int cap) noexcept {
    if (dev < 0 || dev > 1 || cap <= 0) return nullptr;
    static uint64_t* s_buf[2] = {nullptr, nullptr};
    static int s_cap[2] = {0, 0};
    if (s_buf[dev] && s_cap[dev] >= cap) return s_buf[dev];
    int prev = 0;
    (void)cudaGetDevice(&prev);
    (void)cudaSetDevice(dev);
    if (s_buf[dev]) { (void)cudaFree(s_buf[dev]); s_buf[dev] = nullptr; s_cap[dev] = 0; }
    uint64_t* p = nullptr;
    if (cudaMalloc(&p, size_t(cap) * sizeof(uint64_t)) == cudaSuccess && p) {
        s_buf[dev] = p;
        s_cap[dev] = cap;
    }
    (void)cudaSetDevice(prev);
    return s_buf[dev];
}

void sym_pp_graph_ts_mark(uint64_t* d_buf, int idx, void* stream) noexcept {
    if (!d_buf || idx < 0 || !stream) return;
    sym_pp_graph_ts_kernel<<<1u, 1u, 0, static_cast<cudaStream_t>(stream)>>>(d_buf, idx);
}

bool sym_pp_graph_ts_read(uint64_t* d_buf, uint64_t* h_buf, int n, void* stream) noexcept {
    if (!d_buf || !h_buf || n <= 0 || !stream) return false;
    if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess) return false;
    return cudaMemcpy(h_buf, d_buf, size_t(n) * sizeof(uint64_t), cudaMemcpyDeviceToHost) == cudaSuccess;
}

// ============================================================================
// Wave X93: Bar-Safe Copy Kernel (CDM CsFence-skip overlap retired; no-op stubs retained for ABI)
// ============================================================================

bool musa_cdm_overlap_enabled() noexcept { return false; }
void musa_cdm_overlap_register_disjoint_pair(const void*, const void*) noexcept {}
void musa_cdm_overlap_mark_disjoint_next(void*) noexcept {}
void musa_cdm_overlap_begin_instantiate(void*, const char*) noexcept {}
void musa_cdm_overlap_end_instantiate(void*) noexcept {}
void musa_cdm_overlap_before_launch(void*) noexcept {}
void musa_cdm_overlap_after_launch(void*) noexcept {}
void musa_cdm_overlap_destroy_exec(void*) noexcept {}

__global__ void __launch_bounds__(256, 4)
musa_copy_f32_vec4_bar_safe_kernel(float* __restrict__ dst, const float* __restrict__ src, int n_f32) {
    const int n_vec4 = n_f32 >> 2;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
    float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
    for (int i = tid; i < n_vec4; i += stride) {
        dst4[i] = src4[i];
    }
    const int tail_base = n_vec4 << 2;
    const int tail_idx = tail_base + tid;
    if (tail_idx < n_f32) {
        dst[tail_idx] = src[tail_idx];
    }
#if defined(__MUSA_ARCH__)
    // Wave X93: Keep .has_barrier=true so replacing D2D MEMCPY does not trigger 0->1 barrier SplitKick.
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

bool musa_gpu1_hn_copy_kernel_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

void musa_launch_copy_f32_vec4_bar_safe(float* dst, const float* src, int n_f32, void* stream) noexcept {
    if (!dst || !src || n_f32 <= 0 || !stream) return;
    const int n_vec4 = (n_f32 + 3) >> 2;
    int blocks = (n_vec4 + 255) >> 8;
    if (blocks < 1) blocks = 1;
    if (blocks > 16) blocks = 16;
    musa_copy_f32_vec4_bar_safe_kernel<<<static_cast<unsigned>(blocks), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        dst, src, n_f32);
}

const void* musa_copy_f32_vec4_bar_safe_fn_ptr() noexcept {
    return reinterpret_cast<const void*>(&musa_copy_f32_vec4_bar_safe_kernel);
}

} // namespace herd::grouped_moe

extern "C" __attribute__((visibility("default"))) void herd_musa_sym_cleanup_all() noexcept {
    herd::grouped_moe::sym_cleanup_all();
}

#endif // defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
