#include "musa_sym_pp.hpp"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include "imma_u4_experts.hpp"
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
    // Bidirectional Symmetric EP=2 resources (allocated only when HERD_MUSA_SYM_EP2=1)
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
    const bool dbg = (std::getenv("HERD_DEBUG") && std::strcmp(std::getenv("HERD_DEBUG"), "1") == 0);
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

// ============================================================================
// 4. Public Host API Implementations
// ============================================================================

void sym_pp_cleanup_all() noexcept {
    sym_cleanup_all();
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool sym_pp_parse_rocm_env_value(const char* v) noexcept {
    if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-pp] FATAL: invalid HERD_ROCM_SYM_PP='%s' (expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

bool sym_pp_enabled_by_env() noexcept {
    static const bool on = sym_pp_parse_rocm_env_value(std::getenv("HERD_ROCM_SYM_PP"));
    return on;
}

bool sym_ep2_enabled_by_env() noexcept { return false; }
bool sym_split_lmhead_enabled_by_env() noexcept { return false; }
bool sym_pp_gpu0_draft_enabled_by_env() noexcept { return false; }
#else
bool sym_pp_enabled_by_env() noexcept {
    const char* v = std::getenv("HERD_MUSA_SYM_PP");
    return !(v && v[0] == '0');
}

bool sym_ep2_enabled_by_env() noexcept {
    const char* v = std::getenv("HERD_MUSA_SYM_EP2");
    return v && v[0] == '1';
}

bool sym_split_lmhead_enabled_by_env() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_SPLIT_LMHEAD");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool sym_pp_gpu0_draft_enabled_by_env() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_B2_GPU0_DRAFT");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_B2_GPU0_DRAFT='%s' (expected unset, 0, or 1)\n", v);
        std::abort();
    }();
    return enabled;
}
#endif

int sym_tiktok_burst() noexcept {
    const char* v = std::getenv("HERD_MUSA_SYM_TIKTOK_BURST");
    if (!v || !*v) return 64;
    const int n = std::atoi(v);
    return (n < 0) ? 0 : n;
}

bool sym_pp_is_ready() noexcept {
    return sym_rt().ready.load(std::memory_order_acquire);
}

bool sym_ep2_is_ready() noexcept {
    return sym_rt().ep2_ready.load(std::memory_order_acquire);
}

bool sym_pp_init_runtime(bool with_ep2) noexcept {
    auto& rt = sym_rt();
    if (rt.ready.load(std::memory_order_acquire)) {
#if defined(__MUSA_BUILD__)
        if (with_ep2 && !rt.ep2_ready.load(std::memory_order_acquire)) {
            return allocate_ep2_resources(rt);
        }
#else
        (void)with_ep2;
#endif
        return true;
    }
    if (rt.init_attempted.exchange(true, std::memory_order_acq_rel)) {
#if defined(__MUSA_BUILD__)
        if (with_ep2 && rt.ready.load(std::memory_order_acquire)) return allocate_ep2_resources(rt);
#else
        (void)with_ep2;
#endif
        return rt.ready.load(std::memory_order_acquire);
    }
    if (!sym_pp_enabled_by_env()) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        (void)cudaGetLastError();
        return false;
    }

#if defined(__MUSA_BUILD__)
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, 0, 1);
    cudaDeviceCanAccessPeer(&can10, 1, 0);
    if (!can01 || !can10) {
        std::fprintf(stderr, "[herd-sym-pp] BAR2 P2P unavailable (0->1=%d, 1->0=%d)\n", can01, can10);
        cudaSetDevice(prev_dev);
        return false;
    }

    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        cudaFree(nullptr);
        cudaError_t err = cudaDeviceEnablePeerAccess(1 - d, 0);
        if (err == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            err = cudaSuccess;
        }
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[herd-sym-pp] EnablePeerAccess dev=%d failed: %s\n", d, cudaGetErrorString(err));
            (void)cudaGetLastError();
            cudaSetDevice(prev_dev);
            return false;
        }
    }
#else
    (void)with_ep2;
    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        cudaFree(nullptr);
    }
#endif

    rt.pp_inbox_bytes = size_t(kSymPpMaxRows) * 4u * 2048u * sizeof(float); // 1 MiB/slot
    rt.pp_tap_inbox_bytes = size_t(8) * 8u * 2048u * sizeof(float); // 512 KiB/slot (up to 8 rows x 8 GPU0 taps)
    rt.pp_hn_inbox_bytes = size_t(8) * 4u * 2048u * sizeof(float); // 256 KiB/slot (up to 8 rows)

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // canPeer=0 RX 6800: allocate 2-slot forward/reverse payload & 64B-strided flag mailboxes in
    // Coherent-Host memory (Portable | Mapped | Coherent) visible to both GPUs without P2P BAR2.
    cudaSetDevice(0);
    const size_t flag_bytes = size_t(kSymPpSlots) * size_t(kSymPpFlagStride) * sizeof(uint32_t);
    auto fail_hip_init = [&]() noexcept -> bool {
        rt.ready.store(true, std::memory_order_release);
        sym_cleanup_all();
        cudaSetDevice(prev_dev);
        return false;
    };
    for (int s = 0; s < kSymPpSlots; ++s) {
        void* d_in1 = nullptr;
        void* d_hn0 = nullptr;
        if (!sym_pp_alloc_coherent_host(&rt.pp_inbox1_h[s], &d_in1, rt.pp_inbox_bytes) ||
            !sym_pp_alloc_coherent_host(&rt.pp_hn_inbox0_h[s], &d_hn0, rt.pp_hn_inbox_bytes)) {
            return fail_hip_init();
        }
        rt.pp_inbox1[s] = static_cast<uint8_t*>(d_in1);
        rt.pp_hn_inbox0[s] = static_cast<uint8_t*>(d_hn0);
    }
    void* d_f1 = nullptr;
    void* d_f0 = nullptr;
    if (!sym_pp_alloc_coherent_host(&rt.pp_flag1_h, &d_f1, flag_bytes) ||
        !sym_pp_alloc_coherent_host(&rt.pp_hn_flag0_h, &d_f0, flag_bytes)) {
        return fail_hip_init();
    }
    rt.pp_flag1 = static_cast<uint32_t*>(d_f1);
    rt.pp_hn_flag0 = static_cast<uint32_t*>(d_f0);
#endif

    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        if (cudaStreamCreateWithFlags(&rt.dma_st[d], cudaStreamNonBlocking) != cudaSuccess) {
            (void)cudaGetLastError();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return fail_hip_init();
#else
            cudaSetDevice(prev_dev); return false;
#endif
        }
        for (int s = 0; s < kSymPpSlots; ++s) {
            if (cudaEventCreateWithFlags(&rt.ev_ready[d][s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&rt.ev_dma_done[d][s], cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                return fail_hip_init();
#else
                cudaSetDevice(prev_dev); return false;
#endif
            }
        }
        for (int s = 0; s < kSymPpHostAtSlots; ++s) {
            if (cudaEventCreateWithFlags(&rt.ev_h2d_done[d][s], cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                return fail_hip_init();
#else
                cudaSetDevice(prev_dev); return false;
#endif
            }
        }
        if (d == 0) {
            if (cudaMalloc(&rt.pp_seq_tx0, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&rt.pp_hn_seq_rx0, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess) {
                (void)cudaGetLastError();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                return fail_hip_init();
#else
                cudaSetDevice(prev_dev); return false;
#endif
            }
            cudaMemset(rt.pp_seq_tx0, 0, kSymPpSlots * sizeof(uint32_t));
            cudaMemset(rt.pp_hn_seq_rx0, 0, kSymPpSlots * sizeof(uint32_t));
#if defined(__MUSA_BUILD__)
            for (int s = 0; s < kSymPpSlots; ++s) {
                if (cudaMalloc(&rt.pp_hn_inbox0[s], rt.pp_hn_inbox_bytes) != cudaSuccess) {
                    (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
                }
            }
            if (cudaMalloc(&rt.pp_hn_flag0, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess) {
                (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
            }
            cudaMemset(rt.pp_hn_flag0, 0, kSymPpSlots * sizeof(uint32_t));
#endif
        } else {
            if (cudaMalloc(&rt.pp_seq_rx1, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&rt.pp_hn_seq_tx1, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess) {
                (void)cudaGetLastError();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                return fail_hip_init();
#else
                cudaSetDevice(prev_dev); return false;
#endif
            }
            cudaMemset(rt.pp_seq_rx1, 0, kSymPpSlots * sizeof(uint32_t));
            cudaMemset(rt.pp_hn_seq_tx1, 0, kSymPpSlots * sizeof(uint32_t));
#if defined(__MUSA_BUILD__)
            for (int s = 0; s < kSymPpSlots; ++s) {
                if (cudaMalloc(&rt.pp_inbox1[s], rt.pp_inbox_bytes) != cudaSuccess ||
                    cudaMalloc(&rt.pp_tap_inbox1[s], rt.pp_tap_inbox_bytes) != cudaSuccess) {
                    (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
                }
            }
            if (cudaMalloc(&rt.pp_flag1, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess) {
                (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
            }
            cudaMemset(rt.pp_flag1, 0, kSymPpSlots * sizeof(uint32_t));
#endif
            // Wave M4-E1: Pre-allocate dedicated 8-slot GPU1 draft picks outside stream capture!
            if (!rt.dr_picks_d || !rt.dr_picks_h) {
                constexpr int kDrCap = 8;
                constexpr size_t kDrBytes = size_t(kDrCap) * 16u;
                void* d_buf = nullptr;
                void* h_buf = nullptr;
                if (cudaMalloc(&d_buf, kDrBytes) == cudaSuccess && d_buf &&
                    cudaHostAlloc(&h_buf, kDrBytes, cudaHostAllocDefault) == cudaSuccess && h_buf) {
                    rt.dr_picks_d = d_buf;
                    rt.dr_picks_h = h_buf;
                    rt.dr_picks_cap = kDrCap;
                } else {
                    (void)cudaGetLastError();
                    if (h_buf) (void)cudaFreeHost(h_buf);
                    if (d_buf) (void)cudaFree(d_buf);
                }
            }
        }
    }

    cudaSetDevice(prev_dev);

    sym_ensure_cleanup_registered();

    rt.ready.store(true, std::memory_order_release);
#if defined(__MUSA_BUILD__)
    if (with_ep2) {
        if (!allocate_ep2_resources(rt)) {
            std::fprintf(stderr, "[herd-sym-pp] EP=2 resource init failed; continuing with pure PP Tik-Tok\n");
        }
    }
    std::fprintf(stderr,
                 "[herd-sym-pp] ACTIVE on 2x MTT S80: 2-Engine Direct DMA D2D + 2-slot Tik-Tok mailboxes "
                 "(burst=%d, sym_ep2=%s)\n",
                 sym_tiktok_burst(), rt.ep2_ready.load() ? "ON" : "OFF");
#else
    std::fprintf(stderr,
                 "[herd-sym-pp] ACTIVE on ROCm (canPeer=0 Coherent-Host 2-slot Tik-Tok mailboxes, burst=%d)\n",
                 sym_tiktok_burst());
#endif
    return true;
}

float* sym_pp_host_r(int slot, size_t min_floats) noexcept {
    auto& rt = sym_rt();
    slot &= 1;
    if (rt.h_r0[slot] && rt.h_r0_floats >= min_floats) return rt.h_r0[slot];
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 0) cudaSetDevice(0);
    const size_t want = std::max(min_floats, size_t(kSymPpMaxRows) * 4u * 2048u);
    for (int s = 0; s < kSymPpSlots; ++s) {
        if (rt.h_r0[s]) { cudaFreeHost(rt.h_r0[s]); rt.h_r0[s] = nullptr; }
        if (cudaMallocHost(&rt.h_r0[s], want * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (prev != 0) cudaSetDevice(prev);
            return nullptr;
        }
    }
    rt.h_r0_floats = want;
    if (prev != 0) cudaSetDevice(prev);
    return rt.h_r0[slot];
}

long long* sym_pp_host_at(int dev, int slot, size_t min_items) noexcept {
    auto& rt = sym_rt();
    dev = (dev != 0) ? 1 : 0;
    slot &= (kSymPpHostAtSlots - 1);
    if (rt.h_at[dev][slot] && rt.h_at_items[dev] >= min_items) return rt.h_at[dev][slot];
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != dev) cudaSetDevice(dev);
    const size_t want = std::max(min_items, size_t(kSymPpMaxRows) * 2u);
    for (int s = 0; s < kSymPpHostAtSlots; ++s) {
        if (rt.h_at[dev][s]) { cudaFreeHost(rt.h_at[dev][s]); rt.h_at[dev][s] = nullptr; }
        if (cudaMallocHost(&rt.h_at[dev][s], want * sizeof(long long)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (prev != dev) cudaSetDevice(prev);
            return nullptr;
        }
    }
    rt.h_at_items[dev] = want;
    if (prev != dev) cudaSetDevice(prev);
    return rt.h_at[dev][slot];
}

void sym_pp_wait_h2d_done(int dev, int slot) noexcept {
    auto& rt = sym_rt();
    dev = (dev != 0) ? 1 : 0;
    slot &= (kSymPpHostAtSlots - 1);
    if (!rt.h2d_armed[dev][slot]) return;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != dev) cudaSetDevice(dev);
    (void)cudaEventSynchronize(rt.ev_h2d_done[dev][slot]);
    (void)cudaGetLastError();
    rt.h2d_armed[dev][slot] = false;
    if (prev != dev) cudaSetDevice(prev);
}

void sym_pp_mark_h2d_done(int dev, int slot, void* st) noexcept {
    auto& rt = sym_rt();
    dev = (dev != 0) ? 1 : 0;
    slot &= (kSymPpHostAtSlots - 1);
    if (!rt.ev_h2d_done[dev][slot] || !st) return;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != dev) cudaSetDevice(dev);
    if (cudaEventRecord(rt.ev_h2d_done[dev][slot], static_cast<cudaStream_t>(st)) == cudaSuccess) {
        rt.h2d_armed[dev][slot] = true;
    } else {
        (void)cudaGetLastError();
    }
    if (prev != dev) cudaSetDevice(prev);
}

bool sym_pp_protect_r0(int prev_slot, void* st0) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !st0) return false;
    prev_slot &= 1;
    if (!rt.dma_armed[0][prev_slot]) return true;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 0) cudaSetDevice(0);
    const auto err = cudaStreamWaitEvent(static_cast<cudaStream_t>(st0), rt.ev_dma_done[0][prev_slot], 0);
    if (err != cudaSuccess) (void)cudaGetLastError();
    rt.dma_armed[0][prev_slot] = false;
    if (prev != 0) cudaSetDevice(prev);
    return err == cudaSuccess;
}

bool sym_pp_send_r_async(int slot, const float* r0, size_t bytes, void* st0,
                         float* host_pass_dst,
                         const float* extra_src0,
                         size_t extra_bytes) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !r0 || !st0 || bytes == 0 || bytes > rt.pp_inbox_bytes)
        return false;
    slot &= 1;
    if (extra_bytes > 0 && (!extra_src0 || extra_bytes > rt.pp_tap_inbox_bytes || !rt.pp_tap_inbox1[slot]))
        return false;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 0) cudaSetDevice(0);

    cudaStream_t cs0 = static_cast<cudaStream_t>(st0);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // canPeer=0 RX 6800: push payload + release 64B-strided coherent-host flag directly on cs0
    // (0 cross-GPU DeviceToDevice memcpy, 0 event fork stall).
    if ((bytes & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(r0) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(rt.pp_inbox1[slot]) & 15u) == 0u) {
        sym_pp_push_r_coherent_kernel<<<1, 256, 0, cs0>>>(
            reinterpret_cast<const float4*>(r0),
            reinterpret_cast<float4*>(rt.pp_inbox1[slot]),
            rt.pp_flag1,
            rt.pp_seq_tx0,
            slot,
            bytes >> 4);
    } else {
        if (cudaMemcpyAsync(rt.pp_inbox1_h[slot], r0, bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
            (void)cudaGetLastError();
            if (prev != 0) cudaSetDevice(prev);
            return false;
        }
        sym_pp_push_r_coherent_kernel<<<1, 256, 0, cs0>>>(
            reinterpret_cast<const float4*>(r0),
            reinterpret_cast<float4*>(rt.pp_inbox1[slot]),
            rt.pp_flag1,
            rt.pp_seq_tx0,
            slot,
            0u);
    }
    if (cudaGetLastError() != cudaSuccess) {
        if (prev != 0) cudaSetDevice(prev);
        return false;
    }
    if (host_pass_dst &&
        cudaMemcpyAsync(host_pass_dst, r0, bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
        (void)cudaGetLastError();
        if (prev != 0) cudaSetDevice(prev);
        return false;
    }
    if (cudaEventRecord(rt.ev_dma_done[0][slot], cs0) == cudaSuccess) {
        rt.dma_armed[0][slot] = true;
    } else {
        (void)cudaGetLastError();
    }
    if (prev != 0) cudaSetDevice(prev);
    return true;
#else
    cudaStream_t ds0 = rt.dma_st[0];

    // 1. Bump GPU-resident monotonic sequence number on GPU0 compute stream & fork event
    sym_bump_seq_kernel<<<1, 32, 0, cs0>>>(rt.pp_seq_tx0, slot);
    if (cudaEventRecord(rt.ev_ready[0][slot], cs0) != cudaSuccess) {
        (void)cudaGetLastError();
        if (prev != 0) cudaSetDevice(prev);
        return false;
    }

    // 2. Dedicated Copy Engine (dma_st[0]): wait same-device event -> Direct DMA D2D payload + optional
    //    cross-card DFlash-2 GPU0 tap staging (STRICTLY BEFORE 4B pp_flag1!) + 4B flag!
    //    If host_pass_dst is provided (unsnapshotted window t >= 5 for Engine::keep() replay),
    //    queue the async D2H AFTER waking GPU1 so it hides 100% behind GPU1 compute (0 us critical path!).
    if (cudaStreamWaitEvent(ds0, rt.ev_ready[0][slot], 0) != cudaSuccess ||
        cudaMemcpyAsync(rt.pp_inbox1[slot], r0, bytes, cudaMemcpyDeviceToDevice, ds0) != cudaSuccess ||
        (extra_src0 && extra_bytes > 0 &&
         cudaMemcpyAsync(rt.pp_tap_inbox1[slot], extra_src0, extra_bytes, cudaMemcpyDeviceToDevice, ds0) != cudaSuccess) ||
        cudaMemcpyAsync(rt.pp_flag1 + slot, rt.pp_seq_tx0 + slot, sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds0) != cudaSuccess ||
        (host_pass_dst && cudaMemcpyAsync(host_pass_dst, r0, bytes, cudaMemcpyDeviceToHost, ds0) != cudaSuccess) ||
        cudaEventRecord(rt.ev_dma_done[0][slot], ds0) != cudaSuccess) {
        (void)cudaGetLastError();
        if (prev != 0) cudaSetDevice(prev);
        return false;
    }
    rt.dma_armed[0][slot] = true;
    if (prev != 0) cudaSetDevice(prev);
    return true;
#endif
}

void sym_pp_wait_dma_done(int slot) noexcept {
    auto& rt = sym_rt();
    slot &= 1;
    if (!rt.dma_armed[0][slot]) return;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 0) cudaSetDevice(0);
    (void)cudaEventSynchronize(rt.ev_dma_done[0][slot]);
    (void)cudaGetLastError();
    rt.dma_armed[0][slot] = false;
    if (prev != 0) cudaSetDevice(prev);
}

bool sym_pp_recv_r_async(int slot, float* r1, size_t bytes, void* st1) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !r1 || !st1 || bytes == 0 || bytes > rt.pp_inbox_bytes)
        return false;
    slot &= 1;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 1) cudaSetDevice(1);

    cudaStream_t cs1 = static_cast<cudaStream_t>(st1);
    cudaError_t err = cudaSuccess;
    if ((bytes & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(r1) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(rt.pp_inbox1[slot]) & 15u) == 0u) {
        sym_wait_flag_and_copy_r_kernel<<<1, 256, 0, cs1>>>(
            rt.pp_flag1, rt.pp_seq_rx1, slot,
            reinterpret_cast<const float4*>(rt.pp_inbox1[slot]),
            reinterpret_cast<float4*>(r1),
            bytes >> 4);
        err = cudaGetLastError();
    } else {
        sym_wait_flag_backoff_kernel<<<1, 32, 0, cs1>>>(rt.pp_flag1, rt.pp_seq_rx1, slot);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        err = cudaMemcpyAsync(r1, rt.pp_inbox1_h[slot], bytes, cudaMemcpyHostToDevice, cs1);
#else
        err = cudaMemcpyAsync(r1, rt.pp_inbox1[slot], bytes, cudaMemcpyDeviceToDevice, cs1);
#endif
        if (err != cudaSuccess) (void)cudaGetLastError();
    }
    if (prev != 1) cudaSetDevice(prev);
    return err == cudaSuccess;
}

bool sym_pp_scatter_g0_taps_async(int slot, float* landing, int out_row_off, int rows,
                                  int n_taps, int g0_n_taps, const int* g0_slot_ids,
                                  int n_embd, void* st1) noexcept {
    if (g0_n_taps <= 0 || rows <= 0) return true;
    auto& rt = sym_rt();
    slot &= 1;
    if (!rt.ready.load(std::memory_order_acquire) || !landing || !g0_slot_ids || !st1 ||
        out_row_off < 0 || n_taps <= 0 || n_embd <= 0 || !rt.pp_tap_inbox1[slot]) {
        return false;
    }
    const size_t total_bytes = size_t(rows) * size_t(g0_n_taps) * size_t(n_embd) * sizeof(float);
    if (total_bytes > rt.pp_tap_inbox_bytes) return false;
    for (int k = 0; k < g0_n_taps; ++k) {
        if (g0_slot_ids[k] < 0 || g0_slot_ids[k] >= n_taps) return false;
    }

    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 1) cudaSetDevice(1);

    cudaStream_t cs1 = static_cast<cudaStream_t>(st1);
    const size_t row_bytes = size_t(n_embd) * sizeof(float);
    const size_t spitch = size_t(g0_n_taps) * row_bytes;
    const size_t dpitch = size_t(n_taps) * row_bytes;
    cudaError_t err = cudaSuccess;
    for (int k = 0; k < g0_n_taps; ++k) {
        const float* src = rt.pp_tap_inbox1[slot] + size_t(k) * size_t(n_embd);
        float* dst = landing + (size_t(out_row_off) * size_t(n_taps) + size_t(g0_slot_ids[k])) * size_t(n_embd);
        err = cudaMemcpy2DAsync(dst, dpitch, src, spitch, row_bytes, size_t(rows),
                                cudaMemcpyDeviceToDevice, cs1);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            break;
        }
    }
    if (prev != 1) cudaSetDevice(prev);
    return err == cudaSuccess;
}

bool sym_pp_protect_hn1(int prev_slot, void* st1) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !st1) return false;
    prev_slot &= 1;
    if (!rt.dma_armed[1][prev_slot]) return true;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 1) cudaSetDevice(1);
    const auto err = cudaStreamWaitEvent(static_cast<cudaStream_t>(st1), rt.ev_dma_done[1][prev_slot], 0);
    if (err != cudaSuccess) (void)cudaGetLastError();
    rt.dma_armed[1][prev_slot] = false;
    if (prev != 1) cudaSetDevice(prev);
    return err == cudaSuccess;
}

bool sym_pp_send_hn_to_gpu0_async(int slot, const float* hn1, size_t bytes, void* st1) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !hn1 || !st1 || bytes == 0 || bytes > rt.pp_hn_inbox_bytes)
        return false;
    slot &= 1;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 1) cudaSetDevice(1);

    cudaStream_t cs1 = static_cast<cudaStream_t>(st1);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if ((bytes & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(hn1) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(rt.pp_hn_inbox0[slot]) & 15u) == 0u) {
        sym_pp_push_r_coherent_kernel<<<1, 256, 0, cs1>>>(
            reinterpret_cast<const float4*>(hn1),
            reinterpret_cast<float4*>(rt.pp_hn_inbox0[slot]),
            rt.pp_hn_flag0,
            rt.pp_hn_seq_tx1,
            slot,
            bytes >> 4);
    } else {
        if (cudaMemcpyAsync(rt.pp_hn_inbox0_h[slot], hn1, bytes, cudaMemcpyDeviceToHost, cs1) != cudaSuccess) {
            (void)cudaGetLastError();
            if (prev != 1) cudaSetDevice(prev);
            return false;
        }
        sym_pp_push_r_coherent_kernel<<<1, 256, 0, cs1>>>(
            reinterpret_cast<const float4*>(hn1),
            reinterpret_cast<float4*>(rt.pp_hn_inbox0[slot]),
            rt.pp_hn_flag0,
            rt.pp_hn_seq_tx1,
            slot,
            0u);
    }
    if (cudaGetLastError() != cudaSuccess) {
        if (prev != 1) cudaSetDevice(prev);
        return false;
    }
    if (cudaEventRecord(rt.ev_dma_done[1][slot], cs1) == cudaSuccess) {
        rt.dma_armed[1][slot] = true;
    } else {
        (void)cudaGetLastError();
    }
    if (prev != 1) cudaSetDevice(prev);
    return true;
#else
    cudaStream_t ds1 = rt.dma_st[1];

    // 1. Bump GPU1 monotonic sequence number & record same-device fork event
    sym_bump_seq_kernel<<<1, 32, 0, cs1>>>(rt.pp_hn_seq_tx1, slot);
    if (cudaEventRecord(rt.ev_ready[1][slot], cs1) != cudaSuccess) {
        (void)cudaGetLastError();
        if (prev != 1) cudaSetDevice(prev);
        return false;
    }

    // 2. Dedicated GPU1 Copy Engine (dma_st[1]): Direct DMA D2D payload -> GPU0 inbox + 4B flag!
    if (cudaStreamWaitEvent(ds1, rt.ev_ready[1][slot], 0) != cudaSuccess ||
        cudaMemcpyAsync(rt.pp_hn_inbox0[slot], hn1, bytes, cudaMemcpyDeviceToDevice, ds1) != cudaSuccess ||
        cudaMemcpyAsync(rt.pp_hn_flag0 + slot, rt.pp_hn_seq_tx1 + slot, sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds1) != cudaSuccess ||
        cudaEventRecord(rt.ev_dma_done[1][slot], ds1) != cudaSuccess) {
        (void)cudaGetLastError();
        if (prev != 1) cudaSetDevice(prev);
        return false;
    }
    rt.dma_armed[1][slot] = true;
    if (prev != 1) cudaSetDevice(prev);
    return true;
#endif
}

void sym_pp_wait_hn_dma_done(int slot) noexcept {
    auto& rt = sym_rt();
    slot &= 1;
    if (!rt.dma_armed[1][slot]) return;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 1) cudaSetDevice(1);
    (void)cudaEventSynchronize(rt.ev_dma_done[1][slot]);
    (void)cudaGetLastError();
    rt.dma_armed[1][slot] = false;
    if (prev != 1) cudaSetDevice(prev);
}

bool sym_pp_recv_hn_on_gpu0_async(int slot, float* hn0, size_t bytes, void* st0) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !hn0 || !st0 || bytes == 0 || bytes > rt.pp_hn_inbox_bytes)
        return false;
    slot &= 1;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 0) cudaSetDevice(0);

    cudaStream_t cs0 = static_cast<cudaStream_t>(st0);
    cudaError_t err = cudaSuccess;
    if ((bytes & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(hn0) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(rt.pp_hn_inbox0[slot]) & 15u) == 0u) {
        sym_wait_flag_and_copy_r_kernel<<<1, 256, 0, cs0>>>(
            rt.pp_hn_flag0, rt.pp_hn_seq_rx0, slot,
            reinterpret_cast<const float4*>(rt.pp_hn_inbox0[slot]),
            reinterpret_cast<float4*>(hn0),
            bytes >> 4);
        err = cudaGetLastError();
    } else {
        sym_wait_flag_backoff_kernel<<<1, 32, 0, cs0>>>(rt.pp_hn_flag0, rt.pp_hn_seq_rx0, slot);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        err = cudaMemcpyAsync(hn0, rt.pp_hn_inbox0_h[slot], bytes, cudaMemcpyHostToDevice, cs0);
#else
        err = cudaMemcpyAsync(hn0, rt.pp_hn_inbox0[slot], bytes, cudaMemcpyDeviceToDevice, cs0);
#endif
        if (err != cudaSuccess) (void)cudaGetLastError();
    }
    if (prev != 0) cudaSetDevice(prev);
    return err == cudaSuccess;
}

bool sym_pp_copy_r_direct_d2d(const float* r0, void* st0, float* r1, void* st1, size_t bytes) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !r0 || !r1 || !st0 || !st1 || bytes == 0) return false;
    int prev = 0;
    cudaGetDevice(&prev);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // canPeer=0 RX 6800: bounce through pinned/coherent host staging (zero cross-GPU DeviceToDevice memcpy!).
    if (!rt.pp_direct_stage_h || rt.pp_direct_stage_bytes < bytes) {
        if (rt.pp_direct_stage_h) {
            (void)hipHostFree(rt.pp_direct_stage_h);
            rt.pp_direct_stage_h = nullptr;
            rt.pp_direct_stage_bytes = 0;
        }
        void* h_buf = nullptr;
        if (hipHostMalloc(&h_buf, bytes, hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess || !h_buf) {
            (void)hipGetLastError();
            cudaSetDevice(prev);
            return false;
        }
        rt.pp_direct_stage_h = h_buf;
        rt.pp_direct_stage_bytes = bytes;
    }
    cudaSetDevice(0);
    if (cudaMemcpyAsync(rt.pp_direct_stage_h, r0, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(st0)) != cudaSuccess ||
        cudaStreamSynchronize(static_cast<cudaStream_t>(st0)) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev);
        return false;
    }
    cudaSetDevice(1);
    const auto err1 = cudaMemcpyAsync(r1, rt.pp_direct_stage_h, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(st1));
    if (err1 != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev);
        return false;
    }
    cudaSetDevice(prev);
    return true;
#else
    cudaSetDevice(0);
    // Single-stream / prefill handoff: Direct DMA D2D from GPU0 r0 -> GPU1 r1 (bypasses host pinned staging!)
    const auto err = cudaMemcpyAsync(r1, r0, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(st0));
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev);
        return false;
    }
    const auto serr = cudaStreamSynchronize(static_cast<cudaStream_t>(st0));
    if (serr != cudaSuccess) (void)cudaGetLastError();
    cudaSetDevice(prev);
    return serr == cudaSuccess;
#endif
}

#if defined(__MUSA_BUILD__)
bool sym_ep2_register(const SymEp2Context& ctx_in,
                      const void* const* h_slots0, size_t entries0,
                      const void* const* h_slots1, size_t entries1) noexcept {
    if (!sym_pp_init_runtime(/*with_ep2=*/true) || !sym_ep2_is_ready()) return false;
    if (!ctx_in.engine0 || !ctx_in.engine1 || !h_slots0 || !h_slots1 || entries0 == 0 || entries1 == 0) return false;

    int prev = 0;
    cudaGetDevice(&prev);
    void** d_s0 = nullptr;
    void** d_s1 = nullptr;

    cudaSetDevice(0);
    if (cudaMalloc(&d_s0, entries0 * sizeof(void*)) != cudaSuccess ||
        MusaWeightUpload::copy_pinned(d_s0, h_slots0, entries0 * sizeof(void*)) != cudaSuccess) {
        (void)cudaGetLastError();
        if (d_s0) cudaFree(d_s0);
        cudaSetDevice(prev);
        return false;
    }
    cudaSetDevice(1);
    if (cudaMalloc(&d_s1, entries1 * sizeof(void*)) != cudaSuccess ||
        MusaWeightUpload::copy_pinned(d_s1, h_slots1, entries1 * sizeof(void*)) != cudaSuccess) {
        (void)cudaGetLastError();
        if (d_s1) cudaFree(d_s1);
        cudaSetDevice(0);
        cudaFree(d_s0);
        cudaSetDevice(prev);
        return false;
    }
    cudaSetDevice(prev);

    SymEp2Context ctx = ctx_in;
    ctx.d_slots[0] = d_s0;
    ctx.d_slots[1] = d_s1;

    auto& reg = sym_ep2_reg();
    reg.acq();
    const int n = reg.count.load(std::memory_order_relaxed);
    if (n < SymEp2Registry::kMax) {
        reg.entries[n] = ctx;
        reg.count.store(n + 1, std::memory_order_release);
    }
    reg.rel();
    return true;
}

const SymEp2Context* sym_ep2_lookup(const void* engine_key, int il, int* out_owner_dev) noexcept {
    if (!sym_ep2_is_ready()) return nullptr;
    return sym_ep2_reg().find(engine_key, il, out_owner_dev);
}

void sym_ep2_sync_peer(int peer_dev) noexcept {
    auto& rt = sym_rt();
    if (!rt.ep2_ready.load(std::memory_order_acquire)) return;
    peer_dev = (peer_dev != 0) ? 1 : 0;
    if (!rt.ep_peer_st[peer_dev]) return;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != peer_dev) cudaSetDevice(peer_dev);
    (void)cudaStreamSynchronize(rt.ep_peer_st[peer_dev]);
    (void)cudaGetLastError();
    if (prev != peer_dev) cudaSetDevice(prev);
}

bool sym_ep2_moe_decode(const SymEp2Context& ctx, int owner_dev, int layer_idx,
                        const float* rl_owner, const float* xn_owner,
                        float* h_owner, float* d_owner, float* fo_owner,
                        void* x_scratch_owner, size_t x_scratch_bytes,
                        void* h_scratch_owner, size_t h_scratch_bytes,
                        int rows, int n_used_total, float clamp_limit,
                        void* st_owner) noexcept {
    auto& rt = sym_rt();
    if (!rt.ep2_ready.load(std::memory_order_acquire) || (owner_dev != 0 && owner_dev != 1)) return false;
    if (!rl_owner || !xn_owner || !h_owner || !d_owner || !fo_owner || !st_owner) return false;
    if (rows < 1 || rows > 31 || (n_used_total & 1) != 0 || n_used_total > 2 * kSymEpMaxUsedHalf) return false;

    const int peer_dev = 1 - owner_dev;
    const int k_half = n_used_total / 2;
    const ImmaU4ExpertLayer info_own = make_sym_layer_info(ctx, owner_dev == 0 ? ctx.engine0 : ctx.engine1);
    const ImmaU4ExpertLayer info_peer = make_sym_layer_info(ctx, peer_dev == 0 ? ctx.engine0 : ctx.engine1);
    const void* const* slots_own = ctx.d_slots[owner_dev] + size_t(layer_idx) * size_t(ctx.n_expert_half);
    const void* const* slots_peer = ctx.d_slots[peer_dev] + size_t(layer_idx) * size_t(ctx.n_expert_half);

    cudaStream_t st_own = static_cast<cudaStream_t>(st_owner);
    cudaStream_t st_peer = rt.ep_peer_st[peer_dev];
    const size_t wrb = sym_int8_wire_row_bytes(ctx.n_embd);

    int prev_dev = owner_dev;
    cudaGetDevice(&prev_dev);

    // Single-token (G1) or small decode: BAR2 1-CTA Per64-INT8 Posted Write (6.4 us one-way!)
    // + Compute-First overlap (owner computes local 4 experts while peer computes remote 4 experts!)
    // + Late-WaitFlag with clock64() 8-cycle backoff -> zero single-stream idle!
    const int slot = 0;
    cudaSetDevice(owner_dev);
    sym_ep2_route_kernel<<<rows, 256, 0, st_own>>>(
        rl_owner, rt.ep_loc_ids[owner_dev], rt.ep_loc_wts[owner_dev],
        rt.ep_in_ids[peer_dev][slot], rt.ep_in_wts[peer_dev][slot],
        rows, ctx.n_expert_total, ctx.n_expert_half, owner_dev, k_half);
    sym_bar2_push_int8_kernel<<<rows, 256, 0, st_own>>>(
        xn_owner, rt.ep_in_buf[peer_dev][slot], rt.ep_cta_cnt[owner_dev],
        rt.ep_seq_tx[owner_dev], rt.ep_flag[peer_dev], rows, ctx.n_embd, wrb, slot);

    // Peer GPU runs its 4 experts concurrently and BAR2-pushes compressed partial sum back to owner!
    cudaSetDevice(peer_dev);
    sym_wait_flag_backoff_kernel<<<1, 32, 0, st_peer>>>(rt.ep_flag[peer_dev], rt.ep_seq_rx[peer_dev], slot);
    sym_unpack_int8_kernel<false><<<rows, 256, 0, st_peer>>>(
        rt.ep_in_buf[peer_dev][slot], rt.ep_x_fp32[peer_dev], rows, ctx.n_embd, wrb);
    imma_u4_moe_decode(info_peer, slots_peer, rt.ep_in_ids[peer_dev][slot], rt.ep_x_fp32[peer_dev],
                       rt.ep_h_buf[peer_dev], rt.ep_d_buf[peer_dev],
                       rt.ep_sc_a[peer_dev], size_t(12) << 20, rt.ep_sc_b[peer_dev], size_t(12) << 20,
                       rows, k_half, clamp_limit, st_peer);
    sym_ep2_weighted_sum_kernel<false><<<dim3((ctx.n_embd + 255) / 256, rows), 256, 0, st_peer>>>(
        rt.ep_d_buf[peer_dev], rt.ep_in_wts[peer_dev][slot], rt.ep_y_fp32[peer_dev], ctx.n_embd, k_half, rows);
    sym_bar2_push_int8_kernel<<<rows, 256, 0, st_peer>>>(
        rt.ep_y_fp32[peer_dev], rt.ep_in_buf[owner_dev][slot], rt.ep_cta_cnt[peer_dev],
        rt.ep_seq_tx[peer_dev], rt.ep_flag[owner_dev], rows, ctx.n_embd, wrb, slot);

    // Owner GPU computes its 4 local experts concurrently, then Late-Waits peer partial sum!
    cudaSetDevice(owner_dev);
    imma_u4_moe_decode(info_own, slots_own, rt.ep_loc_ids[owner_dev], xn_owner, h_owner, d_owner,
                       x_scratch_owner, x_scratch_bytes, h_scratch_owner, h_scratch_bytes,
                       rows, k_half, clamp_limit, st_own);
    sym_ep2_weighted_sum_kernel<true><<<dim3((ctx.n_embd + 255) / 256, rows), 256, 0, st_own>>>(
        d_owner, rt.ep_loc_wts[owner_dev], fo_owner, ctx.n_embd, k_half, rows);
    sym_wait_flag_backoff_kernel<<<1, 32, 0, st_own>>>(rt.ep_flag[owner_dev], rt.ep_seq_rx[owner_dev], slot);
    sym_unpack_int8_kernel<true><<<rows, 256, 0, st_own>>>(
        rt.ep_in_buf[owner_dev][slot], fo_owner, rows, ctx.n_embd, wrb);

    if (prev_dev != owner_dev) cudaSetDevice(prev_dev);
    return true;
}

bool sym_ep2_moe_prefill(const SymEp2Context& ctx, int owner_dev, int layer_idx,
                         const float* rl_owner, const float* xn_owner,
                         float* hx_owner, float* dx_owner, float* fo_owner,
                         void* mq_owner, size_t mq_bytes,
                         void* mq2_owner, size_t mq2_bytes,
                         int32_t* tab_owner, size_t tab_ints,
                         int rows, int n_used_total, float clamp_limit,
                         void* st_owner) noexcept {
    auto& rt = sym_rt();
    if (!rt.ep2_ready.load(std::memory_order_acquire) || (owner_dev != 0 && owner_dev != 1)) return false;
    if (!rl_owner || !xn_owner || !hx_owner || !dx_owner || !fo_owner || !st_owner) return false;
    if (rows < 1 || rows > kSymEpMaxRows || (n_used_total & 1) != 0 || n_used_total > 2 * kSymEpMaxUsedHalf)
        return false;

    const int peer_dev = 1 - owner_dev;
    const int k_half = n_used_total / 2;
    const ImmaU4ExpertLayer info_own = make_sym_layer_info(ctx, owner_dev == 0 ? ctx.engine0 : ctx.engine1);
    const ImmaU4ExpertLayer info_peer = make_sym_layer_info(ctx, peer_dev == 0 ? ctx.engine0 : ctx.engine1);
    const void* const* slots_own = ctx.d_slots[owner_dev] + size_t(layer_idx) * size_t(ctx.n_expert_half);
    const void* const* slots_peer = ctx.d_slots[peer_dev] + size_t(layer_idx) * size_t(ctx.n_expert_half);

    cudaStream_t st_own = static_cast<cudaStream_t>(st_owner);
    cudaStream_t st_peer = rt.ep_peer_st[peer_dev];
    cudaStream_t ds_own = rt.dma_st[owner_dev];
    cudaStream_t ds_peer = rt.dma_st[peer_dev];
    const size_t wrb = sym_int8_wire_row_bytes(ctx.n_embd);

    int prev_dev = owner_dev;
    cudaGetDevice(&prev_dev);

    // Split large prefill (rows >= 64) into Tik & Tok micro-batches using 2-Engine Direct DMA D2D
    // for 87.8% concurrent overlap between Copy Engine transfer and SM IMMA compute!
    const int n_chunks = (rows >= 64) ? 2 : 1;
    const int m0 = (n_chunks == 2) ? (rows / 2) : rows;
    const int m1 = rows - m0;
    const int r_off[2] = {0, m0};
    const int r_cnt[2] = {m0, m1};

    // Route & push Tik via Direct DMA D2D (or BAR2 if tiny)
    auto push_chunk_from_owner = [&](int s) {
        const int mc = r_cnt[s];
        const int ro = r_off[s];
        const size_t id_off = size_t(ro) * size_t(k_half);
        cudaSetDevice(owner_dev);
        sym_ep2_route_kernel<<<mc, 256, 0, st_own>>>(
            rl_owner + size_t(ro) * size_t(ctx.n_expert_total),
            rt.ep_loc_ids[owner_dev] + id_off, rt.ep_loc_wts[owner_dev] + id_off,
            rt.ep_in_ids[peer_dev][s], rt.ep_in_wts[peer_dev][s],
            mc, ctx.n_expert_total, ctx.n_expert_half, owner_dev, k_half);
        const size_t raw_bytes = size_t(mc) * size_t(ctx.n_embd) * sizeof(float);
        if (raw_bytes >= 16384u && raw_bytes <= rt.ep_mailbox_bytes) {
            // 2-Engine Direct DMA D2D Tell-Not-Ask (zero SM contention!)
            sym_bump_seq_kernel<<<1, 32, 0, st_own>>>(rt.ep_seq_tx[owner_dev], s);
            cudaEventRecord(rt.ep_ev_send[owner_dev][s], st_own);
            cudaStreamWaitEvent(ds_own, rt.ep_ev_send[owner_dev][s], 0);
            cudaMemcpyAsync(rt.ep_in_buf[peer_dev][s], xn_owner + size_t(ro) * size_t(ctx.n_embd),
                            raw_bytes, cudaMemcpyDeviceToDevice, ds_own);
            cudaMemcpyAsync(rt.ep_flag[peer_dev] + s, rt.ep_seq_tx[owner_dev] + s,
                            sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds_own);
        } else {
            sym_bar2_push_int8_kernel<<<mc, 256, 0, st_own>>>(
                xn_owner + size_t(ro) * size_t(ctx.n_embd), rt.ep_in_buf[peer_dev][s],
                rt.ep_cta_cnt[owner_dev], rt.ep_seq_tx[owner_dev], rt.ep_flag[peer_dev],
                mc, ctx.n_embd, wrb, s);
        }
    };

    push_chunk_from_owner(0);

    // Queue peer GPU for all chunks (Compute-First + Direct DMA D2D return!)
    cudaSetDevice(peer_dev);
    for (int s = 0; s < n_chunks; ++s) {
        const int mc = r_cnt[s];
        const size_t raw_bytes = size_t(mc) * size_t(ctx.n_embd) * sizeof(float);
        const bool use_dma = (raw_bytes >= 16384u && raw_bytes <= rt.ep_mailbox_bytes);
        sym_wait_flag_backoff_kernel<<<1, 32, 0, st_peer>>>(rt.ep_flag[peer_dev], rt.ep_seq_rx[peer_dev], s);
        const float* x_in_peer = nullptr;
        if (use_dma) {
            x_in_peer = reinterpret_cast<const float*>(rt.ep_in_buf[peer_dev][s]);
        } else {
            sym_unpack_int8_kernel<false><<<mc, 256, 0, st_peer>>>(
                rt.ep_in_buf[peer_dev][s], rt.ep_x_fp32[peer_dev], mc, ctx.n_embd, wrb);
            x_in_peer = rt.ep_x_fp32[peer_dev];
        }
        imma_u4_moe_prefill(info_peer, slots_peer, rt.ep_in_ids[peer_dev][s], x_in_peer,
                            rt.ep_h_buf[peer_dev], rt.ep_d_buf[peer_dev],
                            rt.ep_sc_a[peer_dev], size_t(12) << 20, rt.ep_sc_b[peer_dev], size_t(12) << 20,
                            rt.ep_tab[peer_dev], rt.ep_tab_ints, mc, k_half, clamp_limit, st_peer);
        float* y_peer_slot = rt.ep_y_fp32[peer_dev] + size_t(s) * size_t(kSymEpMaxRows) * 2048u;
        sym_ep2_weighted_sum_kernel<false><<<dim3((ctx.n_embd + 255) / 256, mc), 256, 0, st_peer>>>(
            rt.ep_d_buf[peer_dev], rt.ep_in_wts[peer_dev][s], y_peer_slot, ctx.n_embd, k_half, mc);
        if (use_dma) {
            sym_bump_seq_kernel<<<1, 32, 0, st_peer>>>(rt.ep_seq_tx[peer_dev], s);
            cudaEventRecord(rt.ep_ev_send[peer_dev][s], st_peer);
            cudaStreamWaitEvent(ds_peer, rt.ep_ev_send[peer_dev][s], 0);
            cudaMemcpyAsync(rt.ep_in_buf[owner_dev][s], y_peer_slot,
                            raw_bytes, cudaMemcpyDeviceToDevice, ds_peer);
            cudaMemcpyAsync(rt.ep_flag[owner_dev] + s, rt.ep_seq_tx[peer_dev] + s,
                            sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds_peer);
        } else {
            sym_bar2_push_int8_kernel<<<mc, 256, 0, st_peer>>>(
                y_peer_slot, rt.ep_in_buf[owner_dev][s], rt.ep_cta_cnt[peer_dev],
                rt.ep_seq_tx[peer_dev], rt.ep_flag[owner_dev], mc, ctx.n_embd, wrb, s);
        }
    }

    // Owner GPU computes Tik -> pushes Tok -> computes Tok -> Late-Waits both!
    cudaSetDevice(owner_dev);
    imma_u4_moe_prefill(info_own, slots_own, rt.ep_loc_ids[owner_dev], xn_owner, hx_owner, dx_owner,
                        mq_owner, mq_bytes, mq2_owner, mq2_bytes, tab_owner, tab_ints,
                        m0, k_half, clamp_limit, st_own);
    sym_ep2_weighted_sum_kernel<true><<<dim3((ctx.n_embd + 255) / 256, m0), 256, 0, st_own>>>(
        dx_owner, rt.ep_loc_wts[owner_dev], fo_owner, ctx.n_embd, k_half, m0);

    if (n_chunks == 2) {
        push_chunk_from_owner(1);
        const size_t id_off = size_t(m0) * size_t(k_half);
        imma_u4_moe_prefill(info_own, slots_own, rt.ep_loc_ids[owner_dev] + id_off,
                            xn_owner + size_t(m0) * size_t(ctx.n_embd), hx_owner, dx_owner,
                            mq_owner, mq_bytes, mq2_owner, mq2_bytes, tab_owner, tab_ints,
                            m1, k_half, clamp_limit, st_own);
        sym_ep2_weighted_sum_kernel<true><<<dim3((ctx.n_embd + 255) / 256, m1), 256, 0, st_own>>>(
            dx_owner, rt.ep_loc_wts[owner_dev] + id_off, fo_owner + size_t(m0) * size_t(ctx.n_embd),
            ctx.n_embd, k_half, m1);
    }

    for (int s = 0; s < n_chunks; ++s) {
        const int mc = r_cnt[s];
        const int ro = r_off[s];
        const size_t raw_bytes = size_t(mc) * size_t(ctx.n_embd) * sizeof(float);
        const bool use_dma = (raw_bytes >= 16384u && raw_bytes <= rt.ep_mailbox_bytes);
        sym_wait_flag_backoff_kernel<<<1, 32, 0, st_own>>>(rt.ep_flag[owner_dev], rt.ep_seq_rx[owner_dev], s);
        if (use_dma) {
            const float* src_p = reinterpret_cast<const float*>(rt.ep_in_buf[owner_dev][s]);
            float* dst_p = fo_owner + size_t(ro) * size_t(ctx.n_embd);
            const size_t nf = size_t(mc) * size_t(ctx.n_embd);
            const unsigned n_blk = unsigned(((nf >> 2) + 255u) / 256u);
            sym_add_fp32_kernel<<<n_blk, 256, 0, st_own>>>(src_p, dst_p, nf);
        } else {
            sym_unpack_int8_kernel<true><<<mc, 256, 0, st_own>>>(
                rt.ep_in_buf[owner_dev][s], fo_owner + size_t(ro) * size_t(ctx.n_embd), mc, ctx.n_embd, wrb);
        }
    }

    if (prev_dev != owner_dev) cudaSetDevice(prev_dev);
    return true;
}

// ============================================================================
// Wave M1B (O-22): Single-Stream Dual-S80 Split U3 lm_head Implementation
// ============================================================================

bool sym_lmhead_split_ensure(const ImmaU4DenseMeta& w_gpu1) noexcept {
    if (!sym_split_lmhead_enabled_by_env() || !sym_pp_is_ready() || sym_ep2_is_ready()) return false;
    if (!w_gpu1.base || !w_gpu1.is_u3 || w_gpu1.n_in != 2048) return false;
    const int n_pad = (w_gpu1.n_out_padded > 0) ? w_gpu1.n_out_padded : w_gpu1.n_out;
    if (!imma_u3_eligible_shape(w_gpu1.n_in, n_pad) || n_pad < 128) return false;
    const int total_blocks = n_pad / 64;
    if (total_blocks < 2 || (total_blocks & 1) != 0) return false;

    auto& rt = sym_rt();
    if (rt.lm_ready && rt.lm_w1_key == w_gpu1.base && rt.lm_half_blocks == total_blocks / 2) {
        return true;
    }

    const int half_blocks = total_blocks / 2;
    const size_t w0_u4_bytes = size_t(half_blocks) * 12u * 256u * sizeof(uint4);
    const size_t w0_meta_bytes = size_t(half_blocks) * 256u * sizeof(uint2);
    const size_t w0_meta_off = imma_u4_align16(w0_u4_bytes);
    const size_t w0_total_bytes = imma_u4_align16(w0_meta_off + w0_meta_bytes);
    const size_t scratch0_need = imma_u4_align16(size_t(8) * size_t(half_blocks) * 12u + 4096u);

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // Allocate GPU0 half mirror + mailbox/scratch buffers (freed on GPU0 in sym_cleanup_all)
    cudaSetDevice(0);
    if (rt.lm_w0_buf) {
        cudaFree(rt.lm_w0_buf);
        rt.lm_w0_buf = nullptr;
    }
    if (cudaMalloc(&rt.lm_w0_buf, w0_total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev_dev);
        return false;
    }
    if (!rt.lm_cx_u32_0) {
        if (cudaMalloc(&rt.lm_cx_u32_0, 8u * 512u * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_cx_scales_0, 8u * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&rt.lm_flag0, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_seq_rx0, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_seq_tx0, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_partial0, 8u * sizeof(U3SplitPartial)) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaSetDevice(prev_dev);
            return false;
        }
        cudaMemset(rt.lm_flag0, 0, sizeof(uint32_t));
        cudaMemset(rt.lm_seq_rx0, 0, sizeof(uint32_t));
        cudaMemset(rt.lm_seq_tx0, 0, sizeof(uint32_t));
    }
    if (!rt.lm_scratch0 || rt.lm_scratch0_bytes < scratch0_need) {
        if (rt.lm_scratch0) {
            cudaFree(rt.lm_scratch0);
            rt.lm_scratch0 = nullptr;
            rt.lm_scratch0_bytes = 0;
        }
        if (cudaMalloc(&rt.lm_scratch0, scratch0_need) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaSetDevice(prev_dev);
            return false;
        }
        rt.lm_scratch0_bytes = scratch0_need;
    }

    // Allocate GPU1 partial inbox & flags (freed on GPU1 in sym_cleanup_all)
    cudaSetDevice(1);
    if (!rt.lm_flag1) {
        if (cudaMalloc(&rt.lm_flag1, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_seq_rx1, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_seq_tx1, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_partial1, 8u * sizeof(U3SplitPartial)) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaSetDevice(prev_dev);
            return false;
        }
        cudaMemset(rt.lm_flag1, 0, sizeof(uint32_t));
        cudaMemset(rt.lm_seq_rx1, 0, sizeof(uint32_t));
        cudaMemset(rt.lm_seq_tx1, 0, sizeof(uint32_t));
    }

    // Copy blocks [0, half_blocks) from GPU1 full U3 output.weight to GPU0 mirror via unified P2P D2D
    // (must use cudaMemcpyDeviceToDevice, NOT cudaMemcpyPeer, which maps to broken musaMemcpyPeer on MUSA 4.3!).
    // GPU1 retains its full 199 MiB weight untouched for multi-stream Tik-Tok / blk.40 draft / non-greedy!
    cudaSetDevice(0);
    const auto* src_base = static_cast<const uint8_t*>(w_gpu1.base);
    if (cudaMemcpy(rt.lm_w0_buf, src_base, w0_u4_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess ||
        cudaMemcpy(rt.lm_w0_buf + w0_meta_off, src_base + w_gpu1.scales_off, w0_meta_bytes,
                   cudaMemcpyDeviceToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev_dev);
        return false;
    }

    ImmaU4DenseMeta m0 = w_gpu1;
    m0.base = rt.lm_w0_buf;
    m0.n_out_padded = half_blocks * 64;
    m0.n_out = std::min(w_gpu1.n_out, m0.n_out_padded);
    m0.scales_off = w0_meta_off;
    m0.total_bytes = w0_total_bytes;
    rt.lm_w0_meta = m0;
    rt.lm_w1_key = w_gpu1.base;
    rt.lm_half_blocks = half_blocks;
    rt.lm_ready = true;

    cudaSetDevice(prev_dev);
    if (std::getenv("HERD_DEBUG") && std::strcmp(std::getenv("HERD_DEBUG"), "1") == 0) {
        std::fprintf(stderr, "[herd-sym-pp] O-22 split U3 lm_head armed: GPU0 half=%d blocks (%.1f MiB), GPU1 full=%d blocks\n",
                     half_blocks, double(w0_total_bytes) / (1024.0 * 1024.0), total_blocks);
    }
    return true;
}

bool sym_lmhead_launch_gpu0(int rows, int logical_n_out, float out_scale, void* st0,
                            int split_blocks_override) noexcept {
    auto& rt = sym_rt();
    // Pre-validate every precondition of imma_u3_lmhead_argmax_half_prequant BEFORE launching
    // sym_wait_flag_backoff_kernel so GPU0 can NEVER be left with an orphan wait kernel!
    if (!rt.lm_ready || !st0 || rows < 1 || rows > 8 || rt.lm_half_blocks < 1 || logical_n_out < 1 ||
        split_blocks_override < 0) return false;
    if (!rt.lm_w0_meta.base || !rt.lm_w0_meta.is_u3 || rt.lm_w0_meta.n_in != 2048 ||
        !rt.lm_cx_u32_0 || !rt.lm_cx_scales_0 || !rt.lm_partial0 || !rt.lm_partial1 ||
        !rt.lm_seq_tx0 || !rt.lm_flag1 || !rt.lm_scratch0) return false;
    const int use_half = (split_blocks_override > 0) ? split_blocks_override : rt.lm_half_blocks;
    const int total_use = (logical_n_out + 63) / 64;
    if (use_half < 1 || use_half > rt.lm_half_blocks || total_use <= use_half) return false;
    const int n_pad0 = (rt.lm_w0_meta.n_out_padded > 0) ? rt.lm_w0_meta.n_out_padded : rt.lm_w0_meta.n_out;
    if (use_half * 64 > n_pad0) return false;
    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(use_half) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(use_half) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(use_half) * sizeof(float));
    if (b_m + b_i + b_s > rt.lm_scratch0_bytes) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(0);
    cudaStream_t s0 = static_cast<cudaStream_t>(st0);

    sym_wait_flag_backoff_kernel<<<1u, 32u, 0, s0>>>(rt.lm_flag0, rt.lm_seq_rx0, 0);
    ImmaCompactX cx0{};
    cx0.x_u32 = rt.lm_cx_u32_0;
    cx0.x_scales = rt.lm_cx_scales_0;
    cx0.n_in = 2048;
    cx0.rows = rows;
    // Wave M3 (O-22c): Fused GPU0 partial argmax reduction + BAR2 push (cuts 1 kernel + 1 CsFence!)
    const bool ok = imma_u3_lmhead_argmax_half_prequant(
        rt.lm_w0_meta, cx0, rows, /*block_start=*/0, use_half, logical_n_out,
        rt.lm_partial0, rt.lm_scratch0, rt.lm_scratch0_bytes, st0, out_scale,
        rt.lm_partial1, rt.lm_seq_tx0, rt.lm_flag1);
    if (prev_dev != 0) cudaSetDevice(prev_dev);
    return ok;
}

bool sym_lmhead_run_gpu1(const ImmaU4DenseMeta& w_gpu1, const float* x_gpu1, int rows,
                         int logical_n_out, float out_scale, void* out_likeliest,
                         void* scratch, size_t scratch_bytes, void* st1,
                         int split_blocks_override) noexcept {
    auto& rt = sym_rt();
    if (!rt.lm_ready || rt.lm_w1_key != w_gpu1.base || !x_gpu1 || !out_likeliest || !scratch || !st1) return false;
    if (rows < 1 || rows > 8 || rt.lm_half_blocks < 1 || logical_n_out < 1 || w_gpu1.n_in != 2048 ||
        split_blocks_override < 0) return false;
    const int n_pad = (w_gpu1.n_out_padded > 0) ? w_gpu1.n_out_padded : w_gpu1.n_out;
    const int total_blocks = n_pad / 64;
    const int use_half = (split_blocks_override > 0) ? split_blocks_override : rt.lm_half_blocks;
    const int total_use = (split_blocks_override > 0) ? std::min(total_blocks, (logical_n_out + 63) / 64) : total_blocks;
    const int hi_blocks = total_use - use_half;
    if (use_half < 1 || use_half > rt.lm_half_blocks || hi_blocks < 1) return false;

    const size_t x_need = imma_compact_x_bytes(w_gpu1.n_in, rows);
    if (x_need == 0 || x_need >= scratch_bytes) return false;

    const size_t codes_b = imma_u4_align16(size_t(rows) * size_t(w_gpu1.n_in));
    auto* base = static_cast<uint8_t*>(scratch);
    auto* local_u32 = reinterpret_cast<uint32_t*>(base);
    auto* local_scales = reinterpret_cast<float*>(base + codes_b);
    ImmaCompactX cx{};
    cx.x_u32 = local_u32;
    cx.x_scales = local_scales;
    cx.x_sums = nullptr;
    cx.n_in = w_gpu1.n_in;
    cx.rows = rows;

    // Wave M3 (O-22c): Fused GPU1 Compact-U8 quantizer + coalesced 16B BAR2 push -> GPU0 (0 atomicAdd!)
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    if (rows == 1) {
        sym_quant_and_bar2_push_compact_x_kernel<false><<<1u, 256u, 0, s1>>>(
            x_gpu1, local_u32, local_scales, rt.lm_cx_u32_0, rt.lm_cx_scales_0, rt.lm_seq_tx1, rt.lm_flag0, 1);
    } else {
        sym_quant_and_bar2_push_compact_x_kernel<true><<<1u, 256u, 0, s1>>>(
            x_gpu1, local_u32, local_scales, rt.lm_cx_u32_0, rt.lm_cx_scales_0, rt.lm_seq_tx1, rt.lm_flag0, rows);
    }

    auto* rem_scratch = base + x_need;
    const size_t rem_bytes = scratch_bytes - x_need;
    return imma_u3_lmhead_argmax_half_merge_peer(
        w_gpu1, cx, rows, /*block_start=*/use_half, hi_blocks, logical_n_out,
        rt.lm_flag1, rt.lm_seq_rx1, rt.lm_partial1, out_likeliest,
        rem_scratch, rem_bytes, st1, out_scale);
}

void sym_lmhead_abort_gpu0_wait(void* st1) noexcept {
    auto& rt = sym_rt();
    if (!rt.lm_ready || !st1) return;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    sym_bar2_abort_flag_kernel<<<1u, 32u, 0, s1>>>(rt.lm_seq_tx1, rt.lm_flag0);
    sym_wait_flag_backoff_kernel<<<1u, 32u, 0, s1>>>(rt.lm_flag1, rt.lm_seq_rx1, 0);
    (void)cudaStreamSynchronize(s1);
    if (prev_dev != 1) cudaSetDevice(prev_dev);
}
#endif // defined(__MUSA_BUILD__)

// Wave M4-E1: Zero-atomic, 0-LMEM multi-seq MTP eh_concat reading non-contiguous seq hn_ pointers.
__device__ __forceinline__ float sym_mtp_block_sum_256(float v, float* part) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = 0.0f;
    if (warp == 0) {
        s = (lane < 8) ? part[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    return part[0];
}

__global__ void __launch_bounds__(256)
sym_mtp_eh_concat_ptrs_kernel(const float* __restrict__ e, SymMtpHPtrs4 h_ptrs,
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
    const float sum_e = sym_mtp_block_sum_256(sse, part);
    __syncthreads(); // WAR barrier before reusing part[8] for ssh!
    const float sum_h = sym_mtp_block_sum_256(ssh, part);
    const float inv_e = rsqrtf(sum_e / float(n_embd) + eps);
    const float inv_h = rsqrtf(sum_h / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

bool sym_mtp_eh_concat_ptrs(const float* e, SymMtpHPtrs4 h_ptrs,
                            const float* w_enorm, const float* w_hnorm,
                            float* eh_in, int n_embd, int hc, int m, float eps,
                            void* stream) noexcept {
    if (!e || !w_enorm || !w_hnorm || !eh_in || n_embd <= 0 || hc <= 0 || m < 1 || m > 4) return false;
    for (int k = 0; k < m; ++k) {
        if (!h_ptrs.p[k]) return false;
    }
    sym_mtp_eh_concat_ptrs_kernel<<<unsigned(m * hc), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        e, h_ptrs, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    return true;
}

__global__ void __launch_bounds__(256)
sym_mtp_eh_concat_dptrs_kernel(const float* __restrict__ e, const float* const* __restrict__ d_h_ptrs,
                               const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                               float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const float* er = e + size_t(t) * size_t(n_embd);
    const float* hr = d_h_ptrs[t] + size_t(c) * size_t(n_embd);
    const float* wh = w_hnorm + size_t(c) * size_t(n_embd);
    float* dst = eh_in + (size_t(t) * size_t(hc) + size_t(c)) * size_t(2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    const float sum_e = sym_mtp_block_sum_256(sse, part);
    __syncthreads(); // WAR barrier before reusing part[8] for ssh!
    const float sum_h = sym_mtp_block_sum_256(ssh, part);
    const float inv_e = rsqrtf(sum_e / float(n_embd) + eps);
    const float inv_h = rsqrtf(sum_h / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

// Called only by staging, after the actual stream passes the capture check.
static bool sym_pp_drbt_hptrs_buf(int sb, const float*** out_d, const float*** out_h) noexcept {
    auto& rt = sym_rt();
    if (!rt.d_drbt_hptrs[sb] || !rt.h_drbt_hptrs[sb] || !rt.ev_drbt_hptrs[sb]) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(1);
        const float** dp = nullptr;
        const float** hp = nullptr;
        cudaEvent_t ev = nullptr;
        if (cudaMalloc(&dp, 4u * sizeof(const float*)) != cudaSuccess || !dp ||
            cudaHostAlloc(&hp, 4u * sizeof(const float*), cudaHostAllocDefault) != cudaSuccess || !hp ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
            (void)cudaGetLastError();
            if (ev) (void)cudaEventDestroy(ev);
            if (hp) (void)cudaFreeHost(hp);
            if (dp) (void)cudaFree(dp);
            if (prev_dev != 1) cudaSetDevice(prev_dev);
            return false;
        }
        rt.d_drbt_hptrs[sb] = dp;
        rt.h_drbt_hptrs[sb] = hp;
        rt.ev_drbt_hptrs[sb] = ev;
        rt.ev_drbt_hptrs_armed[sb] = false;
        if (prev_dev != 1) cudaSetDevice(prev_dev);
    }
    *out_d = rt.d_drbt_hptrs[sb];
    *out_h = rt.h_drbt_hptrs[sb];
    return true;
}

bool sym_pp_stage_drbt_hptrs(int slot, const SymMtpHPtrs4& h_ptrs, void* st1,
                             const float* const** out_d_ptrs) noexcept {
    if (!st1 || !out_d_ptrs || !sym_pp_is_ready()) return false;
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drbt_hptrs_unusable[sb]) return false;
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s1, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    const float** dp = nullptr;
    const float** hp = nullptr;
    if (!sym_pp_drbt_hptrs_buf(sb, &dp, &hp)) return false;
    const auto event = rt.ev_drbt_hptrs[sb];
    if (rt.ev_drbt_hptrs_armed[sb]) {
        if (cudaEventSynchronize(event) != cudaSuccess) return false;
        rt.ev_drbt_hptrs_armed[sb] = false;
    }
    for (int k = 0; k < 4; ++k) hp[k] = h_ptrs.p[k];
    if (cudaMemcpyAsync(dp, hp, 4u * sizeof(const float*), cudaMemcpyHostToDevice, s1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaEventRecord(event, s1) != cudaSuccess) {
        // The copy can still read hp. Do not reuse this slot before teardown.
        rt.drbt_hptrs_unusable[sb] = true;
        return false;
    }
    rt.ev_drbt_hptrs_armed[sb] = true;
    *out_d_ptrs = dp;
    return true;
}

// Wave X9-B + Wave X21-C: 2-slot ping-pong 16-pointer device table staging for DRW2B / DRW2B_R16.
static bool sym_pp_drw2b_hptrs_buf(int sb, const float*** out_d, const float*** out_h) noexcept {
    auto& rt = sym_rt();
    if (!rt.d_drw2b_hptrs[sb] || !rt.h_drw2b_hptrs[sb] || !rt.ev_drw2b_hptrs[sb]) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(1);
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
            if (prev_dev != 1) cudaSetDevice(prev_dev);
            return false;
        }
        rt.d_drw2b_hptrs[sb] = dp;
        rt.h_drw2b_hptrs[sb] = hp;
        rt.ev_drw2b_hptrs[sb] = ev;
        rt.ev_drw2b_hptrs_armed[sb] = false;
        if (prev_dev != 1) cudaSetDevice(prev_dev);
    }
    *out_d = rt.d_drw2b_hptrs[sb];
    *out_h = rt.h_drw2b_hptrs[sb];
    return true;
}

static bool sym_pp_stage_drw2b_hptrs_impl(int slot, const float* const* src_ptrs, int count, int max_cap,
                                          void* st1, const float* const** out_d_ptrs) noexcept {
    if (!st1 || !src_ptrs || !out_d_ptrs || count < 1 || count > max_cap || !sym_pp_is_ready()) return false;
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drw2b_hptrs_unusable[sb]) return false;
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s1, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    const float** dp = nullptr;
    const float** hp = nullptr;
    if (!sym_pp_drw2b_hptrs_buf(sb, &dp, &hp)) return false;
    const auto event = rt.ev_drw2b_hptrs[sb];
    if (rt.ev_drw2b_hptrs_armed[sb]) {
        if (cudaEventSynchronize(event) != cudaSuccess) return false;
        rt.ev_drw2b_hptrs_armed[sb] = false;
    }
    for (int k = 0; k < count; ++k) hp[k] = src_ptrs[k];
    for (int k = count; k < 16; ++k) hp[k] = nullptr;
    if (cudaMemcpyAsync(dp, hp, size_t(count) * sizeof(const float*), cudaMemcpyHostToDevice, s1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaEventRecord(event, s1) != cudaSuccess) {
        rt.drw2b_hptrs_unusable[sb] = true;
        return false;
    }
    rt.ev_drw2b_hptrs_armed[sb] = true;
    *out_d_ptrs = dp;
    return true;
}

bool sym_pp_stage_drw2b_hptrs(int slot, const SymMtpHPtrs8& h_ptrs, int count, void* st1,
                              const float* const** out_d_ptrs) noexcept {
    return sym_pp_stage_drw2b_hptrs_impl(slot, h_ptrs.p, count, 8, st1, out_d_ptrs);
}

bool sym_pp_stage_drw2b_hptrs16(int slot, const SymMtpHPtrs16& h_ptrs, int count, void* st1,
                                const float* const** out_d_ptrs) noexcept {
    return sym_pp_stage_drw2b_hptrs_impl(slot, h_ptrs.p, count, 16, st1, out_d_ptrs);
}

// Wave X35-B: Single contiguous 131456 B H2D staging (emb 131072B @ 0, at 256B @ 131072, hptrs16 128B @ 131328).
// Eliminates 2x MUSA DMA launch latency walls (~0.25-0.30 ms/beat) with strict 0-ULP and 16B alignment.
static constexpr size_t kDrw2bComboEmbOff   = 0u;
static constexpr size_t kDrw2bComboAtOff    = 16u * 2048u * sizeof(float);       // 131072 B
static constexpr size_t kDrw2bComboHptrsOff = kDrw2bComboAtOff + 16u * 2u * 8u;  // 131328 B
static constexpr size_t kDrw2bComboBytes    = kDrw2bComboHptrsOff + 16u * 8u;    // 131456 B

static bool sym_pp_drw2b_combo_ensure(int sb) noexcept {
    auto& rt = sym_rt();
    if (!rt.d_drw2b_combo[sb] || !rt.h_drw2b_combo[sb] || !rt.ev_drw2b_combo[sb]) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(1);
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
            if (prev_dev != 1) cudaSetDevice(prev_dev);
            return false;
        }
        rt.d_drw2b_combo[sb] = dp;
        rt.h_drw2b_combo[sb] = hp;
        rt.ev_drw2b_combo[sb] = ev;
        rt.ev_drw2b_combo_armed[sb] = false;
        if (prev_dev != 1) cudaSetDevice(prev_dev);
    }
    return true;
}

float* sym_pp_drw2b_combo_begin(int slot) noexcept {
    if (!sym_pp_is_ready()) return nullptr;
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drw2b_combo_unusable[sb]) return nullptr;
    if (!sym_pp_drw2b_combo_ensure(sb)) return nullptr;
    if (rt.ev_drw2b_combo_armed[sb]) {
        if (cudaEventSynchronize(rt.ev_drw2b_combo[sb]) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        rt.ev_drw2b_combo_armed[sb] = false;
    }
    return reinterpret_cast<float*>(rt.h_drw2b_combo[sb] + kDrw2bComboEmbOff);
}

bool sym_pp_drw2b_combo_stage16(int slot, const SymMtpHPtrs16& h_ptrs, int count,
                                const int64_t* all_pos, const int64_t* all_turn, void* st1,
                                float** out_cur, long long** out_at,
                                const float* const** out_hptrs) noexcept {
    if (!st1 || !all_pos || !all_turn || !out_cur || !out_at || !out_hptrs ||
        count < 1 || count > 16 || !sym_pp_is_ready()) {
        return false;
    }
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drw2b_combo_unusable[sb]) return false;
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s1, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (!rt.d_drw2b_combo[sb] || !rt.h_drw2b_combo[sb] || !rt.ev_drw2b_combo[sb]) return false;
    if (rt.ev_drw2b_combo_armed[sb]) {
        if (cudaEventSynchronize(rt.ev_drw2b_combo[sb]) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        rt.ev_drw2b_combo_armed[sb] = false;
    }
    uint8_t* h_base = rt.h_drw2b_combo[sb];
    uint8_t* d_base = rt.d_drw2b_combo[sb];
    auto* h_at = reinterpret_cast<long long*>(h_base + kDrw2bComboAtOff);
    for (int i = 0; i < count; ++i) {
        h_at[2 * i] = static_cast<long long>(all_pos[i]);
        h_at[2 * i + 1] = static_cast<long long>(all_turn[i]);
    }
    auto* hp = reinterpret_cast<const float**>(h_base + kDrw2bComboHptrsOff);
    for (int k = 0; k < count; ++k) hp[k] = h_ptrs.p[k];
    for (int k = count; k < 16; ++k) hp[k] = nullptr;

    if (cudaMemcpyAsync(d_base, h_base, kDrw2bComboBytes, cudaMemcpyHostToDevice, s1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaEventRecord(rt.ev_drw2b_combo[sb], s1) != cudaSuccess) {
        (void)cudaGetLastError();
        rt.drw2b_combo_unusable[sb] = true;
        return false;
    }
    rt.ev_drw2b_combo_armed[sb] = true;
    *out_cur = reinterpret_cast<float*>(d_base + kDrw2bComboEmbOff);
    *out_at = reinterpret_cast<long long*>(d_base + kDrw2bComboAtOff);
    *out_hptrs = reinterpret_cast<const float* const*>(d_base + kDrw2bComboHptrsOff);
    return true;
}

bool sym_pp_drw2b_d2h_async(int slot, void* h_dst, const void* d_dst, size_t bytes, void* st1) noexcept {
    if (!st1 || !h_dst || !d_dst || bytes == 0u || !sym_pp_is_ready()) return false;
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (!rt.dma_st[1]) return false;
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s1, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (!rt.ev_drw2b_d2h_ready[sb] || !rt.ev_drw2b_d2h_done[sb]) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(1);
        cudaEvent_t er = rt.ev_drw2b_d2h_ready[sb];
        cudaEvent_t ed = rt.ev_drw2b_d2h_done[sb];
        bool ok = true;
        if (!er && cudaEventCreateWithFlags(&er, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (ok && !ed && cudaEventCreateWithFlags(&ed, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (!ok || !er || !ed) {
            (void)cudaGetLastError();
            if (er && !rt.ev_drw2b_d2h_ready[sb]) (void)cudaEventDestroy(er);
            if (ed && !rt.ev_drw2b_d2h_done[sb]) (void)cudaEventDestroy(ed);
            if (prev_dev != 1) cudaSetDevice(prev_dev);
            return false;
        }
        rt.ev_drw2b_d2h_ready[sb] = er;
        rt.ev_drw2b_d2h_done[sb] = ed;
        rt.ev_drw2b_d2h_armed[sb] = false;
        if (prev_dev != 1) cudaSetDevice(prev_dev);
    }
    if (rt.ev_drw2b_d2h_armed[sb]) {
        if (cudaEventSynchronize(rt.ev_drw2b_d2h_done[sb]) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        rt.ev_drw2b_d2h_armed[sb] = false;
    }
    if (cudaEventRecord(rt.ev_drw2b_d2h_ready[sb], s1) != cudaSuccess ||
        cudaStreamWaitEvent(rt.dma_st[1], rt.ev_drw2b_d2h_ready[sb], 0) != cudaSuccess ||
        cudaMemcpyAsync(h_dst, d_dst, bytes, cudaMemcpyDeviceToHost, rt.dma_st[1]) != cudaSuccess ||
        cudaEventRecord(rt.ev_drw2b_d2h_done[sb], rt.dma_st[1]) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    rt.ev_drw2b_d2h_armed[sb] = true;
    return true;
}

bool sym_pp_drw2b_d2h_wait(int slot) noexcept {
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (!rt.ev_drw2b_d2h_armed[sb]) return true;
    if (!rt.ev_drw2b_d2h_done[sb]) {
        rt.ev_drw2b_d2h_armed[sb] = false;
        return false;
    }
    const cudaError_t err = cudaEventSynchronize(rt.ev_drw2b_d2h_done[sb]);
    rt.ev_drw2b_d2h_armed[sb] = false;
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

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
// Wave X93 Campaign 1: Controlled CDM CsFence-Skip Overlap Runtime & Bar-Safe Copy Kernel
// ============================================================================

namespace {

bool parse_cdm_overlap_env(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr, "FATAL: invalid %s='%s' (expected unset, '', '0', or '1')\n", name, v);
    std::abort();
}

bool cdm_overlap_env_on() noexcept {
    static const bool s_on = parse_cdm_overlap_env("HERD_MUSA_CDM_OVERLAP");
    return s_on;
}

bool cdm_overlap_log_on() noexcept {
    static const bool s_on = parse_cdm_overlap_env("HERD_MUSA_CDM_OVERLAP_LOG");
    return s_on;
}

#if defined(__MUSA_BUILD__)

using CdmVfn148Fn = int (*)(void* cmdbuf, void* info);

static constexpr uintptr_t kLibMusaVfn148TargetOff = 0x3410e0ULL;

static CdmVfn148Fn g_cdm_orig_vfn148 = nullptr;
static std::atomic<bool> g_cdm_have_ok_ret{false};
static std::atomic<int> g_cdm_ok_ret{0};
static std::atomic<bool> g_cdm_hook_ready{false};
static std::once_flag g_cdm_hook_once;

struct CdmThreadSkipState {
    const uint8_t* mask = nullptr;
    int len = 0;
    int bar_idx = 0;
    int emitted = 0;
    int skipped = 0;
    bool active = false;
};

static thread_local CdmThreadSkipState tl_cdm_skip;

struct CdmExecSkipEntry {
    std::vector<uint8_t> mask;
    std::string tag;
    size_t num_nodes = 0;
    size_t first_non_kernel = 0;
    int first_non_kernel_type = -1;
    int planned_skips = 0;
    bool first_launch_done = false;
};

static thread_local CdmExecSkipEntry tl_cdm_pending;
static thread_local bool tl_cdm_has_pending = false;
static thread_local void* tl_cdm_launching_exec = nullptr;

struct CdmOverlapRegistry {
    std::mutex mtx;
    std::vector<std::pair<const void*, const void*>> disjoint_pairs;
    std::unordered_map<void*, std::vector<size_t>> marked_edges;
    std::unordered_map<void*, CdmExecSkipEntry> exec_map;
};

CdmOverlapRegistry& cdm_reg() noexcept {
    static CdmOverlapRegistry r;
    return r;
}

static int cdm_vfn148_hook(void* cmdbuf, void* info) {
    if (tl_cdm_skip.active) {
        int idx = tl_cdm_skip.bar_idx++;
        if (tl_cdm_skip.mask && idx < tl_cdm_skip.len && tl_cdm_skip.mask[idx] &&
            g_cdm_have_ok_ret.load(std::memory_order_acquire)) {
            tl_cdm_skip.skipped++;
            return g_cdm_ok_ret.load(std::memory_order_relaxed);
        }
        tl_cdm_skip.emitted++;
    }
    int rc = g_cdm_orig_vfn148(cmdbuf, info);
    if (!g_cdm_have_ok_ret.load(std::memory_order_relaxed)) {
        g_cdm_ok_ret.store(rc, std::memory_order_relaxed);
        g_cdm_have_ok_ret.store(true, std::memory_order_release);
    }
    return rc;
}

struct CdmPhdrProbe {
    bool found_lib = false;
    bool fingerprint_ok = false;
    int patched_slots = 0;
    uintptr_t base = 0;
};

static int cdm_phdr_cb(struct dl_phdr_info* info, size_t, void* data) {
    if (!info->dlpi_name || !std::strstr(info->dlpi_name, "libmusa." "so")) return 0;
    auto* probe = static_cast<CdmPhdrProbe*>(data);
    probe->found_lib = true;
    const uintptr_t base = static_cast<uintptr_t>(info->dlpi_addr);
    probe->base = base;
    void* const target = reinterpret_cast<void*>(base + kLibMusaVfn148TargetOff);
    // Verify target (base + 0x3410e0) appears in a non-executable PT_LOAD vtable slot (matches verified prototype).
    bool found_target_slot = false;
    for (int i = 0; i < info->dlpi_phnum && !found_target_slot; ++i) {
        if (info->dlpi_phdr[i].p_type != PT_LOAD) continue;
        if ((info->dlpi_phdr[i].p_flags & PF_X) != 0) continue;
        const uintptr_t seg_s = base + info->dlpi_phdr[i].p_vaddr;
        const uintptr_t seg_e = seg_s + info->dlpi_phdr[i].p_memsz;
        for (uintptr_t p = (seg_s + 7ULL) & ~7ULL; p + sizeof(void*) <= seg_e; p += sizeof(void*)) {
            if (*reinterpret_cast<void* const*>(p) == target) {
                found_target_slot = true;
                break;
            }
        }
    }
    if (!found_target_slot) return 1;

    probe->fingerprint_ok = true;
    g_cdm_orig_vfn148 = reinterpret_cast<CdmVfn148Fn>(target);

    const long pgsz = sysconf(_SC_PAGESIZE);
    if (pgsz <= 0) return 1;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        if (info->dlpi_phdr[i].p_type != PT_LOAD) continue;
        if ((info->dlpi_phdr[i].p_flags & PF_X) != 0) continue;
        const uintptr_t seg_s = base + info->dlpi_phdr[i].p_vaddr;
        const uintptr_t seg_e = seg_s + info->dlpi_phdr[i].p_memsz;
        for (uintptr_t p = (seg_s + 7ULL) & ~7ULL; p + sizeof(void*) <= seg_e; p += sizeof(void*)) {
            if (*reinterpret_cast<void* const*>(p) == target) {
                const uintptr_t page = p & ~static_cast<uintptr_t>(pgsz - 1);
                if (mprotect(reinterpret_cast<void*>(page), static_cast<size_t>(pgsz), PROT_READ | PROT_WRITE) == 0) {
                    *reinterpret_cast<void**>(p) = reinterpret_cast<void*>(&cdm_vfn148_hook);
                    probe->patched_slots++;
                }
            }
        }
    }
    return 1;
}

bool ensure_cdm_hook_ready() noexcept {
    if (!cdm_overlap_env_on()) return false;
    std::call_once(g_cdm_hook_once, []() {
        void* h = dlopen("libmusa.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!h) h = dlopen("libmusa.so.1", RTLD_LAZY);
        (void)h;
        CdmPhdrProbe probe{};
        dl_iterate_phdr(cdm_phdr_cb, &probe);
        if (probe.fingerprint_ok && probe.patched_slots > 0) {
            g_cdm_hook_ready.store(true, std::memory_order_release);
            if (cdm_overlap_log_on()) {
                std::fprintf(stderr, "[cdm-overlap] hook ready: base=0x%lx patched=%d slots\n",
                             static_cast<unsigned long>(probe.base), probe.patched_slots);
            }
        } else {
            g_cdm_hook_ready.store(false, std::memory_order_release);
            std::fprintf(stderr,
                         "[cdm-overlap] fingerprint mismatch (found=%d fp_ok=%d patched=%d); fail-closed disabled\n",
                         probe.found_lib ? 1 : 0, probe.fingerprint_ok ? 1 : 0, probe.patched_slots);
        }
    });
    return g_cdm_hook_ready.load(std::memory_order_acquire);
}

#endif // defined(__MUSA_BUILD__)

} // namespace

bool musa_cdm_overlap_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return ensure_cdm_hook_ready();
#else
    return false;
#endif
}

void musa_cdm_overlap_register_disjoint_pair(const void* fn_prev, const void* fn_next) noexcept {
#if defined(__MUSA_BUILD__)
    if (!fn_prev || !fn_next) return;
    auto& r = cdm_reg();
    std::lock_guard<std::mutex> lk(r.mtx);
    for (const auto& kv : r.disjoint_pairs) {
        if (kv.first == fn_prev && kv.second == fn_next) return;
    }
    r.disjoint_pairs.emplace_back(fn_prev, fn_next);
#else
    (void)fn_prev;
    (void)fn_next;
#endif
}

void musa_cdm_overlap_mark_disjoint_next(void* stream) noexcept {
#if defined(__MUSA_BUILD__)
    if (!stream || !ensure_cdm_hook_ready()) return;
    musaStreamCaptureStatus st_cap = musaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    musaGraph_t cap_graph = nullptr;
    const musaGraphNode_t* deps = nullptr;
    size_t num_deps = 0;
    if (musaStreamGetCaptureInfo_v2(static_cast<musaStream_t>(stream), &st_cap, &cap_id, &cap_graph,
                                    &deps, &num_deps) != musaSuccess ||
        st_cap != musaStreamCaptureStatusActive || !cap_graph) {
        return;
    }
    size_t n_nodes = 0;
    if (musaGraphGetNodes(cap_graph, nullptr, &n_nodes) != musaSuccess || n_nodes < 1) {
        return;
    }
    auto& r = cdm_reg();
    std::lock_guard<std::mutex> lk(r.mtx);
    r.marked_edges[static_cast<void*>(cap_graph)].push_back(n_nodes - 1);
#else
    (void)stream;
#endif
}

void musa_cdm_overlap_begin_instantiate(void* graph, const char* tag) noexcept {
#if defined(__MUSA_BUILD__)
    tl_cdm_skip = CdmThreadSkipState{};
    tl_cdm_has_pending = false;
    if (!graph || !ensure_cdm_hook_ready()) return;

    musaGraph_t g = static_cast<musaGraph_t>(graph);
    size_t num_nodes = 0;
    if (musaGraphGetNodes(g, nullptr, &num_nodes) != musaSuccess || num_nodes < 2) return;

    std::vector<musaGraphNode_t> nodes(num_nodes, nullptr);
    if (musaGraphGetNodes(g, &nodes[0], &num_nodes) != musaSuccess || num_nodes < 2) return;

    std::vector<musaGraphNodeType> types(num_nodes, musaGraphNodeTypeEmpty);
    std::vector<const void*> funcs(num_nodes, nullptr);
    size_t first_non_kernel = num_nodes;
    for (size_t i = 0; i < num_nodes; ++i) {
        if (musaGraphNodeGetType(nodes[i], &types[i]) != musaSuccess) {
            first_non_kernel = std::min(first_non_kernel, i);
            continue;
        }
        if (types[i] == musaGraphNodeTypeKernel) {
            musaKernelNodeParams kp{};
            if (musaGraphKernelNodeGetParams(nodes[i], &kp) == musaSuccess) {
                funcs[i] = kp.func;
            }
        } else {
            first_non_kernel = std::min(first_non_kernel, i);
        }
    }

    std::vector<uint8_t> mask(num_nodes - 1, 0);
    int planned = 0;
    {
        auto& r = cdm_reg();
        std::lock_guard<std::mutex> lk(r.mtx);

        // 1) Explicit capture-time marked disjoint edges (validated as consecutive kernels before any non-kernel).
        auto it_m = r.marked_edges.find(graph);
        if (it_m != r.marked_edges.end()) {
            for (size_t e : it_m->second) {
                if (e > 0 && e + 1 < first_non_kernel && types[e] == musaGraphNodeTypeKernel &&
                    types[e + 1] == musaGraphNodeTypeKernel) {
                    if (!mask[e]) {
                        mask[e] = 1;
                        planned++;
                    }
                }
            }
            r.marked_edges.erase(it_m);
        }

        // 2) Registered provably-disjoint adjacent kernel function pointer pairs.
        if (!r.disjoint_pairs.empty()) {
            const size_t limit = (first_non_kernel > 1) ? (first_non_kernel - 1) : 0;
            for (size_t i = 1; i < limit; ++i) {
                if (!funcs[i] || !funcs[i + 1] || mask[i]) continue;
                for (const auto& kv : r.disjoint_pairs) {
                    if (kv.first == funcs[i] && kv.second == funcs[i + 1]) {
                        mask[i] = 1;
                        planned++;
                        break;
                    }
                }
            }
        }
    }

    if (planned <= 0) return;

    tl_cdm_pending.mask = std::move(mask);
    tl_cdm_pending.tag = tag ? std::string(tag) : std::string("graph");
    tl_cdm_pending.num_nodes = num_nodes;
    tl_cdm_pending.first_non_kernel = first_non_kernel;
    tl_cdm_pending.first_non_kernel_type = (first_non_kernel < num_nodes) ? static_cast<int>(types[first_non_kernel]) : -1;
    tl_cdm_pending.planned_skips = planned;
    tl_cdm_pending.first_launch_done = false;
    tl_cdm_has_pending = true;

    tl_cdm_skip.mask = tl_cdm_pending.mask.data();
    tl_cdm_skip.len = static_cast<int>(tl_cdm_pending.mask.size());
    tl_cdm_skip.bar_idx = 0;
    tl_cdm_skip.emitted = 0;
    tl_cdm_skip.skipped = 0;
    tl_cdm_skip.active = true;
#else
    (void)graph;
    (void)tag;
#endif
}

void musa_cdm_overlap_end_instantiate(void* graph_exec) noexcept {
#if defined(__MUSA_BUILD__)
    const int inst_em = tl_cdm_skip.emitted;
    const int inst_sk = tl_cdm_skip.skipped;
    tl_cdm_skip = CdmThreadSkipState{};
    if (!tl_cdm_has_pending) return;
    tl_cdm_has_pending = false;
    if (!graph_exec) return;

    if (cdm_overlap_log_on() && (inst_em > 0 || inst_sk > 0)) {
        std::fprintf(stderr, "[cdm-overlap] instantiate tag=%s nodes=%zu fnk=%zu(t=%d) planned=%d em=%d sk=%d\n",
                     tl_cdm_pending.tag.c_str(), tl_cdm_pending.num_nodes,
                     tl_cdm_pending.first_non_kernel, tl_cdm_pending.first_non_kernel_type,
                     tl_cdm_pending.planned_skips, inst_em, inst_sk);
    }

    auto& r = cdm_reg();
    std::lock_guard<std::mutex> lk(r.mtx);
    r.exec_map[graph_exec] = std::move(tl_cdm_pending);
#else
    (void)graph_exec;
#endif
}

void musa_cdm_overlap_before_launch(void* graph_exec) noexcept {
#if defined(__MUSA_BUILD__)
    tl_cdm_launching_exec = nullptr;
    if (!graph_exec || !g_cdm_hook_ready.load(std::memory_order_relaxed)) return;
    auto& r = cdm_reg();
    std::lock_guard<std::mutex> lk(r.mtx);
    auto it = r.exec_map.find(graph_exec);
    if (it == r.exec_map.end() || it->second.first_launch_done) return;
    tl_cdm_skip.mask = &it->second.mask[0];
    tl_cdm_skip.len = static_cast<int>(it->second.mask.size());
    tl_cdm_skip.bar_idx = 0;
    tl_cdm_skip.emitted = 0;
    tl_cdm_skip.skipped = 0;
    tl_cdm_skip.active = true;
    tl_cdm_launching_exec = graph_exec;
#else
    (void)graph_exec;
#endif
}

void musa_cdm_overlap_after_launch(void* graph_exec) noexcept {
#if defined(__MUSA_BUILD__)
    if (!tl_cdm_launching_exec || tl_cdm_launching_exec != graph_exec) return;
    const int em = tl_cdm_skip.emitted;
    const int sk = tl_cdm_skip.skipped;
    tl_cdm_skip = CdmThreadSkipState{};
    tl_cdm_launching_exec = nullptr;

    std::string tag;
    size_t num_nodes = 0;
    int planned = 0;
    {
        auto& r = cdm_reg();
        std::lock_guard<std::mutex> lk(r.mtx);
        auto it = r.exec_map.find(graph_exec);
        if (it != r.exec_map.end()) {
            it->second.first_launch_done = true;
            tag = it->second.tag;
            num_nodes = it->second.num_nodes;
            planned = it->second.planned_skips;
        }
    }
    if (cdm_overlap_log_on()) {
        std::fprintf(stderr, "[cdm-overlap] first-launch tag=%s nodes=%zu planned=%d em=%d sk=%d\n",
                     tag.c_str(), num_nodes, planned, em, sk);
    }
#else
    (void)graph_exec;
#endif
}

void musa_cdm_overlap_destroy_exec(void* graph_exec) noexcept {
#if defined(__MUSA_BUILD__)
    if (!graph_exec || !g_cdm_hook_ready.load(std::memory_order_relaxed)) return;
    auto& r = cdm_reg();
    std::lock_guard<std::mutex> lk(r.mtx);
    r.exec_map.erase(graph_exec);
#else
    (void)graph_exec;
#endif
}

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
    static const bool s_on = []() {
        const char* v = std::getenv("HERD_MUSA_GPU1_HN_COPY_KERNEL");
        return v && std::strcmp(v, "1") == 0;
    }();
    return s_on;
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
