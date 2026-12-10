#include "musa_sym_pp.hpp"

#if defined(__MUSA_BUILD__)

#include "imma_u4_experts.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

namespace herd::grouped_moe {
namespace {

// ============================================================================
// 1. Symmetric Dual-MTT-S80 Runtime State (2-Engine Direct DMA + BAR2 Small)
// ============================================================================

constexpr int kSymPpSlots = 2;          // Double-buffered Tik/Tok PP activation mailboxes
constexpr int kSymPpMaxRows = 32;       // Max decode rows per beat (32 * 4 * 2048 * 4B = 1 MiB)
constexpr int kSymEpMaxRows = 1344;     // Max prefill rows per symmetric EP=2 chunk
constexpr int kSymEpMaxUsedHalf = 16;   // Max local experts/token (half of n_used)
constexpr int kSymEpSlots = 2;          // Tik/Tok slots for symmetric EP=2

struct SymPpRuntime {
    std::atomic<bool> init_attempted{false};
    std::atomic<bool> ready{false};
    std::atomic<bool> ep2_ready{false};

    // Per-card dedicated hardware Copy Engine streams & same-device Fork/Join events
    cudaStream_t dma_st[2] = {nullptr, nullptr};
    cudaEvent_t ev_ready[2][kSymPpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t ev_dma_done[2][kSymPpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t ev_h2d_done[2][kSymPpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    bool dma_armed[2][kSymPpSlots] = {{false, false}, {false, false}};
    bool h2d_armed[2][kSymPpSlots] = {{false, false}, {false, false}};

    // 2-Slot Double-Buffered PP Activation Mailboxes on GPU1 (written by GPU0 dma_st[0])
    uint8_t* pp_inbox1[kSymPpSlots] = {nullptr, nullptr};
    size_t pp_inbox_bytes = 0;
    uint32_t* pp_seq_tx0 = nullptr; // [kSymPpSlots] on GPU0 (monotonic self-incrementing)
    uint32_t* pp_flag1 = nullptr;   // [kSymPpSlots] on GPU1 (4B DMA target)
    uint32_t* pp_seq_rx1 = nullptr; // [kSymPpSlots] on GPU1 (monotonic expected seq)

    // Double-buffered pinned host staging for zero-stall async H2D
    float* h_r0[kSymPpSlots] = {nullptr, nullptr};
    size_t h_r0_floats = 0;
    long long* h_at[2][kSymPpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    size_t h_at_items[2] = {0, 0};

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
    uint32_t* ep_cta_cnt[2] = {nullptr, nullptr}; // [kSymEpSlots] on each GPU

    // Per-GPU symmetric workspaces when acting as peer in EP=2
    float* ep_x_fp32[2] = {nullptr, nullptr};
    float* ep_y_fp32[2] = {nullptr, nullptr};
    float* ep_h_buf[2] = {nullptr, nullptr};
    float* ep_d_buf[2] = {nullptr, nullptr};
    uint8_t* ep_sc_a[2] = {nullptr, nullptr};
    uint8_t* ep_sc_b[2] = {nullptr, nullptr};
    int32_t* ep_tab[2] = {nullptr, nullptr};
    size_t ep_tab_ints = 0;
};

SymPpRuntime& sym_rt() noexcept {
    static SymPpRuntime rt;
    return rt;
}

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

// Increment GPU-resident monotonic sequence counter (100% MUSA Graph replay safe).
__global__ void __launch_bounds__(32)
sym_bump_seq_kernel(uint32_t* __restrict__ seq_arr, int slot) {
    if (threadIdx.x == 0) {
        seq_arr[slot] = seq_arr[slot] + 1u;
        __threadfence_system();
    }
}

// 1-thread Late-WaitFlag with hardware-calibrated clock64() 8-cycle (~0.64 us) backoff.
// On MTT S80 (mp_21), clock64() runs at 12.5 MHz (12.5 cycles/us), so 8 cycles = 0.64 us
// backoff prevents memory bus saturation when data is still in flight while passing in <1 us
// when Compute-First Tik-Tok has already landed the data.
__global__ void __launch_bounds__(32)
sym_wait_flag_backoff_kernel(volatile uint32_t* __restrict__ my_flag,
                             uint32_t* __restrict__ local_seq_rx,
                             int slot) {
    if (threadIdx.x == 0) {
        const uint32_t want = local_seq_rx[slot] + 1u;
        uint32_t polls = 0u;
        while (my_flag[slot] < want) {
            const long long t0 = clock64();
            while ((clock64() - t0) < 8LL) {}
            if (++polls > 20000000u) break; // ~12 s fail-safe prevents permanent hang
        }
        __threadfence_system();
        local_seq_rx[slot] = want;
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
        __threadfence_system();
        const uint32_t prev = atomicAdd(&local_cta_cnt[slot], 1u);
        if (prev + 1u == uint32_t(rows)) {
            atomicExch(&local_cta_cnt[slot], 0u);
            const uint32_t next_seq = local_seq_tx[slot] + 1u;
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

void sym_cleanup_all() noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.exchange(false, std::memory_order_acq_rel)) return;
    const bool dbg = (std::getenv("HERD_DEBUG") && std::strcmp(std::getenv("HERD_DEBUG"), "1") == 0);
    if (dbg) std::fprintf(stderr, "[herd-sym-pp] ENTER sym_cleanup_all\n");
    rt.ep2_ready.store(false, std::memory_order_release);

    for (int d = 0; d < 2; ++d) {
        if (dbg) std::fprintf(stderr, "[herd-sym-pp] cleanup step=sync d=%d\n", d);
        cudaSetDevice(d);
        (void)cudaDeviceSynchronize();
    }

    auto& ereg = sym_ep2_reg();
    const int ne = ereg.count.exchange(0, std::memory_order_acq_rel);
    for (int i = 0; i < ne; ++i) {
        for (int d = 0; d < 2; ++d) {
            cudaSetDevice(d);
            if (ereg.entries[i].d_slots[d]) cudaFree(ereg.entries[i].d_slots[d]);
            ereg.entries[i].d_slots[d] = nullptr;
        }
    }

    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        for (int s = 0; s < kSymPpSlots; ++s) {
            if (d == 0 && rt.h_r0[s]) { cudaFreeHost(rt.h_r0[s]); rt.h_r0[s] = nullptr; }
            if (rt.h_at[d][s]) { cudaFreeHost(rt.h_at[d][s]); rt.h_at[d][s] = nullptr; }
            // NOTE: Do NOT call cudaEventDestroy / cudaStreamDestroy / cudaDeviceDisablePeerAccess
            // inside std::atexit on mtgpu 5.2.0 / MUSA 4.3: destroying P2P-touched streams/events
            // during process exit triggers glibc "corrupted double-linked list" inside libmusart
            // and aborts before GPU1 BOs are freed. Freeing all VRAM BOs and pinned host buffers
            // first and letting process exit close the driver fd cleanly yields zero BO leak!
            rt.ev_ready[d][s] = nullptr;
            rt.ev_dma_done[d][s] = nullptr;
            rt.ev_h2d_done[d][s] = nullptr;
        }
        if (d == 0) {
            if (rt.pp_seq_tx0) { cudaFree(rt.pp_seq_tx0); rt.pp_seq_tx0 = nullptr; }
        } else {
            for (int s = 0; s < kSymPpSlots; ++s) {
                if (rt.pp_inbox1[s]) { cudaFree(rt.pp_inbox1[s]); rt.pp_inbox1[s] = nullptr; }
            }
            if (rt.pp_flag1) { cudaFree(rt.pp_flag1); rt.pp_flag1 = nullptr; }
            if (rt.pp_seq_rx1) { cudaFree(rt.pp_seq_rx1); rt.pp_seq_rx1 = nullptr; }
        }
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
        rt.dma_st[d] = nullptr;
        (void)cudaGetLastError();
    }
    if (dbg) std::fprintf(stderr, "[herd-sym-pp] EXIT sym_cleanup_all\n");
}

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
            cudaMalloc(&rt.ep_cta_cnt[d], kSymEpSlots * sizeof(uint32_t)) != cudaSuccess ||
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
        cudaMemset(rt.ep_cta_cnt[d], 0, kSymEpSlots * sizeof(uint32_t));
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

} // namespace

// ============================================================================
// 4. Public Host API Implementations
// ============================================================================

bool sym_pp_enabled_by_env() noexcept {
    const char* v = std::getenv("HERD_MUSA_SYM_PP");
    return !(v && v[0] == '0');
}

bool sym_ep2_enabled_by_env() noexcept {
    const char* v = std::getenv("HERD_MUSA_SYM_EP2");
    return v && v[0] == '1';
}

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
        if (with_ep2 && !rt.ep2_ready.load(std::memory_order_acquire)) {
            return allocate_ep2_resources(rt);
        }
        return true;
    }
    if (rt.init_attempted.exchange(true, std::memory_order_acq_rel)) {
        if (with_ep2 && rt.ready.load(std::memory_order_acquire)) return allocate_ep2_resources(rt);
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

    rt.pp_inbox_bytes = size_t(kSymPpMaxRows) * 4u * 2048u * sizeof(float); // 1 MiB/slot
    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        if (cudaStreamCreateWithFlags(&rt.dma_st[d], cudaStreamNonBlocking) != cudaSuccess) {
            (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
        }
        for (int s = 0; s < kSymPpSlots; ++s) {
            if (cudaEventCreateWithFlags(&rt.ev_ready[d][s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&rt.ev_dma_done[d][s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&rt.ev_h2d_done[d][s], cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
            }
        }
        if (d == 0) {
            if (cudaMalloc(&rt.pp_seq_tx0, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess) {
                (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
            }
            cudaMemset(rt.pp_seq_tx0, 0, kSymPpSlots * sizeof(uint32_t));
        } else {
            for (int s = 0; s < kSymPpSlots; ++s) {
                if (cudaMalloc(&rt.pp_inbox1[s], rt.pp_inbox_bytes) != cudaSuccess) {
                    (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
                }
            }
            if (cudaMalloc(&rt.pp_flag1, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&rt.pp_seq_rx1, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess) {
                (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
            }
            cudaMemset(rt.pp_flag1, 0, kSymPpSlots * sizeof(uint32_t));
            cudaMemset(rt.pp_seq_rx1, 0, kSymPpSlots * sizeof(uint32_t));
        }
    }

    cudaSetDevice(prev_dev);

    static bool cleanup_installed = false;
    if (!cleanup_installed) {
        cleanup_installed = true;
        std::atexit([]() noexcept { sym_cleanup_all(); });
        static std::terminate_handler prev_term = std::set_terminate([]() noexcept {
            sym_cleanup_all();
            if (prev_term) prev_term();
            std::abort();
        });
        (void)prev_term;
    }

    rt.ready.store(true, std::memory_order_release);
    if (with_ep2) {
        if (!allocate_ep2_resources(rt)) {
            std::fprintf(stderr, "[herd-sym-pp] EP=2 resource init failed; continuing with pure PP Tik-Tok\n");
        }
    }
    std::fprintf(stderr,
                 "[herd-sym-pp] ACTIVE on 2x MTT S80: 2-Engine Direct DMA D2D + 2-slot Tik-Tok mailboxes "
                 "(burst=%d, sym_ep2=%s)\n",
                 sym_tiktok_burst(), rt.ep2_ready.load() ? "ON" : "OFF");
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
    slot &= 1;
    if (rt.h_at[dev][slot] && rt.h_at_items[dev] >= min_items) return rt.h_at[dev][slot];
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != dev) cudaSetDevice(dev);
    const size_t want = std::max(min_items, size_t(kSymPpMaxRows) * 2u);
    for (int s = 0; s < kSymPpSlots; ++s) {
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
    slot &= 1;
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
    slot &= 1;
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
                         float* host_pass_dst) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !r0 || !st0 || bytes == 0 || bytes > rt.pp_inbox_bytes)
        return false;
    slot &= 1;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 0) cudaSetDevice(0);

    cudaStream_t cs0 = static_cast<cudaStream_t>(st0);
    cudaStream_t ds0 = rt.dma_st[0];

    // 1. Bump GPU-resident monotonic sequence number on GPU0 compute stream & fork event
    sym_bump_seq_kernel<<<1, 32, 0, cs0>>>(rt.pp_seq_tx0, slot);
    if (cudaEventRecord(rt.ev_ready[0][slot], cs0) != cudaSuccess) {
        (void)cudaGetLastError();
        if (prev != 0) cudaSetDevice(prev);
        return false;
    }

    // 2. Dedicated Copy Engine (dma_st[0]): wait same-device event -> Direct DMA D2D payload + 4B flag!
    //    If host_pass_dst is provided (unsnapshotted window t >= 5 for Engine::keep() replay),
    //    queue the async D2H AFTER waking GPU1 so it hides 100% behind GPU1 compute (0 us critical path!).
    if (cudaStreamWaitEvent(ds0, rt.ev_ready[0][slot], 0) != cudaSuccess ||
        cudaMemcpyAsync(rt.pp_inbox1[slot], r0, bytes, cudaMemcpyDeviceToDevice, ds0) != cudaSuccess ||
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
    sym_wait_flag_backoff_kernel<<<1, 32, 0, cs1>>>(rt.pp_flag1, rt.pp_seq_rx1, slot);
    const auto err = cudaMemcpyAsync(r1, rt.pp_inbox1[slot], bytes, cudaMemcpyDeviceToDevice, cs1);
    if (err != cudaSuccess) (void)cudaGetLastError();
    if (prev != 1) cudaSetDevice(prev);
    return err == cudaSuccess;
}

bool sym_pp_copy_r_direct_d2d(const float* r0, void* st0, float* r1, void* st1, size_t bytes) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !r0 || !r1 || !st0 || !st1 || bytes == 0) return false;
    int prev = 0;
    cudaGetDevice(&prev);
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
}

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
        cudaMemcpy(d_s0, h_slots0, entries0 * sizeof(void*), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        if (d_s0) cudaFree(d_s0);
        cudaSetDevice(prev);
        return false;
    }
    cudaSetDevice(1);
    if (cudaMalloc(&d_s1, entries1 * sizeof(void*)) != cudaSuccess ||
        cudaMemcpy(d_s1, h_slots1, entries1 * sizeof(void*), cudaMemcpyHostToDevice) != cudaSuccess) {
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

} // namespace herd::grouped_moe

extern "C" __attribute__((visibility("default"))) void herd_musa_sym_cleanup_all() noexcept {
    herd::grouped_moe::sym_cleanup_all();
}

#endif // defined(__MUSA_BUILD__)
