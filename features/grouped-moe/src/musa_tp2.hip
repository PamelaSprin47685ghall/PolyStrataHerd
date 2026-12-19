#include "musa_tp2.hpp"

#if defined(__MUSA_BUILD__)

#include "imma_repack.hpp"
#include "imma_u4_experts.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "herd_rocm_compat.cuh" // HERD_DEVICE_FENCE_SLC() for PLAN A atom-free tail

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

namespace herd::grouped_moe {
namespace {

// ============================================================================
// 1. Dual-GPU BAR2 P2P "Tell, Don't Ask" Runtime State + Shadow Graph Registry
// ============================================================================

constexpr int kTp2Slots = 4; // 0: MoE Tik, 1: MoE Tok, 2: Dense Tik, 3: Dense Tok
constexpr int kTp2MaxRows = 1344;
constexpr int kTp2MaxDim = 16384; // max output dim per GPU (e.g. 12288 / 2 = 6144 <= 16384)
constexpr int kTp2MaxUsedHalf = 16;

struct Tp2Runtime {
    std::atomic<bool> init_attempted{false};
    std::atomic<bool> ready{false};
    Tp2WireMode wire_mode = Tp2WireMode::kInt8;

    cudaStream_t peer_st = nullptr; // Dedicated stream on GPU1

    // Double/Quad-buffered BAR2 P2P Mailboxes (peer GPU directly Posted-Writes into receiver VRAM!)
    // GPU0 pushes compressed X / routing -> GPU1's in1_buf[slot] + flag1[slot]
    // GPU1 pushes compressed Y / fo_partial -> GPU0's in0_buf[slot] + flag0[slot]
    uint8_t* in0_buf[kTp2Slots]{};      // VRAM on GPU0 (written by GPU1 via BAR2 P2P)
    uint8_t* in1_buf[kTp2Slots]{};      // VRAM on GPU1 (written by GPU0 via BAR2 P2P)
    size_t mailbox_bytes = 0;

    int32_t* in1_ids[kTp2Slots]{};      // VRAM on GPU1 (written by GPU0 via BAR2 P2P)
    float* in1_wts[kTp2Slots]{};        // VRAM on GPU1 (written by GPU0 via BAR2 P2P)

    uint32_t* flag0 = nullptr;          // [kTp2Slots] on GPU0 (written by GPU1)
    uint32_t* flag1 = nullptr;          // [kTp2Slots] on GPU1 (written by GPU0)
    uint32_t* seq_tx0 = nullptr;        // [kTp2Slots] on GPU0 (monotonic self-incrementing!)
    uint32_t* seq_rx0 = nullptr;        // [kTp2Slots] on GPU0
    uint32_t* seq_tx1 = nullptr;        // [kTp2Slots] on GPU1
    uint32_t* seq_rx1 = nullptr;        // [kTp2Slots] on GPU1
    // PLAN A atom-free arrival flags: [kTp2Slots * kTp2MaxRows] (per slot, per CTA index),
    // mirrors musa_sym_pp.hip ep_cta_cnt / sym_bar2_push_int8_kernel tail.
    uint32_t* cta_cnt0 = nullptr;       // on GPU0
    uint32_t* cta_cnt1 = nullptr;       // on GPU1

    // GPU0 local routing buffers for balanced even half
    int32_t* d_even_ids0 = nullptr;
    float* d_even_wts0 = nullptr;

    // GPU1 dedicated workspaces (for MoE decode/prefill & Dense half-GEMM)
    float* x1_fp32 = nullptr;           // [kTp2MaxRows * 4096]
    float* y1_fp32 = nullptr;           // [kTp2MaxRows * 8192]
    float* h1_buf = nullptr;            // [kTp2MaxRows * 4 * 512]
    float* d1_buf = nullptr;            // [kTp2MaxRows * 4 * 2048]
    uint8_t* scratch1_a = nullptr;      // 16 MiB (for quantized X / mq)
    uint8_t* scratch1_b = nullptr;      // 16 MiB (for quantized H / mq2)
    int32_t* tab1 = nullptr;            // GPU1 counting sort table
    size_t tab1_ints = 0;

    // GPU1 slab allocator for Column-Parallel dense half-weights (avoids 160+ per-tensor musaMalloc overhead!)
    static constexpr int kMaxDenseSlabs = 16;
    static constexpr size_t kDenseSlabBytes = size_t(256) << 20;
    uint8_t* dense1_slabs[kMaxDenseSlabs]{};
    int n_dense1_slabs = 0;
    size_t dense1_slab_at = 0;
    size_t dense1_used_bytes = 0;
    int dense1_tensors = 0;
};

Tp2Runtime& tp2_rt() noexcept {
    static Tp2Runtime rt;
    return rt;
}

// Shadow Dual-GPU MUSA Graph Registry (maps GPU0 graph/exec <-> GPU1 peer graph/exec)
struct ShadowGraphMap {
    static constexpr int kCap = 256;
    std::atomic<bool> lock{false};
    bool capturing = false;
    void* capture_stream0 = nullptr;

    struct Pair {
        void* key0;
        void* val1;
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

    static void put(Pair* arr, int& n, void* k, void* v) noexcept {
        for (int i = 0; i < n; ++i) {
            if (arr[i].key0 == k) {
                arr[i].val1 = v;
                return;
            }
        }
        if (n < kCap) arr[n++] = {k, v};
    }

    static void* get(const Pair* arr, int n, void* k) noexcept {
        for (int i = 0; i < n; ++i) {
            if (arr[i].key0 == k) return arr[i].val1;
        }
        return nullptr;
    }

    static void* pop(Pair* arr, int& n, void* k) noexcept {
        for (int i = 0; i < n; ++i) {
            if (arr[i].key0 == k) {
                void* v = arr[i].val1;
                arr[i] = arr[--n];
                return v;
            }
        }
        return nullptr;
    }
};

ShadowGraphMap& shadow_graphs() noexcept {
    static ShadowGraphMap m;
    return m;
}

// Registries for Column-Parallel Dense Matrices & Even/Odd Expert Layers
struct Tp2DenseRegistry {
    static constexpr int kMax = 2048;
    std::atomic<bool> lock{false};
    Tp2DenseMeta entries[kMax]{};
    std::atomic<int> count{0};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    void insert(const Tp2DenseMeta& m) noexcept {
        acq();
        const int n = count.load(std::memory_order_relaxed);
        for (int i = 0; i < n; ++i) {
            if (entries[i].base0 == m.base0) {
                entries[i] = m;
                rel();
                return;
            }
        }
        if (n < kMax) {
            entries[n] = m;
            count.store(n + 1, std::memory_order_release);
        }
        rel();
    }

    const Tp2DenseMeta* find(const void* ptr0) const noexcept {
        if (!ptr0) return nullptr;
        const int n = count.load(std::memory_order_acquire);
        for (int i = 0; i < n; ++i) {
            if (entries[i].base0 == ptr0) return &entries[i];
        }
        return nullptr;
    }

    void clear_range(const void* base0, size_t bytes) noexcept {
        if (!base0 || bytes == 0) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base0);
        const uintptr_t hi = lo + bytes;
        acq();
        int n = count.load(std::memory_order_relaxed);
        int dst = 0;
        for (int i = 0; i < n; ++i) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(entries[i].base0);
            if (p < lo || p >= hi) {
                if (dst != i) entries[dst] = entries[i];
                ++dst;
            }
        }
        count.store(dst, std::memory_order_release);
        rel();
    }
};

Tp2DenseRegistry& tp2_dense_reg() noexcept {
    static Tp2DenseRegistry r;
    return r;
}

struct Tp2ExpertRegistry {
    static constexpr int kMax = 8;
    std::atomic<bool> lock{false};
    Tp2ExpertContext entries[kMax]{};
    std::atomic<int> count{0};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    Tp2ExpertContext* find_mut(const void* engine_key) noexcept {
        const int n = count.load(std::memory_order_relaxed);
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == engine_key) return &entries[i];
        }
        return nullptr;
    }

    const Tp2ExpertContext* find(const void* engine_key, int il) const noexcept {
        if (!engine_key || il < 0 || il >= 64) return nullptr;
        const int n = count.load(std::memory_order_acquire);
        const uint64_t bit = uint64_t(1) << unsigned(il);
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == engine_key && (entries[i].layer_mask & bit)) {
                return &entries[i];
            }
        }
        return nullptr;
    }
};

Tp2ExpertRegistry& tp2_expert_reg() noexcept {
    static Tp2ExpertRegistry r;
    return r;
}

// ============================================================================
// 2. Mathematical Compression + BAR2 P2P "Tell, Don't Ask" Kernels
//    - Mode kInt8   : Per-64 INT8 + FP16 scale (3.88x byte reduction, cos > 0.99997)
//    - Mode kWhtInt4: 64-pt Walsh-Hadamard + Per-64 INT4 + FP16 scale (7.5x reduction!)
//    - Mode kFp16   : Direct FP16 wire (2x reduction)
//    All use GPU-resident self-incrementing monotonic flags (100% Graph replay safe!)
// ============================================================================

__device__ __forceinline__ void wht64_block(float s[64], int t8) {
    // 8 threads cooperate on 64 floats in shared memory (s[0..63]): 6 stages of +/- butterflies.
    // Stage 0 (stride 1), 1 (stride 2), 2 (stride 4) are thread-local on 8 elements or direct SMEM.
    // Simple exact SMEM butterfly (zero divergence, 8 threads x 4 pairs = 32 pairs per stage):
#pragma unroll
    for (int stage = 0; stage < 6; ++stage) {
        const int half = 1 << stage;
        const int span = half << 1;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int pair_id = t8 + p * 8; // 0..31
            const int grp = pair_id / half;
            const int off = pair_id & (half - 1);
            const int i0 = grp * span + off;
            const int i1 = i0 + half;
            const float a = s[i0];
            const float b = s[i1];
            s[i0] = a + b;
            s[i1] = a - b;
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s[t8 * 8 + i] *= 0.125f; // 1 / sqrt(64) = 1/8 -> orthonormal self-inverse!
    }
    __syncthreads();
}

// Push compressed rows [rows, n_dim] from local VRAM -> peer VRAM via BAR2 P2P Posted Write,
// then signal peer_flag[slot] using monotonic GPU-resident seq_tx[slot].
// Grid: (rows), Block: 256 threads (32 groups of 8 threads; each 8-thread group handles 1 or more 64-dim blocks).
template <int Mode>
__global__ void __launch_bounds__(256)
tp2_push_compressed_kernel(const float* __restrict__ src_rows,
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
    const int grp32 = tid >> 3; // 0..31
    const int t8 = tid & 7;     // 0..7 (8 threads per 64-dim group)
    const int n_groups = n_dim >> 6; // n_dim / 64

    const float* row_src = src_rows + size_t(r) * size_t(n_dim);
    uint8_t* row_dst = peer_dst + size_t(r) * wire_row_bytes;

    if constexpr (Mode == int(Tp2WireMode::kFp16)) {
        const int n4 = n_dim >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(row_src);
        uint2* d2 = reinterpret_cast<uint2*>(row_dst);
        for (int i = tid; i < n4; i += 256) {
            const float4 v = s4[i];
            __half2 h01 = __floats2half2_rn(v.x, v.y);
            __half2 h23 = __floats2half2_rn(v.z, v.w);
            uint2 p;
            p.x = *reinterpret_cast<uint32_t*>(&h01);
            p.y = *reinterpret_cast<uint32_t*>(&h23);
            d2[i] = p;
        }
    } else if constexpr (Mode == int(Tp2WireMode::kInt8)) {
        // Per-64 INT8 + FP16 scale (3.88x byte compression)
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
                uint2 packed = make_uint2(w0, w1);
                reinterpret_cast<uint2*>(q_dst + size_t(g) * 64u)[t8] = packed;
            }
            __syncthreads();
        }
    } else {
        // Mode == kWhtInt4: 64-pt WHT + Per-64 INT4 + FP16 scale (7.5x byte compression!)
        __shared__ float s_wht[32][64];
        __shared__ float s_amax[32][8];
        uint8_t* q_dst = row_dst;
        uint16_t* sc_dst = reinterpret_cast<uint16_t*>(row_dst + size_t(n_dim >> 1));

        for (int g0 = 0; g0 < n_groups; g0 += 32) {
            const int g = g0 + grp32;
            const bool active = (g < n_groups);
            if (active) {
                const float* gp = row_src + size_t(g) * 64u + size_t(t8) * 8u;
                const float4 f0 = *reinterpret_cast<const float4*>(gp + 0);
                const float4 f1 = *reinterpret_cast<const float4*>(gp + 4);
                s_wht[grp32][t8 * 8 + 0] = f0.x; s_wht[grp32][t8 * 8 + 1] = f0.y;
                s_wht[grp32][t8 * 8 + 2] = f0.z; s_wht[grp32][t8 * 8 + 3] = f0.w;
                s_wht[grp32][t8 * 8 + 4] = f1.x; s_wht[grp32][t8 * 8 + 5] = f1.y;
                s_wht[grp32][t8 * 8 + 6] = f1.z; s_wht[grp32][t8 * 8 + 7] = f1.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) s_wht[grp32][t8 * 8 + i] = 0.0f;
            }
            __syncthreads();

            wht64_block(s_wht[grp32], t8);

            float am = 0.0f;
            float rv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                rv[i] = s_wht[grp32][t8 * 8 + i];
                am = fmaxf(am, fabsf(rv[i]));
            }
            s_amax[grp32][t8] = am;
            __syncthreads();

            if (active) {
                float gam = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) gam = fmaxf(gam, s_amax[grp32][i]);
                const float sc = (gam > 0.0f) ? (gam * (1.0f / 7.0f)) : 0.0f;
                const float inv = (sc > 0.0f) ? (7.0f / gam) : 0.0f;
                if (t8 == 0) {
                    const __half hs = __float2half(sc);
                    sc_dst[g] = *reinterpret_cast<const uint16_t*>(&hs);
                }
                uint32_t word = 0u;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int qi = (sc > 0.0f) ? __float2int_rn(rv[i] * inv) : 0;
                    qi = max(-7, min(7, qi));
                    word |= (uint32_t(qi + 8) & 0xFu) << (4 * i);
                }
                reinterpret_cast<uint32_t*>(q_dst + size_t(g) * 32u)[t8] = word;
            }
            __syncthreads();
        }
    }

    __syncthreads();
    if (tid == 0) {
        // Atom-free last-CTA (PLAN A, mirrors musa_sym_pp.hip:sym_bar2_push_int8_kernel):
        // this CTA publishes its own arrival slot for this beat; the launcher guarantees
        // rows == CTA count and rows <= kTp2MaxRows, so r < kTp2MaxRows is in bounds.
        // Invariant: multiple CTAs may simultaneously observe all-1 and repeat the
        // publish, but each CTA's base_seq was snapshotted before any arrival flag was
        // set (nobody can publish before all flags are set), so every publisher writes
        // the same base_seq+1 -- plain stores are idempotent, no RMW, no unique winner.
        volatile uint32_t* cta_flags = reinterpret_cast<volatile uint32_t*>(local_cta_cnt) +
                                       size_t(slot) * size_t(kTp2MaxRows);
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

// Single-CTA spin-wait on local mailbox flag using monotonic GPU-resident seq_rx[slot].
// Guarantees all subsequent multi-CTA kernels on this stream observe fully landed BAR2 writes!
__global__ void __launch_bounds__(32)
tp2_wait_flag_kernel(volatile uint32_t* __restrict__ my_flag,
                     uint32_t* __restrict__ local_seq_rx,
                     int slot) {
    if (threadIdx.x == 0) {
        const uint32_t want = local_seq_rx[slot] + 1u;
        uint32_t spins = 0u;
        while (my_flag[slot] < want) {
            if (++spins > 200000000u) break;
        }
        __threadfence_system();
        local_seq_rx[slot] = want;
    }
}

// Decompress rows [rows, n_dim] from local BAR2 inbox into dst (either overwrite or accumulate +=,
// with optional row stride dst_ld and column offset dst_col_off for zero-copy Column-Parallel concat!).
template <int Mode, bool Accumulate>
__global__ void __launch_bounds__(256)
tp2_unpack_inbox_kernel(const uint8_t* __restrict__ my_inbox,
                        float* __restrict__ dst,
                        int rows, int n_dim, size_t wire_row_bytes,
                        int dst_ld, int dst_col_off) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int grp32 = tid >> 3;
    const int t8 = tid & 7;
    const int n_groups = n_dim >> 6;

    const uint8_t* row_src = my_inbox + size_t(r) * wire_row_bytes;
    float* row_dst = dst + size_t(r) * size_t(dst_ld) + size_t(dst_col_off);

    if constexpr (Mode == int(Tp2WireMode::kFp16)) {
        const int n4 = n_dim >> 2;
        const uint2* s2 = reinterpret_cast<const uint2*>(row_src);
        float4* d4 = reinterpret_cast<float4*>(row_dst);
        for (int i = tid; i < n4; i += 256) {
            const uint2 p = s2[i];
            const __half2 h01 = *reinterpret_cast<const __half2*>(&p.x);
            const __half2 h23 = *reinterpret_cast<const __half2*>(&p.y);
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            if constexpr (Accumulate) {
                const float4 cur = d4[i];
                d4[i] = make_float4(cur.x + f01.x, cur.y + f01.y, cur.z + f23.x, cur.w + f23.y);
            } else {
                d4[i] = make_float4(f01.x, f01.y, f23.x, f23.y);
            }
        }
    } else if constexpr (Mode == int(Tp2WireMode::kInt8)) {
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
    } else {
        // kWhtInt4: unpack INT4 * scale -> inverse 64-pt WHT (self-inverse!) -> write/accumulate
        __shared__ float s_wht[32][64];
        const uint8_t* q_src = row_src;
        const uint16_t* sc_src = reinterpret_cast<const uint16_t*>(row_src + size_t(n_dim >> 1));
        for (int g0 = 0; g0 < n_groups; g0 += 32) {
            const int g = g0 + grp32;
            const bool active = (g < n_groups);
            if (active) {
                const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_src[g]));
                const uint32_t word = reinterpret_cast<const uint32_t*>(q_src + size_t(g) * 32u)[t8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int qi = int((word >> (4 * i)) & 0xFu) - 8;
                    s_wht[grp32][t8 * 8 + i] = float(qi) * sc;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) s_wht[grp32][t8 * 8 + i] = 0.0f;
            }
            __syncthreads();
            wht64_block(s_wht[grp32], t8);

            if (active) {
                float4* dp = reinterpret_cast<float4*>(row_dst + size_t(g) * 64u + size_t(t8) * 8u);
                const float4 v0 = make_float4(s_wht[grp32][t8 * 8 + 0], s_wht[grp32][t8 * 8 + 1],
                                              s_wht[grp32][t8 * 8 + 2], s_wht[grp32][t8 * 8 + 3]);
                const float4 v1 = make_float4(s_wht[grp32][t8 * 8 + 4], s_wht[grp32][t8 * 8 + 5],
                                              s_wht[grp32][t8 * 8 + 6], s_wht[grp32][t8 * 8 + 7]);
                if constexpr (Accumulate) {
                    const float4 c0 = dp[0], c1 = dp[1];
                    dp[0] = make_float4(c0.x + v0.x, c0.y + v0.y, c0.z + v0.z, c0.w + v0.w);
                    dp[1] = make_float4(c1.x + v1.x, c1.y + v1.y, c1.z + v1.z, c1.w + v1.w);
                } else {
                    dp[0] = v0;
                    dp[1] = v1;
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 3. Balanced Split Top-(N/2) + Top-(N/2) Partition Routing + BAR2 P2P Push!
//    - Full-256 softmax -> selects top-4 from GPU0 partition [0..n_exp0)
//      and top-4 from GPU1 partition [n_exp0..n_expert) -> globally renormalizes all 8 weights!
//    - Supports both 128+128 and VRAM-balanced asymmetric storage (e.g. 88+168) while keeping
//      100% EXACT 50/50 compute balance (4+4 experts/token, static shape for MUSA Graph!).
//    - Directly BAR2 P2P Posted-Writes ids1 & wts1 into GPU1's inbox (zero extra launch!).
// ============================================================================

__global__ void __launch_bounds__(256)
tp2_balanced_even_odd_route_kernel(const float* __restrict__ rl,
                                   int32_t* __restrict__ even_ids0,
                                   float* __restrict__ even_wts0,
                                   int32_t* __restrict__ peer_odd_ids1,
                                   float* __restrict__ peer_odd_wts1,
                                   int rows, int n_expert, int n_exp0, int k_half) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x; // 0..255

    __shared__ float s_val[256];
    __shared__ float s_red[256];
    __shared__ int32_t s_eids[16];
    __shared__ float s_ewts[16];
    __shared__ int32_t s_oids[16];
    __shared__ float s_owts[16];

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

    // Thread 0 selects top-k_half from GPU0 partition [0 .. n_exp0);
    // Thread 1 selects top-k_half from GPU1 partition [n_exp0 .. n_expert) simultaneously!
    if (tid == 0 || tid == 1) {
        const int lo = (tid == 0) ? 0 : n_exp0;
        const int hi = (tid == 0) ? n_exp0 : n_expert;
        int32_t* dst_ids = (tid == 0) ? s_eids : s_oids;
        float* dst_wts = (tid == 0) ? s_ewts : s_owts;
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
            dst_ids[k] = best_e - lo; // local slot index on GPU0 [0..n_exp0) or GPU1 [0..n_exp1)
            dst_wts[k] = (best_p > 0.0f) ? best_p : 0.0f;
            s_val[best_e] = -2.0f;
        }
    }
    __syncthreads();

    if (tid < k_half) {
        float tot = 0.0f;
        for (int k = 0; k < k_half; ++k) tot += s_ewts[k] + s_owts[k];
        const float norm = (tot > 1e-20f) ? (1.0f / tot) : (1.0f / float(2 * k_half));
        const size_t idx = size_t(r) * size_t(k_half) + size_t(tid);
        even_ids0[idx] = s_eids[tid];
        even_wts0[idx] = s_ewts[tid] * norm;
        peer_odd_ids1[idx] = s_oids[tid];
        peer_odd_wts1[idx] = s_owts[tid] * norm;
    }
    __syncthreads();
    if (tid == 0) __threadfence_system();
}

// Local weighted reduction of k_half expert outputs into fo (either += for GPU0 or = for GPU1 partial).
template <bool Accumulate>
__global__ void __launch_bounds__(256)
tp2_moe_weighted_sum_kernel(const float* __restrict__ d_buf,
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

// Helper launchers for the selected wire compression mode
void launch_push_compressed(Tp2WireMode mode, const float* src, uint8_t* peer_dst,
                            uint32_t* cta_cnt, uint32_t* seq_tx, volatile uint32_t* peer_flag,
                            int rows, int n_dim, int slot, cudaStream_t st) {
    const size_t wrb = tp2_wire_row_bytes(n_dim, mode);
    if (mode == Tp2WireMode::kFp16) {
        tp2_push_compressed_kernel<int(Tp2WireMode::kFp16)><<<rows, 256, 0, st>>>(
            src, peer_dst, cta_cnt, seq_tx, peer_flag, rows, n_dim, wrb, slot);
    } else if (mode == Tp2WireMode::kWhtInt4) {
        tp2_push_compressed_kernel<int(Tp2WireMode::kWhtInt4)><<<rows, 256, 0, st>>>(
            src, peer_dst, cta_cnt, seq_tx, peer_flag, rows, n_dim, wrb, slot);
    } else {
        tp2_push_compressed_kernel<int(Tp2WireMode::kInt8)><<<rows, 256, 0, st>>>(
            src, peer_dst, cta_cnt, seq_tx, peer_flag, rows, n_dim, wrb, slot);
    }
}

template <bool Accumulate>
void launch_unpack_inbox(Tp2WireMode mode, const uint8_t* my_inbox, float* dst,
                         int rows, int n_dim, int dst_ld, int dst_col_off, cudaStream_t st) {
    const size_t wrb = tp2_wire_row_bytes(n_dim, mode);
    if (mode == Tp2WireMode::kFp16) {
        tp2_unpack_inbox_kernel<int(Tp2WireMode::kFp16), Accumulate><<<rows, 256, 0, st>>>(
            my_inbox, dst, rows, n_dim, wrb, dst_ld, dst_col_off);
    } else if (mode == Tp2WireMode::kWhtInt4) {
        tp2_unpack_inbox_kernel<int(Tp2WireMode::kWhtInt4), Accumulate><<<rows, 256, 0, st>>>(
            my_inbox, dst, rows, n_dim, wrb, dst_ld, dst_col_off);
    } else {
        tp2_unpack_inbox_kernel<int(Tp2WireMode::kInt8), Accumulate><<<rows, 256, 0, st>>>(
            my_inbox, dst, rows, n_dim, wrb, dst_ld, dst_col_off);
    }
}

} // namespace

// ============================================================================
// 4. Public Host API Implementations
// ============================================================================

bool tp2_enabled_by_env() noexcept {
    const char* v = std::getenv("HERD_MUSA_TP2");
    return v && v[0] == '1';
}

Tp2WireMode tp2_wire_mode() noexcept {
    return tp2_rt().wire_mode;
}

bool tp2_is_ready() noexcept {
    return tp2_rt().ready.load(std::memory_order_acquire);
}

void* tp2_peer_stream() noexcept {
    return tp2_rt().peer_st;
}

bool tp2_init_runtime() noexcept {
    auto& rt = tp2_rt();
    if (rt.ready.load(std::memory_order_acquire)) return true;
    if (rt.init_attempted.exchange(true, std::memory_order_acq_rel)) {
        return rt.ready.load(std::memory_order_acquire);
    }
    if (!tp2_enabled_by_env()) return false;

    if (const char* w = std::getenv("HERD_MUSA_TP2_WIRE")) {
        if (std::strcmp(w, "int4") == 0 || std::strcmp(w, "wht4") == 0) rt.wire_mode = Tp2WireMode::kWhtInt4;
        else if (std::strcmp(w, "fp16") == 0) rt.wire_mode = Tp2WireMode::kFp16;
        else rt.wire_mode = Tp2WireMode::kInt8;
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::fprintf(stderr, "[herd-tp2] disabled: need >= 2 MUSA GPUs (found %d)\n", ndev);
        return false;
    }
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, 0, 1);
    cudaDeviceCanAccessPeer(&can10, 1, 0);
    if (!can01 || !can10) {
        std::fprintf(stderr, "[herd-tp2] disabled: BAR2 P2P unavailable (0->1=%d, 1->0=%d)\n", can01, can10);
        return false;
    }

    cudaSetDevice(0);
    cudaFree(nullptr);
    cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
    if (e0 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e0 = cudaSuccess; }
    cudaSetDevice(1);
    cudaFree(nullptr);
    cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
    if (e1 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e1 = cudaSuccess; }
    if (e0 != cudaSuccess || e1 != cudaSuccess) {
        std::fprintf(stderr, "[herd-tp2] EnablePeerAccess failed: %s / %s\n",
                     cudaGetErrorString(e0), cudaGetErrorString(e1));
        cudaSetDevice(prev_dev);
        return false;
    }

    // Allocate compact BAR2 P2P mailboxes + workspaces on GPU0 & GPU1 (8 MiB/slot covers chunked Tik/Tok)
    rt.mailbox_bytes = size_t(8) << 20;
    const size_t ids_bytes = size_t(kTp2MaxRows) * size_t(kTp2MaxUsedHalf) * sizeof(int32_t);
    const size_t wts_bytes = size_t(kTp2MaxRows) * size_t(kTp2MaxUsedHalf) * sizeof(float);

    auto fail_cleanup = [&]() {
        cudaSetDevice(prev_dev);
        return false;
    };

    // GPU0 allocations
    cudaSetDevice(0);
    for (int s = 0; s < kTp2Slots; ++s) {
        if (cudaMalloc(&rt.in0_buf[s], rt.mailbox_bytes) != cudaSuccess) return fail_cleanup();
    }
    if (cudaMalloc(&rt.flag0, kTp2Slots * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.seq_tx0, kTp2Slots * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.seq_rx0, kTp2Slots * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.cta_cnt0, size_t(kTp2Slots) * size_t(kTp2MaxRows) * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.d_even_ids0, ids_bytes) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.d_even_wts0, wts_bytes) != cudaSuccess) return fail_cleanup();
    cudaMemset(rt.flag0, 0, kTp2Slots * sizeof(uint32_t));
    cudaMemset(rt.seq_tx0, 0, kTp2Slots * sizeof(uint32_t));
    cudaMemset(rt.seq_rx0, 0, kTp2Slots * sizeof(uint32_t));
    cudaMemset(rt.cta_cnt0, 0, size_t(kTp2Slots) * size_t(kTp2MaxRows) * sizeof(uint32_t));

    // GPU1 allocations
    cudaSetDevice(1);
    if (cudaStreamCreate(&rt.peer_st) != cudaSuccess) return fail_cleanup();
    for (int s = 0; s < kTp2Slots; ++s) {
        if (cudaMalloc(&rt.in1_buf[s], rt.mailbox_bytes) != cudaSuccess) return fail_cleanup();
        if (cudaMalloc(&rt.in1_ids[s], ids_bytes) != cudaSuccess) return fail_cleanup();
        if (cudaMalloc(&rt.in1_wts[s], wts_bytes) != cudaSuccess) return fail_cleanup();
    }
    if (cudaMalloc(&rt.flag1, kTp2Slots * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.seq_tx1, kTp2Slots * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.seq_rx1, kTp2Slots * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.cta_cnt1, size_t(kTp2Slots) * size_t(kTp2MaxRows) * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
    cudaMemset(rt.flag1, 0, kTp2Slots * sizeof(uint32_t));
    cudaMemset(rt.seq_tx1, 0, kTp2Slots * sizeof(uint32_t));
    cudaMemset(rt.seq_rx1, 0, kTp2Slots * sizeof(uint32_t));
    cudaMemset(rt.cta_cnt1, 0, size_t(kTp2Slots) * size_t(kTp2MaxRows) * sizeof(uint32_t));

    if (cudaMalloc(&rt.x1_fp32, size_t(kTp2MaxRows) * 4096u * sizeof(float)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.y1_fp32, size_t(kTp2MaxRows) * 8192u * sizeof(float)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.h1_buf, size_t(kTp2MaxRows) * 4u * 512u * sizeof(float)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.d1_buf, size_t(kTp2MaxRows) * 4u * 2048u * sizeof(float)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.scratch1_a, size_t(16) << 20) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&rt.scratch1_b, size_t(16) << 20) != cudaSuccess) return fail_cleanup();
    rt.tab1_ints = 2u * size_t(kTp2MaxRows) * 8u + 512u;
    if (cudaMalloc(&rt.tab1, rt.tab1_ints * sizeof(int32_t)) != cudaSuccess) return fail_cleanup();

    cudaSetDevice(prev_dev);

    // Register graceful cleanup on both normal exit AND uncaught-exception terminate
    // so mtgpu 5.2.0 kernel driver never leaks GPU1 BOs!
    static bool atexit_installed = false;
    if (!atexit_installed) {
        atexit_installed = true;
        auto cleanup = []() noexcept {
            auto& r = tp2_rt();
            if (!r.ready.exchange(false, std::memory_order_acq_rel)) return;
            cudaSetDevice(0);
            (void)cudaDeviceSynchronize();
            cudaSetDevice(1);
            (void)cudaDeviceSynchronize();
            // Release all TP2 expert buffers on GPU0 & GPU1
            auto& ereg = tp2_expert_reg();
            const int ne = ereg.count.exchange(0, std::memory_order_acq_rel);
            for (int i = 0; i < ne; ++i) {
                cudaSetDevice(0);
                if (ereg.entries[i].d_slots0) cudaFree(ereg.entries[i].d_slots0);
                cudaSetDevice(1);
                if (ereg.entries[i].d_slots1) cudaFree(ereg.entries[i].d_slots1);
                if (ereg.entries[i].peer_exp_buf) cudaFree(ereg.entries[i].peer_exp_buf);
            }
            // Release GPU1 dense slabs & peer stream/workspaces
            cudaSetDevice(1);
            for (int i = 0; i < r.n_dense1_slabs; ++i) {
                if (r.dense1_slabs[i]) cudaFree(r.dense1_slabs[i]);
                r.dense1_slabs[i] = nullptr;
            }
            r.n_dense1_slabs = 0;
            for (int s = 0; s < kTp2Slots; ++s) {
                if (r.in1_buf[s]) cudaFree(r.in1_buf[s]);
                if (r.in1_ids[s]) cudaFree(r.in1_ids[s]);
                if (r.in1_wts[s]) cudaFree(r.in1_wts[s]);
            }
            if (r.flag1) cudaFree(r.flag1);
            if (r.seq_tx1) cudaFree(r.seq_tx1);
            if (r.seq_rx1) cudaFree(r.seq_rx1);
            if (r.cta_cnt1) cudaFree(r.cta_cnt1);
            if (r.x1_fp32) cudaFree(r.x1_fp32);
            if (r.y1_fp32) cudaFree(r.y1_fp32);
            if (r.h1_buf) cudaFree(r.h1_buf);
            if (r.d1_buf) cudaFree(r.d1_buf);
            if (r.scratch1_a) cudaFree(r.scratch1_a);
            if (r.scratch1_b) cudaFree(r.scratch1_b);
            if (r.tab1) cudaFree(r.tab1);
            if (r.peer_st) cudaStreamDestroy(r.peer_st);
            (void)cudaDeviceDisablePeerAccess(0);
            cudaSetDevice(0);
            for (int s = 0; s < kTp2Slots; ++s) {
                if (r.in0_buf[s]) cudaFree(r.in0_buf[s]);
            }
            if (r.flag0) cudaFree(r.flag0);
            if (r.seq_tx0) cudaFree(r.seq_tx0);
            if (r.seq_rx0) cudaFree(r.seq_rx0);
            if (r.cta_cnt0) cudaFree(r.cta_cnt0);
            if (r.d_even_ids0) cudaFree(r.d_even_ids0);
            if (r.d_even_wts0) cudaFree(r.d_even_wts0);
            (void)cudaDeviceDisablePeerAccess(1);
        };
        static void (*cleanup_fn)() noexcept = cleanup;
        std::atexit([]() noexcept { cleanup_fn(); });
        static std::terminate_handler prev_term = std::set_terminate([]() noexcept {
            cleanup_fn();
            if (prev_term) prev_term();
            std::abort();
        });
        (void)prev_term;
    }

    // Register shadow dual-GPU MUSA Graph lifecycle hooks (zero overhead when TP2 is off)
    auto& gh = herd_musa_tp2_graph_hooks();
    gh.on_begin_capture = &tp2_graph_on_begin_capture;
    gh.on_end_capture = &tp2_graph_on_end_capture;
    gh.on_instantiate = &tp2_graph_on_instantiate;
    gh.on_launch = &tp2_graph_on_launch;
    gh.on_destroy_graph = &tp2_graph_on_destroy_graph;
    gh.on_destroy_exec = &tp2_graph_on_destroy_exec;

    rt.ready.store(true, std::memory_order_release);

    const char* wname = (rt.wire_mode == Tp2WireMode::kWhtInt4) ? "WHT-INT4 (7.5x)" :
                        (rt.wire_mode == Tp2WireMode::kFp16) ? "FP16 (2x)" : "Per64-INT8 (3.88x)";
    std::fprintf(stderr,
                 "[herd-tp2] ACTIVE on 2x MTT S80: BAR2 P2P Tell-Not-Ask + %s wire + "
                 "Balanced Even/Odd Top-N/2 MoE + Tik-Tok 2-Slot Overlap + Shadow Graphs!\n",
                 wname);
    return true;
}

bool tp2_upload_dense_peer(const void* base0, const void* host_packed_hi, size_t half_bytes,
                           int n_in, int n_out_total, size_t scales_off, size_t wsums_off,
                           bool is_u4, uint32_t orig_type) noexcept {
    if (!tp2_is_ready() || !base0 || !host_packed_hi || half_bytes == 0) return false;
    auto& rt = tp2_rt();
    const size_t aligned = (half_bytes + 255u) & ~size_t(255u);
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);

    // Bump-allocate from 256 MiB slabs on GPU1 (eliminates 160+ per-tensor musaMalloc pool bloat!).
    void* dev1 = nullptr;
    if (aligned <= Tp2Runtime::kDenseSlabBytes) {
        if (rt.n_dense1_slabs == 0 || rt.dense1_slab_at + aligned > Tp2Runtime::kDenseSlabBytes) {
            if (rt.n_dense1_slabs >= Tp2Runtime::kMaxDenseSlabs) {
                cudaSetDevice(prev_dev);
                return false;
            }
            uint8_t* slab = nullptr;
            if (cudaMalloc(&slab, Tp2Runtime::kDenseSlabBytes) != cudaSuccess) {
                cudaGetLastError();
                cudaSetDevice(prev_dev);
                return false;
            }
            rt.dense1_slabs[rt.n_dense1_slabs++] = slab;
            rt.dense1_slab_at = 0;
        }
        dev1 = rt.dense1_slabs[rt.n_dense1_slabs - 1] + rt.dense1_slab_at;
        rt.dense1_slab_at += aligned;
    } else {
        if (cudaMalloc(&dev1, half_bytes) != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(prev_dev);
            return false;
        }
    }
    if (cudaMemcpy(dev1, host_packed_hi, half_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        cudaSetDevice(prev_dev);
        return false;
    }
    rt.dense1_used_bytes += aligned;
    rt.dense1_tensors += 1;
    cudaSetDevice(prev_dev);

    Tp2DenseMeta meta{};
    meta.base0 = base0;
    meta.base1 = dev1;
    meta.n_in = n_in;
    meta.n_out = n_out_total;
    meta.scales_off = scales_off;
    meta.wsums_off = wsums_off;
    meta.is_u4 = is_u4;
    meta.orig_type = orig_type;
    tp2_dense_reg().insert(meta);
    return true;
}

const Tp2DenseMeta* tp2_lookup_dense(const void* base0) noexcept {
    if (!tp2_is_ready()) return nullptr;
    return tp2_dense_reg().find(base0);
}

void tp2_clear_dense_range(const void* base0, size_t bytes) noexcept {
    tp2_dense_reg().clear_range(base0, bytes);
}

bool tp2_alloc_peer_experts(const void* engine_key, int n_layers, int n_expert_total,
                            int n_expert0, int n_expert1,
                            int n_embd, int n_ff, size_t gate_off, size_t up_off, size_t down_off,
                            size_t gu_scales_off, size_t gu_wsums_off,
                            size_t d_scales_off, size_t d_wsums_off,
                            size_t slot_bytes, uint64_t layer_mask,
                            size_t peer_total_bytes, uint8_t** out_peer_exp_ptr) noexcept {
    if (!tp2_is_ready() || !engine_key || !out_peer_exp_ptr ||
        n_expert0 <= 0 || n_expert1 <= 0 || n_expert0 + n_expert1 != n_expert_total) return false;
    const size_t slot_table0_bytes = size_t(n_layers) * size_t(n_expert0) * sizeof(void*);
    const size_t slot_table1_bytes = size_t(n_layers) * size_t(n_expert1) * sizeof(void*);

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    void** d_slots0 = nullptr;
    void** d_slots1 = nullptr;
    uint8_t* peer_exp = nullptr;

    cudaSetDevice(0);
    if (cudaMalloc(&d_slots0, slot_table0_bytes) != cudaSuccess) {
        cudaGetLastError(); cudaSetDevice(prev_dev); return false;
    }
    cudaSetDevice(1);
    if (cudaMalloc(&d_slots1, slot_table1_bytes) != cudaSuccess ||
        cudaMalloc(&peer_exp, peer_total_bytes + 256u) != cudaSuccess) {
        cudaGetLastError();
        if (d_slots1) cudaFree(d_slots1);
        cudaSetDevice(0); cudaFree(d_slots0);
        cudaSetDevice(prev_dev);
        return false;
    }
    cudaMemset(peer_exp, 0, peer_total_bytes + 256u);
    cudaSetDevice(prev_dev);

    Tp2ExpertContext ctx{};
    ctx.engine_key = engine_key;
    ctx.n_embd = n_embd;
    ctx.n_ff = n_ff;
    ctx.n_expert_total = n_expert_total;
    ctx.n_expert0 = n_expert0;
    ctx.n_expert1 = n_expert1;
    ctx.n_layers = n_layers;
    ctx.gate_off = gate_off;
    ctx.up_off = up_off;
    ctx.down_off = down_off;
    ctx.gu_scales_off = gu_scales_off;
    ctx.gu_wsums_off = gu_wsums_off;
    ctx.d_scales_off = d_scales_off;
    ctx.d_wsums_off = d_wsums_off;
    ctx.slot_bytes = slot_bytes;
    ctx.layer_mask = layer_mask;
    ctx.d_slots0 = d_slots0;
    ctx.d_slots1 = d_slots1;
    ctx.peer_exp_buf = peer_exp;
    ctx.peer_exp_bytes = peer_total_bytes;

    auto& reg = tp2_expert_reg();
    reg.acq();
    if (auto* existing = reg.find_mut(engine_key)) {
        *existing = ctx;
    } else {
        const int n = reg.count.load(std::memory_order_relaxed);
        if (n < Tp2ExpertRegistry::kMax) {
            reg.entries[n] = ctx;
            reg.count.store(n + 1, std::memory_order_release);
        }
    }
    reg.rel();

    *out_peer_exp_ptr = peer_exp;
    return true;
}

bool tp2_upload_slot_tables(const void* engine_key,
                            const void* const* h_slots0, size_t entries0,
                            const void* const* h_slots1, size_t entries1) noexcept {
    auto& reg = tp2_expert_reg();
    reg.acq();
    Tp2ExpertContext* ctx = reg.find_mut(engine_key);
    reg.rel();
    if (!ctx) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(0);
    const auto e0 = cudaMemcpy(ctx->d_slots0, h_slots0, entries0 * sizeof(void*), cudaMemcpyHostToDevice);
    cudaSetDevice(1);
    const auto e1 = cudaMemcpy(ctx->d_slots1, h_slots1, entries1 * sizeof(void*), cudaMemcpyHostToDevice);
    cudaSetDevice(prev_dev);
    return (e0 == cudaSuccess && e1 == cudaSuccess);
}

const Tp2ExpertContext* tp2_lookup_experts(const void* engine_key, int il) noexcept {
    if (!tp2_is_ready()) return nullptr;
    return tp2_expert_reg().find(engine_key, il);
}

void tp2_release_engine(const void* engine_key) noexcept {
    auto& reg = tp2_expert_reg();
    reg.acq();
    int n = reg.count.load(std::memory_order_relaxed);
    int dst = 0;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    for (int i = 0; i < n; ++i) {
        if (reg.entries[i].engine_key == engine_key) {
            cudaSetDevice(0);
            if (reg.entries[i].d_slots0) cudaFree(reg.entries[i].d_slots0);
            cudaSetDevice(1);
            if (reg.entries[i].d_slots1) cudaFree(reg.entries[i].d_slots1);
            if (reg.entries[i].peer_exp_buf) cudaFree(reg.entries[i].peer_exp_buf);
        } else {
            if (dst != i) reg.entries[dst] = reg.entries[i];
            ++dst;
        }
    }
    reg.count.store(dst, std::memory_order_release);
    cudaSetDevice(prev_dev);
    reg.rel();
}

// ============================================================================
// 5. Column-Parallel TP=2 Dense GEMV / GEMM (with Tik-Tok 2-Slot Overlap!)
// ============================================================================

static bool run_local_dense_half(const void* base, int n_in, int half_out,
                                 size_t scales_off, size_t wsums_off, bool is_u4, uint32_t orig_type,
                                 const float* x, float* y, int rows, float out_scale,
                                 void* x_sc, size_t x_sc_bytes, cudaStream_t st) {
    if (is_u4) {
        ImmaU4DenseMeta m{};
        m.base = base;
        m.n_in = n_in;
        m.n_out = half_out;
        m.scales_off = scales_off;
        m.wsums_off = wsums_off;
        m.orig_type = orig_type;
        if (rows <= 31) {
            return imma_u4_dense_decode(m, x, y, rows, st, x_sc, x_sc_bytes, nullptr, out_scale);
        }
        return imma_u4_dense_prefill(m, x, y, rows, x_sc, x_sc_bytes, st, out_scale);
    }
    ImmaU8Meta m{};
    m.base = base;
    m.n_in = n_in;
    m.n_out = half_out;
    m.scales_off = scales_off;
    m.wsums_off = wsums_off;
    m.orig_type = orig_type;
    if (rows <= 31) {
        return imma_u8_decode(m, x, y, rows, st, x_sc, x_sc_bytes, nullptr, nullptr, nullptr, out_scale, 1.0f);
    }
    return imma_u8_prefill(m, x, y, rows, x_sc, x_sc_bytes, st, out_scale);
}

// Note: Column-Parallel writes contiguous [rows, half_out] on GPU0 into y0 (strided by n_out)
// when rows > 1. For rows == 1, y0[0..half_out) and y0[half_out..n_out) are already contiguous!
__global__ void __launch_bounds__(256)
tp2_scatter_half_rows_kernel(const float* __restrict__ src_half, float* __restrict__ dst_full,
                             int rows, int half_out, int full_out) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows || c >= half_out) return;
    dst_full[size_t(r) * size_t(full_out) + size_t(c)] = src_half[size_t(r) * size_t(half_out) + size_t(c)];
}

bool tp2_dense_forward(const Tp2DenseMeta& w, const float* x0, float* y0, int rows,
                       float out_scale, void* x_scratch0, size_t x_scratch0_bytes,
                       void* stream0) noexcept {
    auto& rt = tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !x0 || !y0 || !stream0) return false;
    if (rows < 1 || (w.n_in & 63) != 0 || (w.n_out & 127) != 0) return false;
    const int half_out = w.n_out / 2;
    if (half_out > 8192 || w.n_in > 4096) return false;

    cudaStream_t st0 = static_cast<cudaStream_t>(stream0);
    cudaStream_t st1 = rt.peer_st;
    const Tp2WireMode wm = rt.wire_mode;

    // For rows == 1: single-slot ultra-low-latency direct write into y0[0..half_out) & y0[half_out..n_out)!
    if (rows == 1) {
        const int slot = 2;
        cudaSetDevice(0);
        launch_push_compressed(wm, x0, rt.in1_buf[slot], rt.cta_cnt0, rt.seq_tx0, rt.flag1, 1, w.n_in, slot, st0);

        // GPU1: wait X -> compute hi half -> push compressed Y_hi back to GPU0!
        cudaSetDevice(1);
        tp2_wait_flag_kernel<<<1, 32, 0, st1>>>(rt.flag1, rt.seq_rx1, slot);
        launch_unpack_inbox<false>(wm, rt.in1_buf[slot], rt.x1_fp32, 1, w.n_in, w.n_in, 0, st1);
        run_local_dense_half(w.base1, w.n_in, half_out, w.scales_off, w.wsums_off, w.is_u4, w.orig_type,
                             rt.x1_fp32, rt.y1_fp32, 1, out_scale, rt.scratch1_a, size_t(16) << 20, st1);
        launch_push_compressed(wm, rt.y1_fp32, rt.in0_buf[slot], rt.cta_cnt1, rt.seq_tx1, rt.flag0, 1, half_out, slot, st1);

        // GPU0: compute lo half concurrently while GPU1 works, then harvest Y_hi directly into y0 + half_out!
        cudaSetDevice(0);
        run_local_dense_half(w.base0, w.n_in, half_out, w.scales_off, w.wsums_off, w.is_u4, w.orig_type,
                             x0, y0, 1, out_scale, x_scratch0, x_scratch0_bytes, st0);
        tp2_wait_flag_kernel<<<1, 32, 0, st0>>>(rt.flag0, rt.seq_rx0, slot);
        launch_unpack_inbox<false>(wm, rt.in0_buf[slot], y0, 1, half_out, w.n_out, half_out, st0);
        return true;
    }

    // For rows >= 2: Tik-Tok 2-slot ping-pong (splits each chunk into m0 + m1)!
    // Chunk safely so each half fits both GPU0's temporary staging (in0_buf[0/1]) and x_scratch0!
    const int max_by_mb = int(rt.mailbox_bytes / std::max<size_t>(size_t(half_out) * sizeof(float), 1u));
    const size_t per_row_x = w.is_u4
        ? (imma_u4_x_per256_bytes(w.n_in, 64) / 64u + 64u)
        : (imma_u8_x_scratch_bytes(w.n_in, 64) / 64u + 64u);
    const int max_by_xsc = (x_scratch0_bytes > 0)
        ? int(x_scratch0_bytes / std::max<size_t>(per_row_x, 1u))
        : 24;
    const int max_half = std::max(1, std::min({kTp2MaxRows / 2, max_by_mb, std::max(1, max_by_xsc)}));
    const int max_chunk = std::max(2, std::min(kTp2MaxRows, 2 * max_half));
    float* tmp_lo[2] = {reinterpret_cast<float*>(rt.in0_buf[0]), reinterpret_cast<float*>(rt.in0_buf[1])};
    const int d_slot[2] = {2, 3};

    for (int base_r = 0; base_r < rows; base_r += max_chunk) {
        const int cur_rows = std::min(max_chunk, rows - base_r);
        if (cur_rows == 1) {
            const int slot = 2;
            const float* xc = x0 + size_t(base_r) * size_t(w.n_in);
            float* yc = y0 + size_t(base_r) * size_t(w.n_out);
            cudaSetDevice(0);
            launch_push_compressed(wm, xc, rt.in1_buf[slot], rt.cta_cnt0, rt.seq_tx0, rt.flag1, 1, w.n_in, slot, st0);
            cudaSetDevice(1);
            tp2_wait_flag_kernel<<<1, 32, 0, st1>>>(rt.flag1, rt.seq_rx1, slot);
            launch_unpack_inbox<false>(wm, rt.in1_buf[slot], rt.x1_fp32, 1, w.n_in, w.n_in, 0, st1);
            run_local_dense_half(w.base1, w.n_in, half_out, w.scales_off, w.wsums_off, w.is_u4, w.orig_type,
                                 rt.x1_fp32, rt.y1_fp32, 1, out_scale, rt.scratch1_a, size_t(16) << 20, st1);
            launch_push_compressed(wm, rt.y1_fp32, rt.in0_buf[slot], rt.cta_cnt1, rt.seq_tx1, rt.flag0, 1, half_out, slot, st1);
            cudaSetDevice(0);
            run_local_dense_half(w.base0, w.n_in, half_out, w.scales_off, w.wsums_off, w.is_u4, w.orig_type,
                                 xc, yc, 1, out_scale, x_scratch0, x_scratch0_bytes, st0);
            tp2_wait_flag_kernel<<<1, 32, 0, st0>>>(rt.flag0, rt.seq_rx0, slot);
            launch_unpack_inbox<false>(wm, rt.in0_buf[slot], yc, 1, half_out, w.n_out, half_out, st0);
            continue;
        }
        const int m0 = cur_rows / 2;
        const int m1 = cur_rows - m0;
        const int r_off[2] = {base_r, base_r + m0};
        const int r_cnt[2] = {m0, m1};

        // Tik-Tok launch schedule:
        // 1. GPU0 pushes Tik (slot 2) -> GPU1 starts Tik immediately
        // 2. GPU0 computes lo Tik -> GPU0 pushes Tok (slot 3) -> GPU1 queues Tok right after Tik
        // 3. GPU0 computes lo Tok (while GPU1 transfers Tik result & computes Tok!)
        // 4. GPU0 scatters lo Tik + unpacks hi Tik (already landed!) + scatters lo Tok + unpacks hi Tok!
        cudaSetDevice(0);
        launch_push_compressed(wm, x0 + size_t(r_off[0]) * size_t(w.n_in),
                               rt.in1_buf[d_slot[0]], rt.cta_cnt0, rt.seq_tx0, rt.flag1, r_cnt[0], w.n_in, d_slot[0], st0);

        // Queue GPU1 Tik + Tok
        cudaSetDevice(1);
        for (int s = 0; s < 2; ++s) {
            const int sl = d_slot[s];
            const int mc = r_cnt[s];
            tp2_wait_flag_kernel<<<1, 32, 0, st1>>>(rt.flag1, rt.seq_rx1, sl);
            launch_unpack_inbox<false>(wm, rt.in1_buf[sl], rt.x1_fp32, mc, w.n_in, w.n_in, 0, st1);
            run_local_dense_half(w.base1, w.n_in, half_out, w.scales_off, w.wsums_off, w.is_u4, w.orig_type,
                                 rt.x1_fp32, rt.y1_fp32, mc, out_scale, rt.scratch1_a, size_t(16) << 20, st1);
            launch_push_compressed(wm, rt.y1_fp32, rt.in0_buf[sl], rt.cta_cnt1, rt.seq_tx1, rt.flag0, mc, half_out, sl, st1);
        }

        // GPU0 computes lo Tik, pushes Tok, computes lo Tok, then harvests both!
        cudaSetDevice(0);
        run_local_dense_half(w.base0, w.n_in, half_out, w.scales_off, w.wsums_off, w.is_u4, w.orig_type,
                             x0 + size_t(r_off[0]) * size_t(w.n_in), tmp_lo[0], r_cnt[0], out_scale,
                             x_scratch0, x_scratch0_bytes, st0);
        launch_push_compressed(wm, x0 + size_t(r_off[1]) * size_t(w.n_in),
                               rt.in1_buf[d_slot[1]], rt.cta_cnt0, rt.seq_tx0, rt.flag1, r_cnt[1], w.n_in, d_slot[1], st0);
        run_local_dense_half(w.base0, w.n_in, half_out, w.scales_off, w.wsums_off, w.is_u4, w.orig_type,
                             x0 + size_t(r_off[1]) * size_t(w.n_in), tmp_lo[1], r_cnt[1], out_scale,
                             x_scratch0, x_scratch0_bytes, st0);

        for (int s = 0; s < 2; ++s) {
            const int sl = d_slot[s];
            const int mc = r_cnt[s];
            float* y_dst = y0 + size_t(r_off[s]) * size_t(w.n_out);
            tp2_scatter_half_rows_kernel<<<dim3((half_out + 255) / 256, mc), 256, 0, st0>>>(
                tmp_lo[s], y_dst, mc, half_out, w.n_out);
            tp2_wait_flag_kernel<<<1, 32, 0, st0>>>(rt.flag0, rt.seq_rx0, sl);
            launch_unpack_inbox<false>(wm, rt.in0_buf[sl], y_dst, mc, half_out, w.n_out, half_out, st0);
        }
    }
    return true;
}

// ============================================================================
// 6. Balanced Split Top-(N/2) + Top-(N/2) EP=2 MoE Decode & Prefill (with Tik-Tok!)
// ============================================================================

static ImmaU4ExpertLayer make_part_layer_info(const Tp2ExpertContext& ctx, int n_exp_local) noexcept {
    ImmaU4ExpertLayer info{};
    info.engine_key = ctx.engine_key;
    info.n_embd = ctx.n_embd;
    info.n_ff = ctx.n_ff;
    info.n_expert = n_exp_local;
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

bool tp2_moe_decode_balanced(const Tp2ExpertContext& ctx, int layer_idx,
                             const float* rl0, const float* xn0, float* h0, float* d0, float* fo0,
                             void* x_scratch0, size_t x_scratch0_bytes,
                             void* h_scratch0, size_t h_scratch0_bytes,
                             int rows, int n_used_total, float clamp_limit,
                             void* stream0) noexcept {
    auto& rt = tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !rl0 || !xn0 || !h0 || !d0 || !fo0 || !stream0) return false;
    if (rows < 1 || rows > 31 || (n_used_total & 1) != 0 || n_used_total > 2 * kTp2MaxUsedHalf) return false;

    const int k_half = n_used_total / 2;
    const ImmaU4ExpertLayer info0 = make_part_layer_info(ctx, ctx.n_expert0);
    const ImmaU4ExpertLayer info1 = make_part_layer_info(ctx, ctx.n_expert1);
    const void* const* slots0 = ctx.d_slots0 + size_t(layer_idx) * size_t(ctx.n_expert0);
    const void* const* slots1 = ctx.d_slots1 + size_t(layer_idx) * size_t(ctx.n_expert1);
    cudaStream_t st0 = static_cast<cudaStream_t>(stream0);
    cudaStream_t st1 = rt.peer_st;
    const Tp2WireMode wm = rt.wire_mode;

    // Single-token (G1): ultra-low-latency direct BAR2 P2P Tell-Not-Ask!
    if (rows == 1) {
        const int slot = 0;
        cudaSetDevice(0);
        // 1. Balanced Partition Top-4 + Top-4 route -> pushes ids1/wts1 straight to GPU1!
        tp2_balanced_even_odd_route_kernel<<<1, 256, 0, st0>>>(
            rl0, rt.d_even_ids0, rt.d_even_wts0, rt.in1_ids[slot], rt.in1_wts[slot],
            1, ctx.n_expert_total, ctx.n_expert0, k_half);
        // 2. Push compressed xn0 (2.1 KiB INT8 or 1.08 KiB WHT-INT4) + signal flag1[0]
        //    (signal guarantees both ids1/wts1 AND xn0 have landed on GPU1!).
        launch_push_compressed(wm, xn0, rt.in1_buf[slot], rt.cta_cnt0, rt.seq_tx0, rt.flag1, 1, ctx.n_embd, slot, st0);

        // 3. GPU1: wait flag1[0] -> unpack X -> run 4 GPU1 U4 experts -> weighted sum -> push compressed fo1 back!
        cudaSetDevice(1);
        tp2_wait_flag_kernel<<<1, 32, 0, st1>>>(rt.flag1, rt.seq_rx1, slot);
        launch_unpack_inbox<false>(wm, rt.in1_buf[slot], rt.x1_fp32, 1, ctx.n_embd, ctx.n_embd, 0, st1);
        imma_u4_moe_decode(info1, slots1, rt.in1_ids[slot], rt.x1_fp32, rt.h1_buf, rt.d1_buf,
                           rt.scratch1_a, size_t(16) << 20, rt.scratch1_b, size_t(16) << 20,
                           1, k_half, clamp_limit, st1);
        tp2_moe_weighted_sum_kernel<false><<<dim3((ctx.n_embd + 255) / 256, 1), 256, 0, st1>>>(
            rt.d1_buf, rt.in1_wts[slot], rt.y1_fp32, ctx.n_embd, k_half, 1);
        launch_push_compressed(wm, rt.y1_fp32, rt.in0_buf[slot], rt.cta_cnt1, rt.seq_tx1, rt.flag0, 1, ctx.n_embd, slot, st1);

        // 4. GPU0 concurrently runs 4 GPU0 U4 experts + adds into fo0, then harvests GPU1's fo1_partial into fo0!
        cudaSetDevice(0);
        imma_u4_moe_decode(info0, slots0, rt.d_even_ids0, xn0, h0, d0,
                           x_scratch0, x_scratch0_bytes, h_scratch0, h_scratch0_bytes,
                           1, k_half, clamp_limit, st0);
        tp2_moe_weighted_sum_kernel<true><<<dim3((ctx.n_embd + 255) / 256, 1), 256, 0, st0>>>(
            d0, rt.d_even_wts0, fo0, ctx.n_embd, k_half, 1);
        tp2_wait_flag_kernel<<<1, 32, 0, st0>>>(rt.flag0, rt.seq_rx0, slot);
        launch_unpack_inbox<true>(wm, rt.in0_buf[slot], fo0, 1, ctx.n_embd, ctx.n_embd, 0, st0);
        return true;
    }

    // B2+ (rows >= 2): Tik-Tok 2-Slot Ping-Pong Overlap!
    // Compute Tik on GPU0 while GPU1 runs Tik -> push Tok -> compute Tok on GPU0 while GPU1 pushes back Tik & runs Tok!
    const int m0 = rows / 2;
    const int m1 = rows - m0;
    const int r_off[2] = {0, m0};
    const int r_cnt[2] = {m0, m1};

    // GPU0 pushes Tik (slot 0)
    cudaSetDevice(0);
    tp2_balanced_even_odd_route_kernel<<<m0, 256, 0, st0>>>(
        rl0, rt.d_even_ids0, rt.d_even_wts0, rt.in1_ids[0], rt.in1_wts[0],
        m0, ctx.n_expert_total, ctx.n_expert0, k_half);
    launch_push_compressed(wm, xn0, rt.in1_buf[0], rt.cta_cnt0, rt.seq_tx0, rt.flag1, m0, ctx.n_embd, 0, st0);

    // Queue GPU1 Tik (slot 0) + Tok (slot 1)
    cudaSetDevice(1);
    for (int s = 0; s < 2; ++s) {
        const int mc = r_cnt[s];
        tp2_wait_flag_kernel<<<1, 32, 0, st1>>>(rt.flag1, rt.seq_rx1, s);
        launch_unpack_inbox<false>(wm, rt.in1_buf[s], rt.x1_fp32, mc, ctx.n_embd, ctx.n_embd, 0, st1);
        imma_u4_moe_decode(info1, slots1, rt.in1_ids[s], rt.x1_fp32, rt.h1_buf, rt.d1_buf,
                           rt.scratch1_a, size_t(16) << 20, rt.scratch1_b, size_t(16) << 20,
                           mc, k_half, clamp_limit, st1);
        tp2_moe_weighted_sum_kernel<false><<<dim3((ctx.n_embd + 255) / 256, mc), 256, 0, st1>>>(
            rt.d1_buf, rt.in1_wts[s], rt.y1_fp32, ctx.n_embd, k_half, mc);
        launch_push_compressed(wm, rt.y1_fp32, rt.in0_buf[s], rt.cta_cnt1, rt.seq_tx1, rt.flag0, mc, ctx.n_embd, s, st1);
    }

    // GPU0: compute GPU0 Tik -> push Tok -> compute GPU0 Tok -> harvest Tik (0 wait!) & Tok!
    cudaSetDevice(0);
    imma_u4_moe_decode(info0, slots0, rt.d_even_ids0, xn0, h0, d0,
                       x_scratch0, x_scratch0_bytes, h_scratch0, h_scratch0_bytes,
                       m0, k_half, clamp_limit, st0);
    tp2_moe_weighted_sum_kernel<true><<<dim3((ctx.n_embd + 255) / 256, m0), 256, 0, st0>>>(
        d0, rt.d_even_wts0, fo0, ctx.n_embd, k_half, m0);

    // Push Tok (slot 1)
    const size_t tok_id_off = size_t(m0) * size_t(k_half);
    tp2_balanced_even_odd_route_kernel<<<m1, 256, 0, st0>>>(
        rl0 + size_t(m0) * size_t(ctx.n_expert_total),
        rt.d_even_ids0 + tok_id_off, rt.d_even_wts0 + tok_id_off,
        rt.in1_ids[1], rt.in1_wts[1], m1, ctx.n_expert_total, ctx.n_expert0, k_half);
    launch_push_compressed(wm, xn0 + size_t(m0) * size_t(ctx.n_embd),
                           rt.in1_buf[1], rt.cta_cnt0, rt.seq_tx0, rt.flag1, m1, ctx.n_embd, 1, st0);

    // Compute GPU0 Tok
    imma_u4_moe_decode(info0, slots0, rt.d_even_ids0 + tok_id_off, xn0 + size_t(m0) * size_t(ctx.n_embd),
                       h0, d0, x_scratch0, x_scratch0_bytes, h_scratch0, h_scratch0_bytes,
                       m1, k_half, clamp_limit, st0);
    tp2_moe_weighted_sum_kernel<true><<<dim3((ctx.n_embd + 255) / 256, m1), 256, 0, st0>>>(
        d0, rt.d_even_wts0 + tok_id_off, fo0 + size_t(m0) * size_t(ctx.n_embd), ctx.n_embd, k_half, m1);

    // Harvest Tik (slot 0) and Tok (slot 1)
    for (int s = 0; s < 2; ++s) {
        tp2_wait_flag_kernel<<<1, 32, 0, st0>>>(rt.flag0, rt.seq_rx0, s);
        launch_unpack_inbox<true>(wm, rt.in0_buf[s], fo0 + size_t(r_off[s]) * size_t(ctx.n_embd),
                                  r_cnt[s], ctx.n_embd, ctx.n_embd, 0, st0);
    }
    return true;
}

bool tp2_moe_prefill_balanced(const Tp2ExpertContext& ctx, int layer_idx,
                              const float* rl0, const float* xn0,
                              float* hx0, float* dx0, float* fo0,
                              void* mq0, size_t mq0_bytes,
                              void* mq2_0, size_t mq2_0_bytes,
                              int32_t* tab0, size_t tab0_ints,
                              int rows, int n_used_total, float clamp_limit,
                              void* stream0) noexcept {
    auto& rt = tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !rl0 || !xn0 || !hx0 || !dx0 || !fo0 || !stream0) return false;
    if (rows < 1 || rows > kTp2MaxRows || (n_used_total & 1) != 0 || n_used_total > 2 * kTp2MaxUsedHalf) return false;

    const int k_half = n_used_total / 2;
    const ImmaU4ExpertLayer info0 = make_part_layer_info(ctx, ctx.n_expert0);
    const ImmaU4ExpertLayer info1 = make_part_layer_info(ctx, ctx.n_expert1);
    const void* const* slots0 = ctx.d_slots0 + size_t(layer_idx) * size_t(ctx.n_expert0);
    const void* const* slots1 = ctx.d_slots1 + size_t(layer_idx) * size_t(ctx.n_expert1);
    cudaStream_t st0 = static_cast<cudaStream_t>(stream0);
    cudaStream_t st1 = rt.peer_st;
    const Tp2WireMode wm = rt.wire_mode;

    // Split large prefill into Tik & Tok micro-batches (rows >= 64) to overlap BAR2 P2P with IMMA!
    const int n_chunks = (rows >= 64) ? 2 : 1;
    const int m0 = (n_chunks == 2) ? (rows / 2) : rows;
    const int m1 = rows - m0;
    const int r_off[2] = {0, m0};
    const int r_cnt[2] = {m0, m1};

    // Step 1: GPU0 routes & pushes Tik (slot 0)
    cudaSetDevice(0);
    tp2_balanced_even_odd_route_kernel<<<m0, 256, 0, st0>>>(
        rl0, rt.d_even_ids0, rt.d_even_wts0, rt.in1_ids[0], rt.in1_wts[0],
        m0, ctx.n_expert_total, ctx.n_expert0, k_half);
    launch_push_compressed(wm, xn0, rt.in1_buf[0], rt.cta_cnt0, rt.seq_tx0, rt.flag1, m0, ctx.n_embd, 0, st0);

    // Step 2: Queue GPU1 for all chunks
    cudaSetDevice(1);
    for (int s = 0; s < n_chunks; ++s) {
        const int mc = r_cnt[s];
        tp2_wait_flag_kernel<<<1, 32, 0, st1>>>(rt.flag1, rt.seq_rx1, s);
        launch_unpack_inbox<false>(wm, rt.in1_buf[s], rt.x1_fp32, mc, ctx.n_embd, ctx.n_embd, 0, st1);
        imma_u4_moe_prefill(info1, slots1, rt.in1_ids[s], rt.x1_fp32, rt.h1_buf, rt.d1_buf,
                            rt.scratch1_a, size_t(16) << 20, rt.scratch1_b, size_t(16) << 20,
                            rt.tab1, rt.tab1_ints, mc, k_half, clamp_limit, st1);
        tp2_moe_weighted_sum_kernel<false><<<dim3((ctx.n_embd + 255) / 256, mc), 256, 0, st1>>>(
            rt.d1_buf, rt.in1_wts[s], rt.y1_fp32, ctx.n_embd, k_half, mc);
        launch_push_compressed(wm, rt.y1_fp32, rt.in0_buf[s], rt.cta_cnt1, rt.seq_tx1, rt.flag0, mc, ctx.n_embd, s, st1);
    }

    // Step 3: GPU0 computes Tik -> pushes Tok -> computes Tok -> harvests both!
    cudaSetDevice(0);
    imma_u4_moe_prefill(info0, slots0, rt.d_even_ids0, xn0, hx0, dx0,
                        mq0, mq0_bytes, mq2_0, mq2_0_bytes, tab0, tab0_ints,
                        m0, k_half, clamp_limit, st0);
    tp2_moe_weighted_sum_kernel<true><<<dim3((ctx.n_embd + 255) / 256, m0), 256, 0, st0>>>(
        dx0, rt.d_even_wts0, fo0, ctx.n_embd, k_half, m0);

    if (n_chunks == 2) {
        const size_t tok_id_off = size_t(m0) * size_t(k_half);
        tp2_balanced_even_odd_route_kernel<<<m1, 256, 0, st0>>>(
            rl0 + size_t(m0) * size_t(ctx.n_expert_total),
            rt.d_even_ids0 + tok_id_off, rt.d_even_wts0 + tok_id_off,
            rt.in1_ids[1], rt.in1_wts[1], m1, ctx.n_expert_total, ctx.n_expert0, k_half);
        launch_push_compressed(wm, xn0 + size_t(m0) * size_t(ctx.n_embd),
                               rt.in1_buf[1], rt.cta_cnt0, rt.seq_tx0, rt.flag1, m1, ctx.n_embd, 1, st0);

        imma_u4_moe_prefill(info0, slots0, rt.d_even_ids0 + tok_id_off,
                            xn0 + size_t(m0) * size_t(ctx.n_embd), hx0, dx0,
                            mq0, mq0_bytes, mq2_0, mq2_0_bytes, tab0, tab0_ints,
                            m1, k_half, clamp_limit, st0);
        tp2_moe_weighted_sum_kernel<true><<<dim3((ctx.n_embd + 255) / 256, m1), 256, 0, st0>>>(
            dx0, rt.d_even_wts0 + tok_id_off, fo0 + size_t(m0) * size_t(ctx.n_embd), ctx.n_embd, k_half, m1);
    }

    for (int s = 0; s < n_chunks; ++s) {
        tp2_wait_flag_kernel<<<1, 32, 0, st0>>>(rt.flag0, rt.seq_rx0, s);
        launch_unpack_inbox<true>(wm, rt.in0_buf[s], fo0 + size_t(r_off[s]) * size_t(ctx.n_embd),
                                  r_cnt[s], ctx.n_embd, ctx.n_embd, 0, st0);
    }
    return true;
}

// ============================================================================
// 7. Shadow Dual-GPU MUSA Graph Hooks (called from cuda_runtime_api.h shim)
// ============================================================================

void tp2_graph_on_begin_capture(void* stream0) noexcept {
    if (!tp2_is_ready()) return;
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    if (cur_dev != 0) return;

    auto& sg = shadow_graphs();
    sg.acq();
    if (!sg.capturing) {
        sg.capturing = true;
        sg.capture_stream0 = stream0;
        sg.rel();
        cudaSetDevice(1);
        musaStreamBeginCapture(static_cast<musaStream_t>(tp2_rt().peer_st), musaStreamCaptureModeRelaxed);
        cudaSetDevice(0);
    } else {
        sg.rel();
    }
}

void tp2_graph_on_end_capture(void* stream0, void* graph0) noexcept {
    if (!tp2_is_ready()) return;
    auto& sg = shadow_graphs();
    sg.acq();
    const bool mine = sg.capturing && sg.capture_stream0 == stream0;
    if (mine) {
        sg.capturing = false;
        sg.capture_stream0 = nullptr;
    }
    sg.rel();
    if (!mine) return;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);
    musaGraph_t g1 = nullptr;
    const auto err = musaStreamEndCapture(static_cast<musaStream_t>(tp2_rt().peer_st), &g1);
    if (err != musaSuccess) (void)musaGetLastError();
    cudaSetDevice(prev_dev);

    if (err == musaSuccess && g1 && graph0) {
        size_t n_nodes = 0;
        (void)musaGraphGetNodes(g1, nullptr, &n_nodes);
        if (n_nodes > 0) {
            sg.acq();
            ShadowGraphMap::put(sg.graphs, sg.n_graphs, graph0, g1);
            sg.rel();
        } else {
            // Do not keep/instantiate empty GPU1 graphs (avoids wasting ~25 MiB/graph in MUSA 4.3).
            cudaSetDevice(1);
            (void)musaGraphDestroy(g1);
            (void)musaGetLastError();
            cudaSetDevice(prev_dev);
        }
    } else if (g1) {
        cudaSetDevice(1);
        (void)musaGraphDestroy(g1);
        (void)musaGetLastError();
        cudaSetDevice(prev_dev);
    }
}

void tp2_graph_on_instantiate(void* graph0, void* exec0) noexcept {
    if (!tp2_is_ready() || !graph0 || !exec0) return;
    auto& sg = shadow_graphs();
    sg.acq();
    void* g1 = ShadowGraphMap::get(sg.graphs, sg.n_graphs, graph0);
    sg.rel();
    if (!g1) return;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);
    musaGraphExec_t ge1 = nullptr;
    const auto err = musaGraphInstantiateWithFlags(&ge1, static_cast<musaGraph_t>(g1), 0);
    if (err != musaSuccess) (void)musaGetLastError();
    cudaSetDevice(prev_dev);
    if (err == musaSuccess && ge1) {
        sg.acq();
        ShadowGraphMap::put(sg.execs, sg.n_execs, exec0, ge1);
        sg.rel();
    }
}

void tp2_graph_on_launch(void* exec0, void* /*stream0*/) noexcept {
    if (!tp2_is_ready() || !exec0) return;
    auto& sg = shadow_graphs();
    sg.acq();
    void* ge1 = ShadowGraphMap::get(sg.execs, sg.n_execs, exec0);
    sg.rel();
    if (!ge1) return;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);
    const auto err = musaGraphLaunch(static_cast<musaGraphExec_t>(ge1), static_cast<musaStream_t>(tp2_rt().peer_st));
    if (err != musaSuccess) (void)musaGetLastError();
    cudaSetDevice(prev_dev);
}

void tp2_graph_on_destroy_graph(void* graph0) noexcept {
    if (!graph0) return;
    auto& sg = shadow_graphs();
    sg.acq();
    void* g1 = ShadowGraphMap::pop(sg.graphs, sg.n_graphs, graph0);
    sg.rel();
    if (g1) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(1);
        (void)musaGraphDestroy(static_cast<musaGraph_t>(g1));
        (void)musaGetLastError();
        cudaSetDevice(prev_dev);
    }
}

void tp2_graph_on_destroy_exec(void* exec0) noexcept {
    if (!exec0) return;
    auto& sg = shadow_graphs();
    sg.acq();
    void* ge1 = ShadowGraphMap::pop(sg.execs, sg.n_execs, exec0);
    sg.rel();
    if (ge1) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(1);
        (void)musaGraphExecDestroy(static_cast<musaGraphExec_t>(ge1));
        (void)musaGetLastError();
        cudaSetDevice(prev_dev);
    }
}

} // namespace herd::grouped_moe

#endif // defined(__MUSA_BUILD__)
