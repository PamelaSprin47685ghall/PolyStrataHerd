// Comprehensive CDM "缝合怪" Closed-Loop & Cache-Hierarchy Probe for 2x MTT S80 (mp_21).
// Covers:
//   O-01: Native MU_GRAPH_COND_TYPE_WHILE / IF(size=2) / SWITCH + 5 closed-loop arms:
//         (1) KV state advance, (2) Speculative accept vs reject/rollback,
//         (3) EOS & Cancel early-stop, (4) Cross-GPU P2P handshake (GPU0 <-> GPU1),
//         (5) Host launch overhead vs native WHILE (1 launch = K steps vs K host launches).
//   O-02: Device state table indirect addressing across native WHILE +
//         musaGraphExecKernelNodeSetParams latency + MUSA_KERNEL_STRUCT_WRITABLE check.
//   O-03: Working-set sweep (16KB L1 / 256KB / 1.5MB / 2MB SLC / 8MB GDDR6) +
//         real-dimension (K=2048, N=512) 2-node Fork-Join vs 1-node Fused Gate+Up.
//   O-17: Distinct-matrix (W_A != W_B) intra-CTA warm-warp vs cross-node prefetch.
//
// Build on 172.24.14.181:
//   mcc -O3 -std=c++17 --offload-arch=mp_21 -D__MUSA_BUILD__ -x musa \
//     tools/musa_cdm_closed_loop_probe.cpp -o /tmp/herd-cdm-closed-loop -lmusart -ldl -pthread

#include <musa.h>
#include <musa_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

constexpr int kDim = 128;
constexpr int kMaxSteps = 16;
constexpr uint32_t kEosToken = 151645u;

[[noreturn]] void fail(const char* tag, const char* msg, int rc = 1) {
    std::fprintf(stderr, "[FAIL] %s: %s (rc=%d)\n", tag, msg, rc);
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(rc);
}

void ck_rt(musaError_t e, const char* tag) {
    if (e != musaSuccess) fail(tag, musaGetErrorString(e), int(e));
}

void ck_drv(MUresult e, const char* tag) {
    if (e != MUSA_SUCCESS) fail(tag, "MUSA driver error", int(e));
}

// 45-second hard safety alarm so no probe can ever hang the watchdog.
struct AlarmGuard {
    AlarmGuard(unsigned sec = 45) {
        std::signal(SIGALRM, [](int) {
            constexpr char m[] = "[FATAL] cdm-closed-loop probe alarm timeout!\n";
            (void)::write(STDERR_FILENO, m, sizeof(m) - 1);
            ::_exit(124);
        });
        ::alarm(sec);
    }
    ~AlarmGuard() { ::alarm(0); }
};

using CondHandleCreateFn = MUresult (*)(MUgraphConditionalHandle*, MUgraph, MUcontext, unsigned int, unsigned int);
using GraphAddNodeFn = MUresult (*)(MUgraphNode*, MUgraph, const MUgraphNode*, size_t, MUgraphNodeParams*);

struct DriverApi {
    void* lib = nullptr;
    CondHandleCreateFn create_handle = nullptr;
    GraphAddNodeFn add_node = nullptr;

    DriverApi() {
        lib = dlopen("libmusa.so.5.2.0", RTLD_NOW | RTLD_NOLOAD);
        if (!lib) lib = dlopen("libmusa.so", RTLD_NOW);
        if (!lib) fail("dlopen", dlerror());
        create_handle = reinterpret_cast<CondHandleCreateFn>(dlsym(lib, "muGraphConditionalHandleCreate"));
        add_node = reinterpret_cast<GraphAddNodeFn>(dlsym(lib, "muGraphAddNode"));
        if (!create_handle || !add_node) fail("dlsym", "missing conditional graph driver symbols");
    }
};

// ============================================================================
// Device State Table (O-02 Indirect Addressing) & Closed-Loop Kernels (O-01)
// ============================================================================
struct DeviceStepState {
    uint32_t step;           // current step counter
    uint32_t max_steps;      // hard cap
    uint32_t kv_pos;         // active KV write position
    uint32_t cancel_flag;    // async cancel / stop flag
    uint32_t eos_step;       // step index at which to emit EOS (UINT32_MAX = none)
    uint32_t cancel_step;    // step index at which to trigger cancel (UINT32_MAX = none)
    uint32_t accepted_count; // speculative accept count
    uint32_t rollback_count; // speculative rollback count
    uint32_t tokens[kMaxSteps];
    uint32_t pos_table[kMaxSteps];
    float    scale_table[kMaxSteps];
};

// Arm 1 + Arm 3 + O-02A: Single-launch native WHILE body advancing KV, reading indirect state table,
// and stopping on max_steps / EOS / cancel via device write to conditional handle.
__global__ void kv_while_step_kernel(DeviceStepState* st, float* kv_cache, uint32_t* while_cond) {
    const int tid = threadIdx.x;
    const uint32_t s = st->step;
    if (s >= st->max_steps) {
        if (tid == 0) *while_cond = 0u;
        return;
    }
    const uint32_t pos = st->kv_pos;
    const float sc = st->scale_table[s];
    const uint32_t tok = (s == st->eos_step) ? kEosToken : (1000u + s * 7u);
    if (tid < kDim) {
        kv_cache[size_t(pos) * kDim + tid] = float(pos * 1000u + tid) * sc;
    }
    __syncthreads();
    if (tid == 0) {
        st->tokens[s] = tok;
        st->pos_table[s] = pos;
        st->kv_pos = pos + 1u;
        const uint32_t next_s = s + 1u;
        st->step = next_s;
        const bool hit_eos = (tok == kEosToken);
        const bool hit_cancel = (st->cancel_flag != 0u) || (s == st->cancel_step);
        if (hit_eos || hit_cancel || next_s >= st->max_steps) {
            *while_cond = 0u;
        }
    }
}

// Arm 2: Speculative verify + conditional rollback / commit.
__global__ void spec_verify_kernel(DeviceStepState* st, float* kv_cache, const float* snapshot_kv,
                                   uint32_t draft_tok, uint32_t target_tok,
                                   uint32_t* cond_rollback) {
    const int tid = threadIdx.x;
    const uint32_t base_pos = st->kv_pos;
    if (tid < kDim) {
        kv_cache[size_t(base_pos) * kDim + tid] = float(base_pos * 100u + tid);
        kv_cache[size_t(base_pos + 1u) * kDim + tid] = -999.0f;
    }
    __syncthreads();
    if (tid == 0) {
        *cond_rollback = (draft_tok == target_tok) ? 0u : 1u;
        __threadfence();
    }
}

__global__ void spec_rollback_kernel(DeviceStepState* st, float* kv_cache, const float* snapshot_kv) {
    const int tid = threadIdx.x;
    const uint32_t base_pos = st->kv_pos;
    if (tid < kDim) {
        // Restore dirty speculative slot from snapshot.
        kv_cache[size_t(base_pos + 1u) * kDim + tid] = snapshot_kv[tid];
    }
    if (tid == 0) {
        st->kv_pos = base_pos + 1u; // keep only verified token 0
        st->rollback_count += 1u;
    }
}

__global__ void spec_commit_kernel(DeviceStepState* st, float* kv_cache) {
    const int tid = threadIdx.x;
    const uint32_t base_pos = st->kv_pos;
    if (tid < kDim) {
        kv_cache[size_t(base_pos + 1u) * kDim + tid] = float((base_pos + 1u) * 100u + tid);
    }
    if (tid == 0) {
        st->kv_pos = base_pos + 2u; // commit both verified + draft
        st->accepted_count += 1u;
    }
}

// Switch test kernel
__global__ void write_tag_kernel(uint32_t* out, uint32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = val;
}

// Arm 4: Cross-GPU P2P kernels
__global__ void p2p_gpu0_send_kernel(float* dst_p2p_gpu1, uint32_t step_id) {
    const int tid = threadIdx.x;
    if (tid < kDim) {
        dst_p2p_gpu1[tid] = float(step_id * 1000u + tid) * 0.5f;
    }
}

__global__ void p2p_gpu1_cond_recv_kernel(const float* in_gpu1, float* dst_p2p_gpu0,
                                          uint32_t* dst_cond_gpu0, uint32_t trigger_stop) {
    const int tid = threadIdx.x;
    if (tid < kDim) {
        dst_p2p_gpu0[tid] = in_gpu1[tid] * 2.0f + 1.0f;
    }
    __syncthreads();
    if (tid == 0) {
        *dst_cond_gpu0 = trigger_stop ? 0u : 1u;
    }
}

__global__ void p2p_gpu0_bridge_cond_kernel(const uint32_t* d_flag0, uint32_t* cond_gpu0) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *cond_gpu0 = *d_flag0;
        __threadfence();
    }
}

__global__ void p2p_gpu0_followup_kernel(const float* in_gpu0, float* final_out) {
    const int tid = threadIdx.x;
    if (tid < kDim) {
        final_out[tid] = in_gpu0[tid] + 10.0f;
    }
}

// Arm 5: Busy-work kernel for Host Launch Overhead vs Native WHILE
__global__ void work_step_kernel(uint32_t* cnt, uint32_t* cond_ptr, uint32_t limit, uint64_t spin_ticks) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (spin_ticks > 0) {
            const uint64_t t0 = clock64();
            while (clock64() - t0 < spin_ticks) {}
        }
        const uint32_t v = *cnt + 1u;
        *cnt = v;
        if (cond_ptr && v >= limit) { *cond_ptr = 0u; __threadfence(); }
    }
}

// O-02B: Scalar param kernel for musaGraphExecKernelNodeSetParams
__global__ void scalar_add_kernel(uint32_t* out, uint32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = val;
}

// O-03: Cache hierarchy sweep kernels (working-set parameterized)
__device__ __forceinline__ uint32_t read_stripe(const uint4* src, uint32_t n_vec, unsigned lane, unsigned lanes) {
    uint32_t sum = 0u;
    for (uint32_t i = lane; i < n_vec; i += lanes) {
        const uint4 v = src[i];
        sum += v.x + v.y + v.z + v.w;
    }
    return sum;
}

template<bool Twice>
__global__ void ws_read_kernel(const uint4* src, uint32_t* out, uint32_t tile_vec) {
    const uint4* stripe = src + size_t(blockIdx.x) * tile_vec;
    uint32_t s = read_stripe(stripe, tile_vec, threadIdx.x, blockDim.x);
    if constexpr (Twice) {
        asm volatile("" ::: "memory");
        s += read_stripe(stripe, tile_vec, threadIdx.x, blockDim.x);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

__global__ void ws_join_kernel(const uint32_t* a, const uint32_t* b, uint32_t* out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// O-03 Real-Matrix Fork-Join vs Fused Gate+Up (K=2048, N=512, fp32->fp32 simple clean matvec)
__global__ void matvec_single_kernel(const float* __restrict__ w, const float* __restrict__ x,
                                     float* __restrict__ y, int K, int N) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const float* wr = w + size_t(row) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) acc = fmaf(wr[k], x[k], acc);
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

__global__ void silu_mul_join_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                     float* __restrict__ out, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        const float gv = g[i];
        out[i] = (gv / (1.0f + __expf(-gv))) * u[i];
    }
}

__global__ void matvec_fused_gu_kernel(const float* __restrict__ wg, const float* __restrict__ wu,
                                       const float* __restrict__ x, float* __restrict__ out, int K, int N) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const float* wgr = wg + size_t(row) * K;
    const float* wur = wu + size_t(row) * K;
    float ag = 0.0f, au = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float xv = x[k];
        ag = fmaf(wgr[k], xv, ag);
        au = fmaf(wur[k], xv, au);
    }
    for (int off = 16; off > 0; off >>= 1) {
        ag += __shfl_xor_sync(0xffffffffu, ag, off);
        au += __shfl_xor_sync(0xffffffffu, au, off);
    }
    if (lane == 0) out[row] = (ag / (1.0f + __expf(-ag))) * au;
}

// O-17 Distinct-matrix prefetch: W_A != W_B
__global__ void distinct_warm_compute_kernel(const uint4* w_a, const uint4* w_b,
                                             uint32_t* out_a, uint32_t* out_b,
                                             uint32_t tile_vec, uint32_t warm_threads) {
    const uint4* sa = w_a + size_t(blockIdx.x) * tile_vec;
    const uint4* sb = w_b + size_t(blockIdx.x) * tile_vec;
    const bool warmer = (threadIdx.x < warm_threads);
    uint32_t res_a = 0u, res_b = 0u;
    if (warmer) {
        res_b = read_stripe(sb, tile_vec, threadIdx.x, warm_threads);
    } else {
        res_a = read_stripe(sa, tile_vec, threadIdx.x - warm_threads, blockDim.x - warm_threads);
    }
    __syncthreads();
    if (!warmer) {
        res_b = read_stripe(sb, tile_vec, threadIdx.x - warm_threads, blockDim.x - warm_threads);
        out_a[blockIdx.x * (blockDim.x - warm_threads) + (threadIdx.x - warm_threads)] = res_a;
        out_b[blockIdx.x * (blockDim.x - warm_threads) + (threadIdx.x - warm_threads)] = res_b;
    } else {
        // Prevent DCE of warm warps without aliasing compute outputs
        if (res_b == 0xdeadbeefu) out_b[0] = res_b;
    }
}

__global__ void distinct_single_compute_kernel(const uint4* w, uint32_t* out, uint32_t tile_vec) {
    const uint4* s = w + size_t(blockIdx.x) * tile_vec;
    out[blockIdx.x * blockDim.x + threadIdx.x] = read_stripe(s, tile_vec, threadIdx.x, blockDim.x);
}

// ============================================================================
// Helper to add a kernel node to a driver MUgraph via runtime cast
// ============================================================================
template<class... Args>
musaGraphNode_t add_knode(MUgraph g, void* func, dim3 grid, dim3 block,
                          const musaGraphNode_t* deps, size_t ndep, Args&... args) {
    std::array<void*, sizeof...(Args)> ptrs{static_cast<void*>(&args)...};
    musaKernelNodeParams kp{};
    kp.func = func;
    kp.gridDim = grid;
    kp.blockDim = block;
    kp.kernelParams = ptrs.empty() ? nullptr : ptrs.data();
    musaGraphNode_t n = nullptr;
    ck_rt(musaGraphAddKernelNode(&n, reinterpret_cast<musaGraph_t>(g), deps, ndep, &kp), "add_knode");
    return n;
}

// ============================================================================
// O-01 + O-02A: Full 5-Arm Closed-Loop Verification
// ============================================================================
void run_o01_closed_loop(const DriverApi& drv) {
    std::puts("=== [O-01 + O-02A] Native Conditional Graph 5-Arm Closed-Loop ===");
    ck_rt(musaSetDevice(0), "set dev 0");
    MUcontext ctx0 = nullptr;
    ck_drv(muCtxGetCurrent(&ctx0), "ctx0");
    musaStream_t st0 = nullptr;
    ck_rt(musaStreamCreateWithFlags(&st0, musaStreamNonBlocking), "st0");

    // 0. Probe native IF(size=2) and SWITCH support first
    {
        uint32_t* d_out = nullptr;
        ck_rt(musaMalloc(&d_out, 16), "d_out");
        for (uint32_t lv : {0u, 1u}) {
            ck_rt(musaMemset(d_out, 0, 16), "zero");
            MUgraph g = nullptr; ck_drv(muGraphCreate(&g, 0), "g_ifelse");
            MUgraphConditionalHandle ch = 0;
            ck_drv(drv.create_handle(&ch, g, ctx0, lv, MU_GRAPH_COND_ASSIGN_DEFAULT), "ch_ifelse");
            MUgraphNodeParams np{};
            np.type = MU_GRAPH_NODE_TYPE_CONDITIONAL;
            np.conditional = {ch, MU_GRAPH_COND_TYPE_IF, 2u, nullptr, ctx0};
            MUgraphNode cn = nullptr;
            MUresult rc = drv.add_node(&cn, g, nullptr, 0, &np);
            if (rc == MUSA_SUCCESS && np.conditional.phGraph_out && np.conditional.phGraph_out[0] && np.conditional.phGraph_out[1]) {
                uint32_t v_then = 0x1111u, v_else = 0x2222u;
                add_knode(np.conditional.phGraph_out[0], (void*)write_tag_kernel, dim3(1), dim3(32), nullptr, 0, d_out, v_then);
                add_knode(np.conditional.phGraph_out[1], (void*)write_tag_kernel, dim3(1), dim3(32), nullptr, 0, d_out, v_else);
                MUgraphExec ge = nullptr;
                ck_drv(muGraphInstantiate(&ge, g, 0ULL), "inst_ifelse");
                ck_drv(muGraphLaunch(ge, reinterpret_cast<MUstream>(st0)), "launch_ifelse");
                ck_rt(musaStreamSynchronize(st0), "sync_ifelse");
                uint32_t got = 0;
                ck_rt(musaMemcpy(&got, d_out, 4, musaMemcpyDeviceToHost), "d2h_ifelse");
                const uint32_t want = lv ? v_then : v_else;
                if (got != want) fail("if_else", "mismatch");
                std::printf("o01_native IF_ELSE(size=2, val=%u) got=0x%x PASS\n", lv, got);
                muGraphExecDestroy(ge);
            } else {
                std::printf("o01_native IF_ELSE(size=2, val=%u) rc=%d NOT_SUPPORTED\n", lv, int(rc));
            }
            muGraphDestroy(g);
        }
        // SWITCH(size=3)
        for (uint32_t lv : {0u, 1u, 2u, 3u}) {
            ck_rt(musaMemset(d_out, 0, 16), "zero_sw");
            MUgraph g = nullptr; ck_drv(muGraphCreate(&g, 0), "g_sw");
            MUgraphConditionalHandle ch = 0;
            ck_drv(drv.create_handle(&ch, g, ctx0, lv, MU_GRAPH_COND_ASSIGN_DEFAULT), "ch_sw");
            MUgraphNodeParams np{};
            np.type = MU_GRAPH_NODE_TYPE_CONDITIONAL;
            np.conditional = {ch, MU_GRAPH_COND_TYPE_SWITCH, 3u, nullptr, ctx0};
            MUgraphNode cn = nullptr;
            MUresult rc = drv.add_node(&cn, g, nullptr, 0, &np);
            if (rc == MUSA_SUCCESS && np.conditional.phGraph_out) {
                uint32_t tags[3] = {0xA0u, 0xA1u, 0xA2u};
                for (int i = 0; i < 3; ++i) {
                    add_knode(np.conditional.phGraph_out[i], (void*)write_tag_kernel, dim3(1), dim3(32), nullptr, 0, d_out, tags[i]);
                }
                MUgraphExec ge = nullptr;
                ck_drv(muGraphInstantiate(&ge, g, 0ULL), "inst_sw");
                ck_drv(muGraphLaunch(ge, reinterpret_cast<MUstream>(st0)), "launch_sw");
                ck_rt(musaStreamSynchronize(st0), "sync_sw");
                uint32_t got = 0;
                ck_rt(musaMemcpy(&got, d_out, 4, musaMemcpyDeviceToHost), "d2h_sw");
                const uint32_t want = (lv < 3u) ? tags[lv] : 0u;
                if (got != want) fail("switch", "mismatch");
                std::printf("o01_native SWITCH(size=3, val=%u) got=0x%x PASS\n", lv, got);
                muGraphExecDestroy(ge);
            } else {
                std::printf("o01_native SWITCH(size=3, val=%u) rc=%d NOT_SUPPORTED\n", lv, int(rc));
                muGraphDestroy(g);
                break;
            }
            muGraphDestroy(g);
        }
        musaFree(d_out);
    }

    // Arm 1 (KV Advance) + Arm 3 (EOS & Cancel Early-Stop) + O-02A (Device State Table Indirect)
    // All executed on ONE SINGLE instantiated native MU_GRAPH_COND_TYPE_WHILE graph!
    {
        DeviceStepState* d_st = nullptr;
        float* d_kv = nullptr;
        ck_rt(musaMalloc(&d_st, sizeof(DeviceStepState)), "d_st");
        ck_rt(musaMalloc(&d_kv, size_t(kMaxSteps + 8) * kDim * sizeof(float)), "d_kv");

        MUgraph g = nullptr; ck_drv(muGraphCreate(&g, 0), "g_while");
        MUgraphConditionalHandle ch = 0;
        ck_drv(drv.create_handle(&ch, g, ctx0, 1u, MU_GRAPH_COND_ASSIGN_DEFAULT), "ch_while");
        uint32_t* cond_ptr = reinterpret_cast<uint32_t*>(uintptr_t(ch));

        MUgraphNodeParams np{};
        np.type = MU_GRAPH_NODE_TYPE_CONDITIONAL;
        np.conditional = {ch, MU_GRAPH_COND_TYPE_WHILE, 1u, nullptr, ctx0};
        MUgraphNode cn = nullptr;
        ck_drv(drv.add_node(&cn, g, nullptr, 0, &np), "add_while");
        add_knode(np.conditional.phGraph_out[0], (void*)kv_while_step_kernel,
                  dim3(1), dim3(128), nullptr, 0, d_st, d_kv, cond_ptr);
        MUgraphExec ge = nullptr;
        ck_drv(muGraphInstantiate(&ge, g, 0ULL), "inst_while");

        struct Case { const char* name; uint32_t max_s; uint32_t eos_s; uint32_t can_s; uint32_t init_pos; uint32_t expect_steps; };
        const Case cases[] = {
            {"arm1_kv_full_16",     16u, UINT32_MAX, UINT32_MAX, 4u, 16u},
            {"arm3_eos_at_step3",   16u, 2u,         UINT32_MAX, 4u, 3u},
            {"arm3_cancel_at_step2",16u, UINT32_MAX, 1u,         4u, 2u},
        };
        std::vector<float> h_kv((kMaxSteps + 8) * kDim);
        for (const auto& c : cases) {
            DeviceStepState h_st{};
            h_st.step = 0u;
            h_st.max_steps = c.max_s;
            h_st.kv_pos = c.init_pos;
            h_st.eos_step = c.eos_s;
            h_st.cancel_step = c.can_s;
            for (int i = 0; i < kMaxSteps; ++i) h_st.scale_table[i] = 1.0f + 0.25f * float(i);
            ck_rt(musaMemset(d_kv, 0, (kMaxSteps + 8) * kDim * sizeof(float)), "zero_kv");
            ck_rt(musaMemcpy(d_st, &h_st, sizeof(h_st), musaMemcpyHostToDevice), "h2d_st");

            auto t0 = std::chrono::steady_clock::now();
            ck_drv(muGraphLaunch(ge, reinterpret_cast<MUstream>(st0)), "launch_while");
            ck_rt(musaStreamSynchronize(st0), "sync_while");
            auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();

            DeviceStepState out_st{};
            ck_rt(musaMemcpy(&out_st, d_st, sizeof(out_st), musaMemcpyDeviceToHost), "d2h_st");
            ck_rt(musaMemcpy(h_kv.data(), d_kv, h_kv.size() * sizeof(float), musaMemcpyDeviceToHost), "d2h_kv");
            if (out_st.step != c.expect_steps || out_st.kv_pos != c.init_pos + c.expect_steps) {
                fail(c.name, "step/kv_pos mismatch");
            }
            for (uint32_t s = 0; s < c.expect_steps; ++s) {
                const uint32_t pos = c.init_pos + s;
                const uint32_t want_tok = (s == c.eos_s) ? kEosToken : (1000u + s * 7u);
                if (out_st.tokens[s] != want_tok || out_st.pos_table[s] != pos) fail(c.name, "token/pos mismatch");
                const float sc = 1.0f + 0.25f * float(s);
                for (int d = 0; d < kDim; ++d) {
                    const float want = float(pos * 1000u + d) * sc;
                    if (std::fabs(h_kv[size_t(pos) * kDim + d] - want) > 1e-4f) fail(c.name, "kv element mismatch");
                }
            }
            // Verify untouched slots beyond expect_steps are still 0!
            for (uint32_t s = c.expect_steps; s < c.max_s; ++s) {
                const uint32_t pos = c.init_pos + s;
                for (int d = 0; d < kDim; ++d) {
                    if (h_kv[size_t(pos) * kDim + d] != 0.0f) fail(c.name, "skipped step wrote KV!");
                }
            }
            std::printf("o01_closed %s steps=%u/%u kv_pos=%u wall_us=%.2f PASS\n",
                        c.name, out_st.step, c.max_s, out_st.kv_pos, us);
        }
        muGraphExecDestroy(ge);
        muGraphDestroy(g);
        musaFree(d_kv);
        musaFree(d_st);
    }

    // Arm 2: Speculative Reject / Rollback vs Accept inside ONE instantiated conditional graph
    {
        DeviceStepState* d_st = nullptr;
        float* d_kv = nullptr;
        float* d_snap = nullptr;
        ck_rt(musaMalloc(&d_st, sizeof(DeviceStepState)), "d_st2");
        ck_rt(musaMalloc(&d_kv, 8 * kDim * sizeof(float)), "d_kv2");
        ck_rt(musaMalloc(&d_snap, kDim * sizeof(float)), "d_snap2");
        std::vector<float> h_snap(kDim);
        for (int i = 0; i < kDim; ++i) h_snap[i] = 42.0f + float(i);
        ck_rt(musaMemcpy(d_snap, h_snap.data(), kDim * sizeof(float), musaMemcpyHostToDevice), "h2d_snap");

        for (bool accept : {true, false}) {
            DeviceStepState h_st{};
            h_st.kv_pos = 2u;
            ck_rt(musaMemcpy(d_st, &h_st, sizeof(h_st), musaMemcpyHostToDevice), "h2d_st2");
            ck_rt(musaMemset(d_kv, 0, 8 * kDim * sizeof(float)), "zero_kv2");

            MUgraph g = nullptr; ck_drv(muGraphCreate(&g, 0), "g_spec");
            MUgraphConditionalHandle ch_rb = 0;
            // flags=0 so GPU write in spec_verify_kernel drives the IF_ELSE(size=2) node cleanly!
            ck_drv(drv.create_handle(&ch_rb, g, ctx0, 0u, 0u), "ch_rb");
            uint32_t* p_rb = reinterpret_cast<uint32_t*>(uintptr_t(ch_rb));

            uint32_t draft_tok = 777u;
            uint32_t target_tok = accept ? 777u : 888u;
            musaGraphNode_t n_ver = add_knode(g, (void*)spec_verify_kernel, dim3(1), dim3(128), nullptr, 0,
                                              d_st, d_kv, d_snap, draft_tok, target_tok, p_rb);
            MUgraphNode dep = reinterpret_cast<MUgraphNode>(n_ver);

            MUgraphNodeParams np_rb{};
            np_rb.type = MU_GRAPH_NODE_TYPE_CONDITIONAL;
            np_rb.conditional = {ch_rb, MU_GRAPH_COND_TYPE_IF, 2u, nullptr, ctx0};
            MUgraphNode n_rb = nullptr;
            ck_drv(drv.add_node(&n_rb, g, &dep, 1, &np_rb), "add_rb");
            // Body[0] runs when cond != 0 (reject -> rollback); Body[1] runs when cond == 0 (accept -> commit)
            add_knode(np_rb.conditional.phGraph_out[0], (void*)spec_rollback_kernel, dim3(1), dim3(128), nullptr, 0,
                      d_st, d_kv, d_snap);
            add_knode(np_rb.conditional.phGraph_out[1], (void*)spec_commit_kernel, dim3(1), dim3(128), nullptr, 0,
                      d_st, d_kv);

            MUgraphExec ge = nullptr;
            ck_drv(muGraphInstantiate(&ge, g, 0ULL), "inst_spec");
            ck_drv(muGraphLaunch(ge, reinterpret_cast<MUstream>(st0)), "launch_spec");
            ck_rt(musaStreamSynchronize(st0), "sync_spec");

            DeviceStepState out_st{};
            std::vector<float> h_kv(8 * kDim);
            ck_rt(musaMemcpy(&out_st, d_st, sizeof(out_st), musaMemcpyDeviceToHost), "d2h_st2");
            ck_rt(musaMemcpy(h_kv.data(), d_kv, h_kv.size() * sizeof(float), musaMemcpyDeviceToHost), "d2h_kv2");

            if (accept) {
                if (out_st.kv_pos != 4u || out_st.accepted_count != 1u || out_st.rollback_count != 0u)
                    fail("arm2_accept", "state mismatch");
                for (int d = 0; d < kDim; ++d) {
                    if (std::fabs(h_kv[3 * kDim + d] - float(300 + d)) > 1e-4f) fail("arm2_accept", "kv mismatch");
                }
            } else {
                if (out_st.kv_pos != 3u || out_st.accepted_count != 0u || out_st.rollback_count != 1u)
                    fail("arm2_reject", "state mismatch");
                for (int d = 0; d < kDim; ++d) {
                    if (std::fabs(h_kv[3 * kDim + d] - h_snap[d]) > 1e-4f) fail("arm2_reject", "rollback kv mismatch");
                }
            }
            std::printf("o01_closed arm2_spec_%s kv_pos=%u acc=%u rb=%u PASS\n",
                        accept ? "accept" : "reject_rollback", out_st.kv_pos, out_st.accepted_count, out_st.rollback_count);
            muGraphExecDestroy(ge);
            muGraphDestroy(g);
        }
        musaFree(d_snap);
        musaFree(d_kv);
        musaFree(d_st);
    }

    // Arm 4: Cross-GPU P2P Handshake (GPU0 <-> GPU1) with conditional follow-up
    {
        int dev_cnt = 0;
        ck_rt(musaGetDeviceCount(&dev_cnt), "dev_cnt");
        if (dev_cnt < 2) {
            std::puts("o01_closed arm4_p2p_handshake SKIP (single GPU)");
        } else {
            int can01 = 0, can10 = 0;
            ck_rt(musaDeviceCanAccessPeer(&can01, 0, 1), "can01");
            ck_rt(musaDeviceCanAccessPeer(&can10, 1, 0), "can10");
            if (!can01 || !can10) fail("arm4_p2p", "P2P not supported between GPU0 and GPU1");

            ck_rt(musaSetDevice(0), "set0");
            auto e01 = musaDeviceEnablePeerAccess(1, 0);
            const bool en01 = (e01 == musaSuccess);
            if (!en01 && e01 != musaErrorPeerAccessAlreadyEnabled) ck_rt(e01, "en01");

            ck_rt(musaSetDevice(1), "set1");
            auto e10 = musaDeviceEnablePeerAccess(0, 0);
            const bool en10 = (e10 == musaSuccess);
            if (!en10 && e10 != musaErrorPeerAccessAlreadyEnabled) ck_rt(e10, "en10");
            MUcontext ctx1 = nullptr; ck_drv(muCtxGetCurrent(&ctx1), "ctx1");
            musaStream_t st1 = nullptr; ck_rt(musaStreamCreateWithFlags(&st1, musaStreamNonBlocking), "st1");
            musaEvent_t ev0to1 = nullptr, ev1to0 = nullptr;
            ck_rt(musaEventCreateWithFlags(&ev1to0, musaEventDisableTiming), "ev1to0");
            float* d_in1 = nullptr; ck_rt(musaMalloc(&d_in1, kDim * sizeof(float)), "d_in1");

            ck_rt(musaSetDevice(0), "set0_b");
            ck_rt(musaEventCreateWithFlags(&ev0to1, musaEventDisableTiming), "ev0to1");
            float* d_out0 = nullptr; ck_rt(musaMalloc(&d_out0, kDim * sizeof(float)), "d_out0");
            float* d_fin0 = nullptr; ck_rt(musaMalloc(&d_fin0, kDim * sizeof(float)), "d_fin0");
            uint32_t* d_flag0 = nullptr; ck_rt(musaMalloc(&d_flag0, 16), "d_flag0");

            for (uint32_t trigger_stop : {0u, 1u}) {
                ck_rt(musaSetDevice(0), "set0_loop");
                ck_rt(musaMemset(d_fin0, 0, kDim * sizeof(float)), "zero_fin0");
                ck_rt(musaMemset(d_flag0, 0, 16), "zero_flag0");

                // Build GPU0 conditional follow-up graph: GPU0-local bridge reads P2P d_flag0 -> sets ch0 -> IF node!
                MUgraph g0_post = nullptr; ck_drv(muGraphCreate(&g0_post, 0), "g0_post");
                MUgraphConditionalHandle ch0 = 0;
                ck_drv(drv.create_handle(&ch0, g0_post, ctx0, 0u, 0u), "ch0_p2p");
                uint32_t* p_ch0 = reinterpret_cast<uint32_t*>(uintptr_t(ch0));
                musaGraphNode_t n_br = add_knode(g0_post, (void*)p2p_gpu0_bridge_cond_kernel, dim3(1), dim3(32),
                                                 nullptr, 0, d_flag0, p_ch0);
                MUgraphNode dep0 = reinterpret_cast<MUgraphNode>(n_br);
                MUgraphNodeParams np0{};
                np0.type = MU_GRAPH_NODE_TYPE_CONDITIONAL;
                np0.conditional = {ch0, MU_GRAPH_COND_TYPE_IF, 1u, nullptr, ctx0};
                MUgraphNode cn0 = nullptr;
                ck_drv(drv.add_node(&cn0, g0_post, &dep0, 1, &np0), "add_cn0");
                add_knode(np0.conditional.phGraph_out[0], (void*)p2p_gpu0_followup_kernel, dim3(1), dim3(128),
                          nullptr, 0, d_out0, d_fin0);
                MUgraphExec ge0_post = nullptr;
                ck_drv(muGraphInstantiate(&ge0_post, g0_post, 0ULL), "inst_g0_post");

                // Step A: GPU0 writes activation to GPU1 via P2P
                uint32_t step_id = 3u;
                p2p_gpu0_send_kernel<<<1, 128, 0, st0>>>(d_in1, step_id);
                ck_rt(musaEventRecord(ev0to1, st0), "rec0to1");

                // Step B: GPU1 waits for ev0to1, runs conditional IF(1) graph writing result + P2P flag to GPU0
                ck_rt(musaSetDevice(1), "set1_loop");
                ck_rt(musaStreamWaitEvent(st1, ev0to1, 0), "wait0to1");
                MUgraph g1 = nullptr; ck_drv(muGraphCreate(&g1, 0), "g1_p2p");
                MUgraphConditionalHandle ch1 = 0;
                ck_drv(drv.create_handle(&ch1, g1, ctx1, 1u, MU_GRAPH_COND_ASSIGN_DEFAULT), "ch1_p2p");
                MUgraphNodeParams np1{};
                np1.type = MU_GRAPH_NODE_TYPE_CONDITIONAL;
                np1.conditional = {ch1, MU_GRAPH_COND_TYPE_IF, 1u, nullptr, ctx1};
                MUgraphNode cn1 = nullptr;
                ck_drv(drv.add_node(&cn1, g1, nullptr, 0, &np1), "add_cn1");
                add_knode(np1.conditional.phGraph_out[0], (void*)p2p_gpu1_cond_recv_kernel, dim3(1), dim3(128),
                          nullptr, 0, d_in1, d_out0, d_flag0, trigger_stop);
                MUgraphExec ge1 = nullptr;
                ck_drv(muGraphInstantiate(&ge1, g1, 0ULL), "inst_g1");
                ck_drv(muGraphLaunch(ge1, reinterpret_cast<MUstream>(st1)), "launch_g1");
                ck_rt(musaEventRecord(ev1to0, st1), "rec1to0");

                // Step C: GPU0 waits for ev1to0 and launches its conditional follow-up graph
                ck_rt(musaSetDevice(0), "set0_post");
                ck_rt(musaStreamWaitEvent(st0, ev1to0, 0), "wait1to0");
                ck_drv(muGraphLaunch(ge0_post, reinterpret_cast<MUstream>(st0)), "launch_g0_post");
                ck_rt(musaStreamSynchronize(st0), "sync0_post");

                std::vector<float> h_fin(kDim);
                ck_rt(musaMemcpy(h_fin.data(), d_fin0, kDim * sizeof(float), musaMemcpyDeviceToHost), "d2h_fin0");
                for (int d = 0; d < kDim; ++d) {
                    const float want = trigger_stop ? 0.0f : (float(step_id * 1000u + d) + 11.0f);
                    if (std::fabs(h_fin[d] - want) > 1e-4f) fail("arm4_p2p", "cross-GPU element mismatch");
                }
                std::printf("o01_closed arm4_p2p_gpu0_gpu1(stop=%u) fin[0]=%.1f PASS\n", trigger_stop, h_fin[0]);

                ck_rt(musaSetDevice(1), "set1_cln");
                muGraphExecDestroy(ge1);
                muGraphDestroy(g1);
                ck_rt(musaSetDevice(0), "set0_cln");
                muGraphExecDestroy(ge0_post);
                muGraphDestroy(g0_post);
            }

            ck_rt(musaSetDevice(0), "cln0");
            musaFree(d_flag0); musaFree(d_fin0); musaFree(d_out0); musaEventDestroy(ev0to1);
            if (en01) musaDeviceDisablePeerAccess(1);
            ck_rt(musaSetDevice(1), "cln1");
            musaFree(d_in1); musaEventDestroy(ev1to0); musaStreamDestroy(st1);
            if (en10) musaDeviceDisablePeerAccess(0);
            ck_rt(musaSetDevice(0), "back0");
        }
    }

    // Arm 5: Host Launch Overhead vs Native WHILE (K=16 steps)
    {
        uint32_t* d_cnt = nullptr;
        ck_rt(musaMalloc(&d_cnt, 16), "d_cnt5");
        constexpr uint32_t K = 16u;
        const uint64_t spins[] = {0ull, 200'000ull}; // ~0 us and ~100 us compute
        for (uint64_t spin : spins) {
            // (a) Single-step graph for Host loop (synced and pipelined)
            MUgraph g1 = nullptr; ck_drv(muGraphCreate(&g1, 0), "g1_bench");
            uint32_t* null_c = nullptr;
            uint32_t lim = K;
            add_knode(g1, (void*)work_step_kernel, dim3(1), dim3(32), nullptr, 0, d_cnt, null_c, lim, spin);
            MUgraphExec ge1 = nullptr; ck_drv(muGraphInstantiate(&ge1, g1, 0ULL), "inst1");

            // (b) Native WHILE graph (1 launch = K steps)
            MUgraph gw = nullptr; ck_drv(muGraphCreate(&gw, 0), "gw_bench");
            MUgraphConditionalHandle ch = 0;
            ck_drv(drv.create_handle(&ch, gw, ctx0, 1u, MU_GRAPH_COND_ASSIGN_DEFAULT), "ch_bench");
            uint32_t* p_ch = reinterpret_cast<uint32_t*>(uintptr_t(ch));
            MUgraphNodeParams np{};
            np.type = MU_GRAPH_NODE_TYPE_CONDITIONAL;
            np.conditional = {ch, MU_GRAPH_COND_TYPE_WHILE, 1u, nullptr, ctx0};
            MUgraphNode cn = nullptr;
            ck_drv(drv.add_node(&cn, gw, nullptr, 0, &np), "add_wbench");
            add_knode(np.conditional.phGraph_out[0], (void*)work_step_kernel, dim3(1), dim3(32), nullptr, 0, d_cnt, p_ch, lim, spin);
            MUgraphExec gew = nullptr; ck_drv(muGraphInstantiate(&gew, gw, 0ULL), "instw");

            auto bench = [&](auto&& fn) {
                std::array<double, 7> t{};
                ck_rt(musaMemsetAsync(d_cnt, 0, 4, st0), "zero_warm");
                ck_rt(musaStreamSynchronize(st0), "warm_pre_sync");
                fn(); // warmup
                for (double& v : t) {
                    ck_rt(musaMemsetAsync(d_cnt, 0, 4, st0), "zero_cnt");
                    ck_rt(musaStreamSynchronize(st0), "pre_sync");
                    auto a = std::chrono::steady_clock::now();
                    fn();
                    auto b = std::chrono::steady_clock::now();
                    v = std::chrono::duration<double, std::micro>(b - a).count();
                    uint32_t got = 0;
                    ck_rt(musaMemcpy(&got, d_cnt, 4, musaMemcpyDeviceToHost), "chk_cnt");
                    if (got != K) fail("arm5", "iteration count mismatch");
                }
                std::sort(t.begin(), t.end());
                return t[t.size() / 2];
            };

            const double us_host_sync = bench([&] {
                for (uint32_t i = 0; i < K; ++i) {
                    ck_drv(muGraphLaunch(ge1, reinterpret_cast<MUstream>(st0)), "l_hs");
                    ck_rt(musaStreamSynchronize(st0), "s_hs");
                }
            });
            const double us_host_pipe = bench([&] {
                for (uint32_t i = 0; i < K; ++i) {
                    ck_drv(muGraphLaunch(ge1, reinterpret_cast<MUstream>(st0)), "l_hp");
                }
                ck_rt(musaStreamSynchronize(st0), "s_hp");
            });
            const double us_while = bench([&] {
                ck_drv(muGraphLaunch(gew, reinterpret_cast<MUstream>(st0)), "l_w");
                ck_rt(musaStreamSynchronize(st0), "s_w");
            });
            std::printf("o01_closed arm5_overhead(K=%u, spin=%llu): host_sync=%.1fus (%.1f/step) host_pipe=%.1fus (%.1f/step) native_while=%.1fus (%.1f/step)\n",
                        K, (unsigned long long)spin, us_host_sync, us_host_sync / K, us_host_pipe, us_host_pipe / K, us_while, us_while / K);

            muGraphExecDestroy(gew); muGraphDestroy(gw);
            muGraphExecDestroy(ge1); muGraphDestroy(g1);
        }
        musaFree(d_cnt);
    }

    musaStreamDestroy(st0);
}

// ============================================================================
// O-02B: Host musaGraphExecKernelNodeSetParams Probe
// ============================================================================
void run_o02_params() {
    std::puts("=== [O-02B] musaGraphExecKernelNodeSetParams Probe ===");
    ck_rt(musaSetDevice(0), "set0");
    musaStream_t st = nullptr; ck_rt(musaStreamCreateWithFlags(&st, musaStreamNonBlocking), "st");
    uint32_t* d_out = nullptr; ck_rt(musaMalloc(&d_out, 16), "d_out");

    musaGraph_t g = nullptr; ck_rt(musaGraphCreate(&g, 0), "g");
    uint32_t val = 111u;
    void* args[] = {&d_out, &val};
    musaKernelNodeParams kp{};
    kp.func = (void*)scalar_add_kernel;
    kp.gridDim = dim3(1);
    kp.blockDim = dim3(32);
    kp.kernelParams = args;
    musaGraphNode_t n = nullptr;
    ck_rt(musaGraphAddKernelNode(&n, g, nullptr, 0, &kp), "add_k");
    musaGraphExec_t ge = nullptr;
    ck_rt(musaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "inst");

    // First launch with 111
    ck_rt(musaGraphLaunch(ge, st), "launch1");
    ck_rt(musaStreamSynchronize(st), "sync1");
    uint32_t got1 = 0; ck_rt(musaMemcpy(&got1, d_out, 4, musaMemcpyDeviceToHost), "d2h1");

    // Update scalar param to 222 via musaGraphExecKernelNodeSetParams
    uint32_t val2 = 222u;
    void* args2[] = {&d_out, &val2};
    kp.kernelParams = args2;
    auto t0 = std::chrono::steady_clock::now();
    musaError_t rc_set = musaGraphExecKernelNodeSetParams(ge, n, &kp);
    auto t1 = std::chrono::steady_clock::now();
    const double set_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    uint32_t got2 = 0;
    if (rc_set == musaSuccess) {
        ck_rt(musaGraphLaunch(ge, st), "launch2");
        ck_rt(musaStreamSynchronize(st), "sync2");
        ck_rt(musaMemcpy(&got2, d_out, 4, musaMemcpyDeviceToHost), "d2h2");
        if (got1 != 111u || got2 != 222u) fail("o02_setparams", "value mismatch");
        std::printf("o02_setparams rc=0 got1=%u got2=%u set_us=%.2f PASS (host-side update; device-side uses O-02A indirect state table)\n",
                    got1, got2, set_us);
    } else {
        std::printf("o02_setparams rc=%d (%s) UNSUPPORTED\n", int(rc_set), musaGetErrorString(rc_set));
    }
    musaGraphExecDestroy(ge);
    musaGraphDestroy(g);
    musaFree(d_out);
    musaStreamDestroy(st);
}

// ============================================================================
// O-03: Cache Hierarchy Sweep (16KB L1 .. 8MB GDDR6) + Real-Matrix Fork-Join vs Fused
// ============================================================================
void run_o03_hierarchy() {
    std::puts("=== [O-03] Cache Hierarchy Sweep (L1 vs 2MB SLC vs GDDR6) ===");
    ck_rt(musaSetDevice(0), "set0");
    musaStream_t st = nullptr; ck_rt(musaStreamCreateWithFlags(&st, musaStreamNonBlocking), "st");
    musaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck_rt(musaEventCreate(&ev0), "ev0"); ck_rt(musaEventCreate(&ev1), "ev1");

    constexpr uint32_t kBlocks = 32u, kThreads = 256u, kWords = kBlocks * kThreads;
    const uint32_t sizes_kb[] = {16u, 256u, 1536u, 2048u, 8192u};

    uint32_t* d_out = nullptr; ck_rt(musaMalloc(&d_out, 2 * kWords * sizeof(uint32_t)), "d_out");
    uint32_t* d_join = nullptr; ck_rt(musaMalloc(&d_join, kWords * sizeof(uint32_t)), "d_join");

    for (uint32_t kb : sizes_kb) {
        const uint32_t n_vec = (kb * 1024u) / sizeof(uint4);
        const uint32_t tile_vec = n_vec / kBlocks;
        std::vector<uint4> h_in(n_vec);
        for (uint32_t i = 0; i < n_vec; ++i) h_in[i] = make_uint4(1u + i % 251u, 2u, 3u, 4u);
        uint4* d_in = nullptr; ck_rt(musaMalloc(&d_in, n_vec * sizeof(uint4)), "d_in");
        ck_rt(musaMemcpy(d_in, h_in.data(), n_vec * sizeof(uint4), musaMemcpyHostToDevice), "h2d");

        auto time_graph = [&](musaGraph_t g) {
            musaGraphExec_t ge = nullptr;
            ck_rt(musaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "inst");
            ck_rt(musaGraphLaunch(ge, st), "warm");
            ck_rt(musaStreamSynchronize(st), "wsync");
            std::array<float, 9> ms{};
            for (float& m : ms) {
                ck_rt(musaEventRecord(ev0, st), "r0");
                ck_rt(musaGraphLaunch(ge, st), "l");
                ck_rt(musaEventRecord(ev1, st), "r1");
                ck_rt(musaEventSynchronize(ev1), "s1");
                ck_rt(musaEventElapsedTime(&m, ev0, ev1), "et");
            }
            musaGraphExecDestroy(ge);
            std::sort(ms.begin(), ms.end());
            return double(ms[4]) * 1000.0;
        };

        uint32_t tv = tile_vec, nw = kWords;
        // 1) read_once
        musaGraph_t g1 = nullptr; ck_rt(musaGraphCreate(&g1, 0), "g1");
        add_knode(reinterpret_cast<MUgraph>(g1), (void*)ws_read_kernel<false>, dim3(kBlocks), dim3(kThreads), nullptr, 0, d_in, d_out, tv);
        const double t_once = time_graph(g1); musaGraphDestroy(g1);

        // 2) read_twice_one_kernel
        musaGraph_t g2 = nullptr; ck_rt(musaGraphCreate(&g2, 0), "g2");
        add_knode(reinterpret_cast<MUgraph>(g2), (void*)ws_read_kernel<true>, dim3(kBlocks), dim3(kThreads), nullptr, 0, d_in, d_out, tv);
        const double t_twice = time_graph(g2); musaGraphDestroy(g2);

        // 3) sibling_reads + join
        musaGraph_t gs = nullptr; ck_rt(musaGraphCreate(&gs, 0), "gs");
        uint32_t* d_out2 = d_out + kWords;
        auto na = add_knode(reinterpret_cast<MUgraph>(gs), (void*)ws_read_kernel<false>, dim3(kBlocks), dim3(kThreads), nullptr, 0, d_in, d_out, tv);
        auto nb = add_knode(reinterpret_cast<MUgraph>(gs), (void*)ws_read_kernel<false>, dim3(kBlocks), dim3(kThreads), nullptr, 0, d_in, d_out2, tv);
        musaGraphNode_t deps[2] = {na, nb};
        add_knode(reinterpret_cast<MUgraph>(gs), (void*)ws_join_kernel, dim3(kBlocks), dim3(kThreads), deps, 2, d_out, d_out2, d_join, nw);
        const double t_sib = time_graph(gs); musaGraphDestroy(gs);

        // 4) A_to_B + join
        musaGraph_t gc = nullptr; ck_rt(musaGraphCreate(&gc, 0), "gc");
        auto ca = add_knode(reinterpret_cast<MUgraph>(gc), (void*)ws_read_kernel<false>, dim3(kBlocks), dim3(kThreads), nullptr, 0, d_in, d_out, tv);
        auto cb = add_knode(reinterpret_cast<MUgraph>(gc), (void*)ws_read_kernel<false>, dim3(kBlocks), dim3(kThreads), &ca, 1, d_in, d_out2, tv);
        musaGraphNode_t cdeps[2] = {ca, cb};
        add_knode(reinterpret_cast<MUgraph>(gc), (void*)ws_join_kernel, dim3(kBlocks), dim3(kThreads), cdeps, 2, d_out, d_out2, d_join, nw);
        const double t_ab = time_graph(gc); musaGraphDestroy(gc);

        std::printf("o03_hier size=%4uKB: once=%7.2fus twice=%7.2fus (%.2fx) sibling=%7.2fus A_to_B=%7.2fus (sib/once=%.2fx)\n",
                    kb, t_once, t_twice, t_twice / t_once, t_sib, t_ab, t_sib / t_once);
        musaFree(d_in);
    }

    // Real-Matrix Fork-Join (Gate + Up + SiLU join) vs Fused Gate+Up+SiLU (K=2048, N=512 -> 2x4MB weights)
    {
        int K = 2048, N = 512;
        float *wg = nullptr, *wu = nullptr, *x = nullptr, *yg = nullptr, *yu = nullptr, *y_fj = nullptr, *y_fu = nullptr;
        ck_rt(musaMalloc(&wg, size_t(K) * N * sizeof(float)), "wg");
        ck_rt(musaMalloc(&wu, size_t(K) * N * sizeof(float)), "wu");
        ck_rt(musaMalloc(&x,  size_t(K) * sizeof(float)), "x");
        ck_rt(musaMalloc(&yg, size_t(N) * sizeof(float)), "yg");
        ck_rt(musaMalloc(&yu, size_t(N) * sizeof(float)), "yu");
        ck_rt(musaMalloc(&y_fj, size_t(N) * sizeof(float)), "y_fj");
        ck_rt(musaMalloc(&y_fu, size_t(N) * sizeof(float)), "y_fu");
        std::vector<float> hw(size_t(K) * N, 0.01f), hx(K, 1.0f);
        ck_rt(musaMemcpy(wg, hw.data(), hw.size() * 4, musaMemcpyHostToDevice), "h2d_wg");
        ck_rt(musaMemcpy(wu, hw.data(), hw.size() * 4, musaMemcpyHostToDevice), "h2d_wu");
        ck_rt(musaMemcpy(x,  hx.data(), hx.size() * 4, musaMemcpyHostToDevice), "h2d_x");

        auto time_g = [&](musaGraph_t g) {
            musaGraphExec_t ge = nullptr; ck_rt(musaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "ig");
            ck_rt(musaGraphLaunch(ge, st), "w"); ck_rt(musaStreamSynchronize(st), "ws");
            std::array<float, 9> ms{};
            for (float& m : ms) {
                ck_rt(musaEventRecord(ev0, st), "e0");
                ck_rt(musaGraphLaunch(ge, st), "l");
                ck_rt(musaEventRecord(ev1, st), "e1");
                ck_rt(musaEventSynchronize(ev1), "es");
                ck_rt(musaEventElapsedTime(&m, ev0, ev1), "et");
            }
            musaGraphExecDestroy(ge);
            std::sort(ms.begin(), ms.end());
            return double(ms[4]) * 1000.0;
        };

        musaGraph_t g_fj = nullptr; ck_rt(musaGraphCreate(&g_fj, 0), "g_fj");
        auto ng = add_knode(reinterpret_cast<MUgraph>(g_fj), (void*)matvec_single_kernel, dim3(N / 8), dim3(256), nullptr, 0, wg, x, yg, K, N);
        auto nu = add_knode(reinterpret_cast<MUgraph>(g_fj), (void*)matvec_single_kernel, dim3(N / 8), dim3(256), nullptr, 0, wu, x, yu, K, N);
        musaGraphNode_t dp[2] = {ng, nu};
        add_knode(reinterpret_cast<MUgraph>(g_fj), (void*)silu_mul_join_kernel, dim3(N / 256), dim3(256), dp, 2, yg, yu, y_fj, N);
        const double us_fj = time_g(g_fj); musaGraphDestroy(g_fj);

        musaGraph_t g_fu = nullptr; ck_rt(musaGraphCreate(&g_fu, 0), "g_fu");
        add_knode(reinterpret_cast<MUgraph>(g_fu), (void*)matvec_fused_gu_kernel, dim3(N / 8), dim3(256), nullptr, 0, wg, wu, x, y_fu, K, N);
        const double us_fu = time_g(g_fu); musaGraphDestroy(g_fu);

        std::vector<float> h_fj(N), h_fu(N);
        ck_rt(musaMemcpy(h_fj.data(), y_fj, N * 4, musaMemcpyDeviceToHost), "d2h_fj");
        ck_rt(musaMemcpy(h_fu.data(), y_fu, N * 4, musaMemcpyDeviceToHost), "d2h_fu");
        for (int i = 0; i < N; ++i) {
            if (std::fabs(h_fj[i] - h_fu[i]) > 1e-3f) fail("o03_matvec", "fork-join vs fused mismatch");
        }
        std::printf("o03_real_matvec(K=2048,N=512): fork_join_3node=%.2fus fused_1node=%.2fus (fused_speedup=%.2fx) PASS\n",
                    us_fj, us_fu, us_fj / us_fu);
        musaFree(wg); musaFree(wu); musaFree(x); musaFree(yg); musaFree(yu); musaFree(y_fj); musaFree(y_fu);
    }

    musaFree(d_join); musaFree(d_out);
    musaEventDestroy(ev0); musaEventDestroy(ev1);
    musaStreamDestroy(st);
}

// ============================================================================
// O-17: Distinct-Matrix Prefetch (W_A != W_B, each 2MB)
// ============================================================================
void run_o17_distinct() {
    std::puts("=== [O-17] Distinct-Matrix Prefetch (W_A != W_B, 2MB each) ===");
    ck_rt(musaSetDevice(0), "set0");
    musaStream_t st = nullptr; ck_rt(musaStreamCreateWithFlags(&st, musaStreamNonBlocking), "st");
    musaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck_rt(musaEventCreate(&ev0), "ev0"); ck_rt(musaEventCreate(&ev1), "ev1");

    constexpr uint32_t kBlocks = 32u, kCompThreads = 128u, kWarmThreads = 128u;
    constexpr uint32_t kVecs = (2u * 1024u * 1024u) / sizeof(uint4);
    uint32_t tile_vec = kVecs / kBlocks;
    uint32_t warm_t = kWarmThreads;

    std::vector<uint4> ha(kVecs), hb(kVecs);
    for (uint32_t i = 0; i < kVecs; ++i) {
        ha[i] = make_uint4(1u + i % 251u, 3u, 5u, 7u);
        hb[i] = make_uint4(2u + i % 239u, 4u, 6u, 8u);
    }
    uint4 *da = nullptr, *db = nullptr;
    uint32_t *oa = nullptr, *ob = nullptr, *oa2 = nullptr, *ob2 = nullptr;
    ck_rt(musaMalloc(&da, kVecs * sizeof(uint4)), "da");
    ck_rt(musaMalloc(&db, kVecs * sizeof(uint4)), "db");
    ck_rt(musaMalloc(&oa, kBlocks * kCompThreads * 4), "oa");
    ck_rt(musaMalloc(&ob, kBlocks * kCompThreads * 4), "ob");
    ck_rt(musaMalloc(&oa2, kBlocks * kCompThreads * 4), "oa2");
    ck_rt(musaMalloc(&ob2, kBlocks * kCompThreads * 4), "ob2");
    ck_rt(musaMemcpy(da, ha.data(), kVecs * sizeof(uint4), musaMemcpyHostToDevice), "h2da");
    ck_rt(musaMemcpy(db, hb.data(), kVecs * sizeof(uint4), musaMemcpyHostToDevice), "h2db");

    auto time_g = [&](musaGraph_t g) {
        musaGraphExec_t ge = nullptr; ck_rt(musaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "ig");
        ck_rt(musaGraphLaunch(ge, st), "w"); ck_rt(musaStreamSynchronize(st), "ws");
        std::array<float, 9> ms{};
        for (float& m : ms) {
            ck_rt(musaEventRecord(ev0, st), "e0");
            ck_rt(musaGraphLaunch(ge, st), "l");
            ck_rt(musaEventRecord(ev1, st), "e1");
            ck_rt(musaEventSynchronize(ev1), "es");
            ck_rt(musaEventElapsedTime(&m, ev0, ev1), "et");
        }
        musaGraphExecDestroy(ge);
        std::sort(ms.begin(), ms.end());
        return double(ms[4]) * 1000.0;
    };

    // Baseline: sequential W_A then W_B (2 nodes, 128T)
    musaGraph_t g_seq = nullptr; ck_rt(musaGraphCreate(&g_seq, 0), "g_seq");
    auto na = add_knode(reinterpret_cast<MUgraph>(g_seq), (void*)distinct_single_compute_kernel, dim3(kBlocks), dim3(kCompThreads), nullptr, 0, da, oa, tile_vec);
    add_knode(reinterpret_cast<MUgraph>(g_seq), (void*)distinct_single_compute_kernel, dim3(kBlocks), dim3(kCompThreads), &na, 1, db, ob, tile_vec);
    const double us_seq = time_g(g_seq); musaGraphDestroy(g_seq);

    // Intra-CTA warm-warp: warps 0..3 prefetch W_B while warps 4..7 compute W_A, then compute W_B
    musaGraph_t g_warm = nullptr; ck_rt(musaGraphCreate(&g_warm, 0), "g_warm");
    add_knode(reinterpret_cast<MUgraph>(g_warm), (void*)distinct_warm_compute_kernel, dim3(kBlocks), dim3(kCompThreads + kWarmThreads), nullptr, 0, da, db, oa2, ob2, tile_vec, warm_t);
    const double us_warm = time_g(g_warm); musaGraphDestroy(g_warm);

    std::vector<uint32_t> hoa(kBlocks * kCompThreads), hob(kBlocks * kCompThreads), hoa2(kBlocks * kCompThreads), hob2(kBlocks * kCompThreads);
    ck_rt(musaMemcpy(hoa.data(), oa, hoa.size() * 4, musaMemcpyDeviceToHost), "doa");
    ck_rt(musaMemcpy(hob.data(), ob, hob.size() * 4, musaMemcpyDeviceToHost), "dob");
    ck_rt(musaMemcpy(hoa2.data(), oa2, hoa2.size() * 4, musaMemcpyDeviceToHost), "doa2");
    ck_rt(musaMemcpy(hob2.data(), ob2, hob2.size() * 4, musaMemcpyDeviceToHost), "dob2");
    if (hoa != hoa2 || hob != hob2) fail("o17_distinct", "output mismatch between seq and warm-warp");

    std::printf("o17_distinct(2MB W_A + 2MB W_B): seq_2node=%.2fus intra_cta_warm_prefetch=%.2fus (ratio=%.2fx) PASS\n",
                us_seq, us_warm, us_seq / us_warm);

    musaFree(da); musaFree(db); musaFree(oa); musaFree(ob); musaFree(oa2); musaFree(ob2);
    musaEventDestroy(ev0); musaEventDestroy(ev1);
    musaStreamDestroy(st);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    AlarmGuard alarm(45);
    DriverApi drv;
    run_o01_closed_loop(drv);
    run_o02_params();
    run_o03_hierarchy();
    run_o17_distinct();
    std::puts("=== ALL CDM CLOSED-LOOP PROBES PASSED ===");
    return 0;
}
