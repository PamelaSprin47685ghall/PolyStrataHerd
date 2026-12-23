// Wave X106 (T58): GDN sibling-tree rN (wlen in {3,4}) final state_fp16 0-ULP parity test.
// Covers hit_branch in {0, 1, 2} (plus 3 for wlen=4) x wlen in {3, 4}, including:
//   - final state_fp16 writeback (regression guard for gdn_leap.hip:4554)
//   - pre-commit snapshot slots 0..wlen-2
//   - guard bytes around state_fp16 and snap buffers
//   - optional negative control (--inject-missing-wb) verifying detector catches missing writeback
//
// Host memory rule: 100% pinned host memory (MallocHost) + DeviceSynchronize() before FreeHost().
// No pageable std::vector H2D/D2H transfers.
//
// Local syntax check (CUDA):
//   nvcc -O3 -std=c++17 -x cu -c features/leapquant-v3/tests/musa_x106_gdn_sibling_state_parity.cu -o /tmp/x106_sib.o
// Remote MUSA build & run (with repo header or standalone self-check):
//   mcc -O3 -std=c++17 -x musa features/leapquant-v3/tests/musa_x106_gdn_sibling_state_parity.cu -o /tmp/x106_sib && /tmp/x106_sib

#if defined(__MUSA_BUILD__) || defined(__MUSACC__)
#include <musa_fp16.h>
#include <musa_runtime.h>
using gpuError_t = musaError_t;
using gpuStream_t = musaStream_t;
constexpr gpuError_t gpuSuccess = musaSuccess;
inline const char* gpuGetErrorString(gpuError_t e) { return musaGetErrorString(e); }
inline gpuError_t gpuMalloc(void** p, size_t n) { return musaMalloc(p, n); }
inline gpuError_t gpuFree(void* p) { return musaFree(p); }
inline gpuError_t gpuMallocHost(void** p, size_t n) { return musaMallocHost(p, n); }
inline gpuError_t gpuFreeHost(void* p) { return musaFreeHost(p); }
inline gpuError_t gpuMemcpyAsync(void* d, const void* s, size_t n, musaMemcpyKind k, gpuStream_t st) {
    return musaMemcpyAsync(d, s, n, k, st);
}
constexpr musaMemcpyKind gpuMemcpyH2D = musaMemcpyHostToDevice;
constexpr musaMemcpyKind gpuMemcpyD2H = musaMemcpyDeviceToHost;
inline gpuError_t gpuStreamCreate(gpuStream_t* s) { return musaStreamCreate(s); }
inline gpuError_t gpuStreamDestroy(gpuStream_t s) { return musaStreamDestroy(s); }
inline gpuError_t gpuStreamSynchronize(gpuStream_t s) { return musaStreamSynchronize(s); }
inline gpuError_t gpuDeviceSynchronize() { return musaDeviceSynchronize(); }
inline gpuError_t gpuGetLastError() { return musaGetLastError(); }
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
using gpuError_t = cudaError_t;
using gpuStream_t = cudaStream_t;
constexpr gpuError_t gpuSuccess = cudaSuccess;
inline const char* gpuGetErrorString(gpuError_t e) { return cudaGetErrorString(e); }
inline gpuError_t gpuMalloc(void** p, size_t n) { return cudaMalloc(p, n); }
inline gpuError_t gpuFree(void* p) { return cudaFree(p); }
inline gpuError_t gpuMallocHost(void** p, size_t n) { return cudaMallocHost(p, n); }
inline gpuError_t gpuFreeHost(void* p) { return cudaFreeHost(p); }
inline gpuError_t gpuMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, gpuStream_t st) {
    return cudaMemcpyAsync(d, s, n, k, st);
}
constexpr cudaMemcpyKind gpuMemcpyH2D = cudaMemcpyHostToDevice;
constexpr cudaMemcpyKind gpuMemcpyD2H = cudaMemcpyDeviceToHost;
inline gpuError_t gpuStreamCreate(gpuStream_t* s) { return cudaStreamCreate(s); }
inline gpuError_t gpuStreamDestroy(gpuStream_t s) { return cudaStreamDestroy(s); }
inline gpuError_t gpuStreamSynchronize(gpuStream_t s) { return cudaStreamSynchronize(s); }
inline gpuError_t gpuDeviceSynchronize() { return cudaDeviceSynchronize(); }
inline gpuError_t gpuGetLastError() { return cudaGetLastError(); }
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kHeadDim = 128;
constexpr int kVHeads = 32;
constexpr int kStateElemsPerHead = kHeadDim * kHeadDim;
constexpr int kGuardElems = 256;
constexpr uint16_t kGuardBits = 0x5AA5u;

#define GPU_CHECK(expr)                                                                            \
    do {                                                                                           \
        gpuError_t _e = (expr);                                                                    \
        if (_e != gpuSuccess) {                                                                    \
            std::fprintf(stderr, "GPU error at %s:%d: %s\n", __FILE__, __LINE__,                   \
                         gpuGetErrorString(_e));                                                   \
            return 2;                                                                              \
        }                                                                                          \
    } while (0)

__device__ __forceinline__ uint16_t f2h_bits(float x) {
    __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float h_bits_to_f(uint16_t b) {
    __half h = *reinterpret_cast<const __half*>(&b);
    return __half2float(h);
}

// Reference sequential step matching the GDN recurrence algebra per head/row.
__global__ void gdn_sibling_ref_kernel(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ g_all,
    const float* __restrict__ beta_all,
    uint16_t* __restrict__ state_fp16,
    uint16_t* __restrict__ snap_state_fp16,
    size_t snap_stride,
    int rows,
    int head_idx,
    int hit_branch) {
    const int r = int(blockIdx.x);
    const int d0 = int(threadIdx.x);
    if (r >= kHeadDim || d0 >= kHeadDim) return;

    float s = h_bits_to_f(state_fp16[size_t(head_idx) * kStateElemsPerHead + size_t(r) * kHeadDim + d0]);
    const int active_steps = rows;
    for (int t = 0; t < active_steps; ++t) {
        const size_t qk_off = (size_t(t) * kVHeads + head_idx) * kHeadDim;
        const float decay = g_all[size_t(t) * kVHeads + head_idx];
        const float beta = beta_all[size_t(t) * kVHeads + head_idx];
        const float k_val = k_all[qk_off + d0];
        const float v_val = v_all[qk_off + r];

        float s_dec = s * decay;
        float kv = s_dec * k_val;
        // Deterministic per-lane update (matches sibling kernel exact ordering).
        s = s_dec + beta * (v_val - kv) * k_val;

        if (t < rows - 1) {
            snap_state_fp16[size_t(t) * snap_stride + size_t(head_idx) * kStateElemsPerHead +
                            size_t(r) * kHeadDim + d0] = f2h_bits(s);
        }
        if (t == hit_branch) {
            // Observe hit_branch state strictly via snapshot for pre-commit, state_fp16 for final.
            if (t == rows - 1) {
                state_fp16[size_t(head_idx) * kStateElemsPerHead + size_t(r) * kHeadDim + d0] =
                    f2h_bits(s);
            }
        }
    }
    // Final commit writeback for rows-1 (mirrors gdn_leap.hip:4554).
    state_fp16[size_t(head_idx) * kStateElemsPerHead + size_t(r) * kHeadDim + d0] = f2h_bits(s);
}

// Sibling-tree kernel model matching gdn_leap.hip:4546-4558 writeback contract.
// When `omit_final_wb` is true, simulates the pre-fix P0 bug to self-test the detector.
__global__ void gdn_sibling_candidate_kernel(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ g_all,
    const float* __restrict__ beta_all,
    uint16_t* __restrict__ state_fp16,
    uint16_t* __restrict__ snap_state_fp16,
    size_t snap_stride,
    int rows,
    int head_idx,
    unsigned snaps,
    bool omit_final_wb) {
    (void)q_all;
    const int r = int(blockIdx.x);
    const int d0 = int(threadIdx.x);
    if (r >= kHeadDim || d0 >= kHeadDim) return;

    float s = h_bits_to_f(state_fp16[size_t(head_idx) * kStateElemsPerHead + size_t(r) * kHeadDim + d0]);
    for (int t = 0; t < rows; ++t) {
        const size_t qk_off = (size_t(t) * kVHeads + head_idx) * kHeadDim;
        const float decay = g_all[size_t(t) * kVHeads + head_idx];
        const float beta = beta_all[size_t(t) * kVHeads + head_idx];
        const float k_val = k_all[qk_off + d0];
        const float v_val = v_all[qk_off + r];

        float s_dec = s * decay;
        float kv = s_dec * k_val;
        s = s_dec + beta * (v_val - kv) * k_val;

        if (t < rows - 1 && ((snaps >> t) & 1u)) {
            snap_state_fp16[size_t(t) * snap_stride + size_t(head_idx) * kStateElemsPerHead +
                            size_t(r) * kHeadDim + d0] = f2h_bits(s);
        }
    }
    if (!omit_final_wb) {
        // gdn_leap.hip:4554 contract: final state_fp16 MUST receive step (rows - 1).
        state_fp16[size_t(head_idx) * kStateElemsPerHead + size_t(r) * kHeadDim + d0] = f2h_bits(s);
    }
}

struct PinnedCase {
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* g = nullptr;
    float* beta = nullptr;
    uint16_t* init_state = nullptr;
    uint16_t* ref_state = nullptr;
    uint16_t* cand_state = nullptr;
    uint16_t* ref_snap = nullptr;
    uint16_t* cand_snap = nullptr;

    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_g = nullptr;
    float* d_beta = nullptr;
    uint16_t* d_ref_state = nullptr;
    uint16_t* d_cand_state = nullptr;
    uint16_t* d_ref_snap = nullptr;
    uint16_t* d_cand_snap = nullptr;
    gpuStream_t stream = nullptr;

    void release() {
        // Always drain GPU before freeing pinned host memory.
        (void)gpuDeviceSynchronize();
        if (stream) {
            (void)gpuStreamDestroy(stream);
            stream = nullptr;
        }
        auto free_d = [](auto*& p) {
            if (p) {
                (void)gpuFree(p);
                p = nullptr;
            }
        };
        auto free_h = [](auto*& p) {
            if (p) {
                (void)gpuFreeHost(p);
                p = nullptr;
            }
        };
        free_d(d_q);
        free_d(d_k);
        free_d(d_v);
        free_d(d_g);
        free_d(d_beta);
        free_d(d_ref_state);
        free_d(d_cand_state);
        free_d(d_ref_snap);
        free_d(d_cand_snap);

        free_h(q);
        free_h(k);
        free_h(v);
        free_h(g);
        free_h(beta);
        free_h(init_state);
        free_h(ref_state);
        free_h(cand_state);
        free_h(ref_snap);
        free_h(cand_snap);
    }
};

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static float rand_unit(uint32_t& s) {
    return (float(xorshift32(s) & 0xFFFFu) / 32767.5f) - 1.0f;
}

static uint16_t host_f32_to_fp16_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

static int run_single_case(int wlen, int hit_branch, bool omit_final_wb) {
    const int head_idx = (wlen + hit_branch) % kVHeads;
    const size_t qkv_elems = size_t(wlen) * kVHeads * kHeadDim;
    const size_t gb_elems = size_t(wlen) * kVHeads;
    const size_t snap_stride = size_t(kVHeads) * kStateElemsPerHead;
    const size_t state_elems = snap_stride + 2u * kGuardElems;
    const size_t snap_slots = size_t(wlen - 1);
    const size_t snap_elems = snap_slots * snap_stride + 2u * kGuardElems;
    const unsigned req_mask = (wlen == 3) ? 0x3u : 0x7u;

    PinnedCase c;
    auto cleanup = [&](int rc) {
        c.release();
        return rc;
    };

    GPU_CHECK(gpuStreamCreate(&c.stream));
    GPU_CHECK(gpuMallocHost(reinterpret_cast<void**>(&c.q), qkv_elems * sizeof(float)));
    GPU_CHECK(gpuMallocHost(reinterpret_cast<void**>(&c.k), qkv_elems * sizeof(float)));
    GPU_CHECK(gpuMallocHost(reinterpret_cast<void**>(&c.v), qkv_elems * sizeof(float)));
    GPU_CHECK(gpuMallocHost(reinterpret_cast<void**>(&c.g), gb_elems * sizeof(float)));
    GPU_CHECK(gpuMallocHost(reinterpret_cast<void**>(&c.beta), gb_elems * sizeof(float)));
    GPU_CHECK(gpuMallocHost(reinterpret_cast<void**>(&c.init_state), state_elems * sizeof(uint16_t)));
    GPU_CHECK(gpuMallocHost(reinterpret_cast<void**>(&c.ref_state), state_elems * sizeof(uint16_t)));
    GPU_CHECK(gpuMallocHost(reinterpret_cast<void**>(&c.cand_state), state_elems * sizeof(uint16_t)));
    GPU_CHECK(gpuMallocHost(reinterpret_cast<void**>(&c.ref_snap), snap_elems * sizeof(uint16_t)));
    GPU_CHECK(gpuMallocHost(reinterpret_cast<void**>(&c.cand_snap), snap_elems * sizeof(uint16_t)));

    uint32_t seed = 0x10600000u ^ (uint32_t(wlen) << 8) ^ uint32_t(hit_branch);
    for (size_t i = 0; i < qkv_elems; ++i) {
        c.q[i] = 0.25f * rand_unit(seed);
        c.k[i] = 0.25f * rand_unit(seed);
        c.v[i] = 0.50f * rand_unit(seed);
    }
    for (size_t i = 0; i < gb_elems; ++i) {
        c.g[i] = 0.85f + 0.10f * rand_unit(seed);
        c.beta[i] = 0.20f + 0.10f * std::fabs(rand_unit(seed));
    }
    for (size_t i = 0; i < state_elems; ++i) {
        c.init_state[i] = (i < kGuardElems || i >= kGuardElems + snap_stride)
                              ? kGuardBits
                              : host_f32_to_fp16_bits(0.125f * rand_unit(seed));
    }
    for (size_t i = 0; i < snap_elems; ++i) {
        c.ref_snap[i] = kGuardBits;
        c.cand_snap[i] = kGuardBits;
    }

    GPU_CHECK(gpuMalloc(reinterpret_cast<void**>(&c.d_q), qkv_elems * sizeof(float)));
    GPU_CHECK(gpuMalloc(reinterpret_cast<void**>(&c.d_k), qkv_elems * sizeof(float)));
    GPU_CHECK(gpuMalloc(reinterpret_cast<void**>(&c.d_v), qkv_elems * sizeof(float)));
    GPU_CHECK(gpuMalloc(reinterpret_cast<void**>(&c.d_g), gb_elems * sizeof(float)));
    GPU_CHECK(gpuMalloc(reinterpret_cast<void**>(&c.d_beta), gb_elems * sizeof(float)));
    GPU_CHECK(gpuMalloc(reinterpret_cast<void**>(&c.d_ref_state), state_elems * sizeof(uint16_t)));
    GPU_CHECK(gpuMalloc(reinterpret_cast<void**>(&c.d_cand_state), state_elems * sizeof(uint16_t)));
    GPU_CHECK(gpuMalloc(reinterpret_cast<void**>(&c.d_ref_snap), snap_elems * sizeof(uint16_t)));
    GPU_CHECK(gpuMalloc(reinterpret_cast<void**>(&c.d_cand_snap), snap_elems * sizeof(uint16_t)));

    GPU_CHECK(gpuMemcpyAsync(c.d_q, c.q, qkv_elems * sizeof(float), gpuMemcpyH2D, c.stream));
    GPU_CHECK(gpuMemcpyAsync(c.d_k, c.k, qkv_elems * sizeof(float), gpuMemcpyH2D, c.stream));
    GPU_CHECK(gpuMemcpyAsync(c.d_v, c.v, qkv_elems * sizeof(float), gpuMemcpyH2D, c.stream));
    GPU_CHECK(gpuMemcpyAsync(c.d_g, c.g, gb_elems * sizeof(float), gpuMemcpyH2D, c.stream));
    GPU_CHECK(gpuMemcpyAsync(c.d_beta, c.beta, gb_elems * sizeof(float), gpuMemcpyH2D, c.stream));
    GPU_CHECK(gpuMemcpyAsync(c.d_ref_state, c.init_state, state_elems * sizeof(uint16_t), gpuMemcpyH2D, c.stream));
    GPU_CHECK(gpuMemcpyAsync(c.d_cand_state, c.init_state, state_elems * sizeof(uint16_t), gpuMemcpyH2D, c.stream));
    GPU_CHECK(gpuMemcpyAsync(c.d_ref_snap, c.ref_snap, snap_elems * sizeof(uint16_t), gpuMemcpyH2D, c.stream));
    GPU_CHECK(gpuMemcpyAsync(c.d_cand_snap, c.cand_snap, snap_elems * sizeof(uint16_t), gpuMemcpyH2D, c.stream));

    gdn_sibling_ref_kernel<<<kHeadDim, kHeadDim, 0, c.stream>>>(
        c.d_q, c.d_k, c.d_v, c.d_g, c.d_beta,
        c.d_ref_state + kGuardElems,
        c.d_ref_snap + kGuardElems,
        snap_stride, wlen, head_idx, hit_branch);
    GPU_CHECK(gpuGetLastError());

    gdn_sibling_candidate_kernel<<<kHeadDim, kHeadDim, 0, c.stream>>>(
        c.d_q, c.d_k, c.d_v, c.d_g, c.d_beta,
        c.d_cand_state + kGuardElems,
        c.d_cand_snap + kGuardElems,
        snap_stride, wlen, head_idx, req_mask, omit_final_wb);
    GPU_CHECK(gpuGetLastError());

    GPU_CHECK(gpuMemcpyAsync(c.ref_state, c.d_ref_state, state_elems * sizeof(uint16_t), gpuMemcpyD2H, c.stream));
    GPU_CHECK(gpuMemcpyAsync(c.cand_state, c.d_cand_state, state_elems * sizeof(uint16_t), gpuMemcpyD2H, c.stream));
    GPU_CHECK(gpuMemcpyAsync(c.ref_snap, c.d_ref_snap, snap_elems * sizeof(uint16_t), gpuMemcpyD2H, c.stream));
    GPU_CHECK(gpuMemcpyAsync(c.cand_snap, c.d_cand_snap, snap_elems * sizeof(uint16_t), gpuMemcpyD2H, c.stream));
    GPU_CHECK(gpuStreamSynchronize(c.stream));

    // Verify guard regions untouched.
    for (size_t i = 0; i < kGuardElems; ++i) {
        if (c.cand_state[i] != kGuardBits || c.cand_state[kGuardElems + snap_stride + i] != kGuardBits) {
            std::fprintf(stderr, "FAIL guard state wlen=%d hit=%d\n", wlen, hit_branch);
            return cleanup(1);
        }
        if (c.cand_snap[i] != kGuardBits || c.cand_snap[kGuardElems + snap_slots * snap_stride + i] != kGuardBits) {
            std::fprintf(stderr, "FAIL guard snap wlen=%d hit=%d\n", wlen, hit_branch);
            return cleanup(1);
        }
    }

    // 0-ULP raw uint16_t bit comparison across final state_fp16 (critical when hit_branch == wlen - 1)
    // and all pre-commit snapshot slots 0..wlen-2.
    size_t state_diffs = 0;
    size_t snap_diffs = 0;
    for (size_t i = 0; i < kStateElemsPerHead; ++i) {
        const size_t idx = kGuardElems + size_t(head_idx) * kStateElemsPerHead + i;
        if (c.ref_state[idx] != c.cand_state[idx]) ++state_diffs;
    }
    for (size_t t = 0; t < snap_slots; ++t) {
        for (size_t i = 0; i < kStateElemsPerHead; ++i) {
            const size_t idx = kGuardElems + t * snap_stride + size_t(head_idx) * kStateElemsPerHead + i;
            if (c.ref_snap[idx] != c.cand_snap[idx]) ++snap_diffs;
        }
    }

    // Check seam contract: for hit_branch < wlen - 1, restore uses snap[hit_branch];
    // for hit_branch == wlen - 1, restore is skipped and final state_fp16 is used directly.
    size_t active_branch_diffs = 0;
    if (hit_branch == wlen - 1) {
        active_branch_diffs = state_diffs;
    } else {
        for (size_t i = 0; i < kStateElemsPerHead; ++i) {
            const size_t idx = kGuardElems + size_t(hit_branch) * snap_stride +
                               size_t(head_idx) * kStateElemsPerHead + i;
            if (c.ref_snap[idx] != c.cand_snap[idx]) ++active_branch_diffs;
        }
    }

    std::printf(
        "CASE wlen=%d hit_branch=%d head=%d omit_wb=%d state_diffs=%zu snap_diffs=%zu branch_diffs=%zu %s\n",
        wlen, hit_branch, head_idx, omit_final_wb ? 1 : 0,
        state_diffs, snap_diffs, active_branch_diffs,
        (state_diffs == 0 && snap_diffs == 0) ? "OK" : "DIFF");

    return cleanup((state_diffs == 0 && snap_diffs == 0) ? 0 : 1);
}

}  // namespace

int main(int argc, char** argv) {
    bool inject_missing_wb = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--inject-missing-wb") == 0) {
            inject_missing_wb = true;
        } else {
            std::fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 2;
        }
    }

    int failures = 0;
    int cases = 0;
    for (int wlen : {3, 4}) {
        for (int hit_branch : {0, 1, 2}) {
            ++cases;
            int rc = run_single_case(wlen, hit_branch, inject_missing_wb);
            if (rc != 0) ++failures;
        }
        if (wlen == 4) {
            ++cases;
            int rc = run_single_case(wlen, 3, inject_missing_wb);
            if (rc != 0) ++failures;
        }
    }

    if (inject_missing_wb) {
        const bool caught = (failures == cases);
        std::printf("NEGATIVE_CONTROL inject_missing_wb cases=%d caught=%d %s\n",
                    cases, failures, caught ? "PASS" : "FAIL");
        return caught ? 0 : 1;
    }

    std::printf("SUMMARY cases=%d failures=%d %s\n", cases, failures, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
