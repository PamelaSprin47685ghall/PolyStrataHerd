#include <cuda_runtime.h>
#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[musa-compat-test] CUDA runtime error (%s): %d (%s)\n",
                     what, static_cast<int>(err), cudaGetErrorString(err));
        std::exit(1);
    }
}

void check_blas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[musa-compat-test] cuBLAS error (%s): %d\n",
                     what, static_cast<int>(st));
        std::exit(1);
    }
}

// ---- CCT Table 1: SWAR / DP4A / byte_perm edge-case adversarial vectors ----
struct SwarCase {
    const char* name;
    int32_t a;
    int32_t b;
    int32_t c;
    uint32_t sel;
};

int8_t sbyte(uint32_t w, int i) {
    return static_cast<int8_t>((w >> (8 * i)) & 0xffu);
}

uint8_t ubyte(uint32_t w, int i) {
    return static_cast<uint8_t>((w >> (8 * i)) & 0xffu);
}

constexpr SwarCase kSwarCases[] = {
    // Error-prone signed extremes, saturation (-128-1, 127-(-1)), & MSB borrow edges first
    {"min_sq_overflow", int32_t(0x80ff0100u), int32_t(0x80027f01u), -5, 0x4321u},
    {"sat_pos_neg", int32_t(0x7f807f80u), int32_t(0xff0101ffu), 0, 0xf7e6u},
    {"msb_no_borrow", int32_t(0x00807f01u), int32_t(0x01808001u), 100, 0x0516u},
    {"all_equal_zero", int32_t(0x01020304u), int32_t(0x01020304u), -30, 0x3210u},
};

struct SwarOut {
    int32_t dp4a;
    uint32_t perm;
    int32_t vsub4;
    int32_t vsubss4;
    int32_t vcmpne4;
};

SwarOut ref_swar(const SwarCase& c) {
    SwarOut r{};
    int32_t acc = c.c;
    const uint32_t ua = static_cast<uint32_t>(c.a);
    const uint32_t ub = static_cast<uint32_t>(c.b);
    uint32_t vp = 0, vs = 0, vss = 0, vne = 0;
    for (int i = 0; i < 4; ++i) {
        acc += int32_t(sbyte(ua, i)) * int32_t(sbyte(ub, i));
        const uint32_t idx = (c.sel >> (4 * i)) & 0x7u;
        const uint32_t pb = ubyte(idx < 4 ? ua : ub, int(idx & 3u));
        vp |= pb << (8 * i);
        vs |= uint32_t(uint8_t(ubyte(ua, i) - ubyte(ub, i))) << (8 * i);
        int diff = int(sbyte(ua, i)) - int(sbyte(ub, i));
        diff = diff < -128 ? -128 : (diff > 127 ? 127 : diff);
        vss |= uint32_t(uint8_t(int8_t(diff))) << (8 * i);
        vne |= (ubyte(ua, i) != ubyte(ub, i) ? 0xffu : 0x00u) << (8 * i);
    }
    r.dp4a = acc;
    r.perm = vp;
    r.vsub4 = static_cast<int32_t>(vs);
    r.vsubss4 = static_cast<int32_t>(vss);
    r.vcmpne4 = static_cast<int32_t>(vne);
    return r;
}

__global__ void swar_kernel(const SwarCase* cases, int n, SwarOut* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const SwarCase c = cases[i];
    out[i].dp4a = __dp4a(c.a, c.b, c.c);
    out[i].perm = __byte_perm(static_cast<uint32_t>(c.a), static_cast<uint32_t>(c.b), c.sel);
    out[i].vsub4 = __vsub4(c.a, c.b);
    out[i].vsubss4 = __vsubss4(c.a, c.b);
    out[i].vcmpne4 = __vcmpne4(c.a, c.b);
}

// ---- CCT Table 2: Sub-warp 32 behavior across 128 threads (all 4 subwarps) ----
struct WarpOut {
    int xor1[128];
    int xor1_3arg[128];
    int down2[128];
    int down2_3arg[128];
    int bits[128];
    unsigned ballot_even[4];
    int any_high[4];
    int all_valid[4];
    half f16_fma[128];
    half2 f16x2_fma[128];
    float2 f2_conv[128];
};

__global__ void warp_fp16_kernel(const float* __restrict__ ro_in, WarpOut* out) {
    const int tid = threadIdx.x;
    if (tid >= 128) return;
    const int sub = tid & 31;
    const int grp = tid >> 5;

    // Deliberately test all 4 32-lane subwarps (lanes 0..31, 32..63, 64..95, 96..127)
    // in BOTH explicit width=32 form AND 3-arg default CUDA form!
    const int x1 = __shfl_xor_sync(0xffffffffu, tid, 1, 32);
    const int x1_3 = __shfl_xor_sync(0xffffffffu, tid, 1);
    const int d2 = __shfl_down_sync(0xffffffffu, tid, 2, 32);
    const int d2_3 = __shfl_down_sync(0xffffffffu, tid, 2);
    const unsigned b = __ballot_sync(0xffffffffu, (sub & 1) == 0);
    const int any_hi = __any_sync(0xffffffffu, tid == (grp * 32 + 31));
    const int all_ok = __all_sync(0xffffffffu, tid >= grp * 32 && tid < grp * 32 + 32);
    __syncwarp(0xffffffffu);

    out->xor1[tid] = x1;
    out->xor1_3arg[tid] = x1_3;
    out->down2[tid] = d2;
    out->down2_3arg[tid] = d2_3;
    const unsigned pat = 0x00800010u + unsigned(sub);
    out->bits[tid] = __popc(pat) * 10000 + __ffs(int(pat)) * 100 + __clz(int(pat));
    if (sub == 0) {
        out->ballot_even[grp] = b;
        out->any_high[grp] = any_hi;
        out->all_valid[grp] = all_ok;
    }

    const float rv = __ldg(ro_in + tid);
    const half a = __float2half(rv + 0.01f * float(sub));
    const half hv = __float2half(2.0f);
    const half c = __float2half(-0.5f);
    out->f16_fma[tid] = __hfma(a, hv, c);
    const half2 p2 = __float22half2_rn(make_float2(__half2float(a), -1.5f));
    const half2 q2 = __half2half2(hv);
    out->f16x2_fma[tid] = __hfma2(p2, q2, __half2half2(c));
    out->f2_conv[tid] = __half22float2(out->f16x2_fma[tid]);
}

// ---- CCT Table 3: Shared memory guard (28 KB vs >28 KB on S80) & null-ptr CSE guard ----
__global__ void dynamic_smem_kernel(float* out, int byte_idx) {
    extern __shared__ unsigned char smem[];
    if (threadIdx.x == 0) {
        smem[byte_idx] = 42u;
        out[0] = static_cast<float>(smem[byte_idx]) + CUDART_PI_F * 0.0f;
    }
}

// Guards against MUSA 4.3.0 MTGPU CSE hoisting guarded loads across repeated
// `at ? *at : pos` ternaries (which causes musaErrorIllegalAddress=700 when at==nullptr).
__global__ void repeated_null_ptr_check_kernel(const long long* __restrict__ at,
                                               long long pos, long long* __restrict__ out) {
    const long long a = (at ? *at : pos) + 1;
    const long long b = (at ? *at : pos) + 2;
    if (threadIdx.x == 0) out[0] = a + b;
}

void run_swar_and_warp_checks() {
    constexpr int N = int(sizeof(kSwarCases) / sizeof(kSwarCases[0]));
    SwarCase* d_cases = nullptr;
    SwarOut* d_out = nullptr;
    check_cuda(cudaMalloc(&d_cases, sizeof(kSwarCases)), "malloc swar cases");
    check_cuda(cudaMalloc(&d_out, N * sizeof(SwarOut)), "malloc swar out");
    check_cuda(cudaMemcpy(d_cases, kSwarCases, sizeof(kSwarCases), cudaMemcpyHostToDevice), "h2d swar");
    swar_kernel<<<1, 32>>>(d_cases, N, d_out);
    check_cuda(cudaDeviceSynchronize(), "swar kernel sync");
    SwarOut h_out[N]{};
    check_cuda(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost), "d2h swar");
    for (int i = 0; i < N; ++i) {
        const auto& c = kSwarCases[i];
        const auto& o = h_out[i];
        const auto exp = ref_swar(c);
        if (o.dp4a != exp.dp4a || o.perm != exp.perm ||
            o.vsub4 != exp.vsub4 || o.vsubss4 != exp.vsubss4 ||
            o.vcmpne4 != exp.vcmpne4) {
            std::fprintf(stderr,
                         "[FAIL] swar[%s]: dp4a=%d(!=%d) perm=0x%08x(!=0x%08x) "
                         "vsub4=0x%08x(!=0x%08x) vsubss4=0x%08x(!=0x%08x) vcmpne4=0x%08x(!=0x%08x)\n",
                         c.name, o.dp4a, exp.dp4a, o.perm, exp.perm,
                         static_cast<uint32_t>(o.vsub4), static_cast<uint32_t>(exp.vsub4),
                         static_cast<uint32_t>(o.vsubss4), static_cast<uint32_t>(exp.vsubss4),
                         static_cast<uint32_t>(o.vcmpne4), static_cast<uint32_t>(exp.vcmpne4));
            std::exit(1);
        }
    }
    check_cuda(cudaFree(d_cases), "free swar cases");
    check_cuda(cudaFree(d_out), "free swar out");

    float* d_ro = nullptr;
    WarpOut* d_w = nullptr;
    std::vector<float> h_ro(128, 1.25f);
    check_cuda(cudaMalloc(&d_ro, 128 * sizeof(float)), "malloc ro");
    check_cuda(cudaMemcpy(d_ro, h_ro.data(), 128 * sizeof(float), cudaMemcpyHostToDevice), "h2d ro");
    check_cuda(cudaMalloc(&d_w, sizeof(WarpOut)), "malloc warp out");
    check_cuda(cudaMemset(d_w, 0, sizeof(WarpOut)), "memset warp out");
    warp_fp16_kernel<<<1, 128>>>(d_ro, d_w);
    check_cuda(cudaDeviceSynchronize(), "warp_fp16_kernel sync");
    WarpOut h_w{};
    check_cuda(cudaMemcpy(&h_w, d_w, sizeof(h_w), cudaMemcpyDeviceToHost), "d2h warp out");
    for (int grp = 0; grp < 4; ++grp) {
        if (h_w.ballot_even[grp] != 0x55555555u || h_w.any_high[grp] != 1 || h_w.all_valid[grp] != 1) {
            std::fprintf(stderr, "[FAIL] warp grp=%d ballot=0x%08x any=%d all=%d\n",
                         grp, h_w.ballot_even[grp], h_w.any_high[grp], h_w.all_valid[grp]);
            std::exit(1);
        }
        for (int sub = 0; sub < 32; ++sub) {
            const int tid = grp * 32 + sub;
            const int want_x1 = tid ^ 1;
            const int want_d2 = (sub + 2 < 32) ? (tid + 2) : tid;
            if (h_w.xor1[tid] != want_x1 || h_w.xor1_3arg[tid] != want_x1 ||
                (sub < 30 && (h_w.down2[tid] != want_d2 || h_w.down2_3arg[tid] != want_d2))) {
                std::fprintf(stderr, "[FAIL] shfl tid=%d xor1=(%d,%d vs %d) down2=(%d,%d vs %d)\n",
                             tid, h_w.xor1[tid], h_w.xor1_3arg[tid], want_x1,
                             h_w.down2[tid], h_w.down2_3arg[tid], want_d2);
                std::exit(1);
            }
            const unsigned pat = 0x00800010u + unsigned(sub);
            const int want_bits = __builtin_popcount(pat) * 10000 + __builtin_ffs(int(pat)) * 100 + __builtin_clz(pat);
            if (h_w.bits[tid] != want_bits) {
                std::fprintf(stderr, "[FAIL] bitops tid=%d got=%d want=%d\n", tid, h_w.bits[tid], want_bits);
                std::exit(1);
            }
            const float f_want = 2.0f * (1.25f + 0.01f * float(sub)) - 0.5f;
            if (std::fabs(__half2float(h_w.f16_fma[tid]) - f_want) > 1e-2f ||
                std::fabs(__half2float(__low2half(h_w.f16x2_fma[tid])) - f_want) > 1e-2f ||
                std::fabs(__half2float(__high2half(h_w.f16x2_fma[tid])) - (-3.5f)) > 1e-2f ||
                std::fabs(h_w.f2_conv[tid].x - f_want) > 1e-2f ||
                std::fabs(h_w.f2_conv[tid].y - (-3.5f)) > 1e-2f) {
                std::fprintf(stderr, "[FAIL] fp16 fma/conv tid=%d got=(%f,%f,%f)\n",
                             tid, __half2float(h_w.f16_fma[tid]), h_w.f2_conv[tid].x, h_w.f2_conv[tid].y);
                std::exit(1);
            }
        }
    }
    check_cuda(cudaFree(d_ro), "free ro");
    check_cuda(cudaFree(d_w), "free warp out");
    std::printf("PASS CCT_SWAR_WARP128_FP16 cases=%d warps=4x32\n", N);
}

void run_smem_and_vmm_graph_checks() {
    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    if (prop.sharedMemPerBlock < 16384 || prop.totalGlobalMem == 0) {
        std::fprintf(stderr, "[FAIL] invalid device prop sharedMemPerBlock=%zu totalGlobalMem=%zu\n",
                     prop.sharedMemPerBlock, prop.totalGlobalMem);
        std::exit(1);
    }
    float* d_fo = nullptr;
    check_cuda(cudaMalloc(&d_fo, sizeof(float)), "malloc smem scalar");
    // Dynamic shared memory must match prop.sharedMemPerBlock honestly (no lying 48KB when card stops at 28KB).
    const size_t safe_sizes[] = {16384, prop.sharedMemPerBlock};
    for (size_t bytes : safe_sizes) {
        dynamic_smem_kernel<<<1, 128, bytes>>>(d_fo, int(bytes - 1));
        check_cuda(cudaDeviceSynchronize(), "dynamic smem within reported sharedMemPerBlock");
    }
    check_cuda(cudaFree(d_fo), "free smem scalar");

    // Repeated nullable pointer ternary must not hoist dereference above null check.
    long long* d_ll = nullptr;
    long long* d_at = nullptr;
    check_cuda(cudaMalloc(&d_ll, sizeof(long long)), "malloc null-cse out");
    check_cuda(cudaMalloc(&d_at, sizeof(long long)), "malloc null-cse at");
    const long long h_at = 100;
    check_cuda(cudaMemcpy(d_at, &h_at, sizeof(long long), cudaMemcpyHostToDevice), "h2d null-cse at");
    repeated_null_ptr_check_kernel<<<1, 32>>>(nullptr, 40, d_ll);
    check_cuda(cudaDeviceSynchronize(), "repeated_null_ptr_check_kernel(nullptr)");
    long long h_ll = 0;
    check_cuda(cudaMemcpy(&h_ll, d_ll, sizeof(long long), cudaMemcpyDeviceToHost), "d2h null-cse null");
    if (h_ll != 83) {
        std::fprintf(stderr, "[FAIL] repeated_null_ptr_check_kernel(nullptr) got=%lld want=83\n", h_ll);
        std::exit(1);
    }
    repeated_null_ptr_check_kernel<<<1, 32>>>(d_at, 40, d_ll);
    check_cuda(cudaDeviceSynchronize(), "repeated_null_ptr_check_kernel(valid)");
    check_cuda(cudaMemcpy(&h_ll, d_ll, sizeof(long long), cudaMemcpyDeviceToHost), "d2h null-cse valid");
    if (h_ll != 203) {
        std::fprintf(stderr, "[FAIL] repeated_null_ptr_check_kernel(valid) got=%lld want=203\n", h_ll);
        std::exit(1);
    }
    check_cuda(cudaFree(d_ll), "free null-cse out");
    check_cuda(cudaFree(d_at), "free null-cse at");

    // Stream capture + graph instantiate/launch behavioral check (cannot silently no-op).
    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream create");
    int* d_val = nullptr;
    check_cuda(cudaMalloc(&d_val, sizeof(int)), "malloc graph out");
    check_cuda(cudaMemsetAsync(d_val, 0, sizeof(int), st), "memset graph out");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    check_cuda(cudaMemsetAsync(d_val, 0x5a, sizeof(int), st), "capture memset");
    check_cuda(cudaStreamEndCapture(st, &graph), "end capture");
    check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph instantiate");
    check_cuda(cudaMemset(d_val, 0, sizeof(int)), "clear before graph launch");
    check_cuda(cudaGraphLaunch(exec, st), "graph launch");
    check_cuda(cudaStreamSynchronize(st), "graph sync");
    int h_val = 0;
    check_cuda(cudaMemcpy(&h_val, d_val, sizeof(int), cudaMemcpyDeviceToHost), "d2h graph val");
    if (h_val != 0x5a5a5a5a) {
        std::fprintf(stderr, "[FAIL] graph launch did not execute memset: got=0x%08x\n", h_val);
        std::exit(1);
    }
    check_cuda(cudaGraphExecDestroy(exec), "graph exec destroy");
    check_cuda(cudaGraphDestroy(graph), "graph destroy");
    check_cuda(cudaFree(d_val), "free graph out");
    check_cuda(cudaStreamDestroy(st), "destroy stream");

    // VMM check: must initialize cleanly (cuInit(0)) and must NEVER return CUDA_SUCCESS with gran==0 or null handle.
    if (cuInit(0) != CUDA_SUCCESS) {
        std::fprintf(stderr, "[FAIL] cuInit(0) failed\n");
        std::exit(1);
    }
    CUmemAllocationProp vprop{};
    vprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    vprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    vprop.location.id = dev;
    size_t gran = 0;
    const CUresult gr = cuMemGetAllocationGranularity(&gran, &vprop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    bool vmm_real = false;
    if (gr == CUDA_SUCCESS) {
        if (gran == 0) {
            std::fprintf(stderr, "[FAIL] cuMemGetAllocationGranularity returned CUDA_SUCCESS with gran=0\n");
            std::exit(1);
        }
        CUmemGenericAllocationHandle handle{};
        const CUresult cr = cuMemCreate(&handle, gran, &vprop, 0);
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr ptr = 0;
            const CUresult ar = cuMemAddressReserve(&ptr, gran, 0, 0, 0);
            if (ar != CUDA_SUCCESS || ptr == 0) {
                std::fprintf(stderr, "[FAIL] cuMemAddressReserve returned ar=%d ptr=0x%llx\n",
                             static_cast<int>(ar), static_cast<unsigned long long>(ptr));
                std::exit(1);
            }
            if (cuMemMap(ptr, gran, 0, handle, 0) != CUDA_SUCCESS) {
                std::fprintf(stderr, "[FAIL] cuMemMap failed after create+reserve\n");
                std::exit(1);
            }
            CUmemAccessDesc access{};
            access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access.location.id = dev;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (cuMemSetAccess(ptr, gran, &access, 1) != CUDA_SUCCESS) {
                std::fprintf(stderr, "[FAIL] cuMemSetAccess failed\n");
                std::exit(1);
            }
            uint32_t h_sent = 0;
            const uint32_t magic = 0xA55AA55Au;
            check_cuda(cudaMemcpy(reinterpret_cast<void*>(ptr), &magic, 4, cudaMemcpyHostToDevice), "vmm write");
            check_cuda(cudaMemcpy(&h_sent, reinterpret_cast<void*>(ptr), 4, cudaMemcpyDeviceToHost), "vmm read");
            if (h_sent != magic) {
                std::fprintf(stderr, "[FAIL] VMM readback mismatch: 0x%08x\n", h_sent);
                std::exit(1);
            }
            cuMemUnmap(ptr, gran);
            cuMemAddressFree(ptr, gran);
            cuMemRelease(handle);
            vmm_real = true;
        }
    }
    std::printf("PASS CCT_SMEM_GRAPH_VMM smem=%zu vmm_gran_rc=%d vmm_real=%d\n",
                prop.sharedMemPerBlock, static_cast<int>(gr), int(vmm_real));
}

// ---- CCT Table 4: cublasGemmEx & cublasGemmStridedBatchedEx ----
struct BlasCase {
    const char* name;
    bool trans_a;
    bool trans_b;
    bool a_f16;
    bool batched;
    bool zero_stride_a;
    float alpha;
    float beta;
};

constexpr BlasCase kBlasCases[] = {
    {"nn_f16_single", false, false, true, false, false, 1.0f, 0.0f},
    {"tn_f16_beta1_accum", true, false, true, false, false, 0.5f, 1.0f},
    {"tn_f16_batched_bcast", true, false, true, true, true, 0.25f, 0.0f},
    {"nt_f32_batched_accum", false, true, false, true, false, 1.0f, -0.5f},
};

void run_blas_checks() {
    cublasHandle_t handle = nullptr;
    check_blas(cublasCreate(&handle), "cublasCreate");
    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreate(&st), "stream create blas");
    check_blas(cublasSetStream(handle, st), "cublasSetStream");

    constexpr int M = 17, N = 33, K = 65, B = 3;
    for (const auto& tc : kBlasCases) {
        const int batches = tc.batched ? B : 1;
        const int a_rows = tc.trans_a ? K : M, a_cols = tc.trans_a ? M : K;
        const int b_rows = tc.trans_b ? N : K, b_cols = tc.trans_b ? K : N;
        const int lda = a_rows, ldb = b_rows, ldc = M;
        const int64_t sa = tc.zero_stride_a ? 0 : int64_t(a_rows) * a_cols;
        const int64_t sb = int64_t(b_rows) * b_cols;
        const int64_t sc = int64_t(M) * N;

        std::vector<float> hA(size_t(batches) * size_t(a_rows) * a_cols);
        std::vector<float> hB(size_t(batches) * size_t(b_rows) * b_cols);
        std::vector<float> hC(size_t(batches) * size_t(M) * N, 0.0f);
        std::vector<float> refC(size_t(batches) * size_t(M) * N, 0.0f);
        for (size_t i = 0; i < hA.size(); ++i) hA[i] = float(int(i % 13) - 6) * 0.125f;
        for (size_t i = 0; i < hB.size(); ++i) hB[i] = float(int(i % 11) - 5) * 0.125f;
        for (size_t i = 0; i < hC.size(); ++i) {
            hC[i] = float(int(i % 7) - 3) * 0.25f;
            refC[i] = hC[i];
        }
        std::vector<half> hA16(hA.size()), hB16(hB.size());
        for (size_t i = 0; i < hA.size(); ++i) hA16[i] = __float2half(hA[i]);
        for (size_t i = 0; i < hB.size(); ++i) hB16[i] = __float2half(hB[i]);

        for (int bt = 0; bt < batches; ++bt) {
            const int bt_a = tc.zero_stride_a ? 0 : bt;
            for (int n = 0; n < N; ++n) {
                for (int m = 0; m < M; ++m) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        const float va = tc.trans_a ? hA[bt_a * a_rows * a_cols + k + m * lda]
                                                    : hA[bt_a * a_rows * a_cols + m + k * lda];
                        const float vb = tc.trans_b ? hB[bt * b_rows * b_cols + n + k * ldb]
                                                    : hB[bt * b_rows * b_cols + k + n * ldb];
                        acc += va * vb;
                    }
                    float& dst = refC[bt * sc + m + n * ldc];
                    dst = tc.alpha * acc + tc.beta * dst;
                }
            }
        }

        void *dA = nullptr, *dB = nullptr;
        float* dC = nullptr;
        const size_t eb = tc.a_f16 ? sizeof(half) : sizeof(float);
        check_cuda(cudaMalloc(&dA, hA.size() * eb), "malloc A");
        check_cuda(cudaMalloc(&dB, hB.size() * eb), "malloc B");
        check_cuda(cudaMalloc(&dC, hC.size() * sizeof(float)), "malloc C");
        check_cuda(cudaMemcpy(dA, tc.a_f16 ? static_cast<const void*>(hA16.data()) : static_cast<const void*>(hA.data()),
                              hA.size() * eb, cudaMemcpyHostToDevice), "h2d A");
        check_cuda(cudaMemcpy(dB, tc.a_f16 ? static_cast<const void*>(hB16.data()) : static_cast<const void*>(hB.data()),
                              hB.size() * eb, cudaMemcpyHostToDevice), "h2d B");
        check_cuda(cudaMemcpy(dC, hC.data(), hC.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d C");

        const cublasOperation_t opA = tc.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasOperation_t opB = tc.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cudaDataType_t dt = tc.a_f16 ? CUDA_R_16F : CUDA_R_32F;
        if (tc.batched) {
            check_blas(cublasGemmStridedBatchedEx(
                handle, opA, opB, M, N, K, &tc.alpha, dA, dt, lda, sa, dB, dt, ldb, sb,
                &tc.beta, dC, CUDA_R_32F, ldc, sc, batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), tc.name);
        } else {
            check_blas(cublasGemmEx(
                handle, opA, opB, M, N, K, &tc.alpha, dA, dt, lda, dB, dt, ldb,
                &tc.beta, dC, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), tc.name);
        }
        check_cuda(cudaStreamSynchronize(st), "blas sync");
        check_cuda(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h C");
        float max_err = 0.0f;
        for (size_t i = 0; i < hC.size(); ++i) max_err = std::max(max_err, std::fabs(hC[i] - refC[i]));
        if (max_err > 0.05f) {
            std::fprintf(stderr, "[FAIL] blas[%s] max_err=%g\n", tc.name, max_err);
            std::exit(1);
        }
        check_cuda(cudaFree(dA), "free A");
        check_cuda(cudaFree(dB), "free B");
        check_cuda(cudaFree(dC), "free C");
    }
    check_blas(cublasDestroy(handle), "cublasDestroy");
    check_cuda(cudaStreamDestroy(st), "destroy stream");
    std::printf("PASS CCT_BLAS_GEMM cases=%zu\n", sizeof(kBlasCases) / sizeof(kBlasCases[0]));
}

}  // namespace

int main() {
    run_swar_and_warp_checks();
    run_smem_and_vmm_graph_checks();
    run_blas_checks();
    std::printf("MUSA_COMPAT_CONTRACT_PASS\n");
    return 0;
}
