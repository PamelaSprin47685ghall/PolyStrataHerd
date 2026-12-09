#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>
#include <mublas.h>

extern "C" mublasStatus_t herd_musa_gemm_strided_f16_fallback(
    mublasHandle_t handle, mublasOperation_t transa, mublasOperation_t transb,
    int m, int n, int k, const void* alpha,
    const void* A, musaDataType_t Atype, int lda, long long int strideA,
    const void* B, musaDataType_t Btype, int ldb, long long int strideB,
    const void* beta, void* C, musaDataType_t Ctype, int ldc, long long int strideC,
    int batchCount, mublasComputeType_t computeType);

namespace {

void ck(musaError_t e, const char* w) {
    if (e != musaSuccess) { std::fprintf(stderr, "MUSA error (%s): %s\n", w, musaGetErrorString(e)); std::exit(1); }
}

void ck_blas(mublasStatus_t s, const char* w) {
    if (s != MUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "muBLAS error (%s): %d\n", w, int(s)); std::exit(1); }
}

void require(bool cond, const char* msg) {
    if (!cond) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); }
}

struct GemmCase {
    const char* name;
    mublasOperation_t ta, tb;
    musaDataType_t ab_type;
    int m, n, k;
    int lda_pad, ldb_pad, ldc_pad;
    int batch;
    bool broadcast_a;
    float alpha, beta;
    bool poison_c_nan;
};

void run_case(mublasHandle_t h, const GemmCase& tc) {
    const bool a_trans = (tc.ta != MUBLAS_OP_N);
    const bool b_trans = (tc.tb != MUBLAS_OP_N);
    const int a_rows = a_trans ? tc.k : tc.m;
    const int a_cols = a_trans ? tc.m : tc.k;
    const int b_rows = b_trans ? tc.n : tc.k;
    const int b_cols = b_trans ? tc.k : tc.n;
    const int lda = a_rows + tc.lda_pad;
    const int ldb = b_rows + tc.ldb_pad;
    const int ldc = tc.m + tc.ldc_pad;

    const long long sa = tc.broadcast_a ? 0LL : (long long)lda * a_cols + 7LL;
    const long long sb = (long long)ldb * b_cols + 5LL;
    const long long sc = (long long)ldc * tc.n + 3LL;

    const std::size_t a_tot = tc.broadcast_a ? std::size_t(lda) * a_cols : std::size_t(tc.batch) * std::size_t(sa);
    const std::size_t b_tot = std::size_t(tc.batch) * std::size_t(sb);
    const std::size_t c_tot = std::size_t(tc.batch) * std::size_t(sc);

    std::mt19937 rng(12345u ^ unsigned(tc.m * 31 + tc.n * 17 + tc.k * 7 + tc.batch));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> hA_f(a_tot, 0.0f), hB_f(b_tot, 0.0f);
    std::vector<uint16_t> hA_16(a_tot, 0), hB_16(b_tot, 0);
    for (std::size_t i = 0; i < a_tot; ++i) {
        float v = dist(rng);
        if (tc.ab_type == MUSA_R_16F) {
            __half hv = __float2half(v);
            std::memcpy(&hA_16[i], &hv, 2);
            hA_f[i] = __half2float(hv);
        } else {
            __mt_bfloat16 bv = __float2bfloat16(v);
            std::memcpy(&hA_16[i], &bv, 2);
            hA_f[i] = __bfloat162float(bv);
        }
    }
    for (std::size_t i = 0; i < b_tot; ++i) {
        float v = dist(rng);
        if (tc.ab_type == MUSA_R_16F) {
            __half hv = __float2half(v);
            std::memcpy(&hB_16[i], &hv, 2);
            hB_f[i] = __half2float(hv);
        } else {
            __mt_bfloat16 bv = __float2bfloat16(v);
            std::memcpy(&hB_16[i], &bv, 2);
            hB_f[i] = __bfloat162float(bv);
        }
    }

    std::vector<float> hC_init(c_tot, 0.0f);
    for (std::size_t i = 0; i < c_tot; ++i) {
        hC_init[i] = tc.poison_c_nan ? std::numeric_limits<float>::quiet_NaN() : dist(rng);
    }

    void *dA = nullptr, *dB = nullptr;
    float* dC = nullptr;
    ck(musaMalloc(&dA, a_tot * 2), "malloc A");
    ck(musaMalloc(&dB, b_tot * 2), "malloc B");
    ck(musaMalloc(&dC, c_tot * 4), "malloc C");
    ck(musaMemcpy(dA, hA_16.data(), a_tot * 2, musaMemcpyHostToDevice), "H2D A");
    ck(musaMemcpy(dB, hB_16.data(), b_tot * 2, musaMemcpyHostToDevice), "H2D B");
    ck(musaMemcpy(dC, hC_init.data(), c_tot * 4, musaMemcpyHostToDevice), "H2D C");

    ck_blas(herd_musa_gemm_strided_f16_fallback(
                h, tc.ta, tc.tb, tc.m, tc.n, tc.k, &tc.alpha,
                dA, tc.ab_type, lda, sa, dB, tc.ab_type, ldb, sb,
                &tc.beta, dC, MUSA_R_32F, ldc, sc, tc.batch, MUBLAS_COMPUTE_32F),
            tc.name);
    ck(musaDeviceSynchronize(), "sync");

    std::vector<float> hC_got(c_tot);
    ck(musaMemcpy(hC_got.data(), dC, c_tot * 4, musaMemcpyDeviceToHost), "D2H C");
    musaFree(dA); musaFree(dB); musaFree(dC);

    double max_abs = 0.0;
    for (int bt = 0; bt < tc.batch; ++bt) {
        const std::size_t ao = tc.broadcast_a ? 0u : std::size_t(bt) * std::size_t(sa);
        const std::size_t bo = std::size_t(bt) * std::size_t(sb);
        const std::size_t co = std::size_t(bt) * std::size_t(sc);
        for (int col = 0; col < tc.n; ++col) {
            for (int row = 0; row < tc.m; ++row) {
                double sum = 0.0;
                for (int t = 0; t < tc.k; ++t) {
                    const double av = a_trans ? hA_f[ao + std::size_t(row) * lda + t]
                                              : hA_f[ao + std::size_t(t) * lda + row];
                    const double bv = b_trans ? hB_f[bo + std::size_t(t) * ldb + col]
                                              : hB_f[bo + std::size_t(col) * ldb + t];
                    sum += av * bv;
                }
                const double ref = (tc.beta == 0.0f)
                                       ? (double(tc.alpha) * sum)
                                       : (double(tc.alpha) * sum + double(tc.beta) * double(hC_init[co + std::size_t(col) * ldc + row]));
                const float got = hC_got[co + std::size_t(col) * ldc + row];
                require(std::isfinite(got), "output contains non-finite value (possible NaN leak)");
                const double err = std::abs(double(got) - ref);
                max_abs = std::max(max_abs, err);
                const double tol = 1e-3 + 1e-4 * std::abs(ref);
                if (err > tol) {
                    std::fprintf(stderr, "FAIL [%s] bt=%d row=%d col=%d got=%g ref=%g err=%g tol=%g\n",
                                 tc.name, bt, row, col, got, ref, err, tol);
                    std::exit(1);
                }
            }
        }
    }
    std::printf("PASS: MUSA GEMM [%s] max_abs=%.3g\n", tc.name, max_abs);
}

}  // namespace

int main() {
    mublasHandle_t h = nullptr;
    ck_blas(mublasCreate(&h), "mublasCreate");
    const GemmCase cases[] = {
        // Small-N fast path: odd k, unaligned ld, beta=0 NaN poison, beta!=0, alpha!=1, broadcast A
        {"tn_f16_n1_k1_nan",          MUBLAS_OP_T, MUBLAS_OP_N, MUSA_R_16F,   1,  1,    1, 0, 0, 0, 1, false,  1.0f, 0.0f, true},
        {"tn_f16_n3_k31_unaligned",   MUBLAS_OP_T, MUBLAS_OP_N, MUSA_R_16F,  17,  3,   31, 1, 1, 3, 1, false,  1.0f, 0.0f, true},
        {"tn_f16_n7_k33_alpha_beta",  MUBLAS_OP_T, MUBLAS_OP_N, MUSA_R_16F,  19,  7,   33, 2, 0, 1, 1, false, -1.25f, 0.75f, false},
        {"tn_f16_n8_k2048_moe",       MUBLAS_OP_T, MUBLAS_OP_N, MUSA_R_16F, 512,  8, 2048, 0, 0, 0, 1, false,  1.0f, 0.0f, true},
        {"tn_f16_n9_k257_odd_tail",   MUBLAS_OP_T, MUBLAS_OP_N, MUSA_R_16F,  35,  9,  257, 1, 1, 2, 1, false,  0.5f, 0.25f, false},
        {"tn_f16_n16_k128_b4_bcast",  MUBLAS_OP_T, MUBLAS_OP_N, MUSA_R_16F,  64, 16,  128, 4, 2, 2, 4, true,   1.0f, 0.0f, true},
        {"tn_f16_n24_k128_b4",        MUBLAS_OP_T, MUBLAS_OP_N, MUSA_R_16F,  33, 24,  128, 0, 0, 0, 4, false,  1.5f, -0.5f, false},
        {"tn_f16_n32_k128_nan",       MUBLAS_OP_T, MUBLAS_OP_N, MUSA_R_16F,  65, 32,  128, 0, 0, 0, 2, false,  1.0f, 0.0f, true},
        // Large-N fallback path (n > 32), NN path, and BF16 path
        {"tn_f16_n33_large_fallback", MUBLAS_OP_T, MUBLAS_OP_N, MUSA_R_16F,  32, 33,   64, 0, 0, 0, 2, false,  1.0f, 0.0f, true},
        {"tn_f16_n64_large_fallback", MUBLAS_OP_T, MUBLAS_OP_N, MUSA_R_16F,  64, 64,  128, 0, 0, 0, 1, false,  1.0f, 0.5f, false},
        {"nn_f16_n8_fallback",        MUBLAS_OP_N, MUBLAS_OP_N, MUSA_R_16F,  32,  8,   64, 2, 2, 2, 2, false,  1.0f, 0.0f, true},
        {"tn_bf16_n8_fallback",       MUBLAS_OP_T, MUBLAS_OP_N, MUSA_R_16BF, 32,  8,   64, 0, 0, 0, 2, false,  1.0f, 0.5f, false},
    };
    for (const auto& tc : cases) run_case(h, tc);

    // Quick latency sanity check on 512x8x2048 F16 TN (must be << 0.685ms mublasSgemm)
    __half *dA, *dB; float *dC;
    ck(musaMalloc(&dA, 512 * 2048 * 2), "bm A");
    ck(musaMalloc(&dB, 8 * 2048 * 2), "bm B");
    ck(musaMalloc(&dC, 512 * 8 * 4), "bm C");
    musaMemset(dA, 0, 512 * 2048 * 2); musaMemset(dB, 0, 8 * 2048 * 2);
    float al = 1.0f, be = 0.0f;
    musaEvent_t t0, t1; musaEventCreate(&t0); musaEventCreate(&t1);
    herd_musa_gemm_strided_f16_fallback(h, MUBLAS_OP_T, MUBLAS_OP_N, 512, 8, 2048, &al,
        dA, MUSA_R_16F, 2048, 0, dB, MUSA_R_16F, 2048, 0, &be, dC, MUSA_R_32F, 512, 0, 1, MUBLAS_COMPUTE_32F);
    musaDeviceSynchronize();
    musaEventRecord(t0);
    for (int i = 0; i < 100; ++i)
        herd_musa_gemm_strided_f16_fallback(h, MUBLAS_OP_T, MUBLAS_OP_N, 512, 8, 2048, &al,
            dA, MUSA_R_16F, 2048, 0, dB, MUSA_R_16F, 2048, 0, &be, dC, MUSA_R_32F, 512, 0, 1, MUBLAS_COMPUTE_32F);
    musaEventRecord(t1); musaEventSynchronize(t1);
    float ms = 0.0f; musaEventElapsedTime(&ms, t0, t1);
    std::printf("BENCH 512x8x2048 F16->F32 TN fast path: %.4f ms (vs 1.44ms old pack+SGEMM)\n", ms / 100.0f);
    musaFree(dA); musaFree(dB); musaFree(dC);
    mublasDestroy(h);
    std::printf("ALL MUSA GEMM FAST CONTRACT TESTS PASSED\n");
    return 0;
}
