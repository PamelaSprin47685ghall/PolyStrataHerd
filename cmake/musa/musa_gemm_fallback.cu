#include <cstddef>
#include <cstdint>
#include <mublas.h>
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>

namespace {

// Zero-scratch F16xF16->F32 GEMM for small-N (n <= 32) column-major TN products:
//   C[row, col] = alpha * sum_t A[t, row] * B[t, col] + beta * C[row, col]
// Eliminates pack_f16_to_f32 scratch traffic, ScratchPool locking, and high small-N mublasSgemm latency.
// Uses MTT S80 native 128-thread block (1 row per block), 128-bit uint4 loads (8 halfs), and
// 1-pass parallel 8-column SMEM reduction (0 __shfl_xor_sync calls, 4.5 KiB SMEM).
__global__ void gemm_tn_f16_f32_small_n_kernel(
    const __half* __restrict__ A, int lda, long long strideA,
    const __half* __restrict__ B, int ldb, long long strideB,
    float* __restrict__ C, int ldc, long long strideC,
    int m, int n, int k, float alpha, float beta) {
    __shared__ float s_red[128][8];
    __shared__ float s_col[8][16];

    const int tid = int(threadIdx.x);
    const int row = int(blockIdx.x);
    if (row >= m) return;

    const int col0 = int(blockIdx.y) * 8;
    const int nc = (n - col0 < 8) ? (n - col0) : 8;
    if (nc <= 0) return;

    const int bt = int(blockIdx.z);
    const __half* a_col = A + (strideA == 0 ? 0LL : (long long)bt * strideA) + std::size_t(row) * std::size_t(lda);
    const __half* b_mat = B + (strideB == 0 ? 0LL : (long long)bt * strideB) + std::size_t(col0) * std::size_t(ldb);
    float* c_mat = C + (long long)bt * strideC + std::size_t(col0) * std::size_t(ldc);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    const bool vec8 = ((reinterpret_cast<std::uintptr_t>(a_col) & 15u) == 0u) &&
                      ((reinterpret_cast<std::uintptr_t>(b_mat) & 15u) == 0u) &&
                      ((ldb & 7) == 0);
    if (vec8) {
        const uint4* a4 = reinterpret_cast<const uint4*>(a_col);
        const int k8 = k >> 3;
        const std::size_t ldb4 = std::size_t(ldb >> 3);
        const uint4* b4_base = reinterpret_cast<const uint4*>(b_mat);

        auto dot8_u4 = [](const uint4& bv4, const float2& a0, const float2& a1,
                          const float2& a2, const float2& a3, float acc) -> float {
            const __half2* bh2 = reinterpret_cast<const __half2*>(&bv4);
            const float2 b0 = __half22float2(bh2[0]);
            const float2 b1 = __half22float2(bh2[1]);
            const float2 b2 = __half22float2(bh2[2]);
            const float2 b3 = __half22float2(bh2[3]);
            return fmaf(a0.x, b0.x, fmaf(a0.y, b0.y,
                   fmaf(a1.x, b1.x, fmaf(a1.y, b1.y,
                   fmaf(a2.x, b2.x, fmaf(a2.y, b2.y,
                   fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, acc))))))));
        };

        if (nc == 8) {
            for (int t = tid; t < k8; t += 128) {
                const uint4 av4 = a4[t];
                const __half2* ah2 = reinterpret_cast<const __half2*>(&av4);
                const float2 a0 = __half22float2(ah2[0]);
                const float2 a1 = __half22float2(ah2[1]);
                const float2 a2 = __half22float2(ah2[2]);
                const float2 a3 = __half22float2(ah2[3]);
                acc0 = dot8_u4(b4_base[0 * ldb4 + t], a0, a1, a2, a3, acc0);
                acc1 = dot8_u4(b4_base[1 * ldb4 + t], a0, a1, a2, a3, acc1);
                acc2 = dot8_u4(b4_base[2 * ldb4 + t], a0, a1, a2, a3, acc2);
                acc3 = dot8_u4(b4_base[3 * ldb4 + t], a0, a1, a2, a3, acc3);
                acc4 = dot8_u4(b4_base[4 * ldb4 + t], a0, a1, a2, a3, acc4);
                acc5 = dot8_u4(b4_base[5 * ldb4 + t], a0, a1, a2, a3, acc5);
                acc6 = dot8_u4(b4_base[6 * ldb4 + t], a0, a1, a2, a3, acc6);
                acc7 = dot8_u4(b4_base[7 * ldb4 + t], a0, a1, a2, a3, acc7);
            }
        } else {
            for (int t = tid; t < k8; t += 128) {
                const uint4 av4 = a4[t];
                const __half2* ah2 = reinterpret_cast<const __half2*>(&av4);
                const float2 a0 = __half22float2(ah2[0]);
                const float2 a1 = __half22float2(ah2[1]);
                const float2 a2 = __half22float2(ah2[2]);
                const float2 a3 = __half22float2(ah2[3]);
                if (nc > 0) acc0 = dot8_u4(b4_base[0 * ldb4 + t], a0, a1, a2, a3, acc0);
                if (nc > 1) acc1 = dot8_u4(b4_base[1 * ldb4 + t], a0, a1, a2, a3, acc1);
                if (nc > 2) acc2 = dot8_u4(b4_base[2 * ldb4 + t], a0, a1, a2, a3, acc2);
                if (nc > 3) acc3 = dot8_u4(b4_base[3 * ldb4 + t], a0, a1, a2, a3, acc3);
                if (nc > 4) acc4 = dot8_u4(b4_base[4 * ldb4 + t], a0, a1, a2, a3, acc4);
                if (nc > 5) acc5 = dot8_u4(b4_base[5 * ldb4 + t], a0, a1, a2, a3, acc5);
                if (nc > 6) acc6 = dot8_u4(b4_base[6 * ldb4 + t], a0, a1, a2, a3, acc6);
                if (nc > 7) acc7 = dot8_u4(b4_base[7 * ldb4 + t], a0, a1, a2, a3, acc7);
            }
        }
        const int rem = k & 7;
        if (tid < rem) {
            const int t = (k & ~7) + tid;
            const float av = __half2float(a_col[t]);
            const std::size_t ldbs = std::size_t(ldb);
            if (nc > 0) acc0 = fmaf(av, __half2float(b_mat[0 * ldbs + t]), acc0);
            if (nc > 1) acc1 = fmaf(av, __half2float(b_mat[1 * ldbs + t]), acc1);
            if (nc > 2) acc2 = fmaf(av, __half2float(b_mat[2 * ldbs + t]), acc2);
            if (nc > 3) acc3 = fmaf(av, __half2float(b_mat[3 * ldbs + t]), acc3);
            if (nc > 4) acc4 = fmaf(av, __half2float(b_mat[4 * ldbs + t]), acc4);
            if (nc > 5) acc5 = fmaf(av, __half2float(b_mat[5 * ldbs + t]), acc5);
            if (nc > 6) acc6 = fmaf(av, __half2float(b_mat[6 * ldbs + t]), acc6);
            if (nc > 7) acc7 = fmaf(av, __half2float(b_mat[7 * ldbs + t]), acc7);
        }
    } else {
        const std::size_t ldbs = std::size_t(ldb);
        for (int t = tid; t < k; t += 128) {
            const float av = __half2float(a_col[t]);
            if (nc > 0) acc0 = fmaf(av, __half2float(b_mat[0 * ldbs + t]), acc0);
            if (nc > 1) acc1 = fmaf(av, __half2float(b_mat[1 * ldbs + t]), acc1);
            if (nc > 2) acc2 = fmaf(av, __half2float(b_mat[2 * ldbs + t]), acc2);
            if (nc > 3) acc3 = fmaf(av, __half2float(b_mat[3 * ldbs + t]), acc3);
            if (nc > 4) acc4 = fmaf(av, __half2float(b_mat[4 * ldbs + t]), acc4);
            if (nc > 5) acc5 = fmaf(av, __half2float(b_mat[5 * ldbs + t]), acc5);
            if (nc > 6) acc6 = fmaf(av, __half2float(b_mat[6 * ldbs + t]), acc6);
            if (nc > 7) acc7 = fmaf(av, __half2float(b_mat[7 * ldbs + t]), acc7);
        }
    }

    s_red[tid][0] = acc0;
    s_red[tid][1] = acc1;
    s_red[tid][2] = acc2;
    s_red[tid][3] = acc3;
    s_red[tid][4] = acc4;
    s_red[tid][5] = acc5;
    s_red[tid][6] = acc6;
    s_red[tid][7] = acc7;
    __syncthreads();

    const int col = tid >> 4;  // 0..7
    const int sub = tid & 15;  // 0..15
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sum += s_red[sub + i * 16][col];
    }
    s_col[col][sub] = sum;
    __syncthreads();
    if (sub < 8) s_col[col][sub] += s_col[col][sub + 8];
    __syncthreads();
    if (sub < 4) s_col[col][sub] += s_col[col][sub + 4];
    __syncthreads();
    if (sub < 2) s_col[col][sub] += s_col[col][sub + 2];
    __syncthreads();
    if (sub == 0 && col < nc) {
        const float v = s_col[col][0] + s_col[col][1];
        float* dst = c_mat + std::size_t(col) * std::size_t(ldc) + row;
        *dst = (beta == 0.0f) ? (alpha * v) : fmaf(alpha, v, beta * (*dst));
    }
}

__global__ void pack_f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst,
                                       int rows, int cols, int ld, long long src_stride,
                                       long long dst_stride, int batches) {
    const std::size_t total = std::size_t(batches) * std::size_t(rows) * std::size_t(cols);
    for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += std::size_t(gridDim.x) * blockDim.x) {
        const std::size_t per = std::size_t(rows) * std::size_t(cols);
        const int bt = int(idx / per);
        const std::size_t rem = idx - std::size_t(bt) * per;
        const int col = int(rem / std::size_t(rows));
        const int row = int(rem - std::size_t(col) * std::size_t(rows));
        const __half* s = src + bt * src_stride + std::size_t(col) * std::size_t(ld) + row;
        dst[bt * dst_stride + std::size_t(col) * std::size_t(rows) + row] = __half2float(*s);
    }
}

__global__ void pack_bf16_to_f32_kernel(const __mt_bfloat16* __restrict__ src, float* __restrict__ dst,
                                        int rows, int cols, int ld, long long src_stride,
                                        long long dst_stride, int batches) {
    const std::size_t total = std::size_t(batches) * std::size_t(rows) * std::size_t(cols);
    for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += std::size_t(gridDim.x) * blockDim.x) {
        const std::size_t per = std::size_t(rows) * std::size_t(cols);
        const int bt = int(idx / per);
        const std::size_t rem = idx - std::size_t(bt) * per;
        const int col = int(rem / std::size_t(rows));
        const int row = int(rem - std::size_t(col) * std::size_t(rows));
        const __mt_bfloat16* s = src + bt * src_stride + std::size_t(col) * std::size_t(ld) + row;
        dst[bt * dst_stride + std::size_t(col) * std::size_t(rows) + row] = __bfloat162float(*s);
    }
}

__global__ void unpack_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst,
                                         int rows, int cols, int ld, long long src_stride,
                                         long long dst_stride, int batches) {
    const std::size_t total = std::size_t(batches) * std::size_t(rows) * std::size_t(cols);
    for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += std::size_t(gridDim.x) * blockDim.x) {
        const std::size_t per = std::size_t(rows) * std::size_t(cols);
        const int bt = int(idx / per);
        const std::size_t rem = idx - std::size_t(bt) * per;
        const int col = int(rem / std::size_t(rows));
        const int row = int(rem - std::size_t(col) * std::size_t(rows));
        __half* d = dst + bt * dst_stride + std::size_t(col) * std::size_t(ld) + row;
        *d = __float2half(src[bt * src_stride + std::size_t(col) * std::size_t(rows) + row]);
    }
}

struct ScratchPool {
    volatile bool lock = false;
    float* ptr = nullptr;
    std::size_t bytes = 0;
    bool has_last = false;
    musaStream_t last_stream = nullptr;
    musaEvent_t done_ev = nullptr;

    void acquire() noexcept {
        while (__atomic_test_and_set(&lock, __ATOMIC_ACQUIRE)) {
            while (__atomic_load_n(&lock, __ATOMIC_RELAXED)) {}
        }
    }
    void release() noexcept { __atomic_clear(&lock, __ATOMIC_RELEASE); }
};

ScratchPool& scratch_pool(int dev) noexcept {
    static ScratchPool pools[16]{};
    return pools[(dev >= 0 && dev < 16) ? dev : 0];
}

}  // namespace

extern "C" mublasStatus_t herd_musa_gemm_strided_f16_fallback(
    mublasHandle_t handle, mublasOperation_t transa, mublasOperation_t transb,
    int m, int n, int k, const void* alpha,
    const void* A, musaDataType_t Atype, int lda, long long int strideA,
    const void* B, musaDataType_t Btype, int ldb, long long int strideB,
    const void* beta, void* C, musaDataType_t Ctype, int ldc, long long int strideC,
    int batchCount, mublasComputeType_t computeType) {
    if ((Atype != MUSA_R_16F && Atype != MUSA_R_16BF) || Btype != Atype) return MUBLAS_STATUS_NOT_IMPLEMENTED;
    if (Ctype != MUSA_R_32F && Ctype != MUSA_R_16F) return MUBLAS_STATUS_NOT_IMPLEMENTED;
    if (batchCount <= 0 || m <= 0 || n <= 0 || k <= 0) return MUBLAS_STATUS_SUCCESS;

    float alpha_f = 1.0f, beta_f = 0.0f;
    if (computeType == MUBLAS_COMPUTE_16F || computeType == MUBLAS_COMPUTE_16F_PEDANTIC) {
        if (alpha) alpha_f = __half2float(*static_cast<const __half*>(alpha));
        if (beta) beta_f = __half2float(*static_cast<const __half*>(beta));
    } else {
        if (alpha) alpha_f = *static_cast<const float*>(alpha);
        if (beta) beta_f = *static_cast<const float*>(beta);
    }

    if (Ctype == MUSA_R_16F &&
        (computeType == MUBLAS_COMPUTE_16F || computeType == MUBLAS_COMPUTE_16F_PEDANTIC)) {
        const __half ah = __float2half(alpha_f);
        const __half bh = __float2half(beta_f);
        if (batchCount == 1) {
            return mublasHgemm(handle, transa, transb, m, n, k, &ah,
                               static_cast<const __half*>(A), lda,
                               static_cast<const __half*>(B), ldb, &bh,
                               static_cast<__half*>(C), ldc);
        }
        return mublasHgemmStridedBatched(handle, transa, transb, m, n, k, &ah,
                                         static_cast<const __half*>(A), lda, strideA,
                                         static_cast<const __half*>(B), ldb, strideB, &bh,
                                         static_cast<__half*>(C), ldc, strideC, batchCount);
    }

    musaStream_t st = nullptr;
    if (mublasGetStream(handle, reinterpret_cast<MUstream*>(&st)) != MUBLAS_STATUS_SUCCESS) st = nullptr;

    // Fast path: zero-scratch F16xF16->F32 TN GEMM for small-N (covers MoE expert prefill & sparse attention).
    if (Atype == MUSA_R_16F && Btype == MUSA_R_16F && Ctype == MUSA_R_32F &&
        transa == MUBLAS_OP_T && transb == MUBLAS_OP_N && n <= 32 && batchCount <= 65535) {
        const dim3 grid(static_cast<unsigned>(m),
                        static_cast<unsigned>((n + 7) / 8),
                        static_cast<unsigned>(batchCount));
        gemm_tn_f16_f32_small_n_kernel<<<grid, 128, 0, st>>>(
            static_cast<const __half*>(A), lda, strideA,
            static_cast<const __half*>(B), ldb, strideB,
            static_cast<float*>(C), ldc, strideC,
            m, n, k, alpha_f, beta_f);
        return (musaGetLastError() == musaSuccess) ? MUBLAS_STATUS_SUCCESS : MUBLAS_STATUS_INTERNAL_ERROR;
    }

    const int a_rows = (transa != MUBLAS_OP_N) ? k : m;
    const int a_cols = (transa != MUBLAS_OP_N) ? m : k;
    const int b_rows = (transb != MUBLAS_OP_N) ? n : k;
    const int b_cols = (transb != MUBLAS_OP_N) ? k : n;

    const int a_batches = (strideA == 0) ? 1 : batchCount;
    const int b_batches = (strideB == 0) ? 1 : batchCount;
    const std::size_t a_elems = std::size_t(a_batches) * std::size_t(a_rows) * std::size_t(a_cols);
    const std::size_t b_elems = std::size_t(b_batches) * std::size_t(b_rows) * std::size_t(b_cols);
    const std::size_t c_elems = (Ctype == MUSA_R_16F) ? (std::size_t(batchCount) * std::size_t(m) * std::size_t(n)) : 0;
    const std::size_t need_bytes = ((a_elems + b_elems + c_elems + 63) & ~std::size_t(63)) * sizeof(float);

    musaStreamCaptureStatus cap_status = musaStreamCaptureStatusNone;
    const bool capturing =
        (musaStreamIsCapturing(st, &cap_status) == musaSuccess && cap_status != musaStreamCaptureStatusNone);

    int dev = 0;
    (void)musaGetDevice(&dev);
    auto& pool = scratch_pool(dev);
    pool.acquire();
    // Wave X41-A: Fail-closed under stream capture to prevent cross-stream sync or baking mutable pool.ptr.
    if (capturing) {
        pool.release();
        return MUBLAS_STATUS_NOT_IMPLEMENTED;
    }
    if (!pool.done_ev && !capturing) {
        (void)musaEventCreateWithFlags(&pool.done_ev, musaEventDisableTiming);
    }
    if (pool.bytes < need_bytes) {
        if (capturing) {
            pool.release();
            return MUBLAS_STATUS_NOT_IMPLEMENTED;
        }
        if (pool.ptr) {
            musaStreamSynchronize(pool.has_last ? pool.last_stream : st);
            musaFree(pool.ptr);
            pool.ptr = nullptr;
            pool.bytes = 0;
            pool.has_last = false;
        }
        if (musaMalloc(&pool.ptr, need_bytes) != musaSuccess) {
            pool.release();
            return MUBLAS_STATUS_MEMORY_ERROR;
        }
        pool.bytes = need_bytes;
    } else if (pool.has_last && pool.last_stream != st) {
        if (!capturing && pool.done_ev) {
            (void)musaStreamWaitEvent(st, pool.done_ev, 0);
        } else {
            musaStreamSynchronize(pool.last_stream);
        }
    }

    float* dA32 = pool.ptr;
    float* dB32 = dA32 + a_elems;
    float* dC32 = (Ctype == MUSA_R_16F) ? (dB32 + b_elems) : static_cast<float*>(C);

    constexpr int threads = 256;
    auto launch_pack = [&](const void* src, float* dst, int rows, int cols, int ld,
                           long long s_stride, int batches) {
        const std::size_t total = std::size_t(batches) * std::size_t(rows) * std::size_t(cols);
        const std::size_t raw_blocks = (total + threads - 1) / threads;
        const int blocks = int(raw_blocks < 65535 ? raw_blocks : 65535);
        const long long d_stride = (batches == 1) ? 0LL : (static_cast<long long>(rows) * static_cast<long long>(cols));
        if (Atype == MUSA_R_16F) {
            pack_f16_to_f32_kernel<<<blocks, threads, 0, st>>>(
                static_cast<const __half*>(src), dst, rows, cols, ld, s_stride, d_stride, batches);
        } else {
            pack_bf16_to_f32_kernel<<<blocks, threads, 0, st>>>(
                static_cast<const __mt_bfloat16*>(src), dst, rows, cols, ld, s_stride, d_stride, batches);
        }
    };

    launch_pack(A, dA32, a_rows, a_cols, lda, strideA, a_batches);
    launch_pack(B, dB32, b_rows, b_cols, ldb, strideB, b_batches);

    const long long out_sa = (strideA == 0) ? 0LL : (static_cast<long long>(a_rows) * static_cast<long long>(a_cols));
    const long long out_sb = (strideB == 0) ? 0LL : (static_cast<long long>(b_rows) * static_cast<long long>(b_cols));
    const long long out_sc = (Ctype == MUSA_R_16F) ? (static_cast<long long>(m) * static_cast<long long>(n)) : strideC;
    const int out_ldc = (Ctype == MUSA_R_16F) ? m : ldc;

    if (Ctype == MUSA_R_16F && beta_f != 0.0f) {
        const std::size_t total = std::size_t(batchCount) * std::size_t(m) * std::size_t(n);
        const std::size_t raw_blocks = (total + threads - 1) / threads;
        const int blocks = int(raw_blocks < 65535 ? raw_blocks : 65535);
        pack_f16_to_f32_kernel<<<blocks, threads, 0, st>>>(
            static_cast<const __half*>(C), dC32, m, n, ldc, strideC, out_sc, batchCount);
    }

    mublasStatus_t st_blas = MUBLAS_STATUS_SUCCESS;
    if (batchCount == 1) {
        st_blas = mublasGemmEx(handle, transa, transb, m, n, k, &alpha_f,
                               dA32, MUSA_R_32F, a_rows,
                               dB32, MUSA_R_32F, b_rows,
                               &beta_f, dC32, MUSA_R_32F, out_ldc,
                               MUBLAS_COMPUTE_32F, MUBLAS_GEMM_DEFAULT);
    } else {
        st_blas = mublasGemmStridedBatchedEx(handle, transa, transb, m, n, k, &alpha_f,
                                             dA32, MUSA_R_32F, a_rows, out_sa,
                                             dB32, MUSA_R_32F, b_rows, out_sb,
                                             &beta_f, dC32, MUSA_R_32F, out_ldc, out_sc,
                                             batchCount, MUBLAS_COMPUTE_32F, MUBLAS_GEMM_DEFAULT);
    }

    if (st_blas == MUBLAS_STATUS_SUCCESS && Ctype == MUSA_R_16F) {
        const std::size_t total = std::size_t(batchCount) * std::size_t(m) * std::size_t(n);
        const std::size_t raw_blocks = (total + threads - 1) / threads;
        const int blocks = int(raw_blocks < 65535 ? raw_blocks : 65535);
        unpack_f32_to_f16_kernel<<<blocks, threads, 0, st>>>(
            dC32, static_cast<__half*>(C), m, n, ldc, out_sc, strideC, batchCount);
    }

    if (!capturing) {
        if (pool.done_ev) (void)musaEventRecord(pool.done_ev, st);
        pool.last_stream = st;
        pool.has_last = true;
    }
    pool.release();
    return st_blas;
}
