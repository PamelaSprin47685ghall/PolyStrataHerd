#pragma once

#include <mublas.h>
#include <library_types.h>
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#ifndef cudaDataType_t
#define cudaDataType musaDataType
#define cudaDataType_t musaDataType_t
#define CUDA_R_16F MUSA_R_16F
#define CUDA_C_16F MUSA_C_16F
#define CUDA_R_16BF MUSA_R_16BF
#define CUDA_C_16BF MUSA_C_16BF
#define CUDA_R_32F MUSA_R_32F
#define CUDA_C_32F MUSA_C_32F
#define CUDA_R_64F MUSA_R_64F
#define CUDA_C_64F MUSA_C_64F
#define CUDA_R_4I MUSA_R_4I
#define CUDA_C_4I MUSA_C_4I
#define CUDA_R_4U MUSA_R_4U
#define CUDA_C_4U MUSA_C_4U
#define CUDA_R_8I MUSA_R_8I
#define CUDA_C_8I MUSA_C_8I
#define CUDA_R_8U MUSA_R_8U
#define CUDA_C_8U MUSA_C_8U
#define CUDA_R_16I MUSA_R_16I
#define CUDA_C_16I MUSA_C_16I
#define CUDA_R_16U MUSA_R_16U
#define CUDA_C_16U MUSA_C_16U
#define CUDA_R_32I MUSA_R_32I
#define CUDA_C_32I MUSA_C_32I
#define CUDA_R_32U MUSA_R_32U
#define CUDA_C_32U MUSA_C_32U
#define CUDA_R_64I MUSA_R_64I
#define CUDA_C_64I MUSA_C_64I
#define CUDA_R_64U MUSA_R_64U
#define CUDA_C_64U MUSA_C_64U
#define CUDA_R_8F_E4M3 MUSA_R_8F_E4M3
#define CUDA_R_8F_E5M2 MUSA_R_8F_E5M2
#endif

#if defined(__MUSACC__) && !defined(__MUSACC_RTC__)
#include <cstddef>
#endif

using cublasHandle_t = mublasHandle_t;
using cublasStatus_t = mublasStatus_t;
using cublasOperation_t = mublasOperation_t;
using cublasFillMode_t = mublasFillMode_t;
using cublasDiagType_t = mublasDiagType_t;
using cublasSideMode_t = mublasSideMode_t;
using cublasComputeType_t = mublasComputeType_t;
using cublasGemmAlgo_t = mublasGemmAlgo_t;
using cublasMath_t = mublasMath_t;

constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = MUBLAS_STATUS_SUCCESS;
constexpr cublasStatus_t CUBLAS_STATUS_NOT_INITIALIZED = MUBLAS_STATUS_INVALID_HANDLE;
constexpr cublasStatus_t CUBLAS_STATUS_ALLOC_FAILED = MUBLAS_STATUS_MEMORY_ERROR;
constexpr cublasStatus_t CUBLAS_STATUS_INVALID_VALUE = MUBLAS_STATUS_INVALID_VALUE;
constexpr cublasStatus_t CUBLAS_STATUS_ARCH_MISMATCH = MUBLAS_STATUS_NOT_IMPLEMENTED;
constexpr cublasStatus_t CUBLAS_STATUS_MAPPING_ERROR = MUBLAS_STATUS_INVALID_POINTER;
constexpr cublasStatus_t CUBLAS_STATUS_EXECUTION_FAILED = MUBLAS_STATUS_INTERNAL_ERROR;
constexpr cublasStatus_t CUBLAS_STATUS_INTERNAL_ERROR = MUBLAS_STATUS_INTERNAL_ERROR;
constexpr cublasStatus_t CUBLAS_STATUS_NOT_SUPPORTED = MUBLAS_STATUS_NOT_IMPLEMENTED;

constexpr cublasOperation_t CUBLAS_OP_N = MUBLAS_OP_N;
constexpr cublasOperation_t CUBLAS_OP_T = MUBLAS_OP_T;
constexpr cublasOperation_t CUBLAS_OP_C = MUBLAS_OP_C;

constexpr cublasFillMode_t CUBLAS_FILL_MODE_UPPER = MUBLAS_FILL_MODE_UPPER;
constexpr cublasFillMode_t CUBLAS_FILL_MODE_LOWER = MUBLAS_FILL_MODE_LOWER;
constexpr cublasFillMode_t CUBLAS_FILL_MODE_FULL = MUBLAS_FILL_MODE_FULL;

constexpr cublasDiagType_t CUBLAS_DIAG_NON_UNIT = MUBLAS_DIAG_NON_UNIT;
constexpr cublasDiagType_t CUBLAS_DIAG_UNIT = MUBLAS_DIAG_UNIT;

constexpr cublasSideMode_t CUBLAS_SIDE_LEFT = MUBLAS_SIDE_LEFT;
constexpr cublasSideMode_t CUBLAS_SIDE_RIGHT = MUBLAS_SIDE_RIGHT;

constexpr cublasComputeType_t CUBLAS_COMPUTE_16F = MUBLAS_COMPUTE_16F;
constexpr cublasComputeType_t CUBLAS_COMPUTE_16F_PEDANTIC = MUBLAS_COMPUTE_16F_PEDANTIC;
constexpr cublasComputeType_t CUBLAS_COMPUTE_32F = MUBLAS_COMPUTE_32F;
constexpr cublasComputeType_t CUBLAS_COMPUTE_32F_PEDANTIC = MUBLAS_COMPUTE_32F_PEDANTIC;
constexpr cublasComputeType_t CUBLAS_COMPUTE_32F_FAST_16F = MUBLAS_COMPUTE_32F_FAST_16F;
constexpr cublasComputeType_t CUBLAS_COMPUTE_32F_FAST_16BF = MUBLAS_COMPUTE_32F_FAST_16BF;
constexpr cublasComputeType_t CUBLAS_COMPUTE_32F_FAST_TF32 = MUBLAS_COMPUTE_32F_FAST_TF32;
constexpr cublasComputeType_t CUBLAS_COMPUTE_64F = MUBLAS_COMPUTE_64F;
constexpr cublasComputeType_t CUBLAS_COMPUTE_32I = MUBLAS_COMPUTE_32I;

constexpr cublasGemmAlgo_t CUBLAS_GEMM_DEFAULT = MUBLAS_GEMM_DEFAULT;
constexpr cublasGemmAlgo_t CUBLAS_GEMM_DEFAULT_TENSOR_OP = MUBLAS_GEMM_DEFAULT_TENSOR_OP;
constexpr cublasGemmAlgo_t CUBLAS_GEMM_ALGO2 = MUBLAS_GEMM_DEFAULT;

constexpr cublasMath_t CUBLAS_DEFAULT_MATH = MUBLAS_DEFAULT_MATH;
constexpr cublasMath_t CUBLAS_TENSOR_OP_MATH = MUBLAS_TENSOR_OP_MATH;
constexpr cublasMath_t CUBLAS_TF32_TENSOR_OP_MATH = MUBLAS_TENSOR_OP_MATH;

inline cublasStatus_t cublasCreate(cublasHandle_t* handle) { return mublasCreate(handle); }
inline cublasStatus_t cublasCreate_v2(cublasHandle_t* handle) { return mublasCreate(handle); }
inline cublasStatus_t cublasDestroy(cublasHandle_t handle) { return mublasDestroy(handle); }
inline cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) { return mublasDestroy(handle); }
inline cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t streamId) {
    return mublasSetStream(handle, reinterpret_cast<MUstream>(streamId));
}
inline cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId) {
    return mublasSetStream(handle, reinterpret_cast<MUstream>(streamId));
}
inline cublasStatus_t cublasGetStream(cublasHandle_t handle, cudaStream_t* streamId) {
    return mublasGetStream(handle, reinterpret_cast<MUstream*>(streamId));
}
inline cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) {
    return mublasSetMathMode(handle, mode);
}
inline const char* cublasGetStatusString(cublasStatus_t status) {
    return mublasGetStatusString(status);
}
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t handle, void* workspace, size_t workspaceSizeInBytes) {
    return mublasSetWorkspace(handle, workspace, workspaceSizeInBytes);
}
inline cublasStatus_t cublasLoggerConfigure(int logIsOn, int logToStdOut, int logToStdErr, const char* logFileName) {
    return mublasLoggerConfigure(logIsOn, logToStdOut, logToStdErr, logFileName);
}

inline cublasStatus_t cublasSgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                  int m, int n, int k, const float* alpha, const float* A, int lda,
                                  const float* B, int ldb, const float* beta, float* C, int ldc) {
    return mublasSgemm(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

inline cublasStatus_t cublasSgemmBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                         int m, int n, int k, const float* alpha,
                                         const float* const Aarray[], int lda,
                                         const float* const Barray[], int ldb,
                                         const float* beta, float* const Carray[], int ldc, int batchCount) {
    return mublasSgemmBatched(handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

inline cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                                int m, int n, int k, const float* alpha,
                                                const float* A, int lda, long long int strideA,
                                                const float* B, int ldb, long long int strideB,
                                                const float* beta, float* C, int ldc, long long int strideC,
                                                int batchCount) {
    return mublasSgemmStridedBatched(handle, transa, transb, m, n, k, alpha, A, lda, strideA,
                                     B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}

inline cublasStatus_t cublasStrsmBatched(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo,
                                         cublasOperation_t trans, cublasDiagType_t diag, int m, int n,
                                         const float* alpha, const float* const A[], int lda,
                                         float* const B[], int ldb, int batchCount) {
    return mublasStrsmBatched(handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, batchCount);
}

extern "C" mublasStatus_t herd_musa_gemm_strided_f16_fallback(
    mublasHandle_t handle, mublasOperation_t transa, mublasOperation_t transb,
    int m, int n, int k, const void* alpha,
    const void* A, musaDataType_t Atype, int lda, long long int strideA,
    const void* B, musaDataType_t Btype, int ldb, long long int strideB,
    const void* beta, void* C, musaDataType_t Ctype, int ldc, long long int strideC,
    int batchCount, mublasComputeType_t computeType);

inline cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                   int m, int n, int k, const void* alpha,
                                   const void* A, cudaDataType_t Atype, int lda,
                                   const void* B, cudaDataType_t Btype, int ldb,
                                   const void* beta, void* C, cudaDataType_t Ctype, int ldc,
                                   cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
    cublasStatus_t st = mublasGemmEx(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb,
                                     beta, C, Ctype, ldc, computeType, algo);
    if (st == MUBLAS_STATUS_NOT_IMPLEMENTED) {
        return herd_musa_gemm_strided_f16_fallback(
            handle, transa, transb, m, n, k, alpha, A, Atype, lda, 0,
            B, Btype, ldb, 0, beta, C, Ctype, ldc, 0, 1, computeType);
    }
    return st;
}

inline cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                   int m, int n, int k, const void* alpha,
                                   const void* A, cudaDataType_t Atype, int lda,
                                   const void* B, cudaDataType_t Btype, int ldb,
                                   const void* beta, void* C, cudaDataType_t Ctype, int ldc,
                                   cudaDataType_t computeType, cublasGemmAlgo_t algo) {
    cublasStatus_t st = mublasGemmEx(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb,
                                     beta, C, Ctype, ldc, computeType, algo);
    if (st == MUBLAS_STATUS_NOT_IMPLEMENTED) {
        const cublasComputeType_t ct = (computeType == CUDA_R_16F) ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
        return herd_musa_gemm_strided_f16_fallback(
            handle, transa, transb, m, n, k, alpha, A, Atype, lda, 0,
            B, Btype, ldb, 0, beta, C, Ctype, ldc, 0, 1, ct);
    }
    return st;
}

inline cublasStatus_t cublasGemmBatchedEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                          int m, int n, int k, const void* alpha,
                                          const void* const Aarray[], cudaDataType_t Atype, int lda,
                                          const void* const Barray[], cudaDataType_t Btype, int ldb,
                                          const void* beta, void* const Carray[], cudaDataType_t Ctype, int ldc,
                                          int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
    return mublasGemmBatchedEx(handle, transa, transb, m, n, k, alpha, Aarray, Atype, lda, Barray, Btype, ldb,
                               beta, Carray, Ctype, ldc, batchCount, computeType, algo);
}

inline cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                                 int m, int n, int k, const void* alpha,
                                                 const void* A, cudaDataType_t Atype, int lda, long long int strideA,
                                                 const void* B, cudaDataType_t Btype, int ldb, long long int strideB,
                                                 const void* beta, void* C, cudaDataType_t Ctype, int ldc, long long int strideC,
                                                 int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
    cublasStatus_t st = mublasGemmStridedBatchedEx(handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA,
                                                   B, Btype, ldb, strideB, beta, C, Ctype, ldc, strideC,
                                                   batchCount, computeType, algo);
    if (st == MUBLAS_STATUS_NOT_IMPLEMENTED) {
        return herd_musa_gemm_strided_f16_fallback(
            handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA,
            B, Btype, ldb, strideB, beta, C, Ctype, ldc, strideC, batchCount, computeType);
    }
    return st;
}

inline cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                                 int m, int n, int k, const void* alpha,
                                                 const void* A, cudaDataType_t Atype, int lda, long long int strideA,
                                                 const void* B, cudaDataType_t Btype, int ldb, long long int strideB,
                                                 const void* beta, void* C, cudaDataType_t Ctype, int ldc, long long int strideC,
                                                 int batchCount, cudaDataType_t computeType, cublasGemmAlgo_t algo) {
    cublasStatus_t st = mublasGemmStridedBatchedEx(handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA,
                                                   B, Btype, ldb, strideB, beta, C, Ctype, ldc, strideC,
                                                   batchCount, computeType, algo);
    if (st == MUBLAS_STATUS_NOT_IMPLEMENTED) {
        const cublasComputeType_t ct = (computeType == CUDA_R_16F) ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
        return herd_musa_gemm_strided_f16_fallback(
            handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA,
            B, Btype, ldb, strideB, beta, C, Ctype, ldc, strideC, batchCount, ct);
    }
    return st;
}
