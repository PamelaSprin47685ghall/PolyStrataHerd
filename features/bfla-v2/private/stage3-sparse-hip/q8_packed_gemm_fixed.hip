// Compile-only, private arithmetic ABI. No launcher or allocation.
#include "q8_packed_gemm_contract.hpp"
#include <hipblas/hipblas.h>

namespace herd::bfla_v2::stage3::packed_gemm {
namespace {
void blas_ok(hipblasStatus_t s) {
    if (s!=HIPBLAS_STATUS_SUCCESS) throw std::runtime_error("fixed staged packed GEMM rejected");
}
void check_owner(hipblasHandle_t blas, hipStream_t stream) {
    if (!blas || !stream) throw std::invalid_argument("not admitted fixed owner stream");
    hipStream_t live=nullptr;
    hipblasPointerMode_t mode{};
    blas_ok(hipblasGetStream(blas,&live));
    blas_ok(hipblasGetPointerMode(blas,&mode));
    if (live!=stream || mode!=HIPBLAS_POINTER_MODE_HOST)
        throw std::invalid_argument("unexpected packed GEMM stream or scalar mode");
}
}

// This is the stock staged Q8 GEMM ABI after dequantization. Owners must
// prove exact allocation bounds, disjoint writable ranges and finite data;
// this tiny first primitive neither reads nor publishes an engine buffer.
void scores(hipblasHandle_t h, hipStream_t stream, bool missing,
            const std::uint16_t* k_half, const std::uint16_t* q_half, float* score) {
    if (!k_half || !q_half || !score) throw std::invalid_argument("missing QK planes");
    check_owner(h,stream);
    const int m=missing?384:512;
    const float scale=1.0f/16.0f, zero=0.f;
    blas_ok(hipblasGemmStridedBatchedEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,m,cols,width,&scale,
        k_half,HIP_R_16F,kv_width,width,q_half,HIP_R_16F,width,cols*width,&zero,
        score,HIP_R_32F,m,cols*m,kv_heads,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));
}
// Stock weights are rounded unnormalized exp; divide tentative by the
// sum of those same half weights only after this product.
void weighted_values(hipblasHandle_t h, hipStream_t stream, bool missing,
                     const std::uint16_t* v_half, const std::uint16_t* rounded_exp_half, float* tentative) {
    if (!v_half || !rounded_exp_half || !tentative) throw std::invalid_argument("missing WV planes");
    check_owner(h,stream);
    const int m=missing?384:512;
    const float one=1.f,zero=0.f;
    blas_ok(hipblasGemmStridedBatchedEx(h,HIPBLAS_OP_N,HIPBLAS_OP_N,width,cols,m,&one,
        v_half,HIP_R_16F,kv_width,width,rounded_exp_half,HIP_R_16F,m,cols*m,&zero,
        tentative,HIP_R_32F,width,cols*width,kv_heads,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));
}
}
