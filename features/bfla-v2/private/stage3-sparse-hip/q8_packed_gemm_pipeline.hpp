#pragma once
#include "q8_packed_gemm_contract.hpp"
#include <hipblas/hipblas.h>

namespace herd::bfla_v2::stage3::packed_gemm {
void scores(hipblasHandle_t,hipStream_t,bool,const std::uint16_t*,const std::uint16_t*,float*);
void weighted_values(hipblasHandle_t,hipStream_t,bool,const std::uint16_t*,const std::uint16_t*,float*);
struct Scratch {
    Index* absolute;
    std::uint16_t *dk,*dv,*dq,*weights;
    float *score,*mass,*grouped,*tentative;
    int* invalid;
};
bool publish_fixed(hipblasHandle_t,hipStream_t,const Backing&,const float*,bool,const Scratch&,float*);
}
