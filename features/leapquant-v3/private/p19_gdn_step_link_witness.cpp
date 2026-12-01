// Linkage witness only; forwards every call and cannot activate a candidate.
#include "strata/poly/kernels.hpp"
#include <type_traits>

extern "C" void leap_real_gdn(float*,float*,float*,const float*,const float*,float*,const float*,
                              const float*,float*,int,int,int,int,float,void*,float*,std::size_t,unsigned)
    asm("__real__ZN6strata4poly8gdn_stepEPfS1_S1_PKfS3_S1_S3_S3_S1_iiiifPvS1_mj");
extern "C" void leap_wrap_gdn(float*,float*,float*,const float*,const float*,float*,const float*,
                              const float*,float*,int,int,int,int,float,void*,float*,std::size_t,unsigned)
    asm("__wrap__ZN6strata4poly8gdn_stepEPfS1_S1_PKfS3_S1_S3_S3_S1_iiiifPvS1_mj");

static_assert(std::is_same_v<decltype(&leap_wrap_gdn),decltype(&strata::poly::gdn_step)>);
extern "C" void leap_wrap_gdn(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* matrix,
                              const float* z,const float* norm,float* out,int dim,int vh,int kh,int rows,
                              float eps,void* stream,float* snap,std::size_t stride,unsigned flags) {
    leap_real_gdn(qkv,alpha,beta,dt,a,matrix,z,norm,out,dim,vh,kh,rows,eps,stream,snap,stride,flags);
}
