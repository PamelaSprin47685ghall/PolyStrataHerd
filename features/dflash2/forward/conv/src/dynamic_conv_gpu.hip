#include <dflash2/dynamic_conv_gpu.hpp>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace herd::dflash2 {
namespace {
std::size_t mul(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("DFlash2 GPU convolution: shape overflow");
    return a * b;
}
bool overlap(const float* a, std::size_t an, const float* b, std::size_t bn) {
    auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
    auto as = mul(an, sizeof(float)), bs = mul(bn, sizeof(float));
    if (x > UINTPTR_MAX-as || y > UINTPTR_MAX-bs)
        throw std::overflow_error("DFlash2 GPU convolution: address overflow");
    return x < y+bs && y < x+as;
}
// Match the CPU reference's separately rounded multiply and add operations.
// Contraction can change a later Q8_1 activation code and amplify the error.
#pragma clang fp contract(off)
__global__ void conv_kernel(const float* x, const float* dynamic, const float* base, float* out,
                            std::size_t rows, std::size_t width, std::size_t gs, std::size_t k,
                            std::size_t dstride) {
    const std::size_t total=rows*width, groups=width/gs;
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<total;
         i+=std::size_t(gridDim.x)*blockDim.x) {
        const std::size_t row=i/width, col=i%width;
        float sum=0;
        const std::size_t n=row+1<k ? row+1 : k;
        for (std::size_t t=0;t<n;++t) {
            float v=x[(row-t)*width+col];
            sum += base[t*width+col]*v;
            sum += dynamic[row*dstride+t*groups+col/gs]*v;
        }
        out[i]=sum;
    }
}
}
void grouped_dynamic_conv_gpu(const float* x,const float* d,const float* b,float* out,
                              std::size_t rows,std::size_t width,std::size_t gs,
                              std::size_t k,void* stream,std::size_t dynamic_stride) {
    if (!rows || !width || !gs || !k || width%gs || !x || !d || !b || !out)
        throw std::invalid_argument("DFlash2 GPU convolution: invalid shape or pointer");
    const std::size_t compact=mul(k,width/gs);
    if (dynamic_stride && dynamic_stride<compact)
        throw std::invalid_argument("DFlash2 GPU convolution: a dynamic stride narrower than one row");
    const std::size_t dstride=dynamic_stride?dynamic_stride:compact;
    auto n=mul(rows,width), bn=mul(k,width), dn=mul(rows,dstride);
    if (overlap(out,n,x,n) || overlap(out,n,b,bn) || overlap(out,n,d,dn))
        throw std::invalid_argument("DFlash2 GPU convolution: output overlaps input");
    const unsigned blocks=unsigned(n/256+(n%256!=0)>65535 ? 65535 : n/256+(n%256!=0));
    hipLaunchKernelGGL(conv_kernel,dim3(blocks),dim3(256),0,reinterpret_cast<hipStream_t>(stream),x,d,b,out,rows,width,gs,k,dstride);
    auto e=hipGetLastError();
    if(e!=hipSuccess) throw std::runtime_error(std::string("DFlash2 GPU convolution: launch: ")+hipGetErrorString(e));
}
}
