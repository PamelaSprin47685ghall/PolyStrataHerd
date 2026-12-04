#include "ink_kv_attention.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdexcept>
#include <cmath>
#include <limits>

namespace herd::ink_kv {
namespace {
__global__ void attend_kernel(Attention a) {
    const int d = threadIdx.x;
    const int head = blockIdx.x, row = blockIdx.y;
    const int kh = head / (a.heads / a.kv_heads);
    const long long position = a.first_position + row;
    const long long first = a.window > 0 && position + 1 > a.window ? position + 1 - a.window : 0;
    __shared__ float partial[128], score, old_factor, new_factor, denominator;
    const auto offset = (static_cast<std::size_t>(row) * a.heads + head) * a.dim + d;
    const float q = a.query[offset] * rsqrtf(float(a.dim));
    const float gate = a.gate[offset];
    float result = 0.f;
    if (d == 0) { score = a.sink[static_cast<std::size_t>(row) * a.heads + head]; denominator = 1.f; }
    __syncthreads();
    for (long long k = first; k <= position; ++k) {
        const long long slot = a.ring ? k % a.ring : k;
        const auto address = (static_cast<std::size_t>(slot) * a.kv_heads + kh) * a.dim + d;
        const long long distance = position - k;
        float dot = q * a.keys[address];
        if (d < a.n_rel && distance < a.extent)
            dot += a.relative[(static_cast<std::size_t>(row) * a.heads + head) * a.n_rel + d] *
                   a.relative_bias[static_cast<std::size_t>(distance) * a.n_rel + d];
        partial[d] = dot;
        __syncthreads();
        for (int step = 64; step; step >>= 1) {
            if (d < step) partial[d] += partial[d + step];
            __syncthreads();
        }
        if (d == 0) {
            const float m = fmaxf(score, partial[0]);
            old_factor = expf(score - m);
            new_factor = expf(partial[0] - m);
            denominator = denominator * old_factor + new_factor;
            score = m;
        }
        __syncthreads();
        result = result * old_factor + new_factor * a.values[address];
        __syncthreads();
    }
    a.output[offset] = result / denominator / (1.f + expf(-gate));
}
}
bool attend_decoded(const Attention& a, void* stream) noexcept {
    if (!a.query || !a.relative || !a.relative_bias || !a.sink || !a.gate || !a.keys || !a.values || !a.output ||
        a.first_position < 0 || a.rows <= 0 || a.first_position > std::numeric_limits<std::int64_t>::max() - a.rows ||
        a.heads <= 0 || a.kv_heads <= 0 || a.heads % a.kv_heads ||
        a.dim != 128 || a.n_rel <= 0 || a.n_rel > a.dim || a.extent <= 0 || a.capacity <= 0 ||
        a.window < 0 || a.ring < 0 || a.ring > a.capacity ||
        (a.ring == 0 && (a.first_position >= a.capacity || a.rows > a.capacity - a.first_position)) ||
        (a.ring && (a.window == 0 || a.window > a.ring || a.rows != 1))) return false;
    attend_kernel<<<dim3(a.heads, a.rows), 128, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return cudaGetLastError() == cudaSuccess;
}

namespace {
__constant__ float t3[8]={-.190207f,-.118786f,-.066822f,-.021663f,.021663f,.066822f,.118786f,.190207f};
__constant__ float t4[16]={-.236085253f,-.176638749f,-.136559678f,-.104832337f,-.077886394f,-.053665824f,-.031243261f,-.010162168f,.010470113f,.031551077f,.053827894f,.078026885f,.105005797f,.136559678f,.176638749f,.236085253f};
__constant__ unsigned s1[4]={0xE46A0359u,0x42F85949u,0xA4C63BBBu,0x49F250A9u};
__constant__ unsigned s2[4]={0x16ACEE90u,0x3F628FDCu,0xB7A5357Au,0xBEA56562u};
__device__ float scale16(const uint8_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }
__device__ float sign(float x,const unsigned* s,int d) { return (s[d/32]>>(d%32))&1 ? -x : x; }
__device__ float wht(float x,float* buf,int d) {
    for (int step=1;step<32;step*=2) {
        const float y=__shfl_xor_sync(0xffffffff,x,step);
        x=d&step ? y-x : x+y;
    }
    for (int step=32;step<128;step*=2) {
        buf[d]=x;
        __syncthreads();
        const float y=buf[d^step];
        x=d&step ? y-x : x+y;
        __syncthreads();
    }
    return x*0.08838834764831845f;
}
__device__ float unpack_saw(const uint8_t* p,int width,int kh,int d) {
    const int nib=(p[kh*64+d/2]>>(4*(d%2)))&15;
    return float(nib<8 ? nib : nib-16)*scale16(p+width/2+kh*2);
}
template<int Layout>
__device__ void unpack(const uint8_t* k,const uint8_t* v,int width,int kh,int d,float& x,float& y) {
    if constexpr(Layout==1) {
        const int c=kh*128+d;
        x=reinterpret_cast<const int8_t*>(k)[c]*scale16(k+width+2*(c/32));
    } else if constexpr(Layout==2) {
        k+=kh*66;
        x=t4[(k[2+d/2]>>(4*(d%2)))&15]*scale16(k);
    } else x=unpack_saw(k,width,kh,d);
    if constexpr(Layout==3) y=unpack_saw(v,width,kh,d);
    else {
        v+=kh*50;
        const unsigned id=((v[2+d/4]>>(2*(d%4)))&3)|(((v[34+d/8]>>(d%8))&1)<<2);
        y=t3[id]*scale16(v);
    }
}
template<int Layout>
__global__ void decode_rows(const uint8_t* keys,const uint8_t* values,float* outk,float* outv,int heads,int first) {
    const int d=threadIdx.x, row=blockIdx.x, kh=blockIdx.y;
    constexpr int kb=Layout==1 ? 136 : 66, vb=Layout==3 ? 66 : 50;
    const size_t pos=size_t(first)+row;
    float k,v;
    unpack<Layout>(keys+pos*heads*kb,values+pos*heads*vb,heads*128,kh,d,k,v);
    __shared__ float buf[128];
    if constexpr(Layout!=1) k=sign(wht(sign(k,s2,d),buf,d),s1,d);
    v=sign(wht(sign(v,s2,d),buf,d),s1,d);
    const size_t idx=(pos*heads+kh)*128+d;
    outk[idx]=k; outv[idx]=v;
}
template<int Layout>
__global__ void compressed(Attention a,const uint8_t* keys,const uint8_t* values,const long long* at) {
    const int d=threadIdx.x, head=blockIdx.x,row=blockIdx.y;
    const int kh=head/(a.heads/a.kv_heads),width=128*a.kv_heads;
    const long long pos=at ? at[2*row] : a.first_position+row;
    if (pos<0 || pos>=a.capacity) return;
    constexpr int kb=Layout==1 ? 136 : 66, vb=Layout==3 ? 66 : 50;
    const size_t h=size_t(row)*a.heads+head, off=h*128+d;
    __shared__ float buf[128],of,nf,den,m;
    float q=a.query[off]*0.08838834764831845f;
    if constexpr(Layout!=1) q=sign(wht(sign(q,s1,d),buf,d),s2,d);
    float sum=0.f;
    if (d==0) { m=a.sink[h]; den=1.f; }
    __syncthreads();
    for (long long j=0;j<=pos;++j) {
        const auto* k=keys+size_t(j)*a.kv_heads*kb;
        const auto* v=values+size_t(j)*a.kv_heads*vb;
        float x,y;
        unpack<Layout>(k,v,width,kh,d,x,y);
        float z=q*x;
        const auto dist=pos-j;
        if (d<a.n_rel && dist<a.extent)
            z+=a.relative[h*a.n_rel+d]*a.relative_bias[size_t(dist)*a.n_rel+d];
        for (int step=16;step;step/=2) z+=__shfl_down_sync(0xffffffff,z,step);
        if ((d&31)==0) buf[d/32]=z;
        __syncthreads();
        if (d==0) {
            z=(buf[0]+buf[1])+(buf[2]+buf[3]);
            const float next=fmaxf(z,m);
            of=expf(m-next); nf=expf(z-next); den=den*of+nf; m=next;
        }
        __syncthreads();
        sum=sum*of+y*nf;
        __syncthreads();
    }
    const float out=sign(wht(sign(sum/den,s2,d),buf,d),s1,d);
    a.output[off]=out/(1.f+expf(-a.gate[off]));
}
__global__ void scatter(const uint8_t* k,const uint16_t* ks,const uint8_t* v,const uint16_t* vs,
                        uint8_t* dstk,uint8_t* dstv,int width,long long pos,const long long* at) {
    const int row=blockIdx.x, codes=width/2, groups=width/128, bytes=codes+2*groups;
    const auto at_row=(at ? at[0] : pos)+row;
    dstk+=size_t(at_row)*bytes;
    dstv+=size_t(at_row)*bytes;
    for (int i=threadIdx.x;i<codes;i+=blockDim.x) {
        dstk[i]=k[size_t(row)*codes+i]; dstv[i]=v[size_t(row)*codes+i];
    }
    for (int i=threadIdx.x;i<groups;i+=blockDim.x) {
        reinterpret_cast<uint16_t*>(dstk+codes)[i]=ks[size_t(row)*groups+i];
        reinterpret_cast<uint16_t*>(dstv+codes)[i]=vs[size_t(row)*groups+i];
    }
}
}
bool attend_compressed(const Attention& a,const void* k,const void* v,int layout,const long long* at,void* stream) noexcept {
    const dim3 grid(a.heads,a.rows);
    const auto s=static_cast<cudaStream_t>(stream);
    auto* keys=static_cast<const uint8_t*>(k);
    auto* values=static_cast<const uint8_t*>(v);
    switch (layout) {
    case 1: compressed<1><<<grid,128,0,s>>>(a,keys,values,at); break;
    case 2: compressed<2><<<grid,128,0,s>>>(a,keys,values,at); break;
    case 3: compressed<3><<<grid,128,0,s>>>(a,keys,values,at); break;
    default: return false;
    }
    return cudaGetLastError()==cudaSuccess;
}
bool decode_fp32(const void* keys,const void* values,float* output_k,float* output_v,
                 int heads,int first,int count,int layout,void* stream) noexcept {
    const dim3 grid(count,heads);
    const auto s=static_cast<cudaStream_t>(stream);
    auto* k=static_cast<const uint8_t*>(keys);
    auto* v=static_cast<const uint8_t*>(values);
    switch (layout) {
    case 1: decode_rows<1><<<grid,128,0,s>>>(k,v,output_k,output_v,heads,first); break;
    case 2: decode_rows<2><<<grid,128,0,s>>>(k,v,output_k,output_v,heads,first); break;
    case 3: decode_rows<3><<<grid,128,0,s>>>(k,v,output_k,output_v,heads,first); break;
    default: return false;
    }
    return cudaGetLastError()==cudaSuccess;
}
void scatter_saw(const void* keys,const uint16_t* ks,const void* values,const uint16_t* vs,
                 void* out_keys,void* out_values,int width,int64_t pos,int rows,const long long* at,void* stream) {
    scatter<<<rows,128,0,static_cast<cudaStream_t>(stream)>>>(static_cast<const uint8_t*>(keys),ks,
        static_cast<const uint8_t*>(values),vs,static_cast<uint8_t*>(out_keys),static_cast<uint8_t*>(out_values),width,pos,at);
    if (const auto status=cudaGetLastError();status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}
