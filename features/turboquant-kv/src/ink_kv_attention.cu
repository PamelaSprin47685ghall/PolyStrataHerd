#include "ink_kv_attention.hpp"
#include <cuda_runtime.h>
#include "ink_attention_tile.cuh"
#if !defined(__MUSA_BUILD__)
#include "ink_dense_prefill.cuh"
#endif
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
using namespace herd::ink_codec;
template<int Layout>
__global__ void decode_rows(const uint8_t* keys,const uint8_t* values,float* outk,float* outv,int heads,int first) {
    const int d=threadIdx.x, row=blockIdx.x, kh=blockIdx.y;
    const size_t pos=size_t(first)+row;
    float k=key_component<Layout>(keys,pos,heads,kh,d);
    float v=value_component<Layout>(values,pos,heads,kh,d);
    __shared__ float buf[128];
    if constexpr(Layout!=1 && Layout!=4 && Layout!=5) k=sign(wht(sign(k,s2,d),buf,d),s1,d);
    if constexpr(Layout!=5) v=sign(wht(sign(v,s2,d),buf,d),s1,d);
    const size_t idx=(pos*heads+kh)*128+d;
    outk[idx]=k; outv[idx]=v;
}
__global__ void store_q4k_kernel(const float* in,uint8_t* out,int width,long long pos,const long long* at) {
    const int row=blockIdx.x, block=blockIdx.y;
    if (threadIdx.x) return;
    const float* src=in+size_t(row)*width+256*block;
    const long long target=(at ? at[0] : pos)+row;
    if (target<0) {
#if defined(__MUSA_BUILD__)
        __trap();
#else
        asm("trap;");
#endif
        return;
    }
    auto* dst=out+(size_t(target)*(width/256)+block)*144;
    float steps[8],mins[8],maxstep=0.f,maxmin=0.f;
    for (int g=0;g<8;++g) {
        float lo=0.f,hi=src[g*32],sum2=0.f;
        for (int i=0;i<32;++i) { const float x=src[g*32+i]; lo=fminf(lo,x); hi=fmaxf(hi,x); sum2+=x*x; }
        const float avg=sqrtf(sum2/32.f), range=hi-lo;
        float step=range/15.f, base=lo, best=0.f,sw=0.f,sx=0.f;
        for (int i=0;i<32;++i) { const float x=src[g*32+i],w=avg+fabsf(x);
            const int q=step>0 ? min(15,max(0,int(rintf((x-lo)/step)))) : 0;
            const float err=step*q+lo-x; best+=w*err*err; sw+=w; sx+=w*x; }
        if (range>0.f) for (int trial=0;trial<=20;++trial) {
            float sl=0.f,sl2=0.f,sxl=0.f;
            for (int i=0;i<32;++i) { const float x=src[g*32+i],w=avg+fabsf(x);
                const int q=min(15,max(0,int(rintf((14.f+.1f*trial)*(x-lo)/range))));
                sl+=w*q; sl2+=w*q*q; sxl+=w*q*x; }
            const float det=sw*sl2-sl*sl;
            if (det<=0.f) continue;
            float a=(sw*sxl-sx*sl)/det, b=(sl2*sx-sl*sxl)/det;
            if (b>0.f) { b=0.f; a=sxl/sl2; }
            float err=0.f;
            for (int i=0;i<32;++i) { const float x=src[g*32+i],w=avg+fabsf(x);
                const int q=min(15,max(0,int(rintf((14.f+.1f*trial)*(x-lo)/range))));
                const float delta=a*q+b-x; err+=w*delta*delta; }
            if (err<best) { best=err; step=a; base=b; }
        }
        steps[g]=step; mins[g]=-base;
        maxstep=fmaxf(maxstep,steps[g]); maxmin=fmaxf(maxmin,mins[g]);
    }
    const __half hd=__float2half(maxstep/63.f),hm=__float2half(maxmin/63.f);
    reinterpret_cast<__half*>(dst)[0]=hd; reinterpret_cast<__half*>(dst)[1]=hm;
    const float d=__half2float(hd),m=__half2float(hm);
    uint8_t sc[8],mi[8];
    for (int i=0;i<8;++i) {
        sc[i]=d>0 ? min(63,max(0,int(roundf(steps[i]/d)))) : 0;
        mi[i]=m>0 ? min(63,max(0,int(roundf(mins[i]/m)))) : 0;
    }
    for (int i=0;i<4;++i) {
        dst[4+i]=sc[i]|((sc[i+4]>>4)<<6);
        dst[8+i]=mi[i]|((mi[i+4]>>4)<<6);
        dst[12+i]=(sc[i+4]&15)|((mi[i+4]&15)<<4);
    }
    for (int g=0;g<4;++g) for (int i=0;i<32;++i) {
        int q[2];
        for (int j=0;j<2;++j) { const int h=2*g+j; float scale=d*sc[h];
            q[j]=scale>0 ? min(15,max(0,int(roundf((src[h*32+i]+m*mi[h])/scale)))) : 0; }
        dst[16+g*32+i]=q[0]|(q[1]<<4);
    }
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
bool attend_compressed(const Attention& a,const void* k,const void* v,int layout,const long long* at,
                       float* work,size_t cells,void* stream) noexcept {
    if (!k || !v || !a.query || !a.relative || !a.relative_bias || !a.sink || !a.gate || !a.output ||
        a.dim != 128 || a.rows < 1 || a.rows > 65535 || a.kv_heads < 1 || (layout==5 && a.kv_heads%2) || a.heads < 1 || a.heads % a.kv_heads ||
        a.n_rel < 1 || a.n_rel > a.dim || a.extent < 1 || a.capacity < 1 || a.first_position < 0 ||
        (!at && a.first_position > a.capacity - a.rows) || a.window || a.ring) return false;
    const auto run = [&]<int L>() {
#if !defined(__MUSA_BUILD__)
        if (!at && a.rows >= 16) {
            const auto group = [&]<int G>() {
                constexpr int tile = 16;
                ink_tile::dense_prefill<L,G><<<dim3(a.kv_heads,(a.rows+tile-1)/tile),G*32,0,
                    static_cast<cudaStream_t>(stream)>>>(ink_tile::Compressed<L>{k,v},a.query,a.relative,
                    a.relative_bias,a.sink,a.gate,a.output,int(a.first_position),a.rows,a.heads,a.kv_heads,a.n_rel,a.extent);
                return cudaGetLastError()==cudaSuccess;
            };
            switch (a.heads/a.kv_heads) {
            case 1: return group.template operator()<1>();
            case 2: return group.template operator()<2>();
            case 3: return group.template operator()<3>();
            case 4: return group.template operator()<4>();
            default: return false;
            }
        }
#endif
        return ink_tile::launch(ink_tile::Compressed<L>{k,v},a.query,a.relative,a.relative_bias,a.sink,a.gate,
            a.output,at,int(a.first_position),a.rows,a.heads,a.kv_heads,a.n_rel,a.extent,a.capacity,work,cells,
            static_cast<cudaStream_t>(stream));
    };
    switch (layout) {
    case 1: return run.operator()<1>();
    case 2: return run.operator()<2>();
    case 3: return run.operator()<3>();
    case 4: return run.operator()<4>();
    case 5: return run.operator()<5>();
    default: return false;
    }
}
bool decode_fp32(const void* keys,const void* values,float* output_k,float* output_v,
                 int heads,int first,int count,int layout,void* stream) noexcept {
    if (layout==5 && (heads<=0 || heads%2)) return false;
    const dim3 grid(count,heads);
    const auto s=static_cast<cudaStream_t>(stream);
    auto* k=static_cast<const uint8_t*>(keys);
    auto* v=static_cast<const uint8_t*>(values);
    switch (layout) {
    case 1: decode_rows<1><<<grid,128,0,s>>>(k,v,output_k,output_v,heads,first); break;
    case 2: decode_rows<2><<<grid,128,0,s>>>(k,v,output_k,output_v,heads,first); break;
    case 3: decode_rows<3><<<grid,128,0,s>>>(k,v,output_k,output_v,heads,first); break;
    case 4: decode_rows<4><<<grid,128,0,s>>>(k,v,output_k,output_v,heads,first); break;
    case 5: decode_rows<5><<<grid,128,0,s>>>(k,v,output_k,output_v,heads,first); break;
    default: return false;
    }
    return cudaGetLastError()==cudaSuccess;
}
void store_q4k(const float* input,void* output,int width,int64_t pos,int rows,const long long* at,void* stream) {
    if (!input || !output || width<=0 || width%256 || rows<0 || (!at && pos<0)) throw std::invalid_argument("invalid Q4_K store");
    if (!rows) return;
    store_q4k_kernel<<<dim3(rows,width/256),1,0,static_cast<cudaStream_t>(stream)>>>(input,static_cast<uint8_t*>(output),width,pos,at);
    if (const auto status=cudaGetLastError();status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void scatter_saw(const void* keys,const uint16_t* ks,const void* values,const uint16_t* vs,
                 void* out_keys,void* out_values,int width,int64_t pos,int rows,const long long* at,void* stream) {
    scatter<<<rows,128,0,static_cast<cudaStream_t>(stream)>>>(static_cast<const uint8_t*>(keys),ks,
        static_cast<const uint8_t*>(values),vs,static_cast<uint8_t*>(out_keys),static_cast<uint8_t*>(out_values),width,pos,at);
    if (const auto status=cudaGetLastError();status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}
