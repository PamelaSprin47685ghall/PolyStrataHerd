#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace herd::ink_codec {
static __constant__ float t3[8]={-.190207f,-.118786f,-.066822f,-.021663f,.021663f,.066822f,.118786f,.190207f};
static __constant__ float t4[16]={-.236085253f,-.176638749f,-.136559678f,-.104832337f,-.077886394f,-.053665824f,-.031243261f,-.010162168f,.010470113f,.031551077f,.053827894f,.078026885f,.105005797f,.136559678f,.176638749f,.236085253f};
static __constant__ unsigned s1[4]={0xE46A0359u,0x42F85949u,0xA4C63BBBu,0x49F250A9u};
static __constant__ unsigned s2[4]={0x16ACEE90u,0x3F628FDCu,0xB7A5357Au,0xBEA56562u};
static __device__ __forceinline__ float scale16(const uint8_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }
static __device__ __forceinline__ float sign(float x,const unsigned* s,int d) { return (s[d/32]>>(d%32))&1 ? -x : x; }
static __device__ __forceinline__ float wht(float x,float* buf,int d) {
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
static __device__ __forceinline__ float unpack_saw(const uint8_t* p,int width,int kh,int d) {
    const int nib=(p[kh*64+d/2]>>(4*(d%2)))&15;
    return float(nib<8 ? nib : nib-16)*scale16(p+width/2+kh*2);
}
template<int Layout>
__device__ __forceinline__ float key_component(const uint8_t* k,size_t row,int heads,int kh,int d) {
    k+=row*heads*((Layout==1 || Layout==4 || Layout==5) ? 136 : 66);
    if constexpr(Layout==1 || Layout==4 || Layout==5) {
        const int c=kh*128+d;
        return reinterpret_cast<const int8_t*>(k)[c]*scale16(k+heads*128+2*(c/32));
    } else if constexpr(Layout==2) {
        k+=kh*66;
        return t4[(k[2+d/2]>>(4*(d%2)))&15]*scale16(k);
    } else return unpack_saw(k,heads*128,kh,d);
}
template<int Layout>
__device__ __forceinline__ float value_component(const uint8_t* v,size_t row,int heads,int kh,int d) {
    if constexpr(Layout==5) {
        const int col=kh*128+d, group=(col%256)/32;
        const auto* p=v+(row*(heads/2)+col/256)*144;
        const auto* s=p+4;
        int scale,minimum;
        if (group<4) { scale=s[group]&63; minimum=s[group+4]&63; }
        else { scale=(s[group+4]&15)|((s[group-4]>>6)<<4);
               minimum=(s[group+4]>>4)|((s[group]>>6)<<4); }
        const int q=p[16+(group/2)*32+(col%32)];
        return scale16(p)*scale*((group&1)?q>>4:q&15)-scale16(p+2)*minimum;
    }
    v+=row*heads*((Layout==3 || Layout==4) ? 66 : 50);
    if constexpr(Layout==3) return unpack_saw(v,heads*128,kh,d);
    else if constexpr(Layout==4) {
        v+=kh*66;
        return t4[(v[2+d/2]>>(4*(d%2)))&15]*scale16(v);
    }
    else {
        v+=kh*50;
        const unsigned id=((v[2+d/4]>>(2*(d%4)))&3)|(((v[34+d/8]>>(d%8))&1)<<2);
        return t3[id]*scale16(v);
    }
}
}
