#pragma once

// CPU oracle for Atomic Engine fa190d7 Turbo3, ggml-turbo-quant.c (128-value groups).
#include <cmath>
#include <cstdint>
#include <cstring>

namespace turbo3_reference {
constexpr int values = 128;
constexpr int bytes = 66;
constexpr float centroids[16] = {
    -0.236085253f, -0.176638749f, -0.136559678f, -0.104832337f,
    -0.077886394f, -0.053665824f, -0.031243261f, -0.010162168f,
     0.010470113f,  0.031551077f,  0.053827894f,  0.078026885f,
     0.105005797f,  0.136559678f,  0.176638749f,  0.236085253f
};
constexpr float midpoints[15] = {
    -0.206362001f, -0.156599214f, -0.120696007f, -0.091359366f,
    -0.065776109f, -0.042454542f, -0.020702715f,  0.000153972f,
     0.021010595f,  0.042689485f,  0.065927390f,  0.091516341f,
     0.120782738f,  0.156599214f,  0.206362001f
};
constexpr float s1[128] = {
 -1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,
 -1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,
 -1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,
 -1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1};
constexpr float s2[128] = {
 1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,
 1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,
 1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
 1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1};

inline void wht(float *x, bool inverse = false) {
    const float *a = inverse ? s2 : s1, *b = inverse ? s1 : s2;
    for (int i=0;i<values;++i) x[i] *= a[i];
    for (int h=1;h<values;h*=2)
        for (int i=0;i<values;i+=2*h)
            for (int j=i;j<i+h;++j) {
                float u=x[j], v=x[j+h]; x[j]=u+v; x[j+h]=u-v;
            }
    for (int i=0;i<values;++i) x[i] *= 0.08838834764831845f*b[i];
}

// IEEE binary16 conversion through the compiler's scalar half type, with
// memcpy so the on-wire representation is independent of alignment/aliasing.
inline uint16_t to_half(float x) {
    _Float16 h = static_cast<_Float16>(x); uint16_t bits;
    std::memcpy(&bits, &h, sizeof bits); return bits;
}
inline float from_half(uint16_t bits) {
    _Float16 h; std::memcpy(&h, &bits, sizeof h); return static_cast<float>(h);
}
inline void encode_key(const float* src, uint8_t* dst, int width) {
    for (int b=0;b<width/32;++b) {
        float amax=0;
        for (int i=0;i<32;++i) amax=std::fmax(amax,std::fabs(src[b*32+i]));
        const float d=amax/127.0f, inv=d>0 ? 1.0f/d : 0.0f;
        const uint16_t h=to_half(d);
        std::memcpy(dst+width+2*b,&h,sizeof h);
        for (int i=0;i<32;++i) {
            const float q=std::fmin(127.0f,std::fmax(-127.0f,std::rint(src[b*32+i]*inv)));
            const int8_t code=static_cast<int8_t>(q);
            std::memcpy(dst+b*32+i,&code,1);
        }
    }
}
inline void decode_key(const uint8_t* src, float* dst, int width) {
    for (int b=0;b<width/32;++b) {
        uint16_t h; std::memcpy(&h,src+width+2*b,sizeof h);
        const float d=from_half(h);
        for (int i=0;i<32;++i) {
            int8_t code; std::memcpy(&code,src+b*32+i,1);
            dst[b*32+i]=float(code)*d;
        }
    }
}
inline int index(float x) {
    for (int i=0;i<15;++i) if (x<midpoints[i]) return i;
    return 15;
}
inline void encode(const float *src, uint8_t *dst) {
    float x[values], sum=0;
    for (int i=0;i<values;++i) { x[i]=src[i]; sum+=x[i]*x[i]; }
    const float norm=std::sqrt(sum), inv=norm>1e-10f ? 1.0f/norm : 0.0f;
    for (float &v:x) v*=inv;
    wht(x);
    std::memset(dst,0,bytes);
    float recon=0;
    for (int i=0;i<values;++i) {
        int q=index(x[i]);
        dst[2+i/2] |= static_cast<uint8_t>((q&15)<<((i%2)*4));
        recon+=centroids[q]*centroids[q];
    }
    recon=std::sqrt(recon);
    uint16_t h=to_half(recon>1e-10f ? norm/recon : norm);
    dst[0]=static_cast<uint8_t>(h); dst[1]=static_cast<uint8_t>(h>>8);
}
inline void decode(const uint8_t *src, float *dst) {
    const float norm=from_half(static_cast<uint16_t>(src[0] | (src[1]<<8)));
    for (int i=0;i<values;++i) {
        int q=(src[2+i/2]>>((i%2)*4))&15;
        dst[i]=centroids[q]*norm;
    }
    wht(dst,true);
}
}
