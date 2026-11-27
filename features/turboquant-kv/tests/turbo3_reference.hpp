#pragma once

// CPU oracle for Atomic Engine fa190d7 Turbo3, ggml-turbo-quant.c (128-value groups).
#include <cmath>
#include <cstdint>
#include <cstring>

namespace turbo3_reference {
constexpr int values = 128;
constexpr int bytes = 50;
constexpr float centroids[8] = {
    -0.190207f, -0.118786f, -0.066822f, -0.021663f,
     0.021663f,  0.066822f,  0.118786f,  0.190207f
};
constexpr float midpoints[7] = {
    -0.154496f, -0.092804f, -0.044243f, 0.000000f,
     0.044243f,  0.092804f,  0.154496f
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
    for (int i=0;i<7;++i) if (x<midpoints[i]) return i;
    return 7;
}
inline void encode(const float *src, uint8_t *dst) {
    float x[values], sum=0;
    for (int i=0;i<values;++i) { x[i]=src[i]; sum+=x[i]*x[i]; }
    const float norm=std::sqrt(sum), inv=norm>1e-10f ? 1.0f/norm : 0.0f;
    for (float &v:x) v*=inv;
    wht(x);
    std::memset(dst,0,bytes);
    float recon=0, dot=0;
    for (int i=0;i<values;++i) {
        int q=index(x[i]);
        dst[2+i/4] |= static_cast<uint8_t>((q&3)<<((i%4)*2));
        dst[34+i/8] |= static_cast<uint8_t>((q>>2)<<(i%8));
        recon+=centroids[q]*centroids[q];
        dot+=x[i]*centroids[q];
    }
    // Least-squares optimal scale <y,c>/||c||^2, matching the GPU encoder.
    uint16_t h=to_half(dot>0.0f && recon>1e-20f ? norm*dot/recon
                     : (recon>1e-10f ? norm/std::sqrt(recon) : norm));
    dst[0]=static_cast<uint8_t>(h); dst[1]=static_cast<uint8_t>(h>>8);
}
inline void decode(const uint8_t *src, float *dst) {
    const float norm=from_half(static_cast<uint16_t>(src[0] | (src[1]<<8)));
    for (int i=0;i<values;++i) {
        int q=((src[2+i/4]>>((i%4)*2))&3) |
              (((src[34+i/8]>>(i%8))&1)<<2);
        dst[i]=centroids[q]*norm;
    }
    wht(dst,true);
}
}
