#pragma once
#include "ink_attention_tile.cuh"
#include <math_constants.h>
#include <herd_kv/contract.hpp>

namespace herd::ink_tile {
namespace dense {
__device__ __forceinline__ void mma(float (&c)[4], const unsigned* a, const unsigned* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "r"(a[0]),"r"(a[1]),"r"(b[0]));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "r"(a[2]),"r"(a[3]),"r"(b[1]));
#else
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
#endif
}

template<bool Transpose>
__device__ __forceinline__ void load4(unsigned (&o)[4],const __half* p) {
    const auto addr=static_cast<unsigned>(__cvta_generic_to_shared(p));
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(o[0]),"=r"(o[1]),"=r"(o[2]),"=r"(o[3]) : "r"(addr) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(o[0]),"=r"(o[1]),"=r"(o[2]),"=r"(o[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ unsigned pack(float x,float y) {
    const __half2 h=__floats2half2_rn(x,y);
    unsigned bits;
    memcpy(&bits,&h,sizeof(bits));
    return bits;
}
}

// A warp owns 16 query tokens of one head; all GQA heads share a single
// 64-row unpack. Ampere's accumulator layout keeps the online softmax and
// all 128 output dimensions in registers, including the PV accumulation.
template<int Layout,int Group,bool Sparse=false>
__global__ void __launch_bounds__(Group*32,2) dense_prefill(Compressed<Layout> cache,
        const float* q,const float* r,const float* bias,const float* sink,const float* gate,float* output,
        int first,int rows,int heads,int kv_heads,int rel_dim,int extent,
        const herd::kv::Range* images=nullptr,int image_count=0) {
    using namespace dense;
    using namespace ink_codec;
    constexpr int KeyRows=64, Pitch=136, Tokens=16, Threads=Group*32;
    union Tile {
        __half kv[2][KeyRows][Pitch];
        __half q[Group][Tokens][Pitch];
        float out[Group][Tokens][width];
    };
    __shared__ __align__(16) Tile tile;
    __shared__ float lut[16];
    const int t=threadIdx.x, w=t/32, lane=t%32, y=lane/4, x=lane%4;
    const int kh=blockIdx.x, row0=(gridDim.y-1-blockIdx.y)*Tokens;
    const int hi=first+min(rows,row0+Tokens)-1;
    const int head=kh*Group+w;
    if constexpr (Layout!=3) if (t<8) lut[t]=t3[t];
    if constexpr (Layout==2) if (t<16) lut[t]=t4[t];
    // Rotate whole vectors in warp layout, then load native MMA Q fragments.
    for (int j=0;j<Tokens;++j) {
        const int row=row0+j;
        float z[4];
        #pragma unroll
        for(int i=0;i<4;++i) z[i]=row<rows ? q[(size_t(row)*heads+head)*width+lane+32*i]*0.08838834764831845f : 0.f;
        if constexpr (Layout==2 || Layout==3) rotate(z,s1,s2);
        #pragma unroll
        for(int i=0;i<4;++i) tile.q[w][j][lane+32*i]=__float2half(z[i]);
    }
    __syncwarp();
    unsigned qa[8][4];
    #pragma unroll
    for (int d=0;d<8;d+=2) {
        unsigned b[4];
        load4<false>(b,&tile.q[w][lane%16][16*d+8*(lane/16)]);
        qa[d][0]=b[0]; qa[d][1]=b[1]; qa[d][2]=b[2]; qa[d][3]=b[3];
        load4<false>(b,&tile.q[w][lane%16][16*(d+1)+8*(lane/16)]);
        qa[d+1][0]=b[0]; qa[d+1][1]=b[1]; qa[d+1][2]=b[2]; qa[d+1][3]=b[3];
    }
    const int row[2]={row0+y,row0+y+8};
    const size_t h[2]={size_t(row[0])*heads+head,size_t(row[1])*heads+head};
    float peak[2]={row[0]<rows ? sink[h[0]] : 0.f,row[1]<rows ? sink[h[1]] : 0.f};
    // mass is per lane; the sink lives in lane 0 of each four-lane subgroup.
    float mass[2]={x==0 ? 1.f : 0.f,x==0 ? 1.f : 0.f};
    float acc[16][4]{};
    __syncthreads();
    for (int base=0;base<=hi;base+=KeyRows) {
        for (int i=t;i<KeyRows*64;i+=Threads) {
            const int j=i/64,d=2*(i%64), key=base+j;
            unsigned k=0,v=0;
            if (key<=hi) {
                const auto* ck=static_cast<const uint8_t*>(cache.k);
                const auto* cv=static_cast<const uint8_t*>(cache.v);
                if constexpr (Layout==1 || Layout==4 || Layout==5) {
                    ck+=size_t(key)*kv_heads*136;
                    const float scale=scale16(ck+kv_heads*128+2*(kh*4+d/32));
                    const auto* codes=reinterpret_cast<const int8_t*>(ck)+kh*128+d;
                    k=pack(codes[0]*scale,codes[1]*scale);
                } else if constexpr (Layout==2) {
                    ck+=(size_t(key)*kv_heads+kh)*66;
                    const int code=ck[2+d/2]; const float sc=scale16(ck);
                    k=pack(lut[code&15]*sc,lut[code>>4]*sc);
                } else {
                    k=pack(key_component<Layout>(ck,key,kv_heads,kh,d),key_component<Layout>(ck,key,kv_heads,kh,d+1));
                }
                if constexpr (Layout!=3 && Layout!=4 && Layout!=5) {
                    cv+=(size_t(key)*kv_heads+kh)*50;
                    const int lo=cv[2+d/4]>>(2*(d%4)), up=cv[34+d/8]>>(d%8);
                    const float sc=scale16(cv);
                    if constexpr (Layout==1) v=pack(lut[(lo&3)|((up&1)<<2)]*sc,lut[((lo>>2)&3)|((up&2)<<1)]*sc);
                    else v=pack(t3[(lo&3)|((up&1)<<2)]*sc,t3[((lo>>2)&3)|((up&2)<<1)]*sc);
                } else {
                    v=pack(value_component<Layout>(cv,key,kv_heads,kh,d),value_component<Layout>(cv,key,kv_heads,kh,d+1));
                }
            }
            *reinterpret_cast<unsigned*>(&tile.kv[0][j][d])=k;
            *reinterpret_cast<unsigned*>(&tile.kv[1][j][d])=v;
        }
        __syncthreads();
        float score[8][4]{};
        #pragma unroll
        for (int n=0;n<8;++n) {
            #pragma unroll
            for (int d=0;d<8;d+=2) {
                unsigned b[4];
                load4<false>(b,&tile.kv[0][8*n+lane%8][16*d+8*(lane/8)]);
                mma(score[n],qa[d],b); mma(score[n],qa[d+1],b+2);
            }
        }
        const bool relative=first+row0-(base+KeyRows-1)<extent;
        const bool edge=base+KeyRows-1>first+row0 || row0+Tokens>rows;
        #pragma unroll
        for (int j=0;j<2;++j) {
            float m=Sparse ? -CUDART_INF_F : peak[j];
            #pragma unroll
            for (int n=0;n<8;++n) {
                #pragma unroll
                for (int e=0;e<2;++e) {
                    const int distance=first+row[j]-(base+8*n+2*x+e);
                    float s=-CUDART_INF_F;
                    if (!edge || (row[j]<rows && distance>=0)) {
                        s=score[n][2*j+e];
                        if (relative && distance<extent) {
                            const float* rr=r+h[j]*rel_dim;
                            const float* rb=bias+size_t(distance)*rel_dim;
                            if (rel_dim==16) {
                                #pragma unroll
                                for(int i=0;i<16;++i) s=fmaf(rr[i],rb[i],s);
                            } else for (int i=0;i<rel_dim;++i) s=fmaf(rr[i],rb[i],s);
                        }
                    }
                    score[n][2*j+e]=s;
                    m=fmaxf(m,s);
                }
            }
            m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,1));
            m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,2));
            if constexpr (Sparse) {
                // Discard a 64-row block only when its total softmax mass is
                // bounded by 64*exp(-32) relative to an already seen score.
                // Keeping local blocks exact preserves positional bias and
                // an earlier peak remains a valid lower bound on final peak.
                bool mandatory=first+row[j]-(base+KeyRows-1)<1024 || base==0;
                for (int i=0;!mandatory && i<image_count;++i) {
                    const auto span=images[i];
                    mandatory=span.count && span.first<unsigned(base+KeyRows) &&
                        (span.first>=unsigned(base) || span.count>unsigned(base)-span.first);
                }
                if (!mandatory && m < peak[j]-32.f) {
                    #pragma unroll
                    for (int n=0;n<8;++n) {
                        score[n][2*j]=-CUDART_INF_F;
                        score[n][2*j+1]=-CUDART_INF_F;
                    }
                }
            }
            m=fmaxf(m,peak[j]);
            const float scale=__expf(peak[j]-m);
            peak[j]=m;
            mass[j]*=scale;
            // Unconditional rescale replaces the warp any-guard (a serial
            // branch tree on mp_21, CF-07): when scale==1 the multiply is
            // an exact identity for every bit pattern (incl. inf/nan/-0),
            // so results stay bit-identical. Prefill path, 0 B SMEM delta.
            #pragma unroll
            for (int n=0;n<16;++n) { acc[n][2*j]*=scale; acc[n][2*j+1]*=scale; }
            #pragma unroll
            for (int n=0;n<8;++n) {
                #pragma unroll
                for (int e=0;e<2;++e) {
                    float& s=score[n][2*j+e];
                    s=__expf(s-m);
                    mass[j]+=s;
                }
            }
        }
        if constexpr (Sparse) {
            bool nonzero=false;
            #pragma unroll
            for (int n=0;n<8;++n)
                for (int e=0;e<4;++e) nonzero |= score[n][e]!=0.f;
            // Every warp must agree before bypassing the shared-memory MMA.
            if (!__syncthreads_count(nonzero)) continue;
        }
        #pragma unroll
        for (int k=0;k<4;++k) {
            const float* s0=score[2*k]; const float* s1=score[2*k+1];
            const unsigned p[4]={pack(s0[0],s0[1]),pack(s0[2],s0[3]),pack(s1[0],s1[1]),pack(s1[2],s1[3])};
            #pragma unroll
            for (int n=0;n<16;n+=2) {
                unsigned b[4];
                load4<true>(b,&tile.kv[1][16*k+lane%16][8*n+8*(lane/16)]);
                mma(acc[n],p,b); mma(acc[n+1],p,b+2);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j=0;j<2;++j) {
        float denom=mass[j]+__shfl_xor_sync(0xffffffffu,mass[j],1);
        denom+=__shfl_xor_sync(0xffffffffu,denom,2);
        const float inv=1.f/denom;
        #pragma unroll
        for(int n=0;n<16;++n) {
           tile.out[w][y+8*j][8*n+2*x]=acc[n][2*j]*inv;
           tile.out[w][y+8*j][8*n+2*x+1]=acc[n][2*j+1]*inv;
        }
    }
    __syncwarp();
    for (int j=0;j<Tokens && row0+j<rows;++j) {
        float out[4];
        #pragma unroll
        for(int i=0;i<4;++i) out[i]=tile.out[w][j][lane+32*i];
        const size_t off=(size_t(row0+j)*heads+head)*width;
        finish<Layout!=5>(out,1.f,gate+off,output+off);
    }
}
}
