#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace herd::inkling_expert {
namespace {
struct ControlTile { const float* cur[3]; const float* msg[3]; const void* w[3]; float* y[3]; };
__device__ __forceinline__ float reduce(float a) {
#pragma unroll
    for(int s=16;s;s/=2) a+=__shfl_xor_sync(0xffffffff,a,s);
    return a;
}
__global__ void ctrl_rows(ControlTile a,int n,int rank) {
    __shared__ float pa[8],pb[8],norm[2],part[2][32],cur[2304],msg[2304];
    const int j=blockIdx.y,t=threadIdx.x, first=blockIdx.x*2;
    float a0=0,b0=0;
    for(int i=t;i<n;i+=256) {
        cur[i]=a.cur[j][i]; msg[i]=a.msg[j][i]; a0+=cur[i]*cur[i]; b0+=msg[i]*msg[i];
    }
    a0=reduce(a0); b0=reduce(b0);
    if(t%32==0) { pa[t/32]=a0; pb[t/32]=b0; }
    __syncthreads();
    if(t<2) {
        float sum=0; const auto* p=t==0?pa:pb;
#pragma unroll
        for(int i=0;i<8;i++) sum+=p[i];
        norm[t]=1.f/sqrtf(sum/n+1e-6f);
    }
    __syncthreads();
    for(int i=t;i<n;i+=256) { cur[i]*=norm[0]; msg[i]*=norm[1]; }
    __syncthreads();
    const auto* w0 = static_cast<const uint16_t*>(a.w[j]) + size_t(first) * 2 * n;
    const auto* w1 = w0 + 2 * n;
    const bool paired = first + 1 < rank;
    // Both rows read the same normalized input. Carry two independent sums
    // to the original 1024-thread reduction tree and synchronize only once.
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        float z0 = 0, z1 = 0;
        for (int i = t + v * 256; i < 2 * n; i += 1024) {
            const float x = i < n ? cur[i] : msg[i - n];
            z0 += __uint_as_float(uint32_t(w0[i]) << 16) * x;
            if (paired) z1 += __uint_as_float(uint32_t(w1[i]) << 16) * x;
        }
        z0 = reduce(z0);
        z1 = reduce(z1);
        if (t % 32 == 0) {
            part[0][t / 32 + v * 8] = z0;
            part[1][t / 32 + v * 8] = z1;
        }
    }
    __syncthreads();
    if (t < 2 && first + t < rank) {
        float sum = 0;
#pragma unroll
        for (int k = 0; k < 32; ++k) sum += part[t][k];
        a.y[j][first + t] = sum;
    }
}
}

void control_down(const float* const* cur, const float* const* msg, const void* const* w,
                  float* const* y, int count, int width, int rank, cudaStream_t stream) {
    ControlTile a{};
    for (int j = 0; j < count; ++j) {
        a.cur[j] = cur[j];
        a.msg[j] = msg[j];
        a.w[j] = w[j];
        a.y[j] = y[j];
    }
    ctrl_rows<<<dim3((rank + 1) / 2, count), 256, 0, stream>>>(a, width, rank);
}
}
