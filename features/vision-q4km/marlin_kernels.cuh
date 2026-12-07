#include <cuda_fp16.h>

__global__ void marlin_qwen_qkv(const uint16_t* y, const float* bias, int row0, int nbx, int heads, int hd,
                               float theta_scale, float qscale, uint16_t* q, uint16_t* k, uint16_t* v) {
    const int t = row0 + blockIdx.x, D = heads * hd, half = hd / 2, quarter = hd / 4;
    const int b = t / 4, r = t % 4;
    const int ty = 2 * (b / nbx) + r / 2, tx = 2 * (b % nbx) + r % 2;
    __shared__ float sc_cs[64], sc_sn[64];
    if (half <= 64) {
        for (int j = threadIdx.x; j < half; j += blockDim.x) {
            float sn, cs;
            sincosf((float) (j < quarter ? ty : tx) * powf(theta_scale, (float) (j % quarter)), &sn, &cs);
            sc_cs[j] = cs; sc_sn[j] = sn;
        }
        __syncthreads();
    }
    const uint16_t* yr = y + (size_t) blockIdx.x * 3 * D;
    for (int i = threadIdx.x; i < 2 * heads * half; i += blockDim.x) {
        const int part = i / (heads * half), rem = i % (heads * half), h = rem / half, j = rem % half;
        const int base = part * D + h * hd;
        const float a = h16(yr, base + j) + bias[base + j], c = h16(yr, base + j + half) + bias[base + j + half];
        float sn, cs;
        if (half <= 64) { cs = sc_cs[j]; sn = sc_sn[j]; }
        else sincosf((float) (j < quarter ? ty : tx) * powf(theta_scale, (float) (j % quarter)), &sn, &cs);
        uint16_t* dst = (part == 0 ? q : k) + (size_t) t * D + h * hd;
        const float sc = part == 0 ? qscale : 1.0f;
        dst[j] = f_to_f16bits((a * cs - c * sn) * sc);
        dst[j + half] = f_to_f16bits((a * sn + c * cs) * sc);
    }
    for (int e = threadIdx.x; e < D; e += blockDim.x) v[(size_t) t * D + e] = f_to_f16bits(h16(yr, 2 * D + e) + bias[2 * D + e]);
}

__global__ void marlin_ink_qkv(const uint16_t* y, const float* bias, int row0, int pw, int heads, int hd,
                              float theta_scale, float qscale, uint16_t* q, uint16_t* k, uint16_t* v) {
    const int t = row0 + blockIdx.x, D = heads * hd, half = hd / 2, pairs = half / 2;
    const int px = t == 0 ? 0 : (t - 1) % pw + 1, py = t == 0 ? 0 : (t - 1) / pw + 1;
    __shared__ float sc_c0[64], sc_s0[64], sc_c1[64], sc_s1[64];
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const float f = powf(theta_scale, (float) p);
        sincosf((float) px * f, &sc_s0[p], &sc_c0[p]);
        sincosf((float) py * f, &sc_s1[p], &sc_c1[p]);
    }
    __syncthreads();
    const uint16_t* yr = y + (size_t) blockIdx.x * 3 * D;
    const size_t out = (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const int j = i % hd, part = j / half, jj = j % half, pair = jj >> 1, e0 = i - (jj & 1);
        const float c = part ? sc_c1[pair] : sc_c0[pair], s = part ? sc_s1[pair] : sc_s0[pair];
        const float q0 = h16(yr, e0) + bias[e0], q1 = h16(yr, e0 + 1) + bias[e0 + 1];
        const float k0 = h16(yr, D + e0) + bias[D + e0], k1 = h16(yr, D + e0 + 1) + bias[D + e0 + 1];
        const float qv = (jj & 1) ? q0 * s + q1 * c : q0 * c - q1 * s;
        const float kv = (jj & 1) ? k0 * s + k1 * c : k0 * c - k1 * s;
        q[out + i] = f_to_f16bits(qv * qscale);
        k[out + i] = f_to_f16bits(kv);
        v[out + i] = f_to_f16bits(h16(yr, 2 * D + i) + bias[2 * D + i]);
    }
}

__global__ void marlin_pad_input(const uint16_t* src, uint16_t* dst, int rows, int k, int kp) {
    size_t count = size_t(rows)*kp;
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < count; i += size_t(blockDim.x)*gridDim.x) {
        int col = i % kp;
        dst[i] = col < k ? src[(i/kp)*k + col] : 0;
    }
}
__global__ void marlin_gelu_output(const uint16_t* src, uint16_t* dst, const float* bias,
                                   int rows, int total, int np, int n, int off, bool erf) {
    size_t count = size_t(rows) * n;
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < count; i += size_t(blockDim.x)*gridDim.x) {
        const int col = i % n;
        float x = __half2float(__ushort_as_half(src[(i/n)*np + col])) + bias[off + col];
        dst[(i/n)*total + off + col] = f_to_f16bits(erf ? d_gelu_erf(x) : d_gelu_tanh(x));
    }
}
__global__ void marlin_crop_output(const uint16_t* src, float* dst, int rows, int total, int np, int n, int off) {
    size_t count = size_t(rows)*n;
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < count; i += size_t(blockDim.x)*gridDim.x)
        dst[(i/n)*total + off + i%n] = __half2float(__ushort_as_half(src[(i/n)*np + i%n]));
}
